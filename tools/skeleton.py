"""From the joints each camera saw to a clean game skeleton. Used by tools/process.py.

  solve()      one 3D body for the whole take. The solver is aniposelib's (BSD-2, Anipose project):
               every camera counts as much as it is sure of the joint, bones keep their length, and
               movement stays smooth. So an arm that only one camera sees well is still placed: its
               length says how far away it is.
  animate()    those points as bone rotations on the skeleton below (our own code)
  write_bvh()  the animation file
  positions()  where the finished skeleton's joints are, to check it against the videos

One bone per body segment: thigh, calf, foot; shoulder, upper arm, forearm, hand. Names are
Mixamo's, which retargeting tools know. The rest pose is a T-pose, facing +Z, Y up.
The hand follows the forearm: the body model sees no fingers, so its own angle is not known.
"""

import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

HALPE = ("Nose LEye REye LEar REar LShoulder RShoulder LElbow RElbow LWrist RWrist LHip RHip LKnee RKnee LAnkle RAnkle "
         "Head Neck Hip LBigToe RBigToe LSmallToe RSmallToe LHeel RHeel").split()
J = {n: i for i, n in enumerate(HALPE)}
RIGID = [("LHip", "RHip"), ("LShoulder", "RShoulder"), ("LEar", "REar"), ("LEar", "Nose"), ("REar", "Nose"),
         ("LEar", "Head"), ("REar", "Head"), ("Hip", "LHip"), ("Hip", "RHip"), ("Neck", "LShoulder"), ("Neck", "RShoulder"),
         *[(s + a, s + b) for s in "LR" for a, b in (("Shoulder", "Elbow"), ("Elbow", "Wrist"), ("Hip", "Knee"), ("Knee", "Ankle"),
                                                     ("Ankle", "BigToe"), ("Ankle", "SmallToe"), ("Ankle", "Heel"),
                                                     ("Heel", "BigToe"), ("BigToe", "SmallToe"))]]
BENDY = [("Hip", "Neck"), ("Neck", "LEar"), ("Neck", "REar"), ("LShoulder", "LHip"), ("RShoulder", "RHip")]

PARENT = {"Hips": None, "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck"}
for _s in ("Left", "Right"):
    PARENT |= {f"{_s}Shoulder": "Chest", f"{_s}Arm": f"{_s}Shoulder", f"{_s}ForeArm": f"{_s}Arm", f"{_s}Hand": f"{_s}ForeArm",
               f"{_s}UpLeg": "Hips", f"{_s}Leg": f"{_s}UpLeg", f"{_s}Foot": f"{_s}Leg"}
TIPS = ("Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot")


def camera_group(calib: dict, names: list[str]):
    from aniposelib.cameras import Camera, CameraGroup
    return CameraGroup([Camera(name=n, size=calib[n]["size"], matrix=np.array(calib[n]["matrix"]), dist=np.array(calib[n]["distortions"]),
                               rvec=np.array(calib[n]["rotation"]), tvec=np.array(calib[n]["translation"])) for n in names])


def trust(seen: np.ndarray, sizes: list) -> np.ndarray:
    """0 to 1 for each camera, frame and joint. A joint at the picture's edge is a guess at one outside it."""
    w = np.clip((seen[..., 2] - 0.3) / 0.5, 0, 1)
    for c, (width, height) in enumerate(sizes):
        x, y = seen[c, ..., 0], seen[c, ..., 1]
        w[c][(x < 0.02 * width) | (x > 0.98 * width) | (y < 0.01 * height) | (y > 0.99 * height)] = 0
    return np.nan_to_num(w)


def first_guess(group, xy: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Plain weighted triangulation; not a number where fewer than two cameras are sure."""
    flat = np.stack([c.undistort_points(xy[i].reshape(-1, 2)).reshape(xy[i].shape) for i, c in enumerate(group.cameras)])
    rows = []
    for i, c in enumerate(group.cameras):
        M = c.get_extrinsics_mat()
        rows += [w[i][..., None] * (flat[i][..., k:k + 1] * M[2] - M[k]) for k in (0, 1)]
    X = np.linalg.svd(np.stack(rows, -2))[2][..., -1, :]
    X = X[..., :3] / X[..., 3:]
    X[(w > 0.3).sum(0) < 2] = np.nan
    return X


def solve_part(job: tuple) -> np.ndarray:
    calib, names, xy, w, start, smooth = job
    warnings.filterwarnings("ignore", message="(?s).*object mode")  # numba, about aniposelib's code
    pairs = lambda names_: [[J[a], J[b]] for a, b in names_]
    # Smoothness is on the change of acceleration, which leaves a fast punch fast.
    return camera_group(calib, names).optim_points(
        xy, start, constraints=pairs(RIGID), constraints_weak=pairs(BENDY), scores=w, scale_smooth=smooth,
        scale_length=3, scale_length_weak=0.5, reproj_error_threshold=8, n_deriv_smooth=3)


def solve(calib: dict, names: list[str], seen: np.ndarray, smooth: float = 1.0) -> np.ndarray:
    """seen: (cameras, frames, 26, 3) pixels and confidence -> (frames, 26, 3) meters.
    Solved in overlapping parts, side by side, and faded from one into the next."""
    w = trust(seen, [calib[n]["size"] for n in names])
    xy = np.where(w[..., None] > 0, seen[..., :2], np.nan)
    start = first_guess(camera_group(calib, names), np.nan_to_num(xy), w)
    lost = np.isnan(start[..., 0]).all(0)
    if lost.any():
        raise SystemExit(f"FAILED: never seen by two cameras at once: {[n for n, gone in zip(HALPE, lost) if gone]}")
    n, lap = len(start), 30
    start = np.apply_along_axis(lambda v: np.interp(np.arange(n), np.flatnonzero(np.isfinite(v)), v[np.isfinite(v)]), 0, start)
    edges = np.linspace(0, n, max(1, round(n / 200)) + 1).round().astype(int)
    parts = [(max(0, a - lap), min(n, b + lap)) for a, b in zip(edges, edges[1:])]
    with ProcessPoolExecutor(min(6, len(parts)), mp_context=multiprocessing.get_context("spawn")) as pool:
        solved = list(pool.map(solve_part, [(calib, names, xy[:, a:b], w[:, a:b], start[a:b], smooth) for a, b in parts]))
    total, weight = np.zeros_like(start), np.zeros((n, 1, 1))
    for (a, b), X in zip(parts, solved):
        k = np.arange(b - a)
        fade = np.minimum(1 if a == 0 else np.clip((k + 1) / (2 * lap + 1), 0, 1), 1 if b == n else np.clip((b - a - k) / (2 * lap + 1), 0, 1))
        fade = (np.ones(b - a) * fade)[:, None, None]
        total[a:b] += fade * X
        weight[a:b] += fade
    return total / weight


def steady(points: np.ndarray, fps: float) -> np.ndarray:
    """Take the shake out of joints that are nearly still, such as planted feet, and leave fast ones alone."""
    calm = gaussian_filter1d(points, 0.13 * fps, axis=0)
    speed = np.linalg.norm(np.gradient(gaussian_filter1d(points, 0.04 * fps, axis=0), axis=0), axis=-1) * fps
    # The fastest moment nearby decides, so a punch is not softened at its start or end.
    speed = gaussian_filter1d(maximum_filter1d(speed, 2 * round(0.13 * fps) + 1, axis=0), 0.06 * fps, axis=0)
    fast = np.clip((speed - 0.25) / 0.75, 0, 1)[..., None]  # still below 0.25 m/s, untouched above 1 m/s
    return fast * points + (1 - fast) * calm


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(along: np.ndarray, side: np.ndarray) -> np.ndarray:
    """Rotation matrices with y exactly along the bone and x as near to 'side' as that allows."""
    y = unit(along)
    x = unit(side - (side * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], -1)


def hinge(upper: np.ndarray, lower: np.ndarray, sign: float, fallback: np.ndarray, sigma: float) -> np.ndarray:
    """The axis an elbow or knee bends around. A straight limb does not show it, so there it
    comes from the frames around it and from the fallback."""
    n = sign * np.cross(unit(upper), unit(lower))
    bent = np.clip((np.linalg.norm(n, axis=-1, keepdims=True) - 0.2) / 0.3, 0, 1)  # from 12 degrees of bend, fully at 30
    return unit(gaussian_filter1d(bent * n + 0.2 * unit(fallback), sigma, axis=0))


def animate(points: np.ndarray, fps: float) -> dict:
    """The skeleton (offsets in the rest pose) and every bone's rotation in every frame."""
    p = {n: points[:, i][:, [1, 2, 0]] for n, i in J.items()}  # Z up -> Y up, as Pose2Sim writes it
    hip, neck = (p["LHip"] + p["RHip"]) / 2, (p["LShoulder"] + p["RShoulder"]) / 2
    skull = (p["LEar"] + p["REar"]) / 2
    toes = {s: (p[s + "BigToe"] + p[s + "SmallToe"]) / 2 for s in "LR"}
    length = lambda a, b: float(np.median(np.linalg.norm(a - b, axis=-1)))
    both = lambda a, b: (length(p["L" + a], p["L" + b]) + length(p["R" + a], p["R" + b])) / 2  # left and right alike
    trunk, sigma = length(hip, neck), 0.1 * fps
    low = 0.15 * trunk  # the hips bone; the rest of the back is the spine and chest bones, half each

    up, across, wide = neck - hip, p["LHip"] - p["RHip"], p["LShoulder"] - p["RShoulder"]
    x = unit(across)
    y = unit(up - (up * x).sum(-1, keepdims=True) * x)
    up = neck - (hip + low * y)
    back = length(neck, hip + low * y)
    world = {"Hips": np.stack([x, y, np.cross(x, y)], -1)}

    offset = {"Hips": np.zeros(3), "Spine": np.array([0, low, 0]), "Chest": np.array([0, back / 2, 0]), "Neck": np.array([0, back / 2, 0]),
              "Head": np.array([0, length(neck, skull), 0])}
    tip = {"Head": np.array([0, length(skull, p["Head"]), 0])}
    world["Chest"] = frame(up, wide)
    world["Spine"] = frame(up, unit(across) + unit(wide))
    ears = p["LEar"] - p["REar"]
    world["Neck"] = frame(skull - neck, unit(ears) + unit(wide))
    world["Head"] = frame(p["Head"] - skull, ears)

    foot_len = np.mean([length(p[s + "Ankle"], toes[s]) for s in "LR"])
    drop = np.mean([np.median(np.sort((p[s + "Ankle"] - toes[s])[:, 1])[len(points) // 4:3 * len(points) // 4]) for s in "LR"])
    drop = float(np.clip(drop, 0.02, 0.7 * foot_len))
    flat = np.array([0, -drop, np.sqrt(foot_len**2 - drop**2)])  # ankle to toes when standing
    for s, name, d in (("L", "Left", 1.0), ("R", "Right", -1.0)):
        out = np.array([d, 0, 0])
        offset |= {name + "Shoulder": np.array([0, back / 2, 0]), name + "Arm": out * length(p["LShoulder"], p["RShoulder"]) / 2,
                   name + "ForeArm": out * both("Shoulder", "Elbow"), name + "Hand": out * both("Elbow", "Wrist"),
                   name + "UpLeg": out * length(p["LHip"], p["RHip"]) / 2, name + "Leg": np.array([0, -both("Hip", "Knee"), 0]),
                   name + "Foot": np.array([0, -both("Knee", "Ankle"), 0])}
        tip |= {name + "Hand": out * 0.6 * both("Elbow", "Wrist") * 0.65, name + "Foot": flat}

        chest_up = world["Chest"][..., 1]
        rest_arm = frame(out, np.array([0, 1.0, 0]))
        world[name + "Shoulder"] = frame(d * wide, chest_up) @ rest_arm.T
        upper, lower = p[s + "Elbow"] - p[s + "Shoulder"], p[s + "Wrist"] - p[s + "Elbow"]
        # In the T-pose (palms down) an elbow bends forward: its axis is up on the left arm, down on the right.
        swing = np.stack([Rotation.align_vectors(u[None], (c @ out)[None])[0].as_matrix() @ c[:, 1]
                          for u, c in zip(unit(upper), world["Chest"])])
        axis = hinge(upper, lower, -d, swing, sigma)
        world[name + "Arm"] = frame(upper, axis) @ rest_arm.T
        world[name + "ForeArm"] = frame(lower, axis) @ rest_arm.T
        world[name + "Hand"] = world[name + "ForeArm"]

        thigh, calf, sole = p[s + "Knee"] - p[s + "Hip"], p[s + "Ankle"] - p[s + "Knee"], toes[s] - p[s + "Ankle"]
        left = np.array([1.0, 0, 0])  # a knee's axis points to the body's left
        knee = hinge(thigh, calf, 1.0, np.cross(sole, calf), sigma)
        world[name + "UpLeg"] = frame(thigh, knee) @ frame(np.array([0, -1.0, 0]), left).T
        world[name + "Leg"] = frame(calf, knee) @ frame(np.array([0, -1.0, 0]), left).T
        world[name + "Foot"] = frame(sole, knee) @ frame(flat, left).T
    return {"offset": offset, "tip": tip, "world": world, "root": hip, "fps": fps}


def positions(rig: dict) -> dict[str, np.ndarray]:
    """Joint -> (frames, 3) in the calibration's own axes, walked down the finished skeleton."""
    at = {"Hips": rig["root"]}
    for b, parent in PARENT.items():
        if parent:
            at[b] = at[parent] + rig["world"][parent] @ rig["offset"][b]
    for b in TIPS:
        at[b + "Tip"] = at[b] + rig["world"][b] @ rig["tip"][b]
    return {b: v[:, [2, 0, 1]] for b, v in at.items()}


def write_bvh(rig: dict, path: Path) -> None:
    order, head = [], ["HIERARCHY"]

    def joint(b: str, depth: int) -> None:
        order.append(b)
        pad = "\t" * depth
        o = rig["offset"][b]
        head.extend([f"{pad}{'JOINT' if PARENT[b] else 'ROOT'} {b}", pad + "{", f"{pad}\tOFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}",
                     f"{pad}\tCHANNELS " + ("3 " if PARENT[b] else "6 Xposition Yposition Zposition ") + "Zrotation Xrotation Yrotation"])
        for c in (c for c, q in PARENT.items() if q == b):
            joint(c, depth + 1)
        if b in TIPS:
            o = rig["tip"][b]
            head.extend([f"{pad}\tEnd Site", f"{pad}\t{{", f"{pad}\t\tOFFSET {o[0]:.5f} {o[1]:.5f} {o[2]:.5f}", f"{pad}\t}}"])
        head.append(pad + "}")

    joint("Hips", 0)
    columns = [rig["root"]]
    for b in order:
        R = rig["world"][b]
        if PARENT[b]:
            R = np.swapaxes(rig["world"][PARENT[b]], -1, -2) @ R
        e = np.unwrap(Rotation.from_matrix(R).as_euler("ZXY"), axis=0)
        columns.append(np.degrees(e))
    data = np.hstack(columns)
    head += ["MOTION", f"Frames: {len(data)}", f"Frame Time: {1 / rig['fps']:.8f}"]
    path.write_text("\n".join(head + [" ".join(f"{v:.5f}" for v in row) for row in data]) + "\n")
