"""Turn a synced take into an animated skeleton.

    .venv/bin/python tools/process.py takes/<stamp> [--calib takes/calib_<stamp>]

  takes/<stamp>/videos/<camera>.mp4  (tools/ingest.py) + the newest Calib.toml (tools/calibrate.py)
    -> takes/<stamp>/<stamp>.bvh     the animation, for Blender or a game engine
    -> takes/<stamp>/overlay.mp4     the 3D skeleton drawn back over every camera: if it sits
                                     on the body in all of them, the capture is right
    -> takes/<stamp>/preview.png     the BVH as stick figures, front and side
    -> takes/<stamp>/result.json     how far off the skeleton is in each camera, in pixels

Pose2Sim (BSD-3) finds the joints in each video, with RTMPose. This file times the
cameras to each other by the moving body, and tools/skeleton.py turns the joints into
one body with fixed bone lengths and writes the animation. (Pose2Sim's own last steps
fit a medical skeleton instead: kneecaps, five vertebrae, three bones per foot.)
"""

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("MPLBACKEND", "Agg")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import skeleton  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def newest_calibration() -> Path | None:
    found = sorted((ROOT / "takes").glob("calib_*/Calib.toml"), key=lambda p: p.stat().st_mtime)
    return found[-1].parent if found else None


def set_up(take: Path, calib: dict, work: Path) -> list[str]:
    """A Pose2Sim project with cameras named cam01, cam02...: it pairs videos with the
    calibration by sorting on the last number in the name, which real names would confuse."""
    names = sorted(p.stem for p in (take / "videos").glob("*.mp4"))
    missing = [n for n in names if n not in calib]
    if missing or len(names) < 2:
        raise SystemExit(f"FAILED: videos {names}, but the calibration has {[k for k in calib if k != 'metadata']}")
    for old in work.glob("*"):
        if old.name != "pose":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    (work / "videos").mkdir(parents=True)
    for i, n in enumerate(names, 1):
        (work / "videos" / f"cam{i:02}.mp4").symlink_to((take / "videos" / f"{n}.mp4").resolve())
    return names


def performer(work: Path, cam: int) -> np.ndarray:
    """(frames, 26, 3) x, y, confidence: the biggest person in each frame of this camera.
    (Pose2Sim leaves an empty entry for everyone who has left the picture.)"""
    out = []
    for f in sorted((work / "pose").glob(f"cam{cam:02}*json/*.json")):
        people = [np.array(p["pose_keypoints_2d"], float).reshape(-1, 3) for p in json.loads(f.read_text())["people"]]
        people = [k for k in people if np.isfinite(k).all()]
        out.append(max(people, key=lambda k: np.ptp(k[k[:, 2] > 0.3, 1]) if (k[:, 2] > 0.3).sum() > 3 else 0)
                   if people else np.zeros((26, 3)))
    return np.array(out)


def time_cameras(joints: np.ndarray, calib: dict, names: list[str], fps: float) -> dict:
    """How late each camera's picture is, in frames, from the moving body itself.

    Sound syncs a take to a few hundredths of a second at best, and each phone has its own lag
    between sound and picture. But the cameras' positions are known, so at the right time shift
    a wrist seen by one camera must lie on the line that another camera's wrist draws in it."""
    seen, pose = {}, {}
    for k, n in zip(joints, names):
        c = calib[n]
        xy = cv2.undistortPoints(k[..., :2].reshape(-1, 1, 2), np.array(c["matrix"]), np.array(c["distortions"]))
        seen[n] = xy.reshape(len(k), -1, 2)[:, 5:17], k[:, 5:17, 2] > 0.6
        pose[n] = cv2.Rodrigues(np.array(c["rotation"]))[0], np.array(c["translation"]), c["matrix"][0][0]
    shifts, pairs = np.arange(-6, 6.01, 0.1), {}
    for a, b in itertools.combinations(names, 2):
        (pa, oka), (pb, okb), (Ra, ta, _), (Rb, tb, f) = seen[a], seen[b], pose[a], pose[b]
        R = Rb @ Ra.T
        t = tb - R @ ta
        E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
        k = np.arange(8, min(len(pa), len(pb)) - 8)
        line = np.concatenate([pa[k], np.ones((len(k), 12, 1))], -1) @ E.T
        line = line / np.linalg.norm(line[..., :2], axis=-1, keepdims=True)
        # Only fast joints tell time, and only movement across the line shows.
        fast = np.abs(np.einsum("fji,fji->fj", pb[k + 1] - pb[k - 1], line[..., :2])) * f > 8
        good = oka[k] & fast & np.all([okb[k + d] for d in range(-7, 8)], axis=0)
        if good.sum() < 40:
            continue
        cost = []
        for s in shifts:
            j = int(np.floor(s))
            q = (1 - (s - j)) * pb[k + j] + (s - j) * pb[k + j + 1]
            cost.append(np.median(np.abs((line[..., :2] * q).sum(-1) + line[..., 2])[good]) * f)
        m = int(np.argmin(cost))
        pairs[a, b] = float(shifts[m]), float(cost[m]), float(np.interp(0, shifts, cost)), int(good.sum())
    for (a, b), (s, best, now, count) in pairs.items():
        print(f"  {b} is {s * 1000 / fps:+.0f} ms against {a}: joints miss by {best:.1f} px there, {now:.1f} px as synced ({count} fast joints)")
    result = {n: 0.0 for n in names}
    linked = {names[-1]} | {n for p in pairs for n in p}
    if len(linked) < len(names) or any(abs(v[0]) > 5.5 for v in pairs.values()):
        print("  too little fast movement to time the cameras: keeping the sound sync")
        return {"frames_late": result, "from": "sound"}
    A = [[(n == b) - (n == a) for n in names] for a, b in pairs] + [[n == names[-1] for n in names]]
    y = [v[0] for v in pairs.values()] + [0]
    late = np.linalg.lstsq(np.array(A, float), np.array(y), rcond=None)[0]
    left = float(np.abs(np.array(A, float) @ late - y).max())
    print(f"  the pairs agree to {left * 1000 / fps:.0f} ms")
    if left > 0.5:
        return {"frames_late": result, "from": "sound", "pairs_disagree_ms": round(left * 1000 / fps)}
    return {"frames_late": {n: round(float(v), 2) for n, v in zip(names, late)}, "from": "movement",
            "pairs_agree_ms": round(left * 1000 / fps, 1)}


def shift(seen: np.ndarray, late: float) -> np.ndarray:
    """One camera's joints as they were 'late' frames on, between frames where needed."""
    k, j, w = np.arange(len(seen)), int(np.floor(late)), late - np.floor(late)
    a, b = (seen[np.clip(k + j + d, 0, len(seen) - 1)] for d in (0, 1))
    out = (1 - w) * a + w * b
    out[..., 2] = np.minimum(a[..., 2], b[..., 2])
    out[(k + j < 0) | (k + j + 1 >= len(seen)), :, 2] = 0  # this camera was not filming yet, or no longer
    return out


def find_joints(work: Path, mode: str) -> None:
    """Pose2Sim's first step, on the GPU. The slow part, and the same whatever comes after: kept between runs."""
    made, key = work / "pose" / "made_from.json", json.dumps(
        [mode, [(v.resolve().name, v.stat().st_mtime) for v in sorted(work.glob("videos/*"))]])
    if made.exists() and made.read_text() == key:
        print("joints already found in an earlier run")
        return
    shutil.rmtree(work / "pose", ignore_errors=True)
    import onnxruntime
    onnxruntime.preload_dlls()
    from Pose2Sim import Pose2Sim
    gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    here = Path.cwd()
    os.chdir(work)
    try:
        Pose2Sim.poseEstimation({
            "project": {"project_dir": str(work), "multi_person": False, "frame_range": "all"},
            "pose": {"pose_model": "Body_with_feet", "mode": mode, "device": "CUDA" if gpu else "CPU", "backend": "onnxruntime",
                     "display_detection": False, "run_pose_editor": False, "save_video": "none", "overwrite_pose": True}})
    finally:
        os.chdir(here)
    made.write_text(key)


def compare(calib: dict, names: list[str], seen: np.ndarray, at: dict) -> dict:
    """Pixels between the finished skeleton and the joints each camera saw for itself, where it was sure."""
    group, out = skeleton.camera_group(calib, names), {}
    sure = skeleton.trust(seen, [calib[n]["size"] for n in names]) > 0.9
    bones = {"Arm": "Shoulder", "ForeArm": "Elbow", "Hand": "Wrist", "UpLeg": "Hip", "Leg": "Knee", "Foot": "Ankle"}
    pairs = [(side + b, skeleton.J[side[0] + j]) for side in ("Left", "Right") for b, j in bones.items()]
    px = np.stack([group.project(at[b]).reshape(len(names), -1, 2) for b, _ in pairs], 2)
    ids = [j for _, j in pairs]
    miss = np.linalg.norm(px - seen[:, :, ids, :2], axis=-1)
    for c, n in enumerate(names):
        good, body = sure[c][:, ids], seen[c][sure[c].sum(1) > 20, :, 1]
        out[n] = {"median_px": round(float(np.median(miss[c][good])), 1), "95th_px": round(float(np.percentile(miss[c][good], 95)), 1),
                  "body_height_px": round(float(np.median(np.ptp(body, axis=1)))) if len(body) else None}
    return out


def overlay(take: Path, calib: dict, names: list[str], at: dict, first: int, late: dict, fps: float) -> None:
    """Draw the finished skeleton, bone for bone what is in the BVH, over every camera."""
    group, height = skeleton.camera_group(calib, names), 640
    px = {b: group.project(v).reshape(len(names), -1, 2) for b, v in at.items()}
    lines = [(p, b) for b, p in skeleton.PARENT.items() if p and "Shoulder" not in b] + [(b, b + "Tip") for b in skeleton.TIPS]
    count = len(at["Hips"])
    widths = [int(calib[n]["size"][0] * height / calib[n]["size"][1]) // 2 * 2 for n in names]

    def camera(c: int):
        w, h = (int(v) for v in calib[names[c]]["size"])
        skip = first + round(late[names[c]])  # each camera shows its own frame for this moment
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(0, skip - 0.5) / fps:.4f}", "-i", str(take / "videos" / f"{names[c]}.mp4"),
                               # passthrough: ffmpeg otherwise shows the first frame twice, and the rest late
                               "-fps_mode", "passthrough", "-frames:v", str(count + min(0, skip)),
                               "-vf", f"scale={widths[c]}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
        size, blank = widths[c] * height * 3, np.zeros((height, widths[c], 3), np.uint8)
        for k in range(count):
            raw = ff.stdout.read(size) if k + skip >= 0 else b""
            img = np.frombuffer(raw, np.uint8).reshape(height, widths[c], 3).copy() if len(raw) == size else blank.copy()
            for a, b in lines:
                ends = [tuple(int(v) for v in np.clip(px[q][c, k] * height / h, -9999, 9999)) for q in (a, b)]
                cv2.line(img, *ends, (255, 160, 60) if "Left" in b else (80, 80, 255) if "Right" in b else (240, 240, 240), 3, cv2.LINE_AA)
            yield img
        ff.stdout.close()
        ff.wait()

    out = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sum(widths)}x{height}", "-r", str(fps),
                            "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
                            str(take / "overlay.mp4")], stdin=subprocess.PIPE)
    for tiles in zip(*(camera(c) for c in range(len(names)))):
        out.stdin.write(np.hstack(tiles).tobytes())
    out.stdin.close()
    if out.wait():
        raise SystemExit("FAILED: ffmpeg could not write overlay.mp4")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", type=Path)
    ap.add_argument("--calib", type=Path, help="calibration take (default: the newest one)")
    ap.add_argument("--smooth", type=float, default=1, help="higher is smoother, lower follows the cameras more closely")
    ap.add_argument("--mode", default="performance", choices=("lightweight", "balanced", "performance"))
    ap.add_argument("--span", type=float, nargs=2, metavar=("FROM", "TO"), help="only this part of the take, in seconds")
    args = ap.parse_args()
    take, clock = args.take.resolve(), time.time()
    source = args.calib or newest_calibration()
    if not source:
        raise SystemExit("FAILED: no calibration yet. Record one (k in the studio), then run ingest.py and calibrate.py.")
    calib = tomllib.loads((source / "Calib.toml").read_text())
    work = take / "pose2sim"
    names = set_up(take, calib, work)
    print(f"cameras {names}, calibration {source}")
    fps = cv2.VideoCapture(str(take / "videos" / f"{names[0]}.mp4")).get(cv2.CAP_PROP_FPS)
    find_joints(work, args.mode)
    joints = [performer(work, i) for i in range(1, len(names) + 1)]
    joints = np.stack([k[:min(map(len, joints))] for k in joints])
    timing = time_cameras(joints, calib, names, fps)
    seen = np.stack([shift(k, timing["frames_late"][n]) for k, n in zip(joints, names)])
    first, last = (round(t * fps) for t in args.span) if args.span else (0, seen.shape[1])
    seen = seen[:, first:last]
    print(f"fitting one body to {seen.shape[1]} frames")
    rig = skeleton.animate(skeleton.steady(skeleton.solve(calib, names, seen, args.smooth), fps), fps)
    at, bvh = skeleton.positions(rig), take / f"{take.name}.bvh"
    skeleton.write_bvh(rig, bvh)
    overlay(take, calib, names, at, first, timing["frames_late"], fps)
    cm = {b: round(100 * float(np.linalg.norm(v)), 1) for b, v in {**rig["offset"], "Toes": rig["tip"]["LeftFoot"]}.items() if "Right" not in b}
    result = {"calibration": str(source), "timing": timing, "bone_cm": cm, "skeleton_vs_each_camera": compare(calib, names, seen, at)}
    subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "tools" / "blender_preview.py"), "--",
                    str(bvh), str(take / "preview.png")], capture_output=True, check=True)
    (take / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"done in {time.time() - clock:.0f} s\n{bvh}\n{take / 'overlay.mp4'}\n{take / 'preview.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
