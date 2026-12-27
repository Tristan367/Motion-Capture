"""Turn a synced take into an animated skeleton.

    .venv/bin/python tools/process.py takes/<stamp> [--calib takes/calib_<stamp>]

  takes/<stamp>/videos/<camera>.mp4  (tools/ingest.py) + the newest Calib.toml (tools/calibrate.py)
    -> takes/<stamp>/<stamp>.bvh     the animation, for Blender or a game engine
    -> takes/<stamp>/overlay.mp4     the 3D skeleton drawn back over every camera: if it sits
                                     on the body in all of them, the capture is right
    -> takes/<stamp>/preview.png     the BVH as stick figures, front and side
    -> takes/<stamp>/result.json     how far off the skeleton is in each camera, in pixels

Pose2Sim (BSD-3) does the work: RTMPose finds the joints in each video, they are
triangulated with the calibration, filtered, and fitted with an OpenSim body, so
bones keep their length. This file sets it up and checks the result.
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

ROOT = Path(__file__).resolve().parent.parent
LIMBS = [("Hip", "Neck"), ("Neck", "Head"), ("Head", "Nose"),
         *[(f"{s}{a}", f"{s}{b}") for s in "RL" for a, b in (("Shoulder", "Elbow"), ("Elbow", "Wrist"), ("Hip", "Knee"),
                                                          ("Knee", "Ankle"), ("Ankle", "BigToe"), ("Ankle", "Heel"))],
         ("Neck", "RShoulder"), ("Neck", "LShoulder"), ("Hip", "RHip"), ("Hip", "LHip")]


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
        if old.name != "pose_raw":
            shutil.rmtree(old) if old.is_dir() else old.unlink()
    (work / "videos").mkdir(parents=True)
    (work / "calibration").mkdir()
    text = ""
    for i, n in enumerate(names, 1):
        (work / "videos" / f"cam{i:02}.mp4").symlink_to((take / "videos" / f"{n}.mp4").resolve())
        c = calib[n]
        text += f'[cam{i:02}]\nname = "cam{i:02}"\n' + "".join(
            f"{k} = {json.dumps(c[k])}\n" for k in ("size", "matrix", "distortions", "rotation", "translation", "fisheye")) + "\n"
    (work / "calibration" / "Calib.toml").write_text(text + "[metadata]\nadjusted = false\nerror = 0.0\n")
    return names


def performer(work: Path, cam: int) -> np.ndarray:
    """(frames, 26, 3) x, y, confidence: the biggest person in each frame of this camera."""
    out = []
    for f in sorted((work / "pose").glob(f"cam{cam:02}*json/*.json")):
        people = [np.array(p["pose_keypoints_2d"], float).reshape(-1, 3) for p in json.loads(f.read_text())["people"]]
        out.append(max(people, key=lambda k: np.ptp(k[k[:, 2] > 0.3, 1]) if (k[:, 2] > 0.3).sum() > 3 else 0)
                   if people else np.zeros((26, 3)))
    return np.array(out)


def time_cameras(work: Path, calib: dict, names: list[str], fps: float) -> dict:
    """How late each camera's picture is, in frames, from the moving body itself.

    Sound syncs a take to a few hundredths of a second at best, and each phone has its own lag
    between sound and picture. But the cameras' positions are known, so at the right time shift
    a wrist seen by one camera must lie on the line that another camera's wrist draws in it."""
    seen, pose = {}, {}
    for i, n in enumerate(names, 1):
        k, c = performer(work, i), calib[n]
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


def drop_empty(work: Path) -> None:
    """Pose2Sim keeps an empty entry for everyone who left the picture, leaves those out when it counts
    the people, but not when it then picks one by number: it would pick the empty one."""
    for f in (work / "pose").glob("*json/*.json"):
        frame = json.loads(f.read_text())
        people = [p for p in frame["people"] if np.isfinite(p["pose_keypoints_2d"]).all()]
        if len(people) < len(frame["people"]):
            f.write_text(json.dumps({**frame, "people": people}))


def shift_poses(work: Path, cam: int, late: float) -> None:
    """Rewrite this camera's joints as they were 'late' frames on, between frames where needed."""
    files = sorted((work / "pose").glob(f"cam{cam:02}*json/*.json"))
    frames = [json.loads(f.read_text()) for f in files]
    j, w = int(np.floor(late)), late - np.floor(late)
    read = lambda p: np.array(p["pose_keypoints_2d"], float).reshape(-1, 3)
    for k, f in enumerate(files):
        now, after = (frames[min(max(k + j + d, 0), len(files) - 1)] for d in (0, 1))
        people = []
        others = [read(q) for q in after["people"]]
        for p in now["people"]:
            a, new = read(p), dict(p)
            if others:
                b = min(others, key=lambda q: np.median(np.linalg.norm(q[:, :2] - a[:, :2], axis=1)))
                a = np.column_stack([(1 - w) * a[:, :2] + w * b[:, :2], np.minimum(a[:, 2], b[:, 2])])
            new["pose_keypoints_2d"] = a.ravel().tolist()
            people.append(new)
        f.write_text(json.dumps({**now, "people": people}))


def run_pose2sim(work: Path, height: float | None, cutoff: float, mode: str, calib: dict, names: list[str], fps: float,
                 span: list[float] | None) -> dict:
    import onnxruntime
    onnxruntime.preload_dlls()
    from Pose2Sim import Pose2Sim
    gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    config = {
        "project": {"project_dir": str(work), "multi_person": False, "frame_range": "all",
                    "participant_height": height or "auto"},
        "pose": {"pose_model": "Body_with_feet", "mode": mode, "device": "CUDA" if gpu else "CPU", "backend": "onnxruntime",
                 "display_detection": False, "run_pose_editor": False, "save_video": "none", "overwrite_pose": True},
        # Pose2Sim's default of 6 Hz suits walking and flattens a punch.
        "filtering": {"butterworth": {"cut_off_frequency": cutoff}, "display_figures": False, "save_filt_plots": False},
        "kinematics": {"make_bvh": True},
    }
    here = Path.cwd()
    os.chdir(work)
    try:
        # Finding the joints is the slow part and does not depend on the settings below: keep it between runs.
        raw, key = work / "pose_raw", json.dumps([mode, [(v.resolve().name, v.stat().st_mtime) for v in sorted(work.glob("videos/*"))]])
        if not (raw / "made_from.json").exists() or (raw / "made_from.json").read_text() != key:
            shutil.rmtree(raw, ignore_errors=True)
            Pose2Sim.poseEstimation(config)
            shutil.copytree(work / "pose", raw)
            (raw / "made_from.json").write_text(key)
        else:
            print("  joints already found in an earlier run")
            shutil.copytree(raw, work / "pose", ignore=shutil.ignore_patterns("made_from.json"))
        if span:
            config["project"]["frame_range"] = [round(span[0] * fps), round(span[1] * fps)]
        drop_empty(work)
        timing = time_cameras(work, calib, names, fps)
        for i, n in enumerate(names, 1):
            if timing["frames_late"][n]:
                shift_poses(work, i, timing["frames_late"][n])
        Pose2Sim.runAll(config, do_calibration=False, do_synchronization=False, do_poseEstimation=False)
    finally:
        os.chdir(here)
    return timing


def read_trc(path: Path) -> tuple[dict[str, np.ndarray], int]:
    """Marker name -> (frames, 3) in meters, back in the calibration's Z-up axes; and the first frame's number."""
    lines = path.read_text().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n.strip()]
    data = np.array([[float(v) if v.strip() else np.nan for v in ln.split("\t")[:2 + 3 * len(names)]]
                     for ln in lines[5:] if ln.strip()])
    pts = data[:, 2:].reshape(len(data), -1, 3)[..., [2, 0, 1]]  # Pose2Sim wrote y, z, x
    return {n: pts[:, i] for i, n in enumerate(names)}, int(data[0, 0])


def overlay(take: Path, work: Path, calib: dict, names: list[str], trc: Path, late: dict) -> dict:
    """Draw the 3D skeleton over the videos and measure how far it sits from each camera's own 2D joints."""
    marks, first = read_trc(trc)
    keys = list(marks)
    pts = np.stack([marks[k] for k in keys], 1)
    height, caps, projected, errors = 640, [], [], {}
    for i, n in enumerate(names, 1):
        c = calib[n]
        K, D = np.array(c["matrix"]), np.array(c["distortions"])
        px = cv2.projectPoints(np.nan_to_num(pts.reshape(-1, 3)), np.array(c["rotation"]), np.array(c["translation"]), K, D)[0]
        projected.append(px.reshape(len(pts), len(keys), 2))
        caps.append(cv2.VideoCapture(str(take / "videos" / f"{n}.mp4")))
        errors[n] = compare(work, i, keys, projected[-1], first)
    fps = caps[0].get(cv2.CAP_PROP_FPS)
    widths = [int(calib[n]["size"][0] * height / calib[n]["size"][1]) // 2 * 2 for n in names]
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{sum(widths)}x{height}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                           str(take / "overlay.mp4")], stdin=subprocess.PIPE)
    frame = 0
    while True:
        tiles = []
        for n, cap, px, w in zip(names, caps, projected, widths):
            # (each camera shows its own frame for this moment)
            ok, img = cap.read()
            if not ok:
                break
            k = frame - first - round(late[n])
            if 0 <= k < len(pts):
                size = max(2, img.shape[0] // 300)
                for a, b in LIMBS:
                    if a in keys and b in keys:
                        ia, ib = keys.index(a), keys.index(b)
                        if not np.isnan(pts[k, [ia, ib]]).any():
                            color = (80, 80, 255) if "R" in (a[0], b[0]) else (255, 160, 60) if "L" in (a[0], b[0]) else (240, 240, 240)
                            cv2.line(img, *[tuple(int(np.clip(v, -9999, 9999)) for v in px[k, j]) for j in (ia, ib)],
                                     color, size * 2, cv2.LINE_AA)
            tiles.append(cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA))
        if len(tiles) < len(names):
            break
        ff.stdin.write(np.hstack(tiles).tobytes())
        frame += 1
    ff.stdin.close()
    ff.wait()
    return errors


def compare(work: Path, cam: int, keys: list[str], px: np.ndarray, first: int) -> dict:
    """Pixels between the 3D skeleton seen by this camera and the joints this camera saw itself."""
    ids = {"Nose": 0, "LShoulder": 5, "RShoulder": 6, "LElbow": 7, "RElbow": 8, "LWrist": 9, "RWrist": 10, "LHip": 11,
           "RHip": 12, "LKnee": 13, "RKnee": 14, "LAnkle": 15, "RAnkle": 16}
    files = sorted((work / "pose").glob(f"cam{cam:02}*json/*.json"))
    miss, body = [], []
    for k in range(len(px)):
        if k + first >= len(files):
            break
        people = json.loads(files[k + first].read_text())["people"]
        best = None
        for p in people:
            kp = np.array(p["pose_keypoints_2d"], float).reshape(-1, 3)
            d = [np.linalg.norm(kp[i, :2] - px[k, keys.index(n)]) for n, i in ids.items() if n in keys and kp[i, 2] > 0.5]
            if len(d) >= 6 and (best is None or np.median(d) < np.median(best[0])):
                best = d, np.ptp(kp[kp[:, 2] > 0.5, 1])
        if best:
            miss += best[0]
            body.append(best[1])
    if not miss:
        return {"frames_seen": 0}
    return {"frames_seen": len(body), "median_px": round(float(np.median(miss)), 1),
            "95th_px": round(float(np.percentile(miss, 95)), 1), "body_height_px": round(float(np.median(body)))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", type=Path)
    ap.add_argument("--calib", type=Path, help="calibration take (default: the newest one)")
    ap.add_argument("--height", type=float, help="performer's height in meters (default: measured from the take)")
    ap.add_argument("--cutoff", type=float, default=10, help="smoothing in Hz: lower is smoother, higher keeps fast moves")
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
    timing = run_pose2sim(work, args.height, args.cutoff, args.mode, calib, names, fps, args.span)
    filtered = sorted(p for p in (work / "pose-3d").glob("*filt*.trc") if "LSTM" not in p.name)
    bvhs = sorted((work / "kinematics").glob("*.bvh"))
    if not filtered or not bvhs:
        raise SystemExit(f"FAILED: Pose2Sim made no {'3D points' if not filtered else 'BVH'}; see {work / 'logs.txt'}")
    bvh = take / f"{take.name}.bvh"
    shutil.copy(bvhs[0], bvh)
    result = {"calibration": str(source), "timing": timing,
              "skeleton_vs_each_camera": overlay(take, work, calib, names, filtered[0], timing["frames_late"])}
    subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "tools" / "blender_preview.py"), "--",
                    str(bvh), str(take / "preview.png")], capture_output=True, check=True)
    (take / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"done in {time.time() - clock:.0f} s\n{bvh}\n{take / 'overlay.mp4'}\n{take / 'preview.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
