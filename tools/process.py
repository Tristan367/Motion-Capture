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
    shutil.rmtree(work, ignore_errors=True)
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


def run_pose2sim(work: Path, height: float | None, cutoff: float, mode: str) -> None:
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
        Pose2Sim.runAll(config, do_calibration=False, do_synchronization=False)
    finally:
        os.chdir(here)


def read_trc(path: Path) -> tuple[dict[str, np.ndarray], int]:
    """Marker name -> (frames, 3) in meters, back in the calibration's Z-up axes; and the first frame's number."""
    lines = path.read_text().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n.strip()]
    data = np.array([[float(v) if v.strip() else np.nan for v in ln.split("\t")[:2 + 3 * len(names)]]
                     for ln in lines[5:] if ln.strip()])
    pts = data[:, 2:].reshape(len(data), -1, 3)[..., [2, 0, 1]]  # Pose2Sim wrote y, z, x
    return {n: pts[:, i] for i, n in enumerate(names)}, int(data[0, 0])


def overlay(take: Path, work: Path, calib: dict, names: list[str], trc: Path) -> dict:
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
            ok, img = cap.read()
            if not ok:
                break
            k = frame - first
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
    args = ap.parse_args()
    take, clock = args.take.resolve(), time.time()
    source = args.calib or newest_calibration()
    if not source:
        raise SystemExit("FAILED: no calibration yet. Record one (k in the studio), then run ingest.py and calibrate.py.")
    calib = tomllib.loads((source / "Calib.toml").read_text())
    work = take / "pose2sim"
    names = set_up(take, calib, work)
    print(f"cameras {names}, calibration {source}")
    run_pose2sim(work, args.height, args.cutoff, args.mode)
    filtered = sorted(p for p in (work / "pose-3d").glob("*filt*.trc") if "LSTM" not in p.name)
    bvhs = sorted((work / "kinematics").glob("*.bvh"))
    if not filtered or not bvhs:
        raise SystemExit(f"FAILED: Pose2Sim made no {'3D points' if not filtered else 'BVH'}; see {work / 'logs.txt'}")
    bvh = take / f"{take.name}.bvh"
    shutil.copy(bvhs[0], bvh)
    result = {"calibration": str(source), "skeleton_vs_each_camera": overlay(take, work, calib, names, filtered[0])}
    subprocess.run(["blender", "-b", "--factory-startup", "--python", str(ROOT / "tools" / "blender_preview.py"), "--",
                    str(bvh), str(take / "preview.png")], capture_output=True, check=True)
    (take / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"done in {time.time() - clock:.0f} s\n{bvh}\n{take / 'overlay.mp4'}\n{take / 'preview.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
