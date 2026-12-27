"""Work out where every camera is, from one recording of someone moving the board around.

    .venv/bin/python tools/calibrate.py takes/calib_<stamp>

  takes/calib_<stamp>/videos/<camera>.mp4   (made by tools/ingest.py)
    -> takes/calib_<stamp>/Calib.toml       in Pose2Sim's format, meters, Z up, floor at 0
    -> takes/calib_<stamp>/report.json      how accurate it is

How to record it: hold the board still for about a second, facing between two
cameras, then move and hold again; cover the space you will perform in, near and
far, high and low, tilted different ways. Then rest its bottom edge on the floor
in at least 3 spread-out spots (a triangle, not a line), for two seconds each.

The solving is aniposelib's (BSD-2, from the Anipose project): a pose of the board
per frame per camera, then bundle adjustment of all cameras together. This file
picks the frames, checks the result and finds the floor.

  Still frames only: cameras are synced to about half a frame, so a moving board
  is in a slightly different place in each camera. A held one is not.
  Accuracy is measured on frames the solver never saw: the board is rebuilt in 3D
  and compared with its real size.
  The floor is the plane the board's lowest edges rest on, with nothing below it.
"""

import argparse
import contextlib
import io
import itertools
import json
import pickle
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from aniposelib.boards import CharucoBoard, extract_points, merge_rows
from aniposelib.cameras import CameraGroup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_board import CORNERS, PAPERS_MM  # noqa: E402

SAMPLE_HZ = 6           # frames looked at per second of video
STILL_PX = (4, 8, 16)   # most a held board may drift between samples; the first that leaves enough frames is used
MIN_SHARED = 25         # still frames every camera must share with another one
HOLDOUT_BLOCK_S = 3     # every fifth block of this many seconds is kept back to measure accuracy


def detect(video: Path, make_board, pool: ThreadPoolExecutor) -> tuple[list[dict], tuple[int, int]]:
    """The board's corners in SAMPLE_HZ frames per second; 'frame' counts samples, the same in every camera."""
    local = threading.local()

    def look(k, gray):
        if not hasattr(local, "board"):
            local.board = make_board()
        corners, ids = local.board.detect_image(gray)
        if ids is None or len(ids) < 8:
            return None
        return {"framenum": k, "corners": np.asarray(corners, np.float64).reshape(-1, 1, 2),
                "ids": np.asarray(ids).reshape(-1, 1)}

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    jobs, size, i = [], None, 0
    while cap.grab():
        if i >= round(len(jobs) * fps / SAMPLE_HZ):
            gray = cv2.cvtColor(cap.retrieve()[1], cv2.COLOR_BGR2GRAY)
            size = (gray.shape[1], gray.shape[0])
            jobs.append(pool.submit(look, len(jobs), gray))
        i += 1
    return [r for r in (j.result() for j in jobs) if r], size


def drift(rows: list[dict]) -> np.ndarray:
    """Pixels each detection moved since or until the neighbouring sample, whichever is less."""
    by_frame = {r["framenum"]: dict(zip(r["ids"].ravel(), r["corners"].reshape(-1, 2))) for r in rows}
    out = []
    for r in rows:
        here, best = by_frame[r["framenum"]], np.inf
        for n in (r["framenum"] - 1, r["framenum"] + 1):
            common = here.keys() & by_frame.get(n, {}).keys()
            if len(common) >= 4:
                best = min(best, float(np.median([np.linalg.norm(here[c] - by_frame[n][c]) for c in common])))
        out.append(best)
    return np.array(out)


def shared_counts(rows: dict[str, list[dict]]) -> dict[str, int]:
    seen = {c: {r["framenum"] for r in rs} for c, rs in rows.items()}
    return {c: len(seen[c] & set().union(*(seen[o] for o in seen if o != c))) for c in seen}


def rigid(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t that best carry points a onto b."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return R, cb - R @ ca


def rebuild(group: CameraGroup, rows: dict[str, list[dict]], names: list[str], board) -> dict[int, tuple]:
    """Board corners in 3D for every frame two or more cameras saw: frame -> (ids, points in mm)."""
    merged = merge_rows([[dict(r) for r in rows[n]] for n in names])
    out = {}
    for row in merged:
        pts = np.full((len(names), len(board.objPoints), 2), np.nan)
        frame = None
        for c in range(len(names)):
            if c in row:
                frame = row[c]["framenum"]
                pts[c, row[c]["ids"].ravel()] = row[c]["corners"].reshape(-1, 2)
        ids = np.where((~np.isnan(pts[..., 0])).sum(0) >= 2)[0]
        if len(ids) >= 8:
            out[frame] = (ids, group.triangulate(pts[:, ids], progress=False))
    return out


def board_errors(built: dict[int, tuple], board) -> dict:
    """The rebuilt board against the real one."""
    model = board.objPoints.reshape(-1, 3).astype(float)
    scale, miss = [], []
    for ids, p in built.values():
        m = model[ids]
        pairs = np.array(list(itertools.combinations(range(len(ids)), 2)))
        real = np.linalg.norm(m[pairs[:, 0]] - m[pairs[:, 1]], axis=1)
        got = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
        scale.append(np.median(got / real))
        R, t = rigid(m, p)
        miss.append(np.linalg.norm(m @ R.T + t - p, axis=1))
    miss = np.concatenate(miss)
    return {"frames": len(built), "size_error_percent": round(100 * (float(np.median(scale)) - 1), 3),
            "corner_error_mm_median": round(float(np.median(miss)), 2),
            "corner_error_mm_95th": round(float(np.percentile(miss, 95)), 2)}


def find_floor(built: dict[int, tuple], board, up: np.ndarray, paper: tuple[float, float]):
    """The plane the board rested on, lying flat or standing on an edge: (unit normal, a point on it, stats) or None."""
    model = board.objPoints.reshape(-1, 3).astype(float)
    square = board.get_square_length()
    w, h = square * (CORNERS[1] + 1), square * (CORNERS[0] + 1)
    mx, my = (paper[0] - w) / 2, (paper[1] - h) / 2
    # The solver's board starts at its first inner corner, one square in from the printed pattern's edge.
    outline = model.min(0) - [square, square, 0] + np.array(
        [[-mx, -my, 0], [w + mx, -my, 0], [w + mx, h + my, 0], [-mx, h + my, 0]])
    everything, low = [], []
    for ids, p in built.values():
        R, t = rigid(model[ids], p)
        q = outline @ R.T + t
        everything.append(q)
        flat = abs(np.cross(q[1] - q[0], q[3] - q[0]) @ up) > np.cos(np.radians(30)) * np.linalg.norm(np.cross(q[1] - q[0], q[3] - q[0]))
        low.append(q if flat else q[np.argsort(q @ up)[:2]])
    everything, low = np.concatenate(everything), np.concatenate(low)
    rng, best = np.random.default_rng(0), None
    for _ in range(20000):
        a, b, c = low[rng.choice(len(low), 3, replace=False)]
        n = np.cross(b - a, c - a)
        area = np.linalg.norm(n)
        if area < 1e5:  # mm^2: too thin a triangle to say anything about tilt
            continue
        n = n / area * np.sign(n @ up)
        if n @ up < np.cos(np.radians(30)):
            continue
        if np.mean((everything - a) @ n < -30) > 0.01:  # something is well below it: not the floor
            continue
        near = np.abs((low - a) @ n) < 12
        if best is None or near.sum() > best.sum():
            best = near
    if best is None or best.sum() < 12:
        return None
    pts = low[best]
    center = pts.mean(0)
    _, s, vt = np.linalg.svd(pts - center, full_matrices=False)
    spread = s / np.sqrt(len(pts))
    if spread[1] < 150:  # the touches lie along one line
        return None
    n = vt[2] * np.sign(vt[2] @ up)
    return n, center, {"touching_corners": int(best.sum()), "flatness_mm": round(float(spread[2]), 2),
                       "spread_m": [round(float(v) / 1000, 2) for v in spread[:2]]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("take", type=Path)
    ap.add_argument("--square", type=float, default=111, help="board square in mm, as measured with a ruler")
    ap.add_argument("--paper", default="poster24x36", choices=sorted(PAPERS_MM), help="which board, for its outer edge")
    args = ap.parse_args()

    videos = {p.stem: p for p in sorted((args.take / "videos").glob("*.mp4"))}
    names = list(videos)
    if len(names) < 2:
        print(f"need at least two videos in {args.take / 'videos'}")
        return 1
    clock = time.time()
    make = lambda: CharucoBoard(CORNERS[1] + 1, CORNERS[0] + 1, args.square, args.square * 0.75, 5, 50)
    board = make()
    cv2.setNumThreads(1)  # one frame per core is far faster than every core on one frame
    # Reading the board is most of the work; keep it, so solving again is quick.
    cache = args.take / "board_seen.pkl"
    stamp = {n: (videos[n].stat().st_size, videos[n].stat().st_mtime, SAMPLE_HZ) for n in names}
    saved = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    if saved.get("stamp") == stamp:
        found = saved["found"]
    else:
        with ThreadPoolExecutor() as pool:
            found = {n: detect(videos[n], make, pool) for n in names}
        cache.write_bytes(pickle.dumps({"stamp": stamp, "found": found}))
    rows = {n: found[n][0] for n in names}
    print(f"  looked for the board in {time.time() - clock:.0f} s", flush=True)
    for n in names:
        print(f"  {n}: board read in {len(rows[n])} samples ({len(rows[n]) / SAMPLE_HZ:.0f} s)")
        if not rows[n]:
            print(f"FAILED: {n} never saw the board")
            return 1

    moved = {n: drift(rows[n]) for n in names}
    for limit in STILL_PX:
        still = {n: [r for r, d in zip(rows[n], moved[n]) if d < limit] for n in names}
        shared = shared_counts(still)
        if min(shared.values()) >= MIN_SHARED:
            break
    print(f"  still samples shared with another camera: {shared} (drift under {limit} px)")
    if min(shared.values()) < 10:
        print("FAILED: a camera shares too few still views. Hold the board still, facing between it and its neighbour.")
        return 1

    block = lambda r: (r["framenum"] // (SAMPLE_HZ * HOLDOUT_BLOCK_S)) % 5 == 4
    train = {n: [r for r in still[n] if not block(r)] for n in names}
    test = {n: [r for r in still[n] if block(r)] for n in names}

    group = CameraGroup.from_names(names)
    for cam, n in zip(group.cameras, names):
        cam.set_size(found[n][1])
    np.random.seed(0)
    with contextlib.redirect_stdout(io.StringIO()):  # aniposelib prints every step
        reproj = group.calibrate_rows([[dict(r) for r in train[n]] for n in names], board, verbose=False)
    print(f"  solved after {time.time() - clock:.0f} s", flush=True)
    checked = rebuild(group, test, names, board)
    report = {"cameras": names, "still_samples_shared": shared, "reprojection_px_median": round(float(reproj), 3),
              "unseen_frames": board_errors(checked, board) if checked else None}

    # Level the world: Z up from the floor, Y away from the last camera (the webcam), origin under the action.
    built = rebuild(group, still, names, board)
    Rs = [cv2.Rodrigues(c.get_rotation())[0] for c in group.cameras]
    ts = [c.get_translation().ravel() for c in group.cameras]
    up = -np.sum([R[1] for R in Rs], axis=0)
    up /= np.linalg.norm(up)
    floor = find_floor(built, board, up, PAPERS_MM[args.paper])
    middle = np.median(np.concatenate([p for _, p in built.values()]), axis=0)
    if floor:
        z, on_floor, report["floor"] = floor
    else:
        z, on_floor, report["floor"] = up, middle - up * 1000, None
    origin = middle - z * ((middle - on_floor) @ z)
    y = Rs[-1][2] - z * (Rs[-1][2] @ z)
    y /= np.linalg.norm(y)
    W = np.stack([np.cross(y, z), y, z])  # world = W @ (solver - origin)

    out = []
    report["camera_positions_m"] = {}
    for cam, R, t, n in zip(group.cameras, Rs, ts, names):
        K, D, (w, h) = cam.get_camera_matrix(), cam.get_distortions().ravel(), cam.get_size()
        rot, tran = cv2.Rodrigues(R @ W.T)[0].ravel(), (t + R @ origin) / 1000
        lst = lambda v: "[ " + ", ".join(repr(float(x)) for x in v) + "]"
        out.append(f'[{n}]\nname = "{n}"\nsize = {lst((w, h))}\nmatrix = [ {lst(K[0])}, {lst(K[1])}, {lst(K[2])}]\n'
                   f"distortions = {lst(D[:4])}\nrotation = {lst(rot)}\ntranslation = {lst(tran)}\nfisheye = false\n\n")
        report["camera_positions_m"][n] = [round(float(v), 3) for v in W @ (-R.T @ t - origin) / 1000]
    out.append("[metadata]\nadjusted = false\nerror = 0.0\n")
    (args.take / "Calib.toml").write_text("".join(out))
    (args.take / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not floor:
        print("WARNING: no floor found, so the world is only roughly level. Rest the board's edge on the floor in 3 spread-out spots.")
    print(args.take / "Calib.toml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
