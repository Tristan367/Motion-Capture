"""Turn raw phone clips from inbox/ into synced, constant-frame-rate takes.

inbox/<camera>/*.mp4   (filled by Syncthing, one folder per phone)
  -> takes/<YYYY-MM-DD_HHMMSS>/videos/<camera>.mp4

Clips from different phones are paired by their recording start time (phone
clocks are network-synced, so starts agree within a second or two), then the
exact offset is found from the room's sound, which every camera's mic hears
(GCC-PHAT, the standard way to time one sound across microphones). Any sound
does; a clap or some talking makes it certain. With three cameras each pair is
timed separately and the three answers must add up, or the take is flagged.
Each output video starts on the same instant and is re-encoded at a constant
frame rate, because Android records variable frame rate and pose tools assume
every frame is 1/fps apart.
"""

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".3gp"}
AUDIO_RATE = 16000
BAND = (300, 3000)  # Hz: what every camera's mic hears well
AGREE_S = 0.010     # three or more cameras' offsets must add up to within this


@dataclass
class Clip:
    camera: str
    path: Path
    start: datetime
    duration: float
    fps: float
    # Other possible start times when the stamp's meaning is unknown (see read_clip).
    alternatives: tuple[datetime, ...] = ()


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(out.stdout)


def read_clip(camera: str, path: Path) -> Clip:
    info = probe(path)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    stamp = info["format"].get("tags", {}).get("creation_time")
    duration = float(info["format"]["duration"])
    num, den = video.get("avg_frame_rate", "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    named = re.search(r"(?:take|calib)_(\d{8}_\d{6})", path.name)
    if named:  # tools/record.py names files by their shared UTC start time: exact
        return Clip(camera, path, datetime.strptime(named.group(1), "%Y%m%d_%H%M%S"), duration, fps)
    # A phone's creation_time is when recording started on some apps and when it
    # stopped on others (file mtime, the fallback, is always the stop). Keep both
    # readings; pairing picks the one that matches another camera.
    if stamp:
        t = datetime.fromisoformat(stamp.replace("Z", "+00:00")).replace(tzinfo=None)
        return Clip(camera, path, t, duration, fps, (t - timedelta(seconds=duration),))
    end = datetime.utcfromtimestamp(path.stat().st_mtime)
    return Clip(camera, path, end - timedelta(seconds=duration), duration, fps)


def load_audio(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"{path.name} has no audio track; record with sound on, it is what syncs the cameras")
    return audio


def audio_offset(a: np.ndarray, b: np.ndarray, expected: float, search: float) -> tuple[float, float]:
    """Seconds to skip in b so it lines up with a, and how far that answer beats the next best."""
    n = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    cross = np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n))
    cross /= np.abs(cross) + 1e-12  # every frequency counts the same, so one loud hum cannot decide it
    freq = np.fft.rfftfreq(n, 1 / AUDIO_RATE)
    cross[(freq < BAND[0]) | (freq > BAND[1])] = 0
    corr = np.convolve(np.abs(np.fft.irfft(cross, n)), np.ones(9) / 9, mode="same")
    lags = np.arange(n)
    lags[lags > n // 2] -= n
    corr[np.abs(lags - expected * AUDIO_RATE) > search * AUDIO_RATE] = 0
    best = int(np.argmax(corr))
    rivals = corr[np.abs(lags - lags[best]) > AUDIO_RATE // 20]
    return lags[best] / AUDIO_RATE, float(corr[best] / max(rivals.max(), 1e-12))


def sync(group: list[Clip], search: float) -> tuple[dict[str, float], bool]:
    """Seconds to skip in each camera's clip, and whether the answer can be trusted."""
    audio = {c.camera: load_audio(c.path) for c in group}
    pairs, sure = {}, True
    for i, a in enumerate(group):
        for b in group[i + 1:]:
            off, score = audio_offset(audio[a.camera], audio[b.camera], (a.start - b.start).total_seconds(), search)
            pairs[a.camera, b.camera] = off
            print(f"  {b.camera} vs {a.camera}: {off:+.4f} s, {score:.1f}x the next best")
            sure &= len(group) > 2 or score > 1.5
    ref = group[0].camera
    skips = {ref: 0.0, **{c.camera: pairs[ref, c.camera] for c in group[1:]}}
    worst = max(abs(skips[b] - skips[a] - off) for (a, b), off in pairs.items())
    if len(group) > 2:
        print(f"  the pairs agree to {worst * 1000:.1f} ms")
        sure &= worst <= AGREE_S
    return skips, bool(sure)


def group_takes(clips: list[Clip], tolerance: float) -> list[list[Clip]]:
    # Exact stamps first, so ambiguous phone stamps are matched against them.
    clips = sorted(clips, key=lambda c: (bool(c.alternatives), c.start))
    groups: list[list[Clip]] = []
    for clip in clips:
        for group in groups:
            if clip.camera in {c.camera for c in group}:
                continue
            fits = [t for t in (clip.start, *clip.alternatives)
                    if abs((group[0].start - t).total_seconds()) <= tolerance]
            if fits:
                clip.start = min(fits, key=lambda t: abs((group[0].start - t).total_seconds()))
                group.append(clip)
                break
        else:
            groups.append([clip])
    return groups


def video_encoder() -> list[str]:
    """The NVIDIA encoder when it works here, else the CPU."""
    fast = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "19", "-b:v", "0"]
    ok = subprocess.run(["ffmpeg", "-v", "quiet", "-f", "lavfi", "-i", "color=s=640x360:d=0.1", *fast, "-f", "null", "-"]).returncode == 0
    return fast if ok else ["-c:v", "libx264", "-preset", "fast", "-crf", "16"]


def encode(clip: Clip, skip: float, length: float, fps: int, dest: Path, encoder: list[str]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{skip:.4f}", "-i", str(clip.path), "-t", f"{length:.4f}",
         "-vf", f"fps={fps}", "-fps_mode", "cfr", *encoder,
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-f", "mp4", str(dest) + ".part"],
        check=True,
    )
    Path(str(dest) + ".part").rename(dest)  # so a half-written video is never mistaken for a finished one


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inbox", type=Path, default=ROOT / "inbox")
    ap.add_argument("--out", type=Path, default=ROOT / "takes")
    ap.add_argument("--fps", type=int, default=None, help="constant frame rate to encode at (default: the slowest camera's rate in each take)")
    ap.add_argument("--tolerance", type=float, default=20.0, help="max seconds between phones' start stamps for one take")
    ap.add_argument("--search", type=float, default=8.0, help="audio offset search window in seconds")
    ap.add_argument("--latest", action="store_true", help="only the newest take; leave older clips alone")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    done_file = args.out / ".ingested.json"
    done = set(json.loads(done_file.read_text())) if done_file.exists() else set()

    clips = []
    for cam_dir in sorted(p for p in args.inbox.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(cam_dir.iterdir()):
            if f.suffix.lower() in VIDEO_EXT and str(f) not in done and not f.name.startswith("."):
                clips.append(read_clip(cam_dir.name, f))
    if not clips:
        print("nothing new in", args.inbox)
        return 0

    encoder = video_encoder()
    takes = sorted(group_takes(clips, args.tolerance), key=lambda g: g[0].start)
    for group in [g for g in takes if len(g) > 1][-1:] if args.latest else takes:
        names = ", ".join(f"{c.camera}/{c.path.name}" for c in group)
        if len(group) < 2:
            print(f"SKIP {names}: no matching clip from another phone (yet)")
            continue
        ref = group[0]
        skips, sure = sync(group, args.search)
        if not sure:
            print("  NOT SYNCED WITH CERTAINTY: record again with a loud clap near the start")
        # Shift so nobody skips a negative amount, then cut all to the shared span.
        base = min(skips.values())
        skips = {k: v - base for k, v in skips.items()}
        length = min(c.duration - skips[c.camera] for c in group)
        fps = args.fps or min(round(c.fps) for c in group)
        # A calibration recording (k in the studio) is told apart by its webcam file name.
        kind = "calib_" if any(c.path.name.startswith("calib_") for c in group) else ""
        take = args.out / (kind + ref.start.strftime("%Y-%m-%d_%H%M%S"))
        print(f"TAKE {take.name}: {names} -> {length:.1f}s shared at {fps} fps")
        if args.dry_run:
            continue
        with ThreadPoolExecutor() as pool:
            list(pool.map(lambda c: encode(c, skips[c.camera], length, fps, take / "videos" / f"{c.camera}.mp4", encoder), group))
        done.update(str(c.path) for c in group)
        (take / "sync.json").write_text(json.dumps({c.camera: {"source": str(c.path), "skip_s": skips[c.camera],
                                                                 "source_fps": c.fps, "sync_sure": sure} for c in group}, indent=2))
        args.out.mkdir(parents=True, exist_ok=True)
        done_file.write_text(json.dumps(sorted(done), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
