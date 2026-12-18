"""Turn raw phone clips from inbox/ into synced, constant-frame-rate takes.

inbox/<camera>/*.mp4   (filled by Syncthing, one folder per phone)
  -> takes/<YYYY-MM-DD_HHMMSS>/videos/<camera>.mp4

Clips from different phones are paired by their recording start time (phone
clocks are network-synced, so starts agree within a second or two), then the
exact offset is found by cross-correlating the audio around the opening clap.
Each output video starts on the same instant and is re-encoded at a constant
frame rate, because Android records variable frame rate and pose tools assume
every frame is 1/fps apart.
"""

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.signal import correlate

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".3gp"}
AUDIO_RATE = 8000


@dataclass
class Clip:
    camera: str
    path: Path
    start: datetime
    duration: float
    fps: float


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
    named = re.search(r"take_(\d{8}_\d{6})", path.name)
    if named:  # tools/record.py names files by their shared UTC start time: exact, use it
        stamp = datetime.strptime(named.group(1), "%Y%m%d_%H%M%S").isoformat()
    # creation_time is when recording stopped on many Android phones and when it
    # started on others; file mtime is a fallback. Pairing tolerance absorbs it.
    if stamp:
        start = datetime.fromisoformat(stamp.replace("Z", "+00:00")).replace(tzinfo=None)
    else:
        start = datetime.utcfromtimestamp(path.stat().st_mtime)
    num, den = video.get("avg_frame_rate", "0/1").split("/")
    fps = float(num) / float(den) if float(den) else 0.0
    return Clip(camera, path, start, float(info["format"]["duration"]), fps)


def load_audio(path: Path, seconds: float) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-t", str(seconds), "-ac", "1",
         "-ar", str(AUDIO_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"{path.name} has no audio track; record with sound on so the clap can sync it")
    # Correlate the loudness envelope's rises, not the raw wave: two phone mics
    # differ in phase and frequency response, but a clap is a sharp rise in both.
    env = np.abs(audio)
    win = AUDIO_RATE // 200
    env = np.convolve(env, np.ones(win) / win, mode="same")
    onset = np.clip(np.diff(env, prepend=env[0]), 0, None)
    # Keep only rises far above the room's noise floor (robust scale via MAD),
    # so steady hiss and hum drop out and only clap-like hits remain.
    med = np.median(onset)
    mad = np.median(np.abs(onset - med)) + 1e-9
    return np.clip((onset - med) / mad - 20.0, 0, None)


def audio_offset(ref: Clip, other: Clip, search: float) -> tuple[float, float]:
    """Seconds to skip in `other` so it lines up with `ref`, and a confidence score."""
    length = min(ref.duration, other.duration, 30.0)
    a = load_audio(ref.path, length)
    b = load_audio(other.path, length)
    corr = correlate(b, a, mode="full")
    lags = np.arange(-len(a) + 1, len(b))
    keep = np.abs(lags) <= int(search * AUDIO_RATE)
    corr, lags = corr[keep], lags[keep]
    best = int(np.argmax(corr))
    # Confidence: best peak over the best rival more than 0.1 s away. A clear
    # clap gives one dominant alignment; music or steady noise gives several.
    rivals = corr[np.abs(lags - lags[best]) > AUDIO_RATE // 10]
    score = float(corr[best] / max(rivals.max(), 1e-9)) if rivals.size else float("inf")
    return lags[best] / AUDIO_RATE, score


def group_takes(clips: list[Clip], tolerance: float) -> list[list[Clip]]:
    clips = sorted(clips, key=lambda c: c.start)
    groups: list[list[Clip]] = []
    for clip in clips:
        for group in groups:
            if abs((group[0].start - clip.start).total_seconds()) <= tolerance and clip.camera not in {c.camera for c in group}:
                group.append(clip)
                break
        else:
            groups.append([clip])
    return groups


def encode(clip: Clip, skip: float, length: float, fps: int, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{skip:.4f}", "-i", str(clip.path), "-t", f"{length:.4f}",
         "-vf", f"fps={fps}", "-fps_mode", "cfr", "-c:v", "libx264", "-preset", "fast", "-crf", "16",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest)],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inbox", type=Path, default=ROOT / "inbox")
    ap.add_argument("--out", type=Path, default=ROOT / "takes")
    ap.add_argument("--fps", type=int, default=60, help="constant frame rate to encode at")
    ap.add_argument("--tolerance", type=float, default=20.0, help="max seconds between phones' start stamps for one take")
    ap.add_argument("--search", type=float, default=8.0, help="audio offset search window in seconds")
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

    for group in group_takes(clips, args.tolerance):
        names = ", ".join(f"{c.camera}/{c.path.name}" for c in group)
        if len(group) < 2:
            print(f"SKIP {names}: no matching clip from another phone (yet)")
            continue
        ref = group[0]
        skips = {ref.camera: 0.0}
        for other in group[1:]:
            off, score = audio_offset(ref, other, args.search)
            flag = "" if score > 1.25 else "  LOW CONFIDENCE: was there a clear clap?"
            print(f"  {other.camera} vs {ref.camera}: offset {off:+.3f}s score {score:.1f}{flag}")
            skips[other.camera] = off
        # Shift so nobody skips a negative amount, then cut all to the shared span.
        base = min(skips.values())
        skips = {k: v - base for k, v in skips.items()}
        length = min(c.duration - skips[c.camera] for c in group)
        take = args.out / ref.start.strftime("%Y-%m-%d_%H%M%S")
        print(f"TAKE {take.name}: {names} -> {length:.1f}s shared")
        if args.dry_run:
            continue
        for c in group:
            encode(c, skips[c.camera], length, args.fps, take / "videos" / f"{c.camera}.mp4")
            done.add(str(c.path))
        (take / "sync.json").write_text(json.dumps({c.camera: {"source": str(c.path), "skip_s": skips[c.camera],
                                                                 "source_fps": c.fps} for c in group}, indent=2))
        args.out.mkdir(parents=True, exist_ok=True)
        done_file.write_text(json.dumps(sorted(done), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
