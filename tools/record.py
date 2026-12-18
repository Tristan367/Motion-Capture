"""Record a take from every live camera at once: Enter starts, Enter stops.

  webcam  USB camera on this PC, via ffmpeg (video4linux2 + its own mic)
  phone   Android phone camera streamed over Wi-Fi via scrcpy (no cable)

Files land in inbox/<camera>/ with the same start stamp, so tools/ingest.py
pairs them and fine-syncs on the clap (Wi-Fi adds a variable delay, so the
clap is still needed; you just never copy files by hand).

Phone over Wi-Fi, once: Settings > Developer options > Wireless debugging >
"Pair device with pairing code", then on the PC:
    adb pair <ip>:<pair-port> <code>      (pairing port and code from that screen)
    adb connect <ip>:<port>               (port shown on the Wireless debugging screen)
Then:  .venv/bin/python tools/record.py --phone <ip>:<port>
"""

import argparse
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def v4l2_lock(device: str, exposure_100us: int, focus: int | None) -> None:
    """Fix the webcam's exposure, focus and white balance so nothing drifts mid-take."""
    ctrls = {
        "auto_exposure": 1,                 # 1 = manual
        "exposure_dynamic_framerate": 0,    # never drop below the set fps in dim light
        "exposure_time_absolute": exposure_100us,
        "white_balance_automatic": 0,
        "focus_automatic_continuous": 0,
    }
    if focus is not None:
        ctrls["focus_absolute"] = focus
    for name, value in ctrls.items():
        r = subprocess.run(["v4l2-ctl", "-d", device, "-c", f"{name}={value}"], capture_output=True, text=True)
        if r.returncode:
            print(f"  webcam: could not set {name}: {r.stderr.strip()}")


def v4l2_restore(device: str) -> None:
    """Hand the webcam back in automatic mode so calls and other apps look normal."""
    for name, value in {"auto_exposure": 3, "exposure_dynamic_framerate": 1, "white_balance_automatic": 1,
                        "focus_automatic_continuous": 1}.items():
        subprocess.run(["v4l2-ctl", "-d", device, "-c", f"{name}={value}"], capture_output=True)


def find_webcam_mic() -> str | None:
    out = subprocess.run(["pactl", "list", "short", "sources"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        name = line.split("\t")[1] if "\t" in line else ""
        if "Live_camera" in name and "monitor" not in name:
            return name
    return None


def webcam_cmd(device: str, size: str, fps: int, stamp: str, dest: Path) -> list[str]:
    mic = find_webcam_mic()
    cmd = ["ffmpeg", "-v", "error", "-y", "-thread_queue_size", "512",
           "-f", "v4l2", "-input_format", "mjpeg", "-video_size", size, "-framerate", str(fps), "-i", device]
    if mic:
        cmd += ["-thread_queue_size", "512", "-f", "pulse", "-i", mic]
    else:
        print("  webcam: no webcam mic found; this camera will have no clap audio")
    # Copy the camera's JPEG frames untouched (no re-encode, no CPU load, no quality loss).
    cmd += ["-c:v", "copy", "-c:a", "aac", "-metadata", f"creation_time={stamp}", str(dest)]
    return cmd


def phone_cmd(serial: str, size: str, fps: int, dest: Path) -> list[str]:
    return ["scrcpy", f"--serial={serial}", "--video-source=camera", "--camera-facing=back",
            f"--camera-size={size}", f"--camera-fps={fps}", "--audio-source=mic",
            "--video-bit-rate=24M", "--no-window", "--no-control", f"--record={dest}"]


def stop(proc: subprocess.Popen, name: str) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)  # both tools finish the file cleanly on Ctrl+C
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            print(f"  {name}: had to kill it; file may be cut short")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webcam", default="/dev/video0", help="video device, or 'none'")
    ap.add_argument("--phone", default=None, help="adb serial of the phone over Wi-Fi, e.g. <phone ip>:<port>")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30, help="the webcam's maximum at 1080p is 30")
    ap.add_argument("--exposure", type=int, default=20, help="webcam shutter in 100 us units: 20 = 1/500 s (bright room), 40 = 1/250 s")
    ap.add_argument("--focus", type=int, default=None, help="webcam manual focus (1-1023); default keeps the current value")
    ap.add_argument("--inbox", type=Path, default=ROOT / "inbox")
    ap.add_argument("--seconds", type=float, default=None, help="stop by itself after this long (for tests)")
    args = ap.parse_args()

    if args.phone and not shutil.which("scrcpy"):
        print("scrcpy not installed: sudo pacman -S android-tools scrcpy")
        return 1
    if args.webcam != "none":
        v4l2_lock(args.webcam, args.exposure, args.focus)
    try:
        return run(args)
    finally:
        if args.webcam != "none":
            v4l2_restore(args.webcam)


def run(args) -> int:
    take = 0
    while True:
        if args.seconds is None:
            try:
                if input("\nEnter = start a take, q + Enter = quit: ").strip().lower() == "q":
                    return 0
            except EOFError:
                return 0
        now = datetime.now(timezone.utc)
        stamp, tag = now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), now.strftime("%Y%m%d_%H%M%S")
        procs = []
        if args.webcam != "none":
            dest = args.inbox / "webcam" / f"take_{tag}.mkv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            procs.append(("webcam", dest, subprocess.Popen(webcam_cmd(args.webcam, args.size, args.fps, stamp, dest),
                                                           stdin=subprocess.DEVNULL)))
        if args.phone:
            dest = args.inbox / "phone" / f"take_{tag}.mkv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            procs.append(("phone", dest, subprocess.Popen(phone_cmd(args.phone, args.size, args.fps, dest),
                                                          stdin=subprocess.DEVNULL)))
        if not procs:
            print("no cameras chosen")
            return 1
        print(f"RECORDING take {tag}: clap once overhead, T-pose, then act.")
        if args.seconds is None:
            input("Enter = stop ")
        else:
            time.sleep(args.seconds)
        for name, dest, proc in procs:
            stop(proc, name)
            ok = dest.exists() and dest.stat().st_size > 0
            print(f"  {name}: {dest if ok else 'NOTHING RECORDED'}")
        take += 1
        if args.seconds is not None:
            return 0


if __name__ == "__main__":
    sys.exit(main())
