"""Capture studio: live view of every camera, board check, one key records on all of them.

    .venv/bin/python tools/record.py

  webcam  USB camera on this PC: recorded here by ffmpeg (untouched MJPEG + its mic)
  phones  Open Camera on each phone, recording at full quality on the phone; this
          PC shows the phone's screen live and presses record over Wi-Fi (adb
          wireless debugging). Their files arrive in inbox/<phone>/ by Syncthing.

Keys (in the window):
  space   start / stop a take
  k       start / stop a calibration recording (walk the board around)
  1 2 3   turn that camera's picture a quarter turn
  q       quit

From another terminal, for when your hands are full:
  pkill -USR1 -f tools/record.py    same as space
  pkill -USR2 -f tools/record.py    same as k

tools/ingest.py syncs the cameras by the sound they all hear: clap once after REC
shows on all of them. (No beep from the PC: with headphones on, no camera hears it.)
Every start and stop is written to inbox/log.jsonl.

The green dots are ChArUco corners found in the LIVE PREVIEW, which is lower
resolution than the recording: if the preview finds the board, the video will.

Phones, once each: Developer options > Wireless debugging > Pair device with
pairing code, then  adb pair <ip>:<pairing port> <code>.  After that this tool
finds and connects them by itself (adb mdns), whatever port they are on today.
"""

import json
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from make_board import build  # noqa: E402  the one board definition

# This PC's phones: adb serial number -> camera name (the inbox/<name> folder Syncthing fills), and which of the
# phone's cameras films: "selfie" or "back". Kept out of git; phones.example.json shows the form.
PHONES_FILE = ROOT / "phones.json"
SETTINGS = json.loads(PHONES_FILE.read_text()) if PHONES_FILE.exists() else {}
PHONES = {serial: phone["name"] for serial, phone in SETTINGS.items()}
FACING = {phone["name"]: 0 if phone["camera"] == "back" else 1 for phone in SETTINGS.values()}  # 0 = back, 1 = selfie
OPEN_CAMERA = "net.sourceforge.opencamera/net.sourceforge.opencamera.MainActivity"
PHONE_DIR = "/sdcard/DCIM/Mocap"
# The window: webcam across the top, the upright phones side by side under it.
VIEW_W, ROW_H = 960, 540
STREAM_S = 130  # hand over to a fresh phone stream after this long


def v4l2_lock(device: str, exposure_100us: int, focus: int | None) -> None:
    """Fix the webcam's exposure, focus and white balance so nothing drifts mid-take."""
    ctrls = {
        "auto_exposure": 1,                 # 1 = manual
        "exposure_dynamic_framerate": 0,    # never drop below the set fps in dim light
        "exposure_time_absolute": exposure_100us,
        # Left on automatic this webcam drifts, and turning that off returns it to this fixed value.
        # Its factory 4600 is very yellow under the room's lights; 2800, the lowest, is the closest to neutral.
        "white_balance_automatic": 0,
        "white_balance_temperature": 2800,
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


class Webcam:
    """One ffmpeg process owns the device: it always feeds a small preview, and while
    recording it also copies the camera's JPEG frames and mic audio into a file."""

    def __init__(self, device: str, size: str, fps: int):
        self.name, self.device, self.size, self.fps = "webcam", device, size, fps
        self.mic = find_webcam_mic()
        self.frame, self.proc, self.recording, self.rotation, self.front = None, None, None, 0, False
        self.status = "starting"
        self._start(None)

    def _start(self, dest: Path | None) -> None:
        if self.proc:
            self.proc.terminate()  # SIGTERM: ffmpeg closes the file cleanly
            self.proc.wait(timeout=10)
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "v4l2", "-input_format", "mjpeg",
               "-video_size", self.size, "-framerate", str(self.fps), "-i", self.device]
        if dest and self.mic:
            cmd += ["-f", "pulse", "-i", self.mic]
        if dest:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            cmd += ["-map", "0:v", *(["-map", "1:a", "-c:a", "aac"] if self.mic else []), "-c:v", "copy",
                    "-metadata", f"creation_time={stamp}", str(dest)]
        # Preview at full resolution and frame rate: the board check sees what the recording sees.
        cmd += ["-map", "0:v", "-pix_fmt", "bgr24",
                "-f", "rawvideo", "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self.recording = dest
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc) -> None:
        w, h = (int(v) for v in self.size.split("x"))
        while True:
            buf = proc.stdout.read(w * h * 3)
            if len(buf) < w * h * 3:
                if proc is self.proc:
                    self.status = "webcam stopped (unplugged?)"
                return
            self.frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            self.status = "REC" if self.recording else "live"

    def start_recording(self, dest: Path) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._start(dest)

    def stop_recording(self) -> str:
        dest = self.recording
        self._start(None)
        ok = dest and dest.exists() and dest.stat().st_size > 0
        return str(dest) if ok else "NOTHING RECORDED"

    def close(self) -> None:
        if self.proc:
            self.proc.terminate()
            self.proc.wait(timeout=10)


def adb(addr: str, *args: str, timeout: float = 10) -> str:
    return subprocess.run(["adb", "-s", addr, *args], capture_output=True, text=True, timeout=timeout).stdout.strip()


def find_phones() -> dict[str, str]:
    """camera name -> adb address, connecting to every known phone advertising wireless debugging."""
    found = {}
    out = subprocess.run(["adb", "mdns", "services"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1] == "_adb-tls-connect._tcp":
            serial = parts[0].split("-")[1] if parts[0].startswith("adb-") else ""
            if serial in PHONES:
                subprocess.run(["adb", "connect", parts[2]], capture_output=True, timeout=10)
                found[PHONES[serial]] = parts[2]
    # Phones already connected (mDNS can be slow to answer) count too.
    for line in subprocess.run(["adb", "devices"], capture_output=True, text=True).stdout.splitlines()[1:]:
        if line.endswith("\tdevice") and ":" in line:
            addr = line.split("\t")[0]
            name = PHONES.get(adb(addr, "shell", "getprop", "ro.serialno"))
            if name and name not in found:
                found[name] = addr
    return found


class Stream:
    """One run of the phone's screen stream, feeding phone.frame until it ends or is stopped."""

    def __init__(self, phone: "Phone"):
        self.phone, self.started, self.running, self.live = phone, time.time(), True, False
        # Decoded by an ffmpeg process, not PyAV: importing PyAV next to OpenCV makes imshow hang forever.
        w, h = (int(v) for v in phone.stream_size.split("x"))
        self.grab = subprocess.Popen(["adb", "-s", phone.addr, "exec-out", "screenrecord", "--output-format=h264",
                                      f"--size={phone.stream_size}", "--bit-rate=2000000", "-"],
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.decode = subprocess.Popen(["ffmpeg", "-v", "error", "-fflags", "nobuffer", "-flags", "low_delay",
                                        "-probesize", "32", "-analyzeduration", "0", "-threads", "1",
                                        "-f", "h264", "-i", "pipe:0", "-fps_mode", "passthrough",
                                        "-vf", f"scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"],
                                       stdin=self.grab.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.grab.stdout.close()
        threading.Thread(target=self._read, args=(w, h), daemon=True).start()

    def _read(self, w: int, h: int) -> None:
        while self.running:
            buf = self.decode.stdout.read(w * h * 3)
            if len(buf) < w * h * 3 or not self.running:
                break
            self.phone.frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
            self.phone.status = "REC" if self.phone.recording else "live"
            self.live = True
        self.stop()

    def stop(self) -> None:
        self.running = False
        self.grab.kill()
        self.decode.kill()


class Phone:
    """Streams the phone's screen (Open Camera's viewfinder) and presses its record button."""

    def __init__(self, name: str, addr: str):
        self.name, self.addr = name, addr
        self.frame, self.recording, self.status, self.rotation = None, False, "connecting", 0
        adb(addr, "shell", "svc", "power", "stayon", "true")  # screen must stay on for the preview and recording
        adb(addr, "shell", "input", "keyevent", "KEYCODE_WAKEUP")
        # The video-camera intent opens Open Camera straight into video mode.
        # (and on the camera named in FACING: without it, a relaunch can switch cameras).
        self.front = front = FACING[name] == 1
        adb(addr, "shell", "am", "start", "-a", "android.media.action.VIDEO_CAMERA", "-n", OPEN_CAMERA,
            "--ei", "android.intent.extras.CAMERA_FACING", str(int(front)),
            "--ez", "android.intent.extras.USE_FRONT_CAMERA", str(front).lower())
        w, h = (int(v) for v in adb(addr, "shell", "wm", "size").split()[-1].split("x"))
        # At most 720 wide: the S24's full 1080x2340 swamps the Wi-Fi (12 fps and falling behind),
        # 720 wide at 2 Mbps measured 56 fps, about half a second behind.
        k = min(1, 720 / w)
        self.stream_size = f"{int(w * k) // 2 * 2}x{int(h * k) // 2 * 2}"
        self.alive = True
        threading.Thread(target=self._stream, daemon=True).start()

    def _stream(self) -> None:
        """Android ends every screen stream after exactly 3 minutes. So the next one starts well before
        that, and the old one is dropped only once the new one has a picture: the view never stops."""
        old = None
        while self.alive:
            new = Stream(self)
            while self.alive and new.running and not new.live:
                time.sleep(0.05)
            if new.live:
                if old:
                    old.stop()
                old = new
                while self.alive and new.running and time.time() - new.started < STREAM_S:
                    time.sleep(0.1)
            else:
                new.stop()
                time.sleep(0.5)
            if not (old and old.running):
                self.status = "reconnecting"
        if old:
            old.stop()

    def newest_file(self) -> str:
        return adb(self.addr, "shell", f"ls -t {PHONE_DIR} 2>/dev/null | head -1")

    def press_record(self) -> None:
        # Open Camera's camera-button key starts and stops video (the volume key only starts it).
        adb(self.addr, "shell", "input", "keyevent", "KEYCODE_CAMERA")

    def start_recording(self) -> None:
        self.before = self.newest_file()
        self.press_record()
        self.recording = True

    def stop_recording(self) -> str:
        self.press_record()
        self.recording = False
        time.sleep(1.5)  # let Open Camera finish writing the file
        newest = self.newest_file()
        if not newest or newest == self.before:
            return "NO NEW FILE on the phone: is Open Camera in video mode?"
        return f"{PHONE_DIR}/{newest} (arrives in inbox/{self.name}/ via Syncthing)"

    def close(self) -> None:
        self.alive = False
        adb(self.addr, "shell", "svc", "power", "stayon", "false")


class BoardCheck:
    def __init__(self, square_mm: float):
        self.detector = cv2.aruco.CharucoDetector(build(square_mm))
        self.total = (len(build(square_mm).getChessboardCorners()))

    def draw(self, img: np.ndarray) -> tuple[np.ndarray, int]:
        corners, ids, _, _ = self.detector.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        n = 0 if ids is None else len(ids)
        if n:
            for x, y in corners.reshape(-1, 2):
                cv2.circle(img, (int(x), int(y)), max(3, img.shape[1] // 200), (0, 255, 0), -1)
        return img, n


class Viewer:
    """Checks one camera's newest frame for the board on its own thread, so a slow check
    skips frames instead of holding up the window or the other cameras."""

    def __init__(self, cam, square_mm: float, width: int):
        self.cam, self.check, self.view, self.width = cam, BoardCheck(square_mm), None, width
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        last = None
        while True:
            frame = self.cam.frame
            if frame is None or frame is last:
                time.sleep(0.005)
                continue
            last = frame
            # A selfie preview is mirrored on the phone's screen, and a mirrored board cannot be read.
            img, n = self.check.draw(cv2.flip(frame, 1) if self.cam.front else frame.copy())
            for _ in range(self.cam.rotation):  # keys 1-3 turn a tile to match how its camera is held
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            scale = min(self.width / img.shape[1], ROW_H / img.shape[0])
            self.view = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                                   interpolation=cv2.INTER_AREA), n

    def tile(self) -> np.ndarray:
        cam, total = self.cam, self.check.total
        out = np.zeros((ROW_H, self.width, 3), np.uint8)
        if self.view is not None:
            img, n = self.view
            y0, x0 = (ROW_H - img.shape[0]) // 2, (self.width - img.shape[1]) // 2
            out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
            color = (0, 255, 0) if n >= total // 2 else (0, 200, 255) if n else (160, 160, 160)
            cv2.putText(out, f"board {n}/{total}", (10, ROW_H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        rec = cam.status == "REC"
        cv2.putText(out, f"{cam.name}  {cam.status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 255) if rec else (255, 255, 255), 2)
        if rec:
            cv2.circle(out, (self.width - 24, 24), 10, (0, 0, 255), -1)
        return out


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--webcam", default="/dev/video0", help="video device, or 'none'")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fps", type=int, default=30, help="the webcam's maximum at 1080p is 30")
    ap.add_argument("--exposure", type=int, default=20, help="webcam shutter in 100 us units: 20 = 1/500 s")
    ap.add_argument("--focus", type=int, default=None, help="webcam manual focus (1-1023); default keeps the current value")
    ap.add_argument("--square", type=float, default=111, help="board square size in mm (for the live check)")
    ap.add_argument("--inbox", type=Path, default=ROOT / "inbox")
    args = ap.parse_args()

    # A plain kill still runs the cleanup below (webcam settings, phone stay-awake).
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    remote = []  # keys pressed by signal
    signal.signal(signal.SIGUSR1, lambda *_: remote.append(ord(" ")))
    signal.signal(signal.SIGUSR2, lambda *_: remote.append(ord("k")))
    cams = []
    if args.webcam != "none":
        v4l2_lock(args.webcam, args.exposure, args.focus)
        cams.append(Webcam(args.webcam, args.size, args.fps))
    if not PHONES:
        print("  no phones set up: copy phones.example.json to phones.json and fill it in (see README.md)")
    phones = find_phones()
    for name in PHONES.values():
        if name in phones:
            cams.append(Phone(name, phones[name]))
        else:
            print(f"  {name}: not found. Is Wireless debugging on, and the phone on this Wi-Fi?")
    rows = [[c for c in cams if isinstance(c, Webcam)], [c for c in cams if isinstance(c, Phone)]]
    rows = [[Viewer(c, args.square, VIEW_W // len(row)) for c in row] for row in rows if row]
    # A resizable window without OpenCV's toolbar: a fixed-size one is floated over the others by the tiling desktop.
    cv2.namedWindow("Mocap studio", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.resizeWindow("Mocap studio", VIEW_W, ROW_H * len(rows))
    log = args.inbox / "log.jsonl"
    current = None  # (kind, start, webcam path)
    try:
        while True:
            grid = np.vstack([np.hstack([v.tile() for v in row]) for row in rows])
            hint = (f"RECORDING {current[0]}: space/k = stop" if current
                    else "space = take    k = calibration    1-3 = rotate    q = quit")
            cv2.putText(grid, hint, (10, ROW_H - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.imshow("Mocap studio", grid)
            key = cv2.waitKey(15) & 0xFF
            if remote:
                key = remote.pop(0)
            if key == ord("q"):
                break
            if ord("1") <= key < ord("1") + len(cams):
                cams[key - ord("1")].rotation = (cams[key - ord("1")].rotation + 1) % 4
            if key in (ord(" "), ord("k")) and not current:
                kind = "take" if key == ord(" ") else "calibration"
                now = datetime.now(timezone.utc)
                tag = now.strftime("%Y%m%d_%H%M%S")
                dest = args.inbox / "webcam" / f"{'take' if kind == 'take' else 'calib'}_{tag}.mkv"
                for c in cams:
                    c.start_recording(dest) if isinstance(c, Webcam) else c.start_recording()
                current = (kind, now, dest)
                print(f"\nRECORDING {kind} {tag}")
            elif key in (ord(" "), ord("k")) and current:
                files = {c.name: c.stop_recording() for c in cams}
                for name, f in files.items():
                    print(f"  {name}: {f}")
                with log.open("a") as fh:
                    fh.write(json.dumps({"kind": current[0], "start": current[1].isoformat(),
                                         "stop": datetime.now(timezone.utc).isoformat(), "files": files}) + "\n")
                current = None
    finally:
        if current:
            for c in cams:
                c.stop_recording()
        for c in cams:
            c.close()
        if args.webcam != "none":
            v4l2_restore(args.webcam)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
