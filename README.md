# Motion capture from ordinary cameras

Film yourself with a webcam and two Android phones, get a clean skeleton animation (BVH) for Blender or a game engine.
No suit, no markers. Built and tested on Arch Linux with an NVIDIA RTX 3060 (12 GB); other systems are untested.

How to film: [docs/CAPTURE_GUIDE.md](docs/CAPTURE_GUIDE.md). Why things are the way they are: [AGENTS.md](AGENTS.md).

## Set up the PC, once

```
sudo pacman -S android-tools ffmpeg syncthing v4l-utils blender uv
git clone https://github.com/Tristan367/Motion-Capture.git && cd Motion-Capture
uv venv --python 3.12
uv pip install -r requirements.txt
```

The pose models (a few hundred MB) download by themselves the first time a take is processed.

## Set up each phone, once

1. **Open Camera** (F-Droid or Play): video 1080p at 30 fps, stabilization OFF, audio ON, save location `DCIM/Mocap`, **selfie camera**.
2. **Syncthing-Fork**: run `tools/setup_syncthing.sh s24 phone2` on the PC (one name per phone). On the phone add the PC by the ID it
   prints, then share `DCIM/Mocap` as send-only with the folder ID it prints (`mocap-<name>`). Power saving mode stops the uploads.
3. **Developer options > Wireless debugging > Pair device with pairing code**, then on the PC `adb pair <ip>:<port> <code>`.
   Samsung's Auto Blocker switches wireless debugging off: turn Auto Blocker off.
4. On the PC, `cp phones.example.json phones.json` and put in each phone's serial number (`adb -s <ip>:<port> shell getprop ro.serialno`,
   with the address shown on the Wireless debugging screen) and the same name as in step 2.

## Print the board, once

`calibration_boards/charuco_poster24x36_111mm.pdf` at 100%, 24 x 36 inches, glued flat to foam board. Measure one square with a
ruler. If it is not 111 mm, pass `--square <mm>` to `calibrate.py`.

## Every session

| Step | Command |
|---|---|
| Open the studio | `.venv/bin/python tools/record.py` |
| Record the calibration (key `k`), then the takes (space) | see the capture guide |
| Wait for the phones' files to arrive in `inbox/` under their final names | |
| Sync a recording | `.venv/bin/python tools/ingest.py --latest` |
| Calibrate, once per camera setup | `.venv/bin/python tools/calibrate.py takes/calib_<stamp>` |
| Make the animation | `.venv/bin/python tools/process.py takes/<stamp>` |

`--latest` takes only the newest recording. Without it, `ingest.py` does everything in the inbox.
Useful with `process.py`: `--span 16 68` (only those seconds), `--mode balanced` (faster, a little less exact), `--calib <folder>`.

## What comes out, in `takes/<stamp>/`

- `<stamp>.bvh`: the animation. 19 bones with Mixamo's names, T-pose rest, Y up, meters.
- `overlay.mp4`: that same skeleton drawn over every camera. **Watch this first**: if it sits on the body, the capture is right.
- `preview.png`: the animation in Blender, from two sides.
- `result.json`: bone lengths, camera timing, and how many pixels the skeleton is from what each camera saw.

## What it is made of

| Job | Whose work |
|---|---|
| Finding joints in the video | RTMPose, through Pose2Sim (BSD-3) |
| Calibration solving, and fitting one body with fixed bone lengths | aniposelib (BSD-2), from the Anipose project |
| Recording studio, syncing, camera timing, turning joints into bone rotations, all checks | this repo |

`tests/synthetic_calibration.py` checks the calibration against a rendered room where the right answer is known.

## License

[MIT](LICENSE): use it, change it and sell what you make with it, as long as the copyright notice stays with the code.
That covers the code in this repo. The libraries and pose models it downloads keep their own licenses.
