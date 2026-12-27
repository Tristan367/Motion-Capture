# Motion-Capture

Markerless motion capture from Android phone videos to retargetable animation (BVH/FBX) for Blender, game dev and CGI.
Owner: Tristan. Hardware: RTX 3060 12 GB, Arch Linux, Blender 5.2, Python via `uv` (project venv `.venv`, Python 3.12, `requirements.txt`). Setup and commands: README.md.

## Pipeline

```
tools/record.py     studio: webcam + phones, live view, starts and stops all of them (adb wireless)
                    phones' files arrive by Syncthing in inbox/<camera>/   (send-only -> receive-only)
tools/ingest.py     pairs clips, syncs by room sound, constant 30 fps -> takes/<stamp>/videos/<camera>.mp4
tools/calibrate.py  ChArUco board carried around -> takes/calib_<stamp>/Calib.toml (aniposelib solver)
tools/process.py    Pose2Sim finds 2D joints (RTMPose, GPU) -> cameras timed by body movement -> tools/skeleton.py
tools/skeleton.py   one body with fixed bone lengths (aniposelib solver) -> clean 19 bone BVH, Mixamo names
Blender             next: retarget onto a character, export FBX/glTF
```

Planned second engine: SAM 3D Body + MHR (Meta) per view, for fingers and as a single-phone mode.

## Decisions and why

- **Pose2Sim finds the 2D joints only.** Its last steps fit a medical (OpenSim) skeleton: kneecaps, five vertebrae, three bones per foot, a shin 5 cm too long and joints typically 2 to 6 cm off. Tristan wants thigh, calf, foot. Do not bring it back.
- **Overlays draw the finished BVH skeleton**, never in-between points: the old one hid the extra bones and the errors.
- **aniposelib solves both the calibration and the body**: published, BSD-2, uses each camera by confidence, keeps bone lengths.
- **Android's screenrecord stops after 180 s**: the studio starts the next stream before that.
- **Hands leave the picture easily**: joints at the picture's edge are guesses and are ignored (`trust` in skeleton.py).
- **SMPL-based tools (GVHMR, WHAM, TRAM, Kineo, EasyMocap, Multi-HMR) are not used for shipped work**: the SMPL/SMPL-X/MANO body models are non-commercial. Fine for previs only.
- **SAM 3D Body / MHR is the commercial-friendly route for fingers**: MHR is Apache-2.0, SAM License allows commercial use (bans military etc.).
- **Do not depend on `nlarion/sam-to-bvh`** (one author, one star); write our own if needed.
- **Pose2Sim's COCO_133 whole-body model is non-commercial**; use `Body_with_feet` (HALPE_26).
- **Clothing**: no colored-limb suits; fitted, mid-tone, contrasting with the background (see docs/CAPTURE_GUIDE.md).
- **Cats**: possible but research-grade. Options: DeepLabCut SuperAnimal-Quadruped + Anipose (3D points), AniMer+/PRIMA (SMAL per frame), 4D-Animal (mono video). SMAL and SuperAnimal weights are non-commercial. Pose2Sim also accepts an AP-10K animal RTMPose model. See TICKETS.md.
- **Both phones film with the selfie (front) camera**, set in phones.json (this PC only, not in git: it holds serial numbers). Tristan had to say this three times; never switch them to the back camera.
- **Never import PyAV in a process that opens an OpenCV window**: `cv2.imshow` hangs forever. Decode with an ffmpeg process.
- Disk is tight (~26 GB free on /): one shared venv, no duplicate torch installs.

## Rules

- Git from the first edit, small commits, one plain line per message. No em dashes in anything we write.
- One tool per job; replace, don't add. Read `tools/` before writing a helper.
- Verify on real or synthetic data before claiming anything works; say what was and wasn't verified.
- Tristan sees every change: renders of results go in the reply by absolute path.
