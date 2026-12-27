# Motion-Capture

Markerless motion capture from Android phone videos to retargetable animation (BVH/FBX) for Blender, game dev and CGI.
Owner: Tristan. Hardware: RTX 3060 12 GB, Arch Linux, Blender 5.2, Python via `uv` (project venv `.venv`, Python 3.12).

## Pipeline

```
phones (Open Camera, DCIM/Mocap) --Syncthing--> inbox/<camera>/   (send-only -> receive-only)
tools/ingest.py   pair clips by start time, sync on the clap (audio), re-encode at constant 60 fps
                  -> takes/<stamp>/videos/<camera>.mp4 + sync.json
Pose2Sim          calibrate (ChArUco), 2D pose (RTMPose, GPU via onnxruntime-gpu), triangulate, filter,
                  OpenSim IK -> BVH with world root motion
Blender           import BVH, retarget (Retarget extension), clean feet, export FBX/glTF
```

Planned second engine: SAM 3D Body + MHR (Meta) per view, for fingers and as a single-phone mode.

## Decisions and why

- **Pose2Sim is the primary engine**: multi-view, BSD-3, maintained (0.10.51, Dec 2026), light on the GPU, real BVH with root motion.
- **SMPL-based tools (GVHMR, WHAM, TRAM, Kineo, EasyMocap, Multi-HMR) are not used for shipped work**: the SMPL/SMPL-X/MANO body models are non-commercial. Fine for previs only.
- **SAM 3D Body / MHR is the commercial-friendly route for fingers**: MHR is Apache-2.0, SAM License allows commercial use (bans military etc.).
- **Do not depend on `nlarion/sam-to-bvh`** (one author, one star); write our own if needed.
- **Pose2Sim's COCO_133 whole-body model is non-commercial**; use `Body_with_feet` (HALPE_26).
- **Clothing**: no colored-limb suits; fitted, mid-tone, contrasting with the background (see docs/CAPTURE_GUIDE.md).
- **Cats**: possible but research-grade. Options: DeepLabCut SuperAnimal-Quadruped + Anipose (3D points), AniMer+/PRIMA (SMAL per frame), 4D-Animal (mono video). SMAL and SuperAnimal weights are non-commercial. Pose2Sim also accepts an AP-10K animal RTMPose model. See TICKETS.md.
- **Both phones film with the selfie (front) camera**, set by `FACING` in tools/record.py. Tristan had to say this three times; never switch them to the back camera.
- **Never import PyAV in a process that opens an OpenCV window**: `cv2.imshow` hangs forever. Decode with an ffmpeg process.
- Disk is tight (~26 GB free on /): one shared venv, no duplicate torch installs.

## Rules

- Git from the first edit, small commits, one plain line per message. No em dashes in anything we write.
- One tool per job; replace, don't add. Read `tools/` before writing a helper.
- Verify on real or synthetic data before claiming anything works; say what was and wasn't verified.
- Tristan sees every change: renders of results go in the reply by absolute path.
