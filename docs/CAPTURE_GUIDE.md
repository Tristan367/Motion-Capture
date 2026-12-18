# Capture guide: two cameras, one performer

Current rig (Dec 2026): **USB webcam** on the PC (recorded by `tools/record.py`, 1080p, 30 fps max, shutter locked at 1/500 s)
plus **Galaxy S24 FE** (Android 17) recording in Open Camera, uploaded by Syncthing. The rig runs at **30 fps** because of the webcam.

Per take: press Enter in `tools/record.py`, start the phone recording, walk to the mark, ONE overhead clap, T-pose, act,
stop the phone, press Enter. Starting the two by hand seconds apart is fine: the clap lines them up.

Researched 2026-12-17 (Pose2Sim, FreeMoCap, Rokoko Vision, DeepMotion and MetaHuman capture docs).

## What to wear

Modern pose models (RTMPose, SAM 3D Body) find joints from body shape and context, not color.
No current tool recommends colored sleeves or color-coded limbs, so a "weird jacket" brings nothing.
What does matter is **silhouette and contrast**:

- **Fitted** clothes: athletic top and leggings or slim joggers. Loose layers hide elbows, hips and knees.
- **Mid-tone colors that contrast with the wall and floor.** Avoid solid black (it loses all shading, so depth and twist are lost) and avoid matching the background.
- Top and bottom in different colors: a mild plus, not required.
- Shoes in a color different from the floor, or barefoot. No long coats, skirts or hoods.
- Hair tied back, hands bare (no gloves), sleeves no longer than the wrist.

## The room

- A plain wall and an uncluttered floor. A blank background helps, but "plain and contrasting" matters more than "blank".
- **No mirrors, TVs, posters of people or other people in shot**: each one is a false detection.
- **Bright, even light** (window daylight plus room lights). Fast shutter speeds need a lot of light.
- Tripods and stands out of each other's view (they get detected as limbs).

## Where the phones go

- **Heights and tilts can all differ.** Calibration measures where each camera is, so a phone propped on the floor looking up works as well as a tripod. What matters: the whole body plus margin in frame at all times (feet and raised hands included), and the camera **cannot move** for the whole session (wedge it so it cannot slide or tip).
- About 3-4 m from the center of the capture area. Landscape or portrait, but keep each camera the same way all session (calibration is per orientation).
- Two cameras: **60-90 degrees** apart (one roughly frontal, one to the side; wider than 90 hurts). Three cameras: spread them around the front half, for example front, front-left 60-90 degrees, front-right 60-90 degrees.
- Mark the capture area on the floor with tape; stay inside it.
- **A third phone is the biggest single upgrade.** With two, any limb hidden behind the body is seen by only one camera. Any old phone that can film 1080p helps.
- **Never move or bump a phone after calibrating.** If one moves, recalibrate.

## Phone camera settings (both phones the same)

Use **Open Camera** (free, F-Droid / Play). Blackmagic Camera only supports a short list of newer phones.

| Setting | Value | Why |
|---|---|---|
| Resolution | 1920x1080 | same on both |
| Frame rate | **30 fps** to match the webcam (60 when all cameras can) | below 60 loses some fast motion |
| Shutter | **1/250 to 1/500 s** | motion blur smears limbs |
| ISO | manual, as low as the light allows (max ~800) | noise |
| Focus | locked (manual or tap-lock) | focus hunting changes the lens |
| Exposure, white balance | locked | flicker confuses detection |
| **Video stabilization** | **OFF** | it crops and warps each frame, which breaks calibration |
| Zoom / lens | 1x main lens, never change it | calibration is per lens |
| Audio | **ON** | the clap syncs the phones |
| Save folder | a dedicated folder (Open Camera: Settings > More camera controls > Save location), e.g. `DCIM/Mocap` | only this folder syncs to the PC |

## Every session

1. **Intrinsics (once per phone, redo if you change settings):** film the printed ChArUco board, filling the frame from many angles and distances, tilted, for ~30 s. Board files are in `calibration_boards/`. Print at 100% and glue to foam board or cardboard so it is dead flat. Measure one square and write the size down.
2. **Extrinsics (every time the phones are set up):** lay the board flat on the floor in the middle of the capture area where **both** phones see it, and record a few seconds on both. The poster-sized board detects far better from 3-4 m away than a letter page.
3. **Each take:** start both phones recording, step into the middle, **one sharp overhead clap** (both arms up, so both cameras see it and hear it), hold a T-pose for 1 second, then act. Stop both phones.
   - One clap only; clapping twice can confuse the audio match.
   - Keep takes short (5-60 s). Lots of short takes beat one long one.
4. Syncthing moves the clips to the PC; `tools/ingest.py` pairs, syncs and converts them.

## What the results will and won't do

- Good: body, arms, legs, spine, root motion through space, walking and running, fighting moves, gestures.
- Weak with two phones: a limb fully hidden behind the body (it gets guessed), fingers (handled separately), fast spins, lying on the floor.
- Always: some foot sliding and jitter to clean in Blender.
