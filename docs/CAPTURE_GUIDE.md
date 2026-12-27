# Capture guide

Rig: USB webcam on the PC, plus two phones on their selfie cameras. Everything runs at 30 fps (the webcam's maximum).

## Place the cameras

- Spread them **around** you, not side by side. Three directions about 120 degrees apart works.
- **Far enough back that your outstretched hands and a high kick stay in the picture**, with room to spare. For an upright phone that is
  about 3 m (10 ft); more for a sword. A hand outside one picture is the most common cause of a bad arm.
- Phones upright, tilted slightly down, at different heights. Exact height and angle do not matter: calibration measures them.
- Mark the middle of the floor with tape and stay near it. Do not walk out of any camera's picture during the part you want.
- **After calibrating, do not touch a camera.** A bump too small to notice (about 1 degree) moves things by centimeters. If one is
  bumped, calibrate again.

## Light, room and clothes

- As much even light as possible. Blur is the main enemy of fast moves.
- Fitted clothes in a mid-tone that stands out from the walls. No solid black, nothing baggy. Colored sleeves bring nothing.
- No mirrors, and nobody else in the picture.

## Studio keys

`space` start or stop a take, `k` start or stop a calibration, `1` `2` `3` turn a picture, `q` quit. All cameras start and stop together.

## Calibrate (about 2 minutes, every time the cameras are placed)

1. Press `k`.
2. Hold the board **still for a second**, then move and hold again. Around 12 holds: facing between each pair of cameras, high and low,
   near and far, tilted different ways. All three cameras do not need to see it at once, two at a time is enough.
3. Lay it flat on the floor in the middle, face up, for a few seconds. That sets the floor.
4. Press `k`, wait for the uploads, then run `ingest.py --latest` and `calibrate.py`.

Good numbers in its report: `corner_error_mm_median` under 3, `size_error_percent` under 1.

## Record a take

1. Press space, walk to the mark, **clap once, loudly**.
2. Hold a T-pose for a second.
3. Act. **Start with a few fast punches**: the cameras are timed to each other by fast movement.
4. Press space.

## What to expect

- Good: body, arms, legs, moving through the room, punches and kicks.
- An arm that only one camera sees is still placed from its known length. In a test on a real take: typically 1 cm off with one camera
  lost for 2 seconds, 4 cm with two lost.
- Weak: the phones choose their own shutter speed, so the fastest hands and feet blur. Setting them to about 1/500 s by hand should help
  (not tested yet).
- Not captured: fingers, which way the palm faces, and anything you hold.
