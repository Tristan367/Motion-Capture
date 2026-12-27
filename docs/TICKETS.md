# Tickets

Oldest first. Done only when Tristan has tried it.

1. **Capture pipeline, phones to animation.** "set up a pipeline ... two Android phones at right angles ... act out animations and motion capture myself ... a rigged skeleton that you can retarget onto anything."
   - [x] research engines (Pose2Sim primary, SAM 3D Body second)
   - [x] ingest + clap sync tool (verified on synthetic clips)
   - [x] calibration boards (verified with Pose2Sim's detector)
   - [x] GPU pose estimation working, Pose2Sim demo run end to end (24 s, BVH out, ~2 cm error). Pose2Sim needs explicit backend='onnxruntime', device='CUDA' (auto wants torch) and run_pose_editor=false (it opens a GUI).
   - [x] tools/blender_preview.py: BVH -> rendered frame strip
   - [x] `tools/process.py` take -> BVH, clean 19 bone skeleton (`tools/skeleton.py`), overlay on every camera
   - [ ] **next:** retarget onto a character in Blender, export FBX/glTF
   - [x] first real capture by Tristan, 2026-12-26: punches and kicks, takes/2026-12-27_021509 (folder names are UTC)
   - [ ] phones back about 3 ft (phone2) and 1 ft (s24), or a bigger room, so hands stay in the picture; then recalibrate
   - [ ] phone shutters to about 1/500 s: fast feet blur
   - [ ] studio finds a phone's changed adb port by itself, and warns when a camera moved since calibration (both done by hand so far)
   - [ ] calibrated camera heights are 1 to 2.3 in off Tristan's tape (webcam 40.9 vs 43, phone2 47.0 vs 46, s24 60.2 vs 62.5): find out why
   - [ ] lock planted feet completely (they still drift about 1.5 cm/s)
   - [ ] run the phone preview handover at its real 130 s in the studio (tested at 12 s)
2. **Instant upload with Syncthing.** "lets us just instantly upload that video to my computer without having to manually send it."
   - [x] PC side: Syncthing 2.2.0 user service, receive-only folders mocap-s24 and mocap-phone2 (inbox/s24, inbox/phone2)
   - [x] phones: S24 FE (SM-S721U) -> mocap-s24, A42 (SM-A426U, Android 13) -> mocap-phone2, DCIM/Mocap send-only; test clips arrived 1080p30 with audio. Phone power saving mode stops Syncthing-Fork.
3. **What to wear / background.** Answered in docs/CAPTURE_GUIDE.md: fitted mid-tone clothes, contrast with background, no colored-limb suit.
4. **Quadrupeds / cats.** "if there was one that worked for quadrupeds too, I could film my cats." Research says possible, research-grade, non-commercial weights. Not started; waiting on Tristan to choose after the human pipeline works.
5. **Fingers.** SAM 3D Body + MHR hands merged onto the Pose2Sim body. Not started.
6. **USB webcam + phone plugged into the PC.** "I can use a nice desktop camera, a nice USB camera ... plugged directly into this computer ... the other one is my phone ... plug both directly into my computer and wouldn't even have to do the sync thing."
   - Webcam: "USB Live cam", 1080p MJPG max 30 fps, manual exposure/focus/WB via v4l2-ctl; exposure_dynamic_framerate must be OFF.
   - [x] tools/record.py starts and stops the webcam and both phones together over Wi-Fi
7. **Moves to capture.** "punching, kicking animations, sword slicing animations that I want to perfect ... climbing animation, a couple swimming animations, like swimming upwards ... walking ... running would be nice too." First test: a punch.
   - Third camera (Tristan's second phone) recommended: punches and slices cross the body, which hides limbs from one of two cameras.
   - Sword: body tracking (HALPE_26) has no hand points, so the wrist's roll and the blade angle are guessed; needs the hands engine (ticket 5), a keyed sword in Blender, or (to build) two colors of tape on the blade, tracked by the three cameras. Tristan has a polypropylene sword to test with.
   - Walk: a few steps across the room is enough for a loop; treadmill optional, only really needed for running.
