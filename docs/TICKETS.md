# Tickets

Oldest first. Done only when Tristan has tried it.

1. **Capture pipeline, phones to animation.** "set up a pipeline ... two Android phones at right angles ... act out animations and motion capture myself ... a rigged skeleton that you can retarget onto anything."
   - [x] research engines (Pose2Sim primary, SAM 3D Body second)
   - [x] ingest + clap sync tool (verified on synthetic clips)
   - [x] calibration boards (verified with Pose2Sim's detector)
   - [x] GPU pose estimation working, Pose2Sim demo run end to end (24 s, BVH out, ~2 cm error). Pose2Sim needs explicit backend='onnxruntime', device='CUDA' (auto wants torch) and run_pose_editor=false (it opens a GUI).
   - [x] tools/blender_preview.py: BVH -> rendered frame strip
   - [ ] project template + `tools/process.py` take -> BVH
   - [ ] Blender import + retarget script, preview render
   - [ ] first real capture by Tristan
2. **Instant upload with Syncthing.** "lets us just instantly upload that video to my computer without having to manually send it."
   - [x] PC side: Syncthing 2.2.0 user service, receive-only folders mocap-s24 and mocap-phone2 (inbox/s24, inbox/phone2)
   - [x] phones: S24 FE (SM-S721U) -> mocap-s24, A42 (SM-A426U, Android 13) -> mocap-phone2, DCIM/Mocap send-only; test clips arrived 1080p30 with audio. Phone power saving mode stops Syncthing-Fork.
3. **What to wear / background.** Answered in docs/CAPTURE_GUIDE.md: fitted mid-tone clothes, contrast with background, no colored-limb suit.
4. **Quadrupeds / cats.** "if there was one that worked for quadrupeds too, I could film my cats." Research says possible, research-grade, non-commercial weights. Not started; waiting on Tristan to choose after the human pipeline works.
5. **Fingers.** SAM 3D Body + MHR hands merged onto the Pose2Sim body. Not started.
6. **USB webcam + phone plugged into the PC.** "I can use a nice desktop camera, a nice USB camera ... plugged directly into this computer ... the other one is my phone ... plug both directly into my computer and wouldn't even have to do the sync thing."
   - Webcam: "USB Live cam", 1080p MJPG max 30 fps, manual exposure/focus/WB via v4l2-ctl; exposure_dynamic_framerate must be OFF.
   - [ ] Tristan: `sudo pacman -S android-tools scrcpy syncthing`, USB debugging on the phone
   - [ ] tools/record.py: one key starts webcam (ffmpeg v4l2) + phone (scrcpy camera) together, locks webcam settings, writes inbox/<cam>/, clap check via ingest.py
7. **Moves to capture.** "punching, kicking animations, sword slicing animations that I want to perfect ... climbing animation, a couple swimming animations, like swimming upwards ... walking ... running would be nice too." First test: a punch.
   - Third camera (Tristan's second phone) recommended: punches and slices cross the body, which hides limbs from one of two cameras.
   - Sword: body tracking (HALPE_26) has no hand points, so the wrist's roll and the blade angle are guessed; needs the hands engine (ticket 5) or a keyed sword in Blender.
   - Walk: a few steps across the room is enough for a loop; treadmill optional, only really needed for running.
