# Tickets

Oldest first. Done only when Tristan has tried it.

1. **Capture pipeline, phones to animation.** "set up a pipeline ... two Android phones at right angles ... act out animations and motion capture myself ... a rigged skeleton that you can retarget onto anything."
   - [x] research engines (Pose2Sim primary, SAM 3D Body second)
   - [x] ingest + clap sync tool (verified on synthetic clips)
   - [x] calibration boards (verified with Pose2Sim's detector)
   - [ ] GPU pose estimation working, Pose2Sim demo run end to end
   - [ ] project template + `tools/process.py` take -> BVH
   - [ ] Blender import + retarget script, preview render
   - [ ] first real capture by Tristan
2. **Instant upload with Syncthing.** "lets us just instantly upload that video to my computer without having to manually send it."
   - [ ] PC side: needs `sudo pacman -S syncthing` (Tristan), then `tools/setup_syncthing.sh`
   - [ ] phones: Syncthing-Fork app, share DCIM/Mocap send-only
3. **What to wear / background.** Answered in docs/CAPTURE_GUIDE.md: fitted mid-tone clothes, contrast with background, no colored-limb suit.
4. **Quadrupeds / cats.** "if there was one that worked for quadrupeds too, I could film my cats." Research says possible, research-grade, non-commercial weights. Not started; waiting on Tristan to choose after the human pipeline works.
5. **Fingers.** SAM 3D Body + MHR hands merged onto the Pose2Sim body. Not started.
