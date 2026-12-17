# Chapter 35 ledger

One entry per failed check or false premise, newest last. Only the owner closes an open entry.

## 1. 2026-12-17 the brief's premise: "a built ORB-SLAM3" and "an earlier KITTI 00 run" (open, for the owner)

- `v1/orb_slam3_official/ORB_SLAM3` is commit 4452a3c with a clean `git status`, but `lib/` is empty and no example
  binary exists (`find / -name stereo_inertial_euroc` lists only modified copies under `~/project/ros`). Its
  `build/CMakeCache.txt` (10 Nov 2025) shows a configure step that never produced a library.
- Test that found why: the authors' own `build.sh`, run unchanged on a copy, stops with
  `sigslot/signal.hpp: 'decay_t' is not a member of 'std'`: Pangolin 0.9.3 needs C++14, the CMakeLists forces C++11.
- `v1/results/orb_slam3_kitti_00/result.json` is not an ORB-SLAM3 output. Test: all 4,480 rotations are exactly the
  identity, every step is +3.3 mm in x (one distinct value), the path ends 14.8 m from the start on a 3.7 km
  sequence, and `execution_time_seconds` is 0.0. It was not used.
- Cost: about 40 minutes of building. Detectable before any work: yes, with `ls lib/` and one look at the json.

## 2. 2026-12-17 build attempts 2 and 3 and the first smoke run: every run aborted (closed by a build change)

- Attempt 2 (C++17): `src/LoopClosing.cc` applies `++` to a `bool` at lines 985, 1236 and 1809; C++17 forbids it.
- Attempt 3 (ORB_SLAM3 as C++14, third-party code left to its own CMake): built, and all 10 smoke runs exited with
  SIGABRT, "double free or corruption (out)", at the first map. Smoke FAIL; work stopped.
- Test that found the cause: a gdb backtrace puts the free in `g2o::HyperGraph::clear()`, called from
  `Optimizer::PoseOptimization`. `flags.make` shows g2o compiled with no `-std` flag, so g++ 11 used its default
  gnu++17, while libORB_SLAM3 was gnu++14. Eigen's aligned `operator new` differs between the two standards, so an
  edge allocated in one library was freed by the other. The authors' Ubuntu 18.04 (g++ 7, default gnu++14) never
  mixed them.
- Change: every part built as C++14 (`$SLAM_EXTRA/orbslam3_runs/src/build_ch35.sh`). No source file changed. The
  failed runs are kept in `si_smoke_failed_build3/`. Smoke rerun: all 10 runs exit 0.
- Cost: about 20 minutes. Detectable before the run: yes, by comparing `-std` across the `flags.make` files.

## 3. 2026-12-17 smoke check RS: FAIL, open

- Criterion (written before the first run): in the smoke run no run may fail, a failed run being one whose file
  pairs with ground truth for fewer than 90 % of the frames inside the ground-truth span.
- Result: all 10 runs "failed" with 514 of 575 frames, 89.4 %.
- Test that found the cause: in every run the file starts exactly at given frame 86 and is contiguous after it, and
  the log holds 86 lines "not enough acceleration" or "not IMU meas". The stereo-inertial initialisation
  (`Tracking.cc` line 2347) waits until the mean acceleration changes by 0.5 m/s² between frames; the vehicle sits
  still for 4.3 s, 61 of those frames have ground truth, and on a 30 s prefix that is 10.6 % of the frames. On the
  full sequence the same wait is under 3 %. Post hoc check P-RS records this and passes.
- Not done: the 90 % rule was not changed, for the smoke or the full run.
- Open: the owner may waive RS for the smoke run.
- Cost: 10 minutes. Detectable before the run: yes, from the 1.2 s gap between the first image and the first
  ground-truth sample plus any start-up wait, had I measured the wait first.

## 4. 2026-12-17 a finding from the smoke run, recorded as post hoc check P-YAW (no failed check)

- The smoke output showed a 4-DoF (yaw) aligned ATE of about 1.5 m against 15 mm with SE(3). Test: the first pose
  in `f_traj.txt` is the identity, and the tilt of the SE(3) alignment rotation (107.1 deg) equals the ground-truth
  body tilt at that frame (106.6 deg). `SaveTrajectoryEuRoC` writes poses relative to the first keyframe's IMU body
  frame, so the file has lost the gravity direction the estimator had. `kf_traj.txt` keeps the gravity-aligned world
  and its yaw alignment works (26 mm). Chapter 02's advice (4-DoF for visual-inertial) needs the file's frame to be
  gravity-aligned; this file is not.

## 5. 2026-12-17 smoke check RS for monocular-inertial: FAIL, open

- Criterion (added before any monocular-inertial run): the 5 smoke runs on the first 600 frames of V2_01 pass RS
  with the same bounds as stereo-inertial.
- Result: all 5 runs "failed" the 90 % coverage rule with 499 of 575 frames.
- Test that found the cause: every file starts at given frame 101 (5.05 s, when monocular initialisation succeeds
  after the vehicle starts moving) and is contiguous to the last frame. Same mechanism as entry 3, through a
  different initialiser, which logs nothing while it waits. Post hoc check P-RS for mi records it. I wrote this
  criterion after seeing entry 3 and should have predicted the failure from it.
- Open: the owner may waive RS for the monocular-inertial smoke run.

## 6. 2026-12-17 post hoc check P-YAW: FAIL in the full run, open

- Criterion (written after the smoke run, so post hoc): for the median si run of each sequence, the tilt of the
  SE(3) alignment rotation matches the ground-truth body tilt within 2 deg, and the first pose of the file equals the
  identity to 1e-6.
- Result: tilts agree within 0.7 deg on all three sequences; the first pose differs from the identity by 4e-6 on
  V2_03 (8e-8 and 3e-7 on V2_01 and V2_02).
- Test that found the cause: the first rows of ten files hold translations and quaternion parts between 1e-9 and
  1.6e-6. ORB-SLAM3 composes the saved pose from single-precision `Sophus::SE3f` products (float epsilon 1.2e-7), so
  a few float round-offs on metre-sized terms give exactly this size. My 1e-6 bound was not derived from the float
  type; the finding (the file is in the first body frame) stands.
- Not done: the bound was not changed.

## 7. 2026-12-17 R-si_v203: FAIL, open

- Criterion (pre-registered): Table II's 24 mm lies inside the range of our 10 runs, and our median is within a
  factor 1.5 of it.
- Result: range 18.8 to 258.6 mm contains 24 mm; median 37.1 mm, ratio 1.55. Not reproduced.
- Tests so far: every run kept one map and accepted exactly one loop; the two worst runs (258.6 and 97.8 mm) have
  their largest error (558 and 228 mm) about 5 s after the first estimate, so their excess comes from the
  initialisation; removing them would still leave a median near 35 mm, so the initialisation does not explain the
  median. Diagnostic D1 (5 more runs, one at a time, rule written before they ran): median 22.6 mm (19.1, 36.9,
  26.5, 20.8, 22.6), below the 36 mm line. This points at machine load (1-minute load average median 24, max 67 on
  32 threads, shared with other agents) but does not settle it: a one-sided rank test against the 10 parallel runs,
  chosen after seeing D1, gives p = 0.08. The pre-registered verdict on the 10 runs stays FAIL. Untested causes: the
  code version (V1.0 against the paper's earlier code), the second timestamp file `V203_2.txt` in the repository
  (starts later; nothing says which file the paper used), and the machine itself.

## 8. 2026-12-17 G2 (left-camera ground truth equals the authors'): FAIL, open

- Criterion (written before the stereo runs were scored): positions within 1 mm and rotations within 0.1 deg of the
  repository's `evaluation/Ground_truth/EuRoC_left_cam/V20x_GT.txt` at shared timestamps.
- Result: positions agree to 0.2 micrometres at 5,809 timestamps; rotations differ by up to 179 deg.
- Test that found the cause: compared against four candidates in two quaternion orders, the file's quaternion
  (read w first, as its header says) equals the transpose of R_RC to 0.000 deg: the file pairs the camera position in
  the world with the world-to-camera rotation. ATE uses positions only, so the authors' ATE is unaffected; any
  rotation metric (RPE, evo's full-pose APE) computed with this file is wrong. Our stereo scoring does not use it.
- Not done: the criterion was not changed.

## 9. 2026-12-17 F1 (file accounting) and E1 (slamkit equals evo): FAIL, open

- F1 failed on 10 of 60 files, all stereo (V2_01 and V2_03): timestamps not strictly increasing.
- Test that found the cause: the repeated rows are exact copies of the previous row (same time, same pose), and they
  begin where the log reports "Fail to track local map". `Tracking.cc` lines 2313 to 2317 push the last pose and
  the last timestamp again for a frame that was not tracked, and mark it lost only if the state is LOST, not
  RECENTLY_LOST, so `SaveTrajectoryEuRoC` writes it.
- E1 failed by up to 61 mm with unequal pair counts, on the same stereo files. Test: with the repeated rows removed,
  evo equals slamkit exactly on all 15 stereo runs, pairs included. slamkit pairs each ground-truth sample once and
  keeps the first copy; evo pairs every copy. The authors' script reads the file into a dictionary keyed by time, so
  it also keeps one. This test now runs inside `validate.py` (value `e1_dedup_max_diff_m`: 7e-16 m, pairs equal).
- Not done: neither check was changed; the stereo ATE in the chapter is slamkit's, which matches the authors' rule.

## 10. 2026-12-17 R-mi_v201, R-st_v202, R-st_v203: FAIL, open

- mi V2_01: median 51.1 mm against 42 (ratio 1.22, inside the factor), but 42 lies below all 5 runs. Cause not
  tested.
- st V2_02: median 63.6 mm against 28, ratio 2.27, every run above the paper. Cause not tested.
- st V2_03: all 5 runs fail the 90 % coverage rule (85 % or less; up to 3 maps; tracking lost and new maps started,
  as the paper says happens on this sequence, pdf p. 11). The ATE of the frames that are in the files ranges from
  341 to 1008 mm and contains the paper's 521 mm, which suggests Table II also scored a partial trajectory there.
- mi V2_02 run 4 also failed the coverage rule (first output at 14.2 s instead of 4.6 s: the first map was
  discarded, "Frames set to lost", and initialisation restarted); the verdict for that sequence still passes.
