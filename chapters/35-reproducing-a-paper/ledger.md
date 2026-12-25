# Chapter 35 ledger

One entry per failed check or false premise, newest last.

## 1. 2026-12-17 the plan's premise: "a built ORB-SLAM3" and "an earlier KITTI 00 run" (open)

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
- Open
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
- Open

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
  32 threads, shared with other jobs) but does not settle it: a one-sided rank test against the 10 parallel runs,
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

## 9. 2026-12-17 F1 (file accounting) and E1 (slamfoundry equals evo): FAIL, open

- F1 failed on 10 of 60 files, all stereo (V2_01 and V2_03): timestamps not strictly increasing.
- Test that found the cause: the repeated rows are exact copies of the previous row (same time, same pose), and they
  begin where the log reports "Fail to track local map". `Tracking.cc` lines 2313 to 2317 push the last pose and
  the last timestamp again for a frame that was not tracked, and mark it lost only if the state is LOST, not
  RECENTLY_LOST, so `SaveTrajectoryEuRoC` writes it.
- E1 failed by up to 61 mm with unequal pair counts, on the same stereo files. Test: with the repeated rows removed,
  evo equals slamfoundry exactly on all 15 stereo runs, pairs included. slamfoundry pairs each ground-truth sample once and
  keeps the first copy; evo pairs every copy. The authors' script reads the file into a dictionary keyed by time, so
  it also keeps one. This test now runs inside `validate.py` (value `e1_dedup_max_diff_m`: 7e-16 m, pairs equal).
- Not done: neither check was changed; the stereo ATE in the chapter is slamfoundry's, which matches the authors' rule.

## 10. 2026-12-17 R-mi_v201, R-st_v202, R-st_v203: FAIL, open

- mi V2_01: median 51.1 mm against 42 (ratio 1.22, inside the factor), but 42 lies below all 5 runs. Cause not
  tested.
- st V2_02: median 63.6 mm against 28, ratio 2.27, every run above the paper. Cause not tested.
- st V2_03: all 5 runs fail the 90 % coverage rule (85 % or less; up to 3 maps; tracking lost and new maps started,
  as the paper says happens on this sequence, pdf p. 11). The ATE of the frames that are in the files ranges from
  341 to 1008 mm and contains the paper's 521 mm, which suggests Table II also scored a partial trajectory there.
- mi V2_02 run 4 also failed the coverage rule (first output at 14.2 s instead of 4.6 s: the first map was
  discarded, "Frames set to lost", and initialisation restarted); the verdict for that sequence still passes.

## 11. 2026-12-20 decision

- Findings (`decisions.json`): G2 (the authors' left-camera file pairs R_CW with the camera's world position), F1
  (ORB-SLAM3 rewrites the last pose for RECENTLY_LOST frames), E1 (the duplicate rows; deduplicated, evo equals
  slamfoundry to 7e-16 m), R-st_v203 (every stereo run of V2_03 loses tracking; Table II most likely scored a partial
  trajectory)
- Retired and replaced, the replacements written in `validate.py` before any of their runs: P-YAW by P-YAWr (the
  first-pose bound derived from float32 round-off, 280 u (1 + L)); R-si_v203 and R-st_v202 by R-si_v203r and
  R-st_v202r (10 new runs each, one at a time on a quiet machine, the declared range rule); R-mi_v201 by R-mi_v201r
  (15 new runs: with nine verdicts held to 0.05 / 9, the range rule needs n >= 15 runs, 0.0039 against 0.0056)
- The new runs are in `$SLAM_EXTRA/orbslam3_runs/ch35_serial`. Since the first runs, `SLAM_EUROC` points at an
  external drive; each sequence's images were read once before its first run so that the first read from the drive
  falls outside the runs
- Smoke: P-YAWr's code passes on the 10 si smoke runs (first-pose error at most 2.9e-7 against bounds of 2.2e-5 and
  more)

## 12. 2026-12-20 the serial reruns and the replacement checks

- The machine was shared with other chapter runs all day (1-minute load 30 to 600). The runner waited
  85 min for the first quiet moment; the ten si V2_03 runs then started at loads of 3.0 to 4.0 (each below the gate
  of 4) and ended at 2.3 to 14.2 (another job started during runs 0 and 7). Wall time 125 to 132 s per run
- R-si_v203r passes: median 29.1 mm against the paper's 24 mm (ratio 1.21), range 19.9 to 55.4 mm, no failed run.
  Run three at a time on 17 December the median was 37.1 mm and the range reached 258.6 mm. With the load
  controlled the paper's number reproduces; this is the test D1 could only point at (D1 used 5 runs and a rule
  chosen after the result)
- P-YAWr passes on the 10 new runs: tilt within 0.66 deg of the body's, first pose within 2.2e-6 of the identity
  against bounds of 3.7e-5 to 1.6e-4 (largest ratio 0.01). The finding of entry 4 stands: the frame file is in the
  first body frame
- R-st_v202r and R-mi_v201r: not yet judged. Their runs (10 st V2_02, 15 mi V2_01) are queued behind the same load
  gate (`scratch/ch35_serial.sh`, still running); 1 of 25 was done when the load rose again for over an hour.
  Their retired rulings go into `decisions.json` when `validate.py` has scored them; until then R-st_v202 and
  R-mi_v201 show as open

## 13. 2026-12-22 citation and wording review (no code, check or result changed)

- Cause of the V2_03 difference. The text said the load on the machine "is what moved the V2_03 median". The data do not
  show that. Mann-Whitney on the ten parallel and the ten serial ATEs of `results.json`: U = 58 of 100, one-sided p 0.29,
  two-sided 0.57; with the five D1 runs added to the serial side, two-sided p 0.28. Each set's 97.9 % interval holds
  the other's median. (A test chosen after the results.) Text corrected in three places: V2_03 meets the rule when rerun;
  the load is a candidate cause, not a shown one.
- Range rule. The text gave 0.2 % (n = 10) and one in sixteen (n = 5) as the chance that a true reproduction leaves the
  range. Those hold for a known true median; the paper's value is a median of ten runs. Simulated (2e6 draws): 0.115 for
  n = 5, 0.0167 for n = 10, 0.0039 for n = 15, the values `validate.py` line 59 already used. Derivation added.
- "Byte-for-byte" for the ground truth became "every row equals": G1 compares rows to 1e-6, and the authors' file is three
  files joined.
- A sentence that said every run lies between the smallest and the largest run was replaced by what the runs show: V2_01
  passes narrowly.

## 14. 2026-12-22 fix list, item 7: error rates of the verdict rule (values and text; the rule is unchanged)

- Confirmed by my own resampling of the stored runs (200 000 draws, ten runs a side from the ten serial V2_03 ATEs):
  a true reproduction is called "not reproduced" 31 % of the time (the review found 30 %), 1.4 % of it through the
  range; a method 1.5 times worse passes 31 % (the review found 33 %), one 2 times worse 9 %, 3 times worse 0 %. The
  rates depend on the source: from the ten parallel runs they are 15 % and 51 %, from all 25 runs 23 % and 42 %. The
  text gives the serial set, the one made under controlled load
- Pooled: 25 runs, median 34.0 mm, ratio 1.42, 95.7 % interval 21.0 to 37.6 mm. Printed beside the two verdicts
- New values `rule_*` and `pool_v203_*` in `validate.py`; no check and no threshold changed
- Found while running it: `ch35_serial/st` has ten `meta.json`, so the script would have judged R-st_v202r for the
  first time. Seven of those ten runs exited after 3 s with "Failed to load image": the external drive was gone. The
  script would have counted them as failures of ORB-SLAM3 and printed "not reproduced". A set with such a run is now
  incomplete (`st_v202r_noimg`), the verdict stays open and the runs have to be repeated. A run that starts and fails
  still counts as failed
- Rr, a verdict rule with a known error rate, is proposed and not run

## 15. 2026-12-24 a second rule with a known error rate, `repro.compare` (answers the open item Rr; no verdict changed)

- `three_answers.py`, limits written first: each error at most 8 % (5 % by design) on every distribution. First version, normal logarithms: at most 5.3 % on five smooth distributions, **FAIL** on the serial V2_03 runs
  (15.3 and 16.3 %). Cause, tested: the runs fall into two groups; the log of their median scatters by 0.261, the formula says 0.160.
- Second version, medians drawn from our own runs as well, wider bounds: smooth at most 3.3 %, the V2_03 runs 4.4 and **8.2 %**, two groups 7.7 and **8.3 %**: two of 36 rates over the limit, which stays. Not tuned further.
- The declared rule (`repro.verdict`), its thresholds and every verdict are unchanged. After the fact `compare` gives V2_01 and V2_02 reproduced, V2_03 cannot tell, for both sets of ten runs.
