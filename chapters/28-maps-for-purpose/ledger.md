# Chapter 28 ledger

One entry per failed check. Status stays open until the course owner closes it.

## M1: injected heading error, control above its bound

- Found: first smoke run, 2026-12-17 (stride 20). Control (no injected error) 0.604 m RMS at 30 m against a bound of
  0.10 m; with 1.0 deg injected, 0.637 m against 0.524 +- 0.10 m. Recovered yaw: control +0.434 deg, injected
  -0.565 deg, so the injection itself was recovered to 0.001 deg
- Test that found the cause: raw Velodyne scan pairs across the two passes (nearest frames, 9 pairs from 2347/3285 to
  2453/3405), each placed with its ground-truth pose and registered with Open3D point-to-plane ICP (0.2 m downsampling,
  0.5 m correspondence distance), using no chapter code. The ground truth needs corrections that grow along the pass:
  across the street from -0.14 to +0.77 m, along it up to -1.26 m, vertically up to +0.34 m; yaw within 0.2 deg.
  Consecutive scans inside one pass need under 0.02 deg. Speeds on the two passes match where the offset is largest
  (9.4 and 9.4 m/s at 2386/3330, 0.63 m across), so a clock offset between scans and poses does not explain it
- Cause: the check assumed the KITTI ground truth agrees with itself at the revisit to well under 0.1 m. It does not:
  the two passes are up to about 1 m apart, and a rigid fit absorbs the growing offset as a 0.43 deg rotation. The
  bound was set on a false premise about the reference, not on the apparatus
- Effect on the chapter: the "ground-truth map" is a reference with about 1 m of internal inconsistency at the
  revisit; double-wall offsets below that floor cannot be measured on this street
- Hours: about 0.5 h. Detectable at: the first smoke run (no commits)
- Status: finding (owner's ruling of 2026-12-20, entry below)

## M2: double-wall offset of the dead-reckoning map

- Found: first smoke run, 2026-12-17. Dead reckoning: measured 1.197 m, predicted 7.115 m. LiDAR odometry in the same
  check: measured 4.635 m, predicted 4.515 m, within its bound
- Test that found the cause: the same pass maps registered with the correspondence distance staged from 12 m down
  (12, 6, 3, 1, 0.4 m) instead of from 3 m: 6.912 m (stride 20) and 6.918 m (stride 5), against 7.115 m predicted
- Cause: the measurement's ICP started at a 3 m correspondence distance, smaller than the 7 m offset it had to
  measure, and converged to a local minimum. The check's procedure, not the prediction, was wrong
- Full run 1 (2026-12-17): dead reckoning measured 2.125 m against 7.112 m predicted; LiDAR odometry 4.708 m against
  4.641 m
- Fix (2026-12-20): `icp_maps` stages its correspondence distance 12, 6, 3, 1, 0.4 m, the schedule test D2 and P2 used,
  so the first stage can reach a 7 m offset. Criterion unchanged. `icp_maps` also serves M1
- Outcome: M2 PASS. Smoke: dead reckoning 6.912 m against 7.115 m, odometry 4.636 m against 4.515 m. Full: 6.918 m
  against 7.112 m, 4.707 m against 4.641 m. M1 still FAILS with the same numbers as before (full: 0.700 m against
  0.524 m, control 0.646 m; its cause is the reference, entry above). No other check changed outcome. Load average at
  the start: smoke (87.7, 103.7, 151.3), full (66.2, 73.9, 111.9). That full run skipped T0: `SLAM_ORB3_V1` is not
  in `.env.local`. Rerun with it set (load 35.5, 36.5, 59.8): the same numbers, T0 FAIL as before
- Status: fixed (owner closes)

## T0 (post hoc): the ORB-SLAM3 result file

- Found: inspecting `v1/results/orb_slam3_kitti_00/result.json` before building anything from it (2026-12-17)
- Test: 4480 poses whose rotations are all exactly the identity; translation steps of a constant 3.3 mm in x; a path
  of 14.9 m against 3724 m for KITTI 00; `execution_time_seconds` 0.0. It is a placeholder written by a stub, not an
  ORB-SLAM3 run
- Effect: the chapter uses LiDAR odometry (Open3D ICP) as its estimated trajectory instead
- Status: finding (owner's ruling of 2026-12-20, entry below)

## Self-correction (not a check): the cause of the low LiDAR-odometry IoU

- Claim I drafted into the chapter before testing it: the odometry map scores far below dead reckoning at a similar
  ATE because of tilt (1.71 deg RMS against 0.04 deg)
- Test: rebuild the odometry map with the ground truth's roll and pitch. IoU 0.103 -> 0.107; the claim was wrong
- Second test: also give it the true height (vertical RMS error 1.63 m against 0.05 m for dead reckoning). IoU 0.300,
  Chamfer 0.333 m, in line with dead reckoning (0.295, 0.400 m). The chapter text states this result
- Both are diagnostics in `validate.py`, not pass/fail checks

## Owner's ruling (2026-12-20): M1 and T0 recorded as findings

- Ruling (Arman, 2026-12-20): M1 and T0 are findings about outside references. Recorded in `decisions.json`;
  `results.json` keeps both as measured.
- Verified before recording. M1: the cause was found with a tool that shares no code with the chapter (Open3D ICP on
  raw scans across the two passes): the KITTI 00 ground truth needs corrections growing to 0.77 m across, 1.26 m along
  and 0.34 m up at the revisit, against under 0.02 deg between consecutive scans of one pass; the control, with nothing
  injected, fails by itself (0.646 m at 30 m, +0.36 deg), and the injection is recovered relative to it (P1, -0.967
  against -1.000 deg). T0: the file at `SLAM_ORB3_V1` (v1/results/orb_slam3_kitti_00/result.json) has 4480 identity
  rotations, constant 3.3 mm steps, a 14.9 m path against 3724 m and `execution_time_seconds` 0.0; it is not a
  trajectory of the sequence.
- Reruns, no code changed, `SLAM_ORB3_V1` set to that file: smoke same outcomes as before (M1 0.637 against 0.524 m,
  control 0.604 m; T0 fails); full run identical to the previous one (M1 0.700 m, control 0.646 m; T0 path 14.9 m),
  no warnings. Load average at the start (75.7, 35.1, 19.5); the machine was shared with other chapters' runs, and no
  check is timed (runtime_s changed only).

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- The closing section said OctoMap's evaluation scores a map only against the scans that built it. Hornung et al. (p. 11)
  also hold out every fifth scan, which is what check H1 copies; the section contradicted H1. They name three causes of
  the remaining error (noise, discretisation, alignment) and do not separate them. Both corrected.
- "The Chamfer distance does not saturate" was too strong. Nearest-neighbour distance is bounded by the spacing of the
  structures: a wall moved by more than half the spacing matches a different wall. Reworded.
- The clock-offset argument at the revisit needs both passes driven in the same direction. Checked from the KITTI poses at
  the nine pairs (velocity vectors agree in sign and axis); now stated in the text.
- H1 cannot fail for a useless map (open, needs a new check). Recomputed on the same data with the two classes apart:
  the same 93.24 % of 15,789,627 known voxels, made of 95.2 % agreement on 14,783,041 crossed voxels and 64.9 % on
  1,006,586 hit voxels. A map that calls every known voxel free would score 93.6 %, above the real map and above the 90 %
  bound. H1's pass stands as recorded; the text now says what it does not show. A replacement would bound the agreement on
  hit voxels and on crossed voxels separately. Why a third of the held-out hits read free is not tested (candidates:
  grazing beams clearing the road, one beam per hit voxel, moving objects, pose error).

## 2026-12-22 H1 cannot see the obstacles (review finding; values added, no check or threshold changed)

- Defect confirmed. H1 passes at 93.24 % and a map that calls every known voxel free scores 93.63 %. Per class: 95.17 % of
  the crossed voxels read free and 64.91 % of the hit voxels read occupied (`h1_cause.py`, whose first row had to give the
  93.24 % of the lab and the per-class values of the review, and did).
- Ground-truth floor. The maps are ranked against a reference that disagrees with itself where the street is driven twice.
  `validate.py` now places the scans of the second pass twice, with their ground-truth poses and registered onto the first pass, and
  scores one map against the other; control: registered onto their own pass.
- Predictions for the floor before any run: registration moves the second pass by 0.5 to 1.2 m, the control by under 0.1 m;
  floor IoU at 0.2 m below 0.35 and Chamfer distance 0.2 to 0.5 m; the LiDAR odometry's score on the same scans is not
  distinguishable from the floor, dead reckoning's at 0.001° is worse than it.
- Outcome of the floor (29 scans of the second pass, full run). Registration onto the first pass moves the scans by 0.75 m in the median
  (1.10 m at most), the control by 0.03 m (0.07 m). Floor against control: IoU 0.224 / 0.405 / 0.586 against 0.734 / 0.865 / 0.925
  at 0.2 / 0.4 / 0.8 m; Chamfer distance about 0.20 m against 0.03 m. Dead reckoning at 0.0573 deg per frame: 0.207 and
  0.665 m at 0.4 m; LiDAR odometry: 0.047 and 1.403 m; dead reckoning at 0.0057 deg: 0.519 and 0.132 m, better than the floor.
- One prediction was wrong: the LiDAR odometry is far worse than the floor, not level with it (its map is off in height, as the
  tilt test above already showed). The order of the two real trajectories stands; differences below the floor cannot be ranked.
- Causes of the misread hit voxels (`h1_cause.py`, one input changed at a time; hit / crossed in %):
  base 64.91 / 95.17; moving objects removed 64.92 / 95.16; no clamp 63.81 / 95.60; beams raised 0.205 deg 67.56 / 95.29; ground beams
  stop clearing 1.5 voxels above their end 76.66 / 92.84; voxel 0.1 m 42.71 / 98.24, 0.4 m 83.40 / 89.09; only the four nearest scans
  77.02 / 96.35, those registered by ICP 81.00 / 96.64, and with short ground beams 87.82 / 96.01; in-sample 77.72 / 95.86.
  So: grazing ground beams first, disagreement between scans far apart second, not movers, not the clamp. About 12 % stay
  misread with both treated, half of them on vegetation; why was not tested.
- All other checks and values are as before (full run: M1 and T0 fail, the rest pass; only `runtime_s` changed among the old values).
  The pool is 6 processes instead of 8. Replacement for H1: `docs/plan/proposals/28-H1r.md`, waiting for review.

## 2026-12-23 H1r registered before any run on its frames

- H1r as in `docs/plan/proposals/28-H1r.md`, approved in review; full text in `validate.py`, code in `h1r.py`. Frames 0 to
  1119, 1180 to 2299 and 3420 to 4539 of KITTI 00; bootstrap seed 28, 10,000 resamples, blocks of 3 held-out scans. Pass: lower ends
  of the 95 % intervals above 50 % (obstacle hits), above 50 % (crossed) and above 0 (unmoved minus moved 0.2 m).
- Expected: 70 to 78 %, 95 % and about 13 points.
- Smoke: the same code on frames 2300 to 3419 must give 65.5 % (all hits), 72.5 % (obstacle hits), 95.0 % (crossed), 59.9 and 94.5 %
  moved, a difference of 13.2 points, and H1's counts of 1,006,586 hit and 14,783,041 crossed voxels.
- H1 stays as measured. The outcome of H1r is kept whatever it is.
- Smoke: PASS, all eight known answers reproduced to the printed digit. M1 and T0 fail as before.
- Full run, once: H1r PASS. Obstacle hits 75.8 % [74.2, 77.2], crossed 95.4 % [95.1, 95.6], unmoved minus moved 12.8 points [11.7, 14.1];
  132 scans, 45 blocks; standard errors 0.76, 0.12 and 0.62. By stretch: 75.8 / 73.4 / 78.1 %, 95.6 / 95.4 / 95.2 %, 13.0 / 12.7 / 12.9 points.
  All three inside the expected ranges. Ground hits, not tested: 50.8 % [48.7, 52.9], and 50.3 % moved, as a flat road should.
- The standard errors came out about half of the proposal's (1.4 and 0.9): the scans of these stretches
  vary less than the lab's. The lab's stretch has a street driven twice and these have none; whether that is the reason was not tested.
- All eleven earlier checks give the same outcome and detail; among the old values only `runtime_s` changed.

## 2026-12-23 H1 retired, replaced by H1r

Decided in review under the owner's delegation of 2026-12-21. H1 passes as measured, and so does a map without obstacles, so its pass says
nothing about the map. H1r was registered, run once on unused frames and passes. The owner can reverse this in `decisions.json`.
