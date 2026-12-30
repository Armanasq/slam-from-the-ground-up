# The record of the pipelines

<!-- written by tools/benchmark_page.py from benchmarks.json, do not edit by hand -->

`benchmarks.json` says what `lio.Odometry`, `LidarSLAM`, `KeyframeSLAM` and `vio.StereoInertial` did on recordings of KITTI and EuRoC.
`tools/benchmark.py` writes it:

```
python tools/benchmark.py --smoke          # known answers and 200 frames of each run, do this first
python tools/benchmark.py --jobs 4         # the record: KITTI 00, frames 0 to 999, and five EuRoC flights
```

The data lie under `SLAM_KITTI`, `SLAM_EUROC` and `SLAM_EXTRA`, as for the course. A second call makes the runs that are missing or
failed, or were made with another version of the library or of the tool.

The sections "Against ..." are written by `tools/compare_others.py`, the ones on time by it and by `tools/where_time_goes.py`:

```
python tools/benchmark.py --jobs 4 --keep runs/                 # keeps the trajectories that the comparisons score
python tools/compare_others.py kiss --traj runs/ --jobs 4       # needs pip install kiss-icp evo
python tools/compare_others.py orbslam3 --traj runs/ --jobs 4   # needs ORB-SLAM3 runs in $SLAM_EXTRA/orbslam3_runs
python tools/compare_others.py graphs                           # needs GTSAM and the g2o files in $SLAM_EXTRA/g2o
taskset -c 2 python tools/compare_others.py times               # times: one core, a load of at most 4
taskset -c 2 python tools/where_time_goes.py
```

## Draws and two trajectories

One run of a sequence is one draw from a spread: on EuRoC V2_02, changes that no sensor would call a change have moved the ATE of
`KeyframeSLAM` by a factor of five. So each entry of the camera pipelines is run five times, draw 0 on the recording as it is, draw d with
-1, 0 or +1 grey level added to every pixel, and the tables give the median and the range. The LiDAR pipelines repeat themselves and
are run once (`--draws` changes this; there, draw d starts at scan d). Draws are small disturbances of one recording, not new data: their
range says how much of a number is luck, not how the pipeline does elsewhere.

`KeyframeSLAM` and `LidarSLAM` correct the past. Their causal trajectory is the poses as they were given out, one at each frame,
which is what a robot would have had; the corrected one is `trajectory()` after the last frame. `lio.Odometry` has only the causal one.
`StereoInertial` also corrects, at keyframes only: with `smooth()`, or, in a record made before it, as the keyframes left its window. Set
causal against causal and corrected against corrected.

## Results

Library at commit 71c247e, 8cbcba0, a0c477c, run on 2026-12-30. Median of the runs, and in brackets the least and the most.

| pipeline | sequence | runs | ATE causal, cm | ATE corrected, cm | KITTI % causal / corrected | lost frames | ms per frame | peak MB |
|---|---|---|---|---|---|---|---|---|
| `keyframe_slam` | MH_01_easy | 5 of 5 | 4.7 (4.5 to 7.4) | 3.4 (2.8 to 3.6) | - | 0 (0 to 1) | 23 (22 to 23) | 400 (399 to 406) |
| `keyframe_slam` | MH_03_medium | 5 of 5 | 9.2 (7.3 to 11.3) | 5.5 (5.0 to 5.8) | 0.20 (0.19 to 0.27) / 0.19 (0.18 to 0.20) | 0 | 23 (21 to 23) | 411 (408 to 419) |
| `keyframe_slam` | V1_01_easy | 5 of 5 | 4.0 (3.9 to 4.3) | 3.8 (3.7 to 4.2) | - | 0 | load too high | 405 (396 to 408) |
| `keyframe_slam` | V2_01_easy | 5 of 5 | 5.2 (4.8 to 5.6) | 4.2 (2.5 to 5.5) | - | 108 | load too high | 319 (314 to 322) |
| `keyframe_slam` | V2_02_medium | 5 of 5 | 13.2 (6.7 to 45.8) | 10.9 (4.7 to 20.2) | - | 3 (2 to 5) | 20 (18 to 20) | 374 (373 to 386) |
| `keyframe_slam` | kitti_00 | 5 of 5 | 92.1 (90.1 to 108.4) | 92.1 (90.0 to 108.4) | 1.08 (1.06 to 1.14) / 1.08 (1.06 to 1.14) | 0 | 23 (22 to 23) | 318 (316 to 321) |
| `keyframe_slam` | kitti_09 | 5 of 5 | 541.9 (530.4 to 579.7) | 542.4 (530.2 to 579.7) | 1.82 (1.77 to 1.92) / 1.82 (1.77 to 1.91) | 0 | load too high | 316 (315 to 319) |
| `keyframe_slam` | kitti_10 | 5 of 5 | 85.1 (75.6 to 106.6) | 85.1 (75.8 to 106.8) | 0.62 (0.62 to 0.76) / 0.62 (0.61 to 0.76) | 0 | load too high | 317 (313 to 319) |
| `lidar_slam` | kitti_00 | 1 of 1 | 67.4 | 67.4 | 1.17 / 1.17 | 0 | 9 | 269 |
| `lidar_slam` | kitti_09 | 1 of 1 | 118.4 | 118.4 | 1.05 / 1.05 | 18 | load too high | 334 |
| `lidar_slam` | kitti_10 | 1 of 1 | 225.6 | 225.6 | 1.55 / 1.55 | 4 | load too high | 272 |
| `lio` | kitti_00 | 1 of 1 | 67.4 | - | 1.17 | 0 | 8 | 137 |
| `lio` | kitti_09 | 1 of 1 | 118.4 | - | 1.05 | 18 | load too high | 146 |
| `lio` | kitti_10 | 1 of 1 | 225.6 | - | 1.55 | 4 | load too high | 132 |
| `stereo_inertial` | MH_01_easy | 5 of 5 | 12.1 (11.5 to 12.7) | 4.4 (3.7 to 5.0) (keyframes) | - | 0 | load too high | 643 (643 to 644) |
| `stereo_inertial` | MH_03_medium | 5 of 5 | 15.8 (15.0 to 17.8) | 3.7 (3.2 to 4.2) (keyframes) | 0.30 (0.26 to 0.32) | 0 | load too high | 537 (533 to 538) |
| `stereo_inertial` | V1_01_easy | 5 of 5 | 4.8 (4.5 to 5.0) | 3.6 (3.5 to 3.9) (keyframes) | - | 0 | load too high | 560 |
| `stereo_inertial` | V2_01_easy | 5 of 5 | 4.6 (4.2 to 4.7) | 3.2 (2.9 to 3.3) (keyframes) | - | 0 | load too high | 488 (484 to 489) |
| `stereo_inertial` | V2_02_medium | 5 of 5 | 4.1 (4.1 to 4.9) | 1.3 (1.2 to 1.4) (keyframes) | - | 0 | load too high | 497 (496 to 497) |
| `stereo_inertial` | V2_03_difficult | 5 of 5 | 11.1 (9.7 to 11.6) | 5.4 (4.3 to 5.7) (keyframes) | - | 14 (8 to 16) | load too high | 455 (455 to 456) |

## Against KISS-ICP

Commit 71c247e, 2026-12-30.

`lio.Odometry` against KISS-ICP 1.3.0, KITTI 00, 09, 10, all scans, 5 draws each (draw d starts at scan d),
both scored from the same scan on.

- Matched: scans, one thread, no loop closing, no sweep correction (KITTI's scans come corrected for motion), poses as given out.
  First table: the scans as they are. Second: the vertical angle of KITTI's
  beams corrected by 0.205 deg on both sides, which KISS-ICP's own KITTI reader does (ours by `lio.kitti_vertical_correction`)
- Not matched: each has its own defaults (KISS-ICP's map voxel is 1 m with 20 points, ours 0.5 m with 2; its threshold adapts,
  ours is fixed)
- Points beyond KISS-ICP's 100 m, which it drops: 00 4541 scans, 0 of 551704700 points; 09 1591 scans, 0 of 197895475 points; 10 1201 scans, 0 of 151218248 points
- KITTI 00 is development data of SLAMFoundry and a tuning sequence of most LiDAR odometry, and its reference is too long in the first frames.
  09 and 10 were held out: nothing in SLAMFoundry had seen them before this comparison. Whether KISS-ICP's authors tuned on them is not known here


| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| kitti_00 | ATE, cm | 4533 of 4537 | 365.8 (363.6 to 375.4) | 395.4 (383.5 to 408.9) | 99.9 % / 100.0 % | ours better | 0.008 | 4 % or more |
| kitti_00 | KITTI translation, % | 4533 of 4537 | 1.00 (0.98 to 1.01) | 0.91 (0.89 to 0.92) | 99.9 % / 100.0 % | **ours worse** | 0.008 | 3 % or more |
| kitti_09 | ATE, cm | 1564 of 1587 | 137.2 (136.5 to 137.7) | 156.7 (147.3 to 157.9) | 98.9 % / 100.0 % | ours better | 0.008 | 7 % or more |
| kitti_09 | KITTI translation, % | 1564 of 1587 | 1.10 (1.09 to 1.11) | 0.87 (0.87 to 0.89) | 98.9 % / 100.0 % | **ours worse** | 0.008 | 2 % or more |
| kitti_10 | ATE, cm | 1181 of 1197 | 208.8 (202.9 to 211.5) | 180.6 (178.7 to 183.7) | 99.2 % / 100.0 % | **ours worse** | 0.008 | 4 % or more |
| kitti_10 | KITTI translation, % | 1181 of 1197 | 1.43 (1.41 to 1.44) | 1.39 (1.36 to 1.40) | 99.2 % / 100.0 % | **ours worse** | 0.008 | 3 % or more |

| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| corrected: kitti_00 | ATE, cm | 4537 of 4537 | 324.7 (314.6 to 333.4) | 338.3 (336.0 to 350.0) | 100.0 % / 100.0 % | ours better | 0.008 | 4 % or more |
| corrected: kitti_00 | KITTI translation, % | 4537 of 4537 | 0.52 | 0.53 (0.52 to 0.54) | 100.0 % / 100.0 % | cannot tell | 0.056 | 2 % or more |
| corrected: kitti_09 | ATE, cm | 1587 of 1587 | 80.8 (74.3 to 87.1) | 131.9 (130.1 to 141.3) | 100.0 % / 100.0 % | ours better | 0.008 | 9 % or more |
| corrected: kitti_09 | KITTI translation, % | 1587 of 1587 | 0.52 (0.51 to 0.52) | 0.54 (0.53 to 0.54) | 100.0 % / 100.0 % | ours better | 0.008 | 3 % or more |
| corrected: kitti_10 | ATE, cm | 1197 of 1197 | 72.1 (68.9 to 78.6) | 70.2 (68.4 to 71.8) | 100.0 % / 100.0 % | cannot tell | 0.222 | 9 % or more |
| corrected: kitti_10 | KITTI translation, % | 1197 of 1197 | 0.51 (0.47 to 0.51) | 0.51 (0.50 to 0.52) | 100.0 % / 100.0 % | cannot tell | 0.421 | 8 % or more |

## Against ORB-SLAM3

Commit 71c247e, 2026-12-30.

ORB-SLAM3 v1.0 (commit 4452a3c, the authors' settings) against `KeyframeSLAM` (stereo) and `StereoInertial`, on the frames that every run of both has a
pose of; 5 draws of ours. ORB-SLAM3 was stored for KITTI 00, 09 and 10 and the V2 flights only.

- Stereo, matched: images, stereo only, loop closing on, both corrected after the run (ORB-SLAM3 saves no poses as given out, so there
  is no causal comparison)
- Stereo, not matched: ORB-SLAM3 runs at the camera's rate on three threads or more and may skip work when late, ours takes every
  frame on one thread and as long as it needs; ORB-SLAM3 rectifies with the calibration of its settings file, ours with the dataset's;
  features (1200 on EuRoC, 2000 on KITTI against our 2000); the vocabularies
- Inertial: `StereoInertial` gives each pose when the frame comes and closes no loop. ORB-SLAM3's file holds every frame as corrected
  after the run, so **causal against corrected: not matched, in ORB-SLAM3's favour**. 'no loops' is ORB-SLAM3 with loop closing off.
  The keyframe rows score both at the keyframes of ours, which the window has smoothed: closer to matched, still not equal
- 'both corrected': `StereoInertial.smooth()` after the last frame against ORB-SLAM3 with its loop closing, both at the keyframes of ours.
  Matched in that both have seen the whole flight; ORB-SLAM3 still runs at the camera's rate and ours takes what it needs
- 'images with a pose': of the worst run of each side; errors are on the common frames only, so a system that drops hard frames is flattered
- All sequences but KITTI 09 and 10 are development data of SLAMFoundry (`registry.csv`)

- stereo: V2_01_easy 5 runs, load not recorded, three runs side by side; V2_02_medium 5 runs, load not recorded, three runs side by side; kitti_00 3 runs, load 139 to 140; kitti_09 3 runs, load 9 to 20; kitti_10 3 runs, load 9 to 13
- KITTI 00, ORB-SLAM3 by the load of the machine, ATE on all its frames: load 139 to 140: 119 cm, 123 cm, 116 cm; load 14: 118 cm
- inertial, no loops: V2_01_easy 12 runs, load 3 to 52; V2_02_medium 12 runs, load 4 to 73
- inertial, loops: V2_01_easy 10 runs, load not recorded, three runs side by side; V2_02_medium 10 runs, load not recorded, three runs side by side
- inertial, no loops, keyframes: V2_01_easy 12 runs, load 3 to 52; V2_02_medium 12 runs, load 4 to 73
- inertial, both corrected: V2_01_easy 10 runs, load not recorded, three runs side by side; V2_02_medium 10 runs, load not recorded, three runs side by side; V2_03_difficult 10 runs, load not recorded, three runs side by side


| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| stereo: V2_01_easy | ATE, cm | 2172 of 2280 | 4.2 (2.5 to 5.5) | 5.7 (3.2 to 7.0) | 95.3 % / 95.3 % | cannot tell | 0.095 | 50 % or more |
| stereo: V2_02_medium | ATE, cm | 2341 of 2348 | 10.9 (4.7 to 20.2) | 6.4 (4.2 to 12.1) | 99.8 % / 100.0 % | cannot tell | 0.421 | 69 % or more |
| stereo: kitti_00 | ATE, cm | 4541 of 4541 | 154.1 (148.8 to 164.8) | 118.6 (116.3 to 123.0) | 100.0 % / 100.0 % | **ours worse** | 0.036 | 10 % or more |
| stereo: kitti_00 | KITTI translation, % | 4541 of 4541 | 0.85 (0.83 to 0.87) | 0.68 (0.66 to 0.69) | 100.0 % / 100.0 % | **ours worse** | 0.036 | 7 % or more |
| stereo: kitti_09 | ATE, cm | 1591 of 1591 | 432.8 (408.4 to 443.1) | 197.3 (194.2 to 202.7) | 100.0 % / 100.0 % | **ours worse** | 0.036 | 9 % or more |
| stereo: kitti_09 | KITTI translation, % | 1591 of 1591 | 1.68 (1.60 to 1.73) | 1.05 (1.02 to 1.05) | 100.0 % / 100.0 % | **ours worse** | 0.036 | 7 % or more |
| stereo: kitti_10 | ATE, cm | 1201 of 1201 | 94.6 (82.9 to 123.0) | 113.6 (93.5 to 128.1) | 100.0 % / 100.0 % | cannot tell | 0.571 | 38 % or more |
| stereo: kitti_10 | KITTI translation, % | 1201 of 1201 | 0.63 (0.59 to 0.74) | 0.66 (0.60 to 0.71) | 100.0 % / 100.0 % | cannot tell | 0.786 | 22 % or more |

| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| inertial, no loops: V2_01_easy | ATE, cm | 2194 of 2280 | 4.4 (4.1 to 4.6) | 3.6 (3.2 to 3.9) | 99.1 % / 96.2 % | **ours worse** | 0.000 | 11 % or more |
| inertial, no loops: V2_02_medium | ATE, cm | 2276 of 2348 | 4.1 (4.1 to 4.9) | 2.2 (1.8 to 2.5) | 99.1 % / 96.9 % | **ours worse** | 0.000 | 16 % or more |

| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| inertial, loops: V2_01_easy | ATE, cm | 2194 of 2280 | 4.4 (4.1 to 4.6) | 3.7 (2.8 to 4.0) | 99.1 % / 96.2 % | **ours worse** | 0.001 | 16 % or more |
| inertial, loops: V2_02_medium | ATE, cm | 2276 of 2348 | 4.1 (4.1 to 4.9) | 1.4 (1.2 to 4.4) | 99.1 % / 96.9 % | **ours worse** | 0.005 | 39 % or more |

| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| inertial, no loops, keyframes: V2_01_easy | ATE, cm | 1097 of 1140 | 4.4 (4.1 to 4.6) | 3.6 (3.2 to 3.9) | 100.0 % / 96.2 % | **ours worse** | 0.000 | 11 % or more |
| inertial, no loops, keyframes: V2_02_medium | ATE, cm | 1138 of 1174 | 3.9 (3.9 to 4.8) | 2.2 (1.8 to 2.5) | 100.0 % / 96.9 % | **ours worse** | 0.000 | 16 % or more |

| sequence | error | common frames of fed | ours | theirs | images with a pose, ours / theirs | verdict, on this recording | p | these runs would show |
|---|---|---|---|---|---|---|---|---|
| inertial, both corrected: V2_01_easy | ATE, cm | 1097 of 1140 | 3.0 (2.8 to 3.1) | 3.7 (2.8 to 4.0) | 100.0 % / 96.2 % | ours better | 0.008 | 16 % or more |
| inertial, both corrected: V2_02_medium | ATE, cm | 1138 of 1174 | 1.3 (1.2 to 1.4) | 1.4 (1.2 to 4.4) | 100.0 % / 96.9 % | cannot tell | 0.254 | 42 % or more |
| inertial, both corrected: V2_03_difficult | ATE, cm | 906 of 961 | 5.5 (4.3 to 5.8) | 3.7 (1.8 to 25.9) | 100.0 % / 94.3 % | cannot tell | 0.099 | 64 % or more |

## Against GTSAM on pose graphs

Commit 75bc93b, 2026-12-29.

`solve.solve` against GTSAM 4.2 on the pose graphs of chapter 13. A cost is half the sum of squared whitened residuals,
computed for all three answers by GTSAM's classes, with the logarithm of the error (`Logmap`) unless said; lower is better.

- Matched: files, noise, pose 0 held (ours exactly, GTSAM by a prior of 1e-6), the start of the two batch solvers (the file's poses, the
  odometry where it has none)
- Not matched: iSAM2 takes the graph pose by pose from its own estimates, which is its use, with one update per pose and its default
  relinearisation: a different job from a batch solve. SLAMFoundry has no incremental solver
- In the plane the costs differ: GTSAM's between factor has the residual (x, y, theta), not the logarithm. Set ours in its column against
  GTSAM's in the column of GTSAM's own cost, each on what it minimises; the other numbers of a plane graph score one solver on the other's cost
- GTSAM 4.2 from pip leaves the inverse right Jacobian out in 3-D and ends a little beside the minimum (chapter 13)
- One deterministic run each: `compare`, below, on the two graphs in space cannot reach a verdict; the table is the result


| graph | kind | poses | measurements | cost, solve.solve | cost, GTSAM batch | cost, iSAM2 | 2-D only: GTSAM's own cost, ours / batch / iSAM2 | steps, ours / GTSAM |
|---|---|---|---|---|---|---|---|---|
| intel | 2-D | 1728 | 2512 | 22.5021 | 22.5025 | 22.5334 | 22.5024 / 22.5026 / 22.5337 | 9 / 3 |
| manhattan | 2-D | 3500 | 5453 | 1774.52 | 1955.46 | 2466.37 | 1950.47 / 1774.73 / 2327.84 | 27 / 6 |
| parking-garage | 3-D | 1661 | 6275 | 0.634192 | 0.634193 | 0.634193 | - | 11 / 6 |
| sphere2500 | 3-D | 2500 | 4949 | 675.701 | 675.742 | 675.816 | - | 11 / 5 |

```
solve.solve against GTSAM batch, 2 sequences
  parking-garage       solve.solve 0.6342 (1 of 1 runs)         GTSAM batch 0.6342 (1 of 1 runs)
  sphere2500           solve.solve 675.7 (1 of 1 runs)          GTSAM batch 675.7 (1 of 1 runs)
difference  solve.solve has 0 % less error than GTSAM batch, p = 0.5
verdict     CANNOT TELL
why         with so few runs even a complete separation gives p = 0.5
next        these runs cannot show any difference; about 50 sequences with one run each would show the one found

solve.solve against iSAM2, 2 sequences
  parking-garage       solve.solve 0.6342 (1 of 1 runs)         iSAM2 0.6342 (1 of 1 runs)
  sphere2500           solve.solve 675.7 (1 of 1 runs)          iSAM2 675.8 (1 of 1 runs)
difference  solve.solve has 0 % less error than iSAM2, p = 0.5
verdict     CANNOT TELL
why         with so few runs even a complete separation gives p = 0.5
next        these runs cannot show any difference; about 50 sequences with one run each would show the one found
```

## Times against the others

Commit 8cbcba0, 2026-12-30.

One thread each on the same core, load at most 2.7. KITTI: the time of one scan in `lio.Odometry.step` and in
KISS-ICP's `register_frame`, all of KITTI 00, three rounds in turns. Graphs: from the call with the graph read to the answer; GTSAM's
time includes building its graph from our arrays in Python, as ours includes building the problem.


| job | SLAMFoundry | other (KISS-ICP, GTSAM batch) | iSAM2 |
|---|---|---|---|
| KITTI 00, round 1, ms per scan (median) | 6.8 | 39.4 | - |
| KITTI 00, round 2, ms per scan (median) | 6.7 | 39.3 | - |
| KITTI 00, round 3, ms per scan (median) | 6.8 | 41.9 | - |
| intel, ms, best of rounds: solve.solve, GTSAM batch; iSAM2 all updates (median, worst) | 49 | 72 | 348 (0.03, 5) |
| manhattan, ms, best of rounds: solve.solve, GTSAM batch; iSAM2 all updates (median, worst) | 276 | 260 | 1440 (0.04, 29) |
| parking-garage, ms, best of rounds: solve.solve, GTSAM batch; iSAM2 all updates (median, worst) | 313 | 271 | 1098 (0.09, 29) |
| sphere2500, ms, best of rounds: solve.solve, GTSAM batch; iSAM2 all updates (median, worst) | 521 | 491 | 23747 (7.78, 35) |

## Where the time goes

Commit 8cbcba0, 2026-12-30.

Time of each part without the parts it calls, one thread, load at most 1.8, in fifths of the run as the map grows.
The factorisation is a part of the pose graph and of the bundle adjustment, so these bounds are generous.

- LidarSLAM, KITTI 00, 137 loops, 1544 keyframes: the back end takes 75.4 %. An incremental solver (the pose graph, 9.9 %) can speed the run up at most 1.110 times
- KeyframeSLAM, MH_01, 10 loops, 359 keyframes: the back end takes 16.6 %. An incremental solver (the pose graph, 0.6 %) can speed the run up at most 1.006 times, a sparse solver on a graphics card (pose graph and bundle adjustment, 6.4 %) at most 1.068 times


| LidarSLAM, KITTI 00: frames | ms per frame | odometry, % | keyframes, % | loop search, % | pose graph, % |
|---|---|---|---|---|---|
| 0 to 907 | 29.7 | 28.3 | 1.8 | 70.0 | 0.0 |
| 908 to 1815 | 35.9 | 23.5 | 1.4 | 73.7 | 1.4 |
| 1816 to 2723 | 34.3 | 23.1 | 1.6 | 74.2 | 1.2 |
| 2724 to 3631 | 37.8 | 23.2 | 1.6 | 56.9 | 18.2 |
| 3632 to 4540 | 46.9 | 19.1 | 1.6 | 56.8 | 22.5 |
| 0 to 4540 | 36.9 | 23.0 | 1.6 | 65.5 | 9.9 |

| KeyframeSLAM, MH_01: frames | ms per frame | tracking, % | rest of mapping, % | local bundle adjustment, % | loop detection, % | loop correction, % | pose graph, % |
|---|---|---|---|---|---|---|---|
| 0 to 735 | 23.2 | 86.3 | 9.6 | 2.9 | 1.3 | 0.0 | 0.0 |
| 736 to 1471 | 31.1 | 73.8 | 13.2 | 6.1 | 6.7 | 0.0 | 0.1 |
| 1472 to 2208 | 40.0 | 55.3 | 15.0 | 6.9 | 22.8 | 0.0 | 0.0 |
| 2209 to 2944 | 35.9 | 70.7 | 13.0 | 5.6 | 8.2 | 1.0 | 1.5 |
| 2945 to 3681 | 38.6 | 73.6 | 12.9 | 6.1 | 5.2 | 1.0 | 1.3 |
| 0 to 3681 | 33.8 | 70.4 | 13.0 | 5.7 | 9.8 | 0.4 | 0.6 |

## One run in the record

| Field | Meaning |
|---|---|
| `status`, `error` | a run that did not end with a result is `failed` and stays in the file |
| `draw` | 0: the recording as it is, see above |
| `use` | `development` or `held-out`, from `registry.csv` |
| `version`, `machine`, `settings` | what was run, and on what |
| `frames`, `poses`, `frames_lost`, `frames_without_pose` | fed; with a pose that is trusted; with a pose that the pipeline calls lost; with none, such as before a start |
| `coverage_percent` | share of the reference's seconds that hold a trusted pose |
| `losses` | `score.losses`: stretches of more than 1 s without a trusted pose, and the time to recover |
| `ate_m`, `ate_deg`, `rpe_m`, `rpe_deg`, `kitti_percent` | `score.score` after an SE(3) alignment, the relative error over one frame; of the corrected trajectory where there is one |
| `causal_ate_m`, `causal_rpe_m`, `causal_kitti_percent` | the same of the poses as given out, for the systems that correct the past |
| `keyframe_ate_m` | `StereoInertial` only: of the keyframes that left the window, which `slamfoundry odometry` writes |
| `smoothed_ate_m` | `StereoInertial` only: of `smooth()` after the last frame, of the keyframes of the newest piece |
| `ms_per_frame_median`, `ms_per_frame_p95`, `finish_s` | time in `step` or `images`, and of the work after the last frame |
| `load_max`, `times_usable` | a time taken with a load above 4 is not to be used |
| `base_mb`, `peak_mb`, `finish_peak_mb` | resident memory before the first frame, the most up to the last frame, and the most up to the last result |
| `reference_check` | what `score` found wrong with the reference, or could not tell |
| `warnings`, `stderr_tail` | what the run said |

## What it can and cannot say

- Every sequence of this record was used while the library was written (`registry.csv` says where), so none of its errors is evidence of how the
  pipelines do on new data
- A difference between two entries is not a verdict: `slamfoundry compare` says what the runs can tell
- A verdict in the tables of the sections "Against ..." is on one recording. The runs behind it are draws of that recording, not independent
  recordings: "ours better" there says nothing about another one
- The first 1000 frames of KITTI 00 come back to no place, so `LidarSLAM` closes no loop there
- The rotation errors after an alignment of positions mean little where the path is short or straight
- Two of the references have known faults (`known-issues.md`): the ground truth of KITTI 00 is too long in its first frames, and the orientation
  in EuRoC's reference of V1_01 is wrong by over 2 deg, which shows in `ate_deg` there
- `reference_check` compares two trajectories and cannot say which is wrong. A `FAULT` in one entry that the other pipeline's entry on the same
  flight does not show is more likely the estimate's than the reference's
