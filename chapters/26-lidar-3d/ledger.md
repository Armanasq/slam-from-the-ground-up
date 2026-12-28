# Chapter 26 ledger

Entries D1 to D3 are from development, before `validate.py` was first run. L1 is from the first smoke run, K1 from the full run. No git
commits were made for this chapter.

## K1 The devkit's rotational mean differs from slamfoundry's by 1.6e-4 relative (full run, finding)

What failed: K1, bound 1e-4 relative, written before the run (the same bound chapter 02 uses). Full run: 3283
segments in both, translational means 4.9e-6 apart, rotational means 1.6e-4 apart. The smoke run (frames 0 to 1199)
passed at 5.5e-5.

Tests that found the cause (the course trajectory re-run with `validate.py`'s own `run("lo")`, then per segment):
1. The difference is not spread evenly. One segment, first frame 2720 and 100 m, carries most of it: devkit 8e-6 rad/m,
   slamfoundry 2.96e-5 rad/m.
2. The devkit (evaluate_odometry.cpp, `trajectoryDistances`) sums the ground-truth path length in float; slamfoundry sums
   it in double. In double, frame 2834 is 0.36 mm past the 100 m; in float it is not, so the devkit ends that segment
   at frame 2835. The course error over 2720 to 2835 is 9.9e-4 rad against 3.0e-3 rad over 2720 to 2834.
   `k1_cause.py` (ground truth only) lists the four segments of 00 where the two end on different frames: 2720/100,
   3260/700, 3500/800 and 3590/400. None lies in frames 0 to 1199, which is why the smoke run passed.
3. The devkit's err.txt also rounds each segment's rotational error to six decimals (two significant digits here);
   that alone moves the mean by about 1e-5, below the bound.

So the two programs compute the same metric and disagree on which frame ends four segments. Neither is wrong by its
own definition; the double-precision one is the one slamfoundry keeps. The bound of 1e-4 did not allow for a segment
boundary flipping, and a single flip on a sequence with small rotational errors is enough to exceed it.

Status: finding, by the decision of 2026-12-20 (`decisions.json`): the float path length is a property of the
devkit, not a fault of slamfoundry's metric. K1 stays FAIL in results.json. The same bound in chapter 02 (S3) can fail the same way on other
trajectories; reported, not changed here.

## L1 Own error: an answerability rule that ignored the reference's own error (smoke run, open)

What failed: check L1, "the LIO's RMS tilt error is below the LiDAR-only one", on the synthetic IMU. Smoke run
(frames 0 to 1199): LIO 1.20 deg, LiDAR only 1.14 deg, so L1 FAIL.

Test that found the cause (frames 0 to 59, script in the scratch folder, then built into `validate.py` as post hoc
values): both the course odometry and KISS-ICP 1.3.0, two independent implementations, reach a tilt error of about
1 deg against the KITTI ground truth by frame 15 (course 0.96, KISS-ICP 0.99 deg; 1.02 and 1.05 deg without the
vertical correction). The road normal fitted in the raw scans changes by 0.27 to 0.36 deg between frame 0 and frames
5 to 15, while the ground-truth rotation predicts a change of 0.62 to 0.94 deg over the same frames. The scans and
two odometries agree with each other and disagree with the reference by about 1 deg in the first 1.5 s; the reference
cannot measure tilt below that. The synthetic IMU is built from the same reference, so it carries the same 1 deg, and
the filter, weighting about 1000 point residuals of 5 cm against it, follows the LiDAR.

Why this is an own error: the answerability rule written before the run ("answerable if the LiDAR-only tilt error
reaches 0.1 deg at its 95th percentile") compared the effect with nothing but itself. It left out the reference error,
which the rule has to include. A one-minute check of the reference's vertical against the scans (the road-normal
test above) was possible before any LIO code was written.
Time spent on the LIO line before the stop: about 1.5 hours (derivation, `slamfoundry.lio` LIO code, tests, one smoke
run). Earliest point it was detectable: before the first line of LIO code. No commits.

Consequences: L1 stays as written and stays FAIL wherever it fails. The LIO line stops: no further LIO experiment or
tuning in this chapter. The post hoc values in `validate.py` (tilt at frame 15, tilt drift after frame 20, the road
normal test) are labelled post hoc and change no outcome. A new LIO question needs an answerability check
first. Also noted: because the synthetic IMU is built from the ground truth, any gain of the LIO in
RPE against that ground truth is partly the ground truth leaking through the IMU, not evidence for LIO.

Full run (all 4541 frames): L1 passed, LIO 1.07 deg against LiDAR only 1.31 deg. A check that fails on the first
1200 frames and passes on all of them, against a reference with a 1 deg error of its own, is not evidence either way;
the chapter reports both outcomes and calls L1 uninformative.

Status: open (cause found; the question is not answerable on this data).

## D1 Course odometry slipped sideways 37 to 41 frames after any start (development, fixed)

What failed: the scan-to-map loop written out by hand (numpy step or compiled step, `pose.inv_T` for the frame-to-frame
motion) drifted sideways by 0.1 to 1.8 m per frame from about frame 37 of KITTI 00, and from frame 137 when started at
frame 100. The exercise harness, which has the same loop, diverged on frames 100 to 159 in the same way.

Detectable: at the first 80-frame development run. Time spent before the cause was found: about 3 hours of runs.

Settings changed without effect, each run once (so none of these is evidence about the setting itself): centred
rotation update, planarity gate, KITTI vertical correction, newest point per voxel, 10 neighbours, a KISS-ICP-like map
(1 m voxels, 20 points), association threshold 1.5 m and 2.0 m, Geman-McClure scale 0.05, 0.7 and 1.0 m, 1.0 m
registration voxels, 0.25 m map voxels, point-to-point residuals, starting at frame 20.

Status: cause found (D3), fixed.

## D2 A wrong explanation, recorded as such

During D1 the working note said "tiny numeric differences decide whether a run slips". It was wrong. The differences
were not tiny: they were being doubled every frame (D3). The `slamfoundry.lio.Odometry` class, which inverts with
`np.linalg.inv`, never slipped; the note had put that down to chance.

## D3 Cause: the rotation left SO(3) and the error roughly doubled every frame (test found it, fixed)

Tests that found it:

1. Swapping halves with KISS-ICP 1.3.0 over frames 0 to 79: KISS-ICP's registration against the course map, worst
   one-frame error 0.059 m; the course registration against KISS-ICP's map, 0.064 m. Feeding course poses into
   KISS-ICP's map aborted the process inside Sophus, which asserts an orthonormal rotation. With the rotation projected
   back by SVD before that call, the swap ran.
2. At frame 37 of the failing run, the robust cost at the ground-truth pose was 25.7 against 33.4 where Gauss-Newton
   stopped, and the lateral cost profile around the truth was a clean bowl. The map was fine and the optimiser was
   being fed a distorted scan: the estimated rotation had $\max|RR^\top - I| = 0.025$.
3. The same loop, with `np.linalg.inv` in place of `pose.inv_T` for the frame-to-frame motion, did not slip.
4. Reproduction without data: random small updates through `apply_about` with the constant-velocity prediction
   $T_0 = T_{k-1}\,(T_{k-2}^{-1} T_{k-1})$ and the transpose as inverse. The deviation grew from 1e-16 to 3.3e-3 in 36
   steps (about 2.4 times per step) and to 0.47 by step 42.

Why: `pose.inv_T` returns $(R^\top, -R^\top t)$, the inverse only if $R$ is a rotation. If $R_{k-1} = Q(I + E)$ with
$E$ small and symmetric, the prediction $R_{k-1} R_{k-2}^\top R_{k-1}$ carries about $E_{k-1} + 2E_{k-2}$, so the
deviation obeys $e_k \approx e_{k-1} + 2e_{k-2}$ and grows like $2^k$. `apply_about` multiplies by an exact rotation
and so keeps whatever deviation it is given. A scan rotated by a matrix 1 % off orthonormal is sheared by about 12 cm
at 12 m, the distance of the street walls at frame 38.

Fix: `slamfoundry.lio.apply_about` projects $R$ to the nearest rotation (SVD) after every update.
Regression test: `tests/test_lio.py::test_apply_about_keeps_rotation_orthonormal_under_cv_chaining`.
After the fix, the hand-written loop ran frames 0 to 299, 100 to 399 and 400 to 699 with worst one-frame errors of
0.087, 0.126 and 0.094 m, and the swap of transpose and `np.linalg.inv` changed nothing.

Development data: frames 0 to 699 were used to find this, so the smoke frames (0 to 1199) are not held out. The
settings in `validate.py` were the ones in use before D1 and were not tuned after the fix.

Shared code: `slamfoundry.pose.inv_T` is used in other chapters. Any loop there that composes inverted estimates without
re-projecting can show the same growth; reported, not changed here.

## 2026-12-20 rerun after the slamfoundry IMU hold fix (chapters 18 to 20): nothing moved

This chapter imports `slamfoundry.imu` only for `GRAVITY`; `slamfoundry.lio` has its own IMU propagation (a forward hold
that its synthetic IMU matches, not changed). Smoke (load 62.1) and full (load 18.6, 25 min) give the same checks,
outcomes and details as before (K1 and L1 FAIL as before). Only timings changed, and `kiss_deskew_effect`
1.5e-12 -> 8.5e-13 (rounding level).

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- D3's recurrence was wrong. The prediction R_{k-1} R_{k-2}^T R_{k-1} contains R_{k-1} twice, so the deviation obeys
  e_k = 2 e_{k-1} + e_{k-2} (not e_{k-1} + 2 e_{k-2}), with growth 1 + sqrt(2) = 2.414 per frame, not 2. Test: the
  recursion run alone from 1e-15 grows by 2.414 per step, and the measured factor in `results.json` is 2.4. From 1e-16,
  2.4^36 gives 1e-3 to 1e-2, as measured; 2^36 would give 1e-5. With the exact inverse the recurrence is
  2 e_{k-1} - e_{k-2} and 400 steps leave the deviation near rounding error. The text, exercise 4 and two sentences are
  corrected; the cause and the fix of D3 stand.
- "The step errors are independent" in scan-to-scan odometry was wrong: consecutive steps share a scan. Reworded.
- KISS-ICP's kernel was called "the same". Its eq. 13 has the scale unsquared (metres plus square metres). Stated.
- The 0.205 degree correction "without a stated reason": IMLS-SLAM (p. 5) gives the reason (wrong intrinsic calibration).
- LOAM "ten years earlier" than KISS-ICP's de-skew: removed, and the real difference (current motion against last) stated.

## 2026-12-22 What the iteration cap costs, and M4 on frames that development had not seen (values added, no check changed)

- Review finding: 34.3 % of the frames stop at the cap of 50 and nothing measured the cost; M4 rests on the sequence the code was
  developed on. New `cap_cause.py`, a diagnostic: caps 10, 50 and 200 over the whole sequence, and every fifth capped frame
  continued from the same start to 200.
- Predictions before the full run: the cap-50 row repeats M4's own numbers (0.516 %, 0.178, 34.3 %); capped frames are in limit
  cycles, so they never stop, and their shift between iteration 50 and 200 is under 1 mm in the median; cap 200 changes the
  translational error by less than 0.01 points. On frames 1200 to 4540 both ratios to KISS-ICP are between 0.7 and 1.3.
- Two smoke runs were started and stopped before the one that counts: 60 frames are shorter than KITTI's shortest segment, and
  continuing every capped frame one iteration at a time cost more than an hour for 1200 frames.
- Outcome (full run, 4541 frames). Known answer reproduced: 0.5165 %, 0.1776, 34.3 % at the cap. Of 311 capped frames continued to 200
  iterations none stopped; pose at 200 against pose at 50: median 0.00 mm, 95th percentile 0.83 mm and 2.6 mdeg, largest 2.7 mm;
  the poses of the cycle are 0.59 mm apart in the median. Cap 10 / 50 / 200: 0.510 / 0.516 / 0.516 %, 0.1825 / 0.1776 / 0.1855 deg per
  100 m, ATE 3.20 / 3.14 / 3.27 m. The cap costs no accuracy that this sequence can show. The predictions held.
- The smoke run raised a doubt: 27.4 % of frames reached 200 in one chain and 33.0 % reached 50 in the other, yet no continued frame
  stopped. Test on frames 0 to 299: all 101 frames capped at 50 were still running at 200 from their own start, and in the chain with
  cap 200 every frame that reached 50 reached 200 (82). The two chains put different frames in a cycle (they agree on 64 % of
  frames), because their maps differ by fractions of a millimetre. No error in the counting.
- Frames 1200 to 4540: course 0.501 % and 0.184, KISS-ICP 0.503 % and 0.194, ratios 1.00 and 0.95. Over 11 stretches of 320 m the
  translational ratio runs from 0.75 to 1.53 (standard deviation of its logarithm 0.17; rotation 0.13).
- Data for a held-out run: Velodyne scans of the odometry benchmark are on disk for 00 only. The one other KITTI drive with scans,
  raw 2011_09_26_drive_0009, is 321 m long, lacks four scans and is not motion-compensated, so it cannot decide M4. Proposal
  M4r (sequences 05, 06, 07 and 01) needs a download.

## 2026-12-24 Two statements of the text that a figure contradicted (text corrected, values added, no check changed)

- The text said that the five nearest neighbours of a point in one scan lie mostly on one ring. Measured with `neighbours.py` on
  14 frames spread over KITTI 00, 22233 registration points: 30 % of the matched points in the previous scan as measured, 5 % in the
  scan thinned to 0.5 m, which is what the scan-to-scan arm of S1 holds. Known answer: every scan splits into 64 rings.
- What does separate the map from one scan: usable planes for 62 % of the points against 42 % (as measured) and 44 % (thinned),
  and normals more than 30 deg away from the map's for 33 % and 20 %. That these two explain S1 is not tested.
- The text gave the growth of the condition number of J'WJ as |t|^2/|q|^2. For points on the walls of a box and t from 1 to 8 km the
  slope of its logarithm is 4.00, and that of J is 2.00. The text now says so.

## 2026-12-24 The ground truth of 00 is about 1.2 m too long at its start (value added, no check changed)

- The redrawn `trajectories.png` shows all odometries leaving the ground truth by about 0.7 m within the first five frames. Two
  explanations: a fault common to the LiDAR runs, or the ground truth. Test: chapter 10's stereo odometry, which uses no LiDAR.
- Outcome (`gt_start.py`), metres per frame over steps 0 to 5: ground truth 0.860, stereo 0.718, LiDAR 0.716. Steps 25 to 30: 0.943,
  0.930, 0.942. The excess of the ground truth over the first 15 steps is 1.2 m against either sensor.
- The published errors are unchanged. They include this offset, for the course and for KISS-ICP alike.

## 2026-12-25 The odometry said nothing when a scan did not match (library fault, no check changed)

- Found by reading `scan_to_map` and `Odometry.step`: with fewer than 6 matches the prediction came back as the pose, the scan went into the
  map, and only the iteration count was kept. Ten blocked scans at 0.5 m per scan: 5.27 m of error (5.0 m by hand)
- First idea, a reason for stopping ("tol", "max_iter", "too_few_pairs"): tried on scans from more than 100 m away before it was
  relied on, and not enough. None of 108 had too few pairs, and 23 of 108 right scans reach the cap
- Chosen on frames 0 to 600: the matched share, limit 0.49 (right scans 0.529 and more, foreign 0.450 and less). Judged on frames 2000 to 2300 and 3000 to
  3300 with the bar written before: 0 of 112 foreign scans silent (bar 0), 0 of 112 right ones flagged (bar 3 %). The nearest foreign scan had 0.479
- My mistake: the measurement skipped the first 20 frames of every stretch, and an assertion that no right scan is ever flagged failed. Test:
  every scan of 20 fresh starts. 2 of 1180 are flagged, scans 1 and 2 of the start at frame 1320. The flag only reports, so this costs nothing
- Limits: one drive, one sensor, one set of voxel sizes; no other LiDAR data here

## 2026-12-25 The repair of the day locked the odometry out of its own map (library fault, found in review)

- Keeping unregistered scans out of the map assumed that the map is good. With the first scan covered it holds a few points in front of the lens, and no later scan
  could ever enter: one covered scan and then 20 real ones of KITTI 00 gave 0.0 m where the version before gave 18.0 m. The scans were flagged; the first one was not
- Missed because the test blocked scans 6 to 8 only. The case to ask about was the start, where the rule has nothing to stand on
- Repair: a scan that matches nothing and has more points than the whole map begins the map again, and the scan before it is marked as lost too. Tests: first
  scan covered, first scan empty
- The same review broke the limit and the share on purpose and no test noticed. One does now

## 2026-12-25 The filter with an IMU let covered scans into its map, and a jump of the ground truth looked like a fault of the filter

- `lio.LIO` now reports `share` and `lost`, and a scan that matches nothing stays out of its map. Tests: covered scans in flight and at the start. On three
  stretches of 60 scans the paths are bit for bit those of the code before
- The limit: planned as the middle of the gap on frames 0 to 600, about 0.445. It failed on frames 3120 to 3180, where a foreign scan had 0.45. The 0.49 of
  `Odometry` was then tested as it stands on ten stretches not looked at before: 1 of 590 right scans flagged (bar 3 %), 0 of 150 foreign ones silent (bar 0)
- One of the first 20 stretches ended 32 m off, plain odometry 1.0 m. Tested before anything was tuned: the same filter with an IMU made from the LiDAR path stays
  within 0.01 m of it. The ground truth moves 276 mm and 0.94 degrees away from the LiDAR between frames 2129 and 2130, and the stereo camera sides with
  the LiDAR (`truth_jump.py`). It also explains the 3.6 m against 1.9 m of the stretch from frame 0, where `gt_start.py` had found the ground truth wrong
- The mistake was mine: a reference was turned into a sensor without looking at its accelerations. The published run over the whole drive has the same jump in its
  IMU and gets past it; its numbers are unchanged

## 2026-12-27 After covered scans the odometry seldom found its map again (library faults, no check changed)

- Measured at 40 places of KITTI 00 with 0, 5, 10, 20 and 40 covered scans, against the same odometry with nothing covered: back within 0.5 m and 1 degree ten
  scans later at 40, 38, 30, 15 and 6 places. Registered from the reference's pose, the first good scan lands within 0.14 m and 0.8 degrees at every place, so it can be done
- Cause 1: at 15 of the 40 places `scan_to_map` gave up after a step that had thrown the scan up to 245 m away, and returned that pose; the odometry took it for
  its speed. It returns the guess now, as documented (`registration.register` too), and singular normal equations no longer raise. Alone: 40, 38, 30, 18, 9
- A search over arcs from the last good pose (0 to 1.5 times the distance expected, 90 degrees to either side) against matching at 5, 2 and 1 m from the
  prediction, first good scan right: 40, 40, 38, 33, 6 against 40, 40, 37, 31, 15. The search was dropped. No limit on the share separates right from wrong
- First rule, coarse to fine alone, with the bars written before (at least 38, 34 and 26 places after 5, 10 and 20 scans; every place not recovered has its first good scan flagged): FAIL on 40
  new places, 18 after 20 scans, and 4 broken links not flagged
- Cause 2, tested on the first places: 11 of the 31 that were right at the first good scan were lost again, and their next prediction was off by a median of 3.1 m. The
  correction had been taken for the speed. With the last measured speed kept, none was lost again
- Second rule, same bars, 40 places not looked at before (`blocked_scans.py`): PASS with 40, 40 and 33, 17 after 40 scans, no broken link without a flag. The code before
  gives 39, 37, 18 and 3 there. 200 ordinary scans give the same poses to the last bit
- Correction of an earlier statement in the known issues: after a long covered stretch not every later scan is flagged. The first is, and the later ones match the misplaced scans in the map
- `lio.LIO` at the same 40 places, with a synthetic IMU made from the odometry's path (bar written before: 36 after 40 scans): 40 of 40 after every gap, blind pose
  at most 0.7 m off. No wider search is needed there, so none was added
- Limits: one drive, one sensor, a car on roads, no real IMU

## 2026-12-28 A good map was thrown away, one point moved the filter, and sharp turns broke the odometry (library faults, no check changed)

- The map began again whenever a scan matched nothing and had more points than the map. Three scans of a corner had matched (3617 points, share 0.92); one scan from 60 m away with more points
  replaced them, in `Odometry` and in `LIO`. The rule was meant for a first scan that was blocked and asked only for the number of points. It asks now whether anything has matched the map
- `LIO` made its update even from fewer than six points. One point 0.2 m above the floor moved the height by 0.18 m, with share 1.0 and not lost. Now nothing changes there. The same place now judges
  the geometry (`weak_directions`). The smallest share of the points' motion that the matched planes see is 10.7 % over all scans of KITTI 00, and in simulated corridors without an end at most 2.2 %
  with 2 cm of noise and 6.9 % with 5 cm. The limit of 4 % was chosen on these numbers and has not been tried on another sensor
- First form of that measure, with every point of the scan in it: FAIL. A test with a third of the points 300 m away called the turns weak, because points without a match made the scan look larger. Only
  points with neighbours in the map count now
- Sharp turns: in a simulated town the odometry fails at the first scan of a corner from 3.6 degrees per scan on, up to 131 m off after 140 m, with shares of 0.43 to 0.56, so often not flagged. Cause, by a
  test: with the true motion as prediction the same scans are followed to 3 cm, four of four towns. Repair: a share that falls by a tenth from one scan to the next asks for a second registration, coarse
  to fine, and it counts if it matches 0.02 more. Seven of 16 drives failed before and none after; on six towns not used for this, all twelve at 7.2 and 10.7 degrees per scan failed before
  and none after. In one of them two scans were still 0.46 m off, with a share of 0.62 and no flag, and the third was right again
- KITTI 00 with every second, third and fourth scan only, twelve stretches of 360 scans, steps more than 0.3 m or 1 degree from the odometry on all scans: 0, 60 and 244 before, 0, 0 and 16 after. The 16 are one
  stretch that begins at 18 m/s without a prediction
- All of 00 at ten scans per second gives equal bits with the second registration, and so do 100 fresh starts
- `LIO` takes the place of the LiDAR on the IMU and a time for every sample. By hand: an IMU that turns on the spot moves a LiDAR 0.8 m in front of it on a circle. A simulated drive of 40 m at 10 m/s with a
  corner, LiDAR 1.2, 0.3 and 0.9 m away, turned by 90 and tilted by 15 degrees, two towns: at most 0.014 and 0.013 m off, the same as with both in one frame; with the lever left out 3.0 and
  3.1 m, with all of it left out 53 and 42 m
- That drive found a fault in the repair above, made an hour before: the filter ran 34 m off in one of the two towns, also with one frame. It judged the geometry in every iteration, and as long as the pose is 1 m
  off, the planes ahead have large residuals and hardly any weight, so the way ahead looked weak and the scan was refused its say. It is judged now when the update has settled. The seven stretches of KITTI 00 had not
  shown it, because the filter gave equal bits there with either form

## 2026-12-28 A scan from elsewhere stays out of the map (library fault, no check changed)

- Measured first, on 40 places of KITTI 00, with the rule of before (every scan that can be registered goes in): after 1, 3 and 10 scans from more than 150 m away the odometry was back within 0.5 m and
  1 degree ten scans later at 22, 5 and 0 places. After 5, 10, 20 and 40 covered scans at 40, 39, 30 and 11
- Refusing every scan below 0.49 for up to ten in a row gave 40, 36 and 13 on 40 other places, and as many or more places after covered scans. It is not used, because it moves the published run: scan 1830 has a share of 0.483,
  is right, and would stay out. Refusing without an end leaves the odometry lost for good after 20 covered scans, 37 of 40 places still flagged after 30 good scans
- So a fall by a fifth is asked for as well. On 00 the share never falls by more than 15 % from one scan to the next. On the first 40 places: 39, 36 and 20 after scans from elsewhere, 40, 40, 33 and 17 after covered ones
- FAIL of that form on KITTI 00 with every third and fourth scan only: 10 and 107 broken steps where it had been 0 and 16. There the share falls because the ground is new, and a map that refuses ten scans falls
  behind. Broken steps with 0, 1, 2, 3, 5 and 10 scans refused at most: 0, 0, 0, 0, 0 and 10 at every third, 16, 15, 16, 17, 26 and 107 at every fourth. Three was taken. On twelve
  other stretches, begun 180 scans later, it breaks 0 and 1 steps, as many as without the rule
- For `LIO` the rule with ten was tried and dropped. Scans from elsewhere did no lasting harm there before (40 of 40 after 1, 3 and 10), and after 20 and 40 covered scans it fell from 40 and 37 places to 30 and 6:
  the pose is right, the low share is new ground, and the map has to grow
- `blocked_scans.py` with the fourth version, on the places published before, with the bars written before the run for ten refused scans. With ten: PASS, 40, 40, 37 and 19 after covered scans and 40, 34 and 13 after
  scans from elsewhere. With three, the library now: 40, 40, 36 and 18, and 40, 30 and 3. FAIL at one bar, 32 places after 3 scans from elsewhere. The version before has 40, 40, 33 and 17, and 28, 7 and 0
- Cause of the 30: the fourth scan goes in wherever it was found, and three foreign ones have moved the pose by then. Tried on the first 40 places: the prediction as the pose of a refused scan, which gives 40 of 40 after three
  scans from elsewhere in place of 32, but 5 and 26 broken steps at every third and fourth scan in place of 0 and 17. Not taken
- The first version in the figure gives its old numbers. The second gives 40, 40, 30 and 11 in place of 40, 38, 21 and 7, because of the second registration of this morning, and the filter's blind pose is at most 0.4 m off
  in place of 0.7. The likely reason is that one to five matched points of a covered scan no longer move it: such a scan was found at one of three places looked at. The worst place itself was not examined
- The published runs of this chapter do not change. On all of KITTI 00, in each of the seven other configurations of `validate.py`, no scan is refused and no second registration counts, and for the filter nothing is weak. The main run
  and scan-to-scan were compared with the code of before, and are equal bit for bit
