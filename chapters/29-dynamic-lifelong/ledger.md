# Chapter 29 ledger

One entry per failed check. Status stays open until the course owner closes it.

## D2: depth, intrinsics and ground truth, nearest-neighbour distance 1 s apart

- Found: first smoke run, 2026-12-19 (first 200 frames of each sequence). Worst per-pair median nearest-neighbour
  distance 19.2 mm (sitting_static), 26.7 mm (walking_static), 126.5 mm (walking_xyz), 420.7 mm (walking_halfsphere)
  against a bound of 20 mm
- Tests that found the cause (scratch scripts ch29-d2diag*.py, no chapter code beyond the reader):
  1. the same statistic between a frame and itself resampled 2 px off: 13 to 15 mm. The sampling (every 4th pixel,
     depth noise of 1 to 2.5 cm at 2 to 3 m) puts the floor of the statistic at the bound
  2. consecutive frames (1/30 s apart) give 8 to 27 mm, so the large values are not drift of the ground truth over 1 s
  3. scoring only points that land where the earlier frame has a background depth reading (a z-buffer comparison,
     DynaSLAM's depth difference without its threshold): with the ground-truth poses the worst per-pair median is
     19 to 40 mm on the full sequences, with the identity 66 to 340 mm. The poses explain the geometry
  4. the worst pairs (walking_static frames 381 and 411, walking_halfsphere 220 and 250, images inspected) have a person
     covering 22 to 39 % of the image, a chair moved by the people, and background seen in one frame and occluded in
     the other
- Cause: the check's statistic compared everything one frame saw with everything the other saw. Unshared content
  (occluded background, moved chairs) and the sampling floor dominate its median; the bound sat at that floor. The
  ground truth, K and the depth scale agree with each other to the depth noise (test 3)
- Hours: about 0.7 h. Detectable at: the first smoke run (no commits)
- Status: open

## D2b (post hoc): depth difference where both frames saw background

- Found: second smoke run, 2026-12-19. walking_halfsphere worst per-pair median 53 mm, walking_xyz 43 mm, against
  50 mm. The threshold was chosen after the full-sequence diagnostic of D2 had shown a worst value of 40 mm, so a pass
  of D2b on the full run is not independent evidence; the smoke pairs (frames 0 to 199) are different ones
- Test that found the cause: ground truth interpolated (slerp) and shifted in time by -40 to +40 ms for the smoke pairs
  of walking_halfsphere. The two worst pairs (frames 75/105 and 93/123, 4 and 17 deg of rotation) fall from 54 and
  47 mm to 24 and 28 mm with a -20 ms shift; other pairs change little or rise. Sturm et al. report that the depth
  images arrive about 20 ms after the colour images and that the time stamps were left as recorded (pdf p. 6)
- Cause: during fast rotation a depth image and the pose at the colour image's time stamp differ by tens of
  milliseconds of motion; one shift does not fit every pair, so the offset is not constant
- Hours: about 0.3 h. Detectable at: the second smoke run
- Status: open

## X1: two sessions in one motion-capture frame

- Found: second smoke run, 2026-12-19: ICP correction 3.44 cm and 1.13 deg between sitting_static and walking_static
  (every 30th frame) against 2 cm and 1 deg
- Test that found the cause: the same ICP between the two halves of one session, the control: 0.76 cm, 0.18 deg
  (sitting_static) and 1.39 cm, 0.65 deg (walking_static, where people move chairs). Between the sessions, every 10th
  frame: 2.22 cm, 1.23 deg (fitness 0.65), and 2.36 cm, 1.14 deg with a coarse-to-fine schedule from 0.2 m, so the
  correspondence distance does not limit it
- Cause: the two recordings' ground truths are offset by about 1.2 deg and 2 cm, which neither session shows against
  itself. Whether the motion capture was recalibrated or the static scene itself moved between recordings cannot be
  told from these data
- Effect on the chapter: the change detection moves the second session by the ICP correction before differencing
  (the Handbook's advice to register sessions before comparing them, pdf p. 454)
- Full run: 2.23 cm and 1.238 deg, fitness 0.65; X1 fails again for the same cause
- Hours: about 0.3 h. Detectable at: the second smoke run
- Status: open

## X2: differencing an unchanged scene

- Found: second smoke run, 2026-12-19: 629 clustered changed voxels against 1597 persistent (bound 1 %)
- Test that found the cause: (a) distance of every clustered changed voxel to the nearest persistent voxel: 85 % (smoke)
  and 92 % (every 10th frame) lie within one voxel, 100 % within two; (b) the same differencing with three crossing
  beams (log-odds at most -1.2) required as evidence of absence: 0 clustered changed voxels (every 30th frame), 62
  (every 10th)
- Cause: a single beam passing through a voxel was taken as evidence that it is empty. With 5 cm voxels and depth noise
  of 1 to 2.5 cm, surfaces thicken and thin by a voxel between the two halves, and grazing beams carve surface voxels;
  every "change" sits on a surface. Requiring three beams removes most of it
- Effect on the chapter: the two-session demonstration requires three crossing beams (difference(..., l_free=-1.2));
  X2 is reported as failed with the one-beam rule it was written for
- Full run (every 10th frame): 309 clustered changed voxels against 2970 persistent, 100 % of them within two voxels
  of a persistent one; with three beams 62 (2.1 %), still above the 1 % bound, so even the corrected rule does not
  pass the check as written
- Hours: about 0.3 h. Detectable at: the second smoke run
- Status: open

## E1: slamkit.eval against TUM's evaluate_rpe.py

- Found: full run, 2026-12-19. ATE equal to 0.000 mm on every sequence; RPE over 30 frames differs by up to 2.25 %
  (walking_halfsphere 156.63 mm against TUM's 153.18 mm), bound 2 %. The smoke run passed (stretches of 200 frames)
- Test that found the cause: the same pairs recomputed by hand in both composition orders. TUM's script forms the
  error as ominus(ominus(Q_j, Q_i), ominus(P_j, P_i)) with ominus(a, b) = inv(a) b, i.e. (P_i^-1 P_j)^-1 (Q_i^-1 Q_j)
  read from the estimate's side; Sturm et al.'s eq. (1) (pdf p. 6) is (Q_i^-1 Q_j)^-1 (P_i^-1 P_j). In TUM's order:
  152.99 mm against the script's 153.18 mm; in the paper's order: 156.52 mm against slamkit's 156.63 mm. The pairing
  of frames is the same in both (the residual 0.1 to 0.2 mm is TUM's time-stamp matching)
- Cause: the two definitions differ in which frame the relative error is expressed in; the translation of the error
  then differs when the rotation error is large (walking_halfsphere rotates fastest). slamkit follows the paper; no bug
  on either side, but "TUM's RPE" is not one number
- Hours: about 0.3 h. Detectable at: the full run (the smoke stretches rotate less)
- Status: open

## F2: the error follows the people (walking_static)

- Found: full run, 2026-12-19. Median 30-frame RPE 2.42 cm over 199 windows with at least 20 % person against 2.45 cm
  over 145 windows with less than 5 %; the check wanted a factor 2. In the smoke run it was untestable (no window
  under 5 %)
- Test that found the cause (scratch ch29-f2diag.py): the upper tail of the same two groups. 90th percentile 21.1 cm
  against 4.1 cm, 95th 22.7 against 5.0 cm. The error is one episode, a plateau of 20 to 35 cm between about 14.5 and
  16.5 s, when up to 55 % of the tracking inliers lie on the person label (outside it the 95th percentile is 18 %)
- Cause: the static method does not drift with the person coverage; it is pulled when a person fills enough of the
  view that their points win the RANSAC consensus. A median over windows cannot see an episode that covers a tenth of
  them. The check's statistic was wrong for the phenomenon, not the data
- Hours: about 0.2 h. Detectable at: the first full run
- Status: open

## P1: precision and recall of the motion-consistency flags

- Found: second smoke run and full run, 2026-12-19. Full: precision 0.49 against a base rate of 0.13 (passes), recall
  0.17 against 0.2 (fails). With the ground-truth ego-motion (no estimation error) the recall is 0.14, so the estimated
  pose is not the cause
- Test that found the cause (scratch ch29-p1diag.py, now gap_recall in validate.py): the same test with the
  ground-truth ego-motion between frames k and k+g. walking_xyz: recall 0.13, 0.40, 0.63 at g = 1, 3, 10, with median
  compensated person motion 3.2, 5.6, 11.6 px; walking_static: 0.05, 0.17, 0.12, with person motion 1.9 to 2.3 px at
  every gap. False flags on the background rise from 3.5 to 13.6 % on walking_xyz as the gap grows
- Cause: between consecutive frames at 30 Hz most person keypoints move 2 to 3 px, below the 3 to 5 px the test can
  resolve; on walking_static the person keypoints that still match after 10 frames are mostly parts of a person that
  did not move. The label counts a still person as dynamic, the test cannot. Recall of 0.2 at one frame was not a
  reachable bound for this label
- Hours: about 0.3 h. Detectable at: the second smoke run
- Status: open

## A1: the answerability floor rested on a spread of zero

- Found: reading the full-run numbers, 2026-12-19, after the comparisons R1, R2, M1, M2 had been seen. Every ATE range
  over the three seeds is 0.0 cm, so every floor was the 5 mm of the motion capture and A1 passed trivially
- Test that found the cause (scratch ch29-seedvo.py, ch29-seedtest.py): seeds 0 and 1 on 300 frames of walking_xyz
  give identical trajectories (max difference 0 m, identical inlier counts); on a synthetic problem with 50 % outliers
  and 3 iterations, cv2.setRNGSeed does change solvePnPRansac's result. With 1000 points and confidence 0.999 RANSAC
  reaches the same inlier set whatever its samples, and the refinement then gives the same pose
- Cause: the RANSAC seed is not a source of variation for this odometry, so three seeds are one run. Starting the
  same run one frame later changes the lost-frame count from 43 to 50 on the same stretch: the trajectory is sensitive
  to small perturbations, and that sensitivity is what a single ATE hides
- Effect: post hoc checks A1b, R1b and M1b take the spread from starting each run 0, 1 and 2 frames late. Smoke: floor
  7.0 cm on walking_xyz. Full run: start-frame ranges on walking_xyz 17.9 cm (static), 88.0 cm (mc, one start ends at
  105.8 cm) and 13.4 cm (mask); walking_static static 4.5 cm; sitting_static 0.1 to 0.3 cm. Floors 8.9 to 176 cm on the
  walking sequences; every one of the eight verdicts is unresolved, so A1b, R1b and M1b fail. The lab cannot say
  whether either rejection lowers the ATE.
  The pre-registered A1, R1 and M1 passes are not evidence; the chapter reports A1b, R1b and M1b
- Hours: about 0.4 h. Detectable at: the first smoke run (the range column was printed there)
- Status: open

## R1b, M1b: the verdicts compared the seed medians, not the start-frame medians (fixed 2026-12-20; checks still fail)

- Cause (read in the code): `verdict_b` took the floor from the start-frame runs (ATS) but the difference from the
  medians of the seed runs (ATE), which are three copies of one run (entry A1). Difference and floor described
  different samples.
- Fix: `verdict_b` takes the medians of ATS. Floors, thresholds and criteria unchanged.
- Outcome, full run (load average 79 at start, 32 cores): all eight verdicts still unresolved, before and after.
  Start-frame median differences, mc: sitting_static -0.2, walking_static +0.3, walking_xyz +24.9,
  walking_halfsphere -8.2 cm (floors 0.7, 8.9, 176.0, 24.8); mask: +0.1, +0.4, -8.9, -12.6 cm (floors 0.5, 8.9,
  35.8, 24.6). R1b and M1b fail; A1b still fails (floor 176 cm against half the static ATE, 6.9 cm), so the
  comparison stays unanswerable with three unpaired starts, not a finding against either method. Smoke: same, all
  unresolved. No other check changed.
- Status: open (A1)

## Owner's ruling (2026-12-20): D2 and F2 retired and replaced; E1 and X1 findings; A1b, P1, X2, R1b, M1b open

- Ruling (Arman, 2026-12-20): D2 and F2 retired (`decisions.json`), replaced by D2r and F2r; E1 and X1 findings about
  outside references; A1b, P1, X2, R1b and M1b stay open. `results.json` keeps every check as measured.
- E1 verified before recording it: TUM's `evaluate_rpe.py` (lines 285 to 287) forms
  ominus(ominus(P_j, P_i), ominus(Q_j, Q_i)) with ominus(a, b) = a^-1 b, i.e. (P_j^-1 P_i)^-1 (Q_j^-1 Q_i) from the
  backward motions; Sturm et al.'s eq. (1) is (Q_i^-1 Q_j)^-1 (P_i^-1 P_j). On a random pose pair with a 3 deg rotation
  error the two translation norms are 0.029 and 0.110. The E1 entry above wrote TUM's order as (P_i^-1 P_j)^-1 (Q_i^-1
  Q_j), which has the same norm as the paper's; the hand numbers there were computed in the script's order and stand
- X1 recorded as a finding about the dataset: the two recordings' ground truths do not place the static office in one
  frame (2.23 cm, 1.24 deg between sessions against 0.76 cm, 0.18 deg between the halves of one); whether the motion
  capture or the office changed between recordings is not decided by these data
- D2r, written in the docstring before its first run: D2b's z-buffer statistic on 10 held-out pairs per sequence (seed
  20261220, frames 200 on, at least 16 frames from any D2/D2b pair), each against a bound derived per pair: median of
  (sampled two-reading depth noise sqrt(2) c z^2 + each camera's motion (|v| + |w| r) over depth-stamp offset + 20 ms
  + ground-truth match) + 5 mm. Controls: the pose moved 3 bounds along the optical axis must exceed the bound; a frame
  against itself must not
- Smoke (frames 0 to 199, exclusion not applied, not evidence): D2r FAIL, 2 of 40 pairs above their bound
  (walking_static 84/114, walking_halfsphere 94/124, worst ratio 1.20); controls behaved. Test that found the cause
  (scratch d2r_diag.py, ground truth interpolated): shifting both poses by -20 ms lowers the medians from 36 to 20 mm and
  from 94 to 38 mm. The excess is the depth-colour delay, larger than the bound's first-order term during fast motion:
  the angular rate over +-1 ground-truth sample (0.39 rad/s) is 2.3 times that over +-5 samples (0.17 rad/s) at frame 94.
  D2r was not changed; the full run decides
- Full run (load average 76 at start, 46 at end, 32 cores; 16.6 min): D2r PASS. 40 held-out pairs, medians up to 50 mm
  against per-pair bounds 22 to 112 mm, worst ratio 0.87; both controls behaved. D2b passes again (worst 40 mm)
- F2r, written in the docstring before its first run: F2's groups and factor 2, statistic the 90th percentile, data the
  two walking_static static runs started 1 and 2 frames late (never scored by window); known-fail control the
  coverage shifted by half the run (must give < 2); the seed-0 run as known-pass control (5.1, seen)
- Smoke: F2r untestable (no window under 5 % person in 200 frames), as F2
- Full run: F2r FAIL. 90th-percentile ratio 1.0 (start 1) and 1.2 (start 2), 199 and 145 windows; shifted control 0.7
  in both. Reading, from the same run's numbers: the start-frame runs end with an ATE of about 2.1 cm against 6.6 cm for
  the run started at frame 0 (range 4.5 cm), so the person did not win the consensus in them and there was no episode
  to see. The statistic is not the problem here; the episode is a property of one run, not of the people being in view.
  F2r stays open and unchanged
- Other checks: as before (D2, E1, F2, A1b, R1b, M1b, P1, X1, X2 fail; no warning)
- Status: D2r pass; F2r, A1b, R1b, M1b, P1, X2 open

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- F1's factor was presented as the effect of people. walking_xyz and sitting_static differ in camera motion too. The text
  now says so and gives the clean pair (sitting_xyz against walking_xyz, Bescos et al. Table II: 0.009 and 0.459 m).
- "One start avoids the episode and the others do not" was the wrong way round: the seed run (start 0) met it, starts 1
  and 2 did not (F2r entry above: about 2.1 cm against 6.6 cm).
- "A path less than a metre long" for walking_xyz: TUM lists 5.79 m of path within 0.94 x 0.82 x 1.15 m. Reworded.
- "What the test cannot see" gave the wrong reason. The depth term does not absorb radial motion (0.0056 px^2 against 2);
  the residual j dz is small because the baseline is. Run with `mc_test` on the hand example: 3.3 cm gives 0.22 px,
  30 cm gives d2 = 2.78, both pass. The depth measured in frame 1 would see them (2.1 and 18.9 sigma) and is not used.
- Added: the test fails when the mover has won the consensus. Synthetic run with 600 points, PnP RANSAC and `mc_test`:
  with 30 % of the points on a mover, 95 % of them and 1 % of the background are flagged; with 60 %, 1 % and 98 %.
- Exercise 4 asked for motion along the baseline "instead of across it"; the hand example already moves along it, and
  the epipolar test gives d2 = 0 there. Reworded.
- The depth constant is from the benchmark's Kinects (Sturm et al. p. 5, Fig. 4: fr1 and fr2); fr3 is an Asus Xtion. Stated.
- The Sturm et al. paper does not describe the fr3 walking sequences. Bescos et al. p. 5 does, and says the people also
  sit down, which bears on P1's label. Citation and text corrected. DynaSLAM's 0.4 m was tuned on the same dataset. Stated.

## 2026-12-22 The odometry cannot measure rejection of movers (text; no code, check or result changed)

- Confirmed from `results.json`: ATE on walking_xyz 13.9 cm without rejection, 17.8 with motion consistency, 25.4 with every person
  masked (seed runs), start-frame ranges 17.9, 88.0 and 13.4 cm. DynaSLAM with masks alone reports 1.5 cm. The residual
  error with the people removed is larger than any effect the comparison could show.
- Text: the callout, @tbl-dyn-ate's reading and the closing section now say that the instrument is at fault and that more
  starts would not help. R1, M1, R2 and M2 stay as measured and marked void; A1b, R1b and M1b stay open.
- Proposal for a score without drift, on data on disk: `docs/plan/proposals/29-R3.md`, not run.

## 2026-12-23 R3 registered before arm B was run

- R3 as in `docs/plan/proposals/29-R3.md`, approved in review; full text in `validate.py`, code in `r3.py`. Every pair (k, k + 5)
  of the four sequences; RANSAC seed 0, random arm seed k, bootstrap seed 29, 10,000 resamples, blocks of 60 frames. Pass:
  95 % interval of B - N below 0 on walking_static and its upper end below 1 mm on sitting_static.
- The review's condition: the detectable effect is computed from the measured spread of B - N; above 4.6 mm on
  walking_static the outcome is "undecided", whatever the interval.
- Expected: walking_static between 0 and -4.6 mm; walking_xyz no effect; walking_halfsphere no prediction.
- Smoke: arms A and N must repeat 671 / 709 / 759 / 930 pairs, 6.3 / 12.3 / 32.9 / 31.0 mm and N - A of +0.21 / -0.33 / +1.06 / +1.54 mm.
  Arm B is a second random draw there, so no result with the masks is seen before the full run, and the rule must not pass.
- The pool of the odometry runs is 6 processes instead of 14; it changes no number.
- Smoke: arms A and N reproduced all twelve stored numbers. With a second random draw as arm B the rule did not pass, and B - N was
  within 1.4 mm of zero with every interval across it. The other checks gave their known smoke outcomes.
- Full run, once: R3 FAIL, on both parts. B - N with 95 % interval, detectable effect, pairs:
  sitting_static +2.55 mm [+1.77, +3.29], 1.1 mm, 671 (needed an upper end below 1 mm);
  walking_static -1.67 mm [-4.27, +0.65], 3.5 mm, 709 (needed an upper end below 0);
  walking_xyz -4.00 mm [-6.25, -1.83], 3.1 mm, 759; walking_halfsphere +4.07 mm [-8.86, +24.34], 24.5 mm, 928 (both reported only).
- The review's condition: the detectable effect on walking_static, 3.5 mm from the measured spread of B - N, is below 4.6 mm, so
  the outcome is "fail" and not "undecided". The proposal had assumed 1.3 mm from the spread of N - A; the true standard error is 2.6
  times larger (1.26 against 0.48 mm). An effect of 1 to 3 mm is therefore not excluded, and the text says so.
- Wrong predictions: the control was expected to pass, and walking_xyz to show no effect.
- The proposal's reading of a failed control, "masks remove needed background", does not fit: the masks remove people who sit still and so
  belong to the static scene. Why their points matter more than random ones (near, accurate depth?) was not tested.
- All 23 earlier checks give the same outcome and detail; only the two timing values changed. R3 stays open.

## 2026-12-22 does the newest-descriptor rule change this chapter's odometry? (`diag_descriptor.py`)

- Question from the fix list: `dynamic.rgbd_vo` gives a tracked map point its newest descriptor, as chapter 10 does. Kept or
  changed? Decision rule, written before the run: change it only if the medians over three starts differ by more than the
  spread between starts, in one direction, on most of the four sequences
- Smoke (150 frames) ran end to end. Full run: the known answer holds, "newest" from frame 0 gives `results.json`'s static ATE
  on all four sequences (1.8, 6.6, 13.9, 32.5 cm)

| sequence | newest, starts 0, 1, 2 (cm) | first, starts 0, 1, 2 (cm) | medians |
|---|---|---|---|
| sitting_static | 1.8, 1.9, 1.9 | 1.3, 1.3, 1.6 | 1.9 / 1.3 |
| walking_static | 6.6, 2.2, 2.4 | 2.3, 1.9, 2.4 | 2.4 / 2.3 |
| walking_xyz | 13.9, 31.0, 31.8 | 16.3, 22.2, 45.9 | 31.0 / 22.2 |
| walking_halfsphere | 32.5, 22.4, 34.7 | 25.3, 24.7, 27.8 | 32.5 / 25.3 |

- Reading: all four medians are lower with the first descriptor (one chance in eight if there were no effect), and only one
  gap exceeds the spread. The condition is not met and the chapter is not changed. The first descriptor also makes 10 to 25 %
  more keyframes. Seen on the way: the static ATE of one sequence moves by a factor of 2 to 3 with the starting
  frame, more than the text's single run suggests
- Not tested: ORB-SLAM's representative descriptor in this odometry
