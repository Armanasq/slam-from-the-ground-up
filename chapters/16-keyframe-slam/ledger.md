# Chapter 16 ledger

One entry per failed check or finding. Status stays open until the course owner closes it. No commits were made; hours
are wall-clock.

## L1 (smoke): every closed loop is real, first smoke run

- Found: first smoke run, 2026-12-18. L1 reported the jump run's two loops 134.42 m and 15.48 deg from the ground truth,
  while the same run's ATE was 0.42 m. SMOKE FAIL; the full run was not started
- Test that found the cause: the ground-truth relative pose between the frames the closure names, computed both ways.
  Rows 19 and 266 of the run are 132.66 m and 16.03 deg apart in the ground truth; KITTI frames 19 and 4466 (rows 19 and
  266 of the jump run, frames 0 to 199 then 4400 on) are 1.93 m and 0.70 deg apart. The check read the ground truth at
  the run's row index instead of the KITTI frame index; for the full run, where rows and frames coincide, the bug would
  have been invisible
- Fix: `loop_truth` reads `TG[ix[row]]`. The check, its thresholds and the system were not changed. Second smoke run:
  L1 PASS, worst loop 0.53 m and 0.68 deg; SMOKE PASS
- Hours: 0.2. Detectable at: writing the check, by testing it on the jump run, whose rows are not frames
- Status: open

## A4 (finding in the smoke run): the essential graph's theta sweep differs by 30.78 m at one loop

- Found: first and second smoke runs. A4 is a full-run check, but the smoke run computes its statistic: the largest
  difference between theta = 100 and another theta at a loop was 30.78 m
- Test that found the cause (scratch diag_a4.py): the jump run's two loops re-solved for every theta with 20 and with 200
  Levenberg-Marquardt iterations. At the first loop, which joins a second map started after the jump to the first map
  (120 m correction), the spanning tree alone (65 edges) and theta 200 (80 edges) stop at the 20-iteration cap with
  cost 82 and 127 and keyframe ATEs of 28.83 and 31.23 m; with 200 iterations they reach 0.45 m, the same as theta 100,
  50 and 15, which converge in 10 to 14 iterations. At the second loop every theta converges within 13 iterations and
  the ATEs agree to 0.01 m
- Cause: convergence, not the graph. The propagation (eq-sys-propagate) moves only keyframe k and its covisible
  neighbours; the rest of the second map starts 120 m away, and a sparse graph needs more iterations to carry the
  correction along a chain. ORB-SLAM's 20 iterations (Optimizer.cc line 1731) are kept; ORB-SLAM3 merges maps with a
  separate procedure, not with the essential graph
- Post hoc: none. The settings and A4 stay as written
- Hours: 0.3
- Status: open

## A3: no culling gives at least 10 % more keyframes (full run)

- Found: full run, 2026-12-18. Keyframes 1243 with culling, 1220 without (-2 %); the full system culled no keyframe
  (kf_active = kf in every run, smoke included). ATE 1.77 and 1.77 m, t_err 0.90 and 0.96 %, unresolved as expected
- Test that found the cause (scratch diag_a3f1.py, KITTI 00 frames 0 to 299, loops off, the culling test wrapped to
  record its inputs): 604 calls; keyframes with a median of 448 points, 62 of them close; a close point is seen by a
  median of 1.0 other keyframe; the share of a keyframe's close points seen by more than three others has median
  0.048, 90th percentile 0.151, maximum 0.370, against the 0.9 the rule needs
- Cause: the input the rule assumes is absent. ORB-SLAM's points collect observations through local mapping's
  neighbour search and fusion; this system's points are observed only by the keyframes whose tracking matched them
  (chapter 10's descriptor matching), so no keyframe is redundant. Why the observation count is that low was not
  isolated further (hypothesis: no projection search into covisible keyframes). The -2 % comes from map-point culling,
  which did run and lowers the tracked inliers, so the keyframe rule fires more often
- Detectable at: the smoke run, where kf_active equalled kf (90 and 90); it was not looked at then
- Hours: 0.4
- Status: open

## F1: relocalisation after a 1.5 s gap in a turn (full run)

- Found: full run. Relocalised at frame 3560; error across the gap 0.25 m and 1.04 deg against 0.5 m and 1 deg;
  without relocalisation 8.02 m and 34.96 deg (> 2 m, as expected)
- Test that found the cause (diag_a3f1.py): the full system on frames 3400 to 3699 with every frame present gives an
  error of 0.12 m and 0.58 deg over the same pair 3544 to 3560. The 1 deg bound is 1.7 times the tracker's own error
  across this turn, and was written without measuring it. The same short run with the gap was lost and did not
  relocalise (its map held only keyframes since 3400), so whether relocalisation succeeds depends on the map's extent
- Cause: a bound set without its floor. The system is not shown to be wrong; the check is not changed
- Hours: 0.3. Detectable at: writing the check, by running the no-gap pair first
- Status: open

## Penalty (answerability): F1's bound and A3's premise were set without measuring their inputs

- The answerability rule asks for the instrument floor before a check is built. F1's 1 deg was not compared with the
  tracker's error over the same frames (0.58 deg), and A3 assumed ORB-SLAM's point observation counts without counting
  them in this map. Spent on them: the full run's two configurations each (about 20 min of compute) and 0.7 h of
  diagnosis; no commits. Earliest detectable: before the first full run (A3 already at the smoke run)
- Status: open, for review by the course owner
