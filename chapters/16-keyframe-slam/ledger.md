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

## Owner's ruling (2026-12-20): F1 retired and replaced by F1r; A3 stays open

- Ruling (Arman, 2026-12-20): F1 retired (`decisions.json`): its 1 deg bound was 1.7 times the tracker's own 0.58 deg
  over the same pair with every frame present, and one gap decided it. A3 stays open. `results.json` keeps F1 as
  measured. Triage checked against the code before acting: agreed. Commit 9e3ad17 (constant-velocity prediction
  across dropped frames) does not touch this chapter's runs: `system.run` calls `step` without a frame index, so every
  call counts as one frame and the gap is bridged by the plain last motion, as before (F1 reproduced 0.25 m, 1.04 deg
  exactly in this run)
- F1r, written in the docstring before its first run: five held-out 15-frame gaps in KITTI 00 chosen from the ground
  truth alone (largest rotation across the gap, at least 300 frames apart and from F1's): 579, 946, 2115, 2981, 3959;
  runs k_gaps and k_gaps_noreloc; bound per gap e_nogap + M, with e_nogap from k_full over the same pair and M twice
  the largest |k_full - k_jitter| over the five pairs; premise at least 3 gaps lost without relocalisation; pass when
  every lost gap is relocalised at a+15 and within the bound; controls in the same run (no-reloc must exceed the
  bound, jitter must pass)
- Smoke (frames 0 to 599, gap 200 to 214): F1r (smoke) FAIL, not relocalised (6.82 m, 53.6 deg against 1.03 m,
  1.29 deg); every other smoke check passed. Test that found the cause (ground truth only): for each gap, is there a
  frame before the gap within 10 m and 20 deg of view of frame a+15? F1's frame 3560: yes, frames 592 to 614 (the
  second pass over the first loop; that is the keyframe it relocalised against). Smoke gap 200 and all five full-run
  gaps: none. Relocalisation can only find a place the map has seen, so F1r's pass condition cannot hold on these
  gaps; its premise (rule 5) was not checked before it was written. F1r was not changed after the smoke
- Full run (load 62, 57, 35 before; 19, 53, 55 at the end): F1r FAIL. Margin M = 0.17 m, 0.34 deg. Four of five gaps
  lost tracking without relocalisation (2115 was bridged); none of the four was relocalised (0 of 4). Errors across
  the gap with relocalisation on: 579 0.11 m 0.76 deg (within its bound 0.36 m 1.12 deg, but lost and not
  relocalised), 946 109 m 32.8 deg, 2981 96 m 66.7 deg, 3959 7.4 m 49.5 deg. Controls: no-reloc exceeded the bound
  on every lost gap (6.0 to 7.9 m, 40 to 58 deg), jitter within it. The no-gap floors were 0.47 to 0.78 deg
- Not explained: at gap 579, k_gaps ends 0.11 m from the ground truth's relative pose and k_gaps_noreloc 6.05 m,
  though neither relocalised and both runs should be identical up to that frame. Not tested
- What F1r shows: relocalisation in this system recovers from a loss only where an earlier keyframe saw the place
  (F1's gap is in a revisit). A replacement that can answer the bound question needs gaps at revisits: KITTI 00 has
  four revisit stretches and F1 uses one. For the owner
- Penalty (answerability, rule 5): F1r was built without checking its premise on the ground truth, a ten-line test
  that runs in a second. Spent: one smoke (3 min of compute) and one full run (42 min, 15 jobs); no commits.
  Detectable at: writing F1r, before the smoke
- Status: F1r open; A3 open
