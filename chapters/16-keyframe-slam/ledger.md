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

## Review of the interrupted work, 2026-12-21 (owner's direction: F1r at actual revisits)

- Revisits (revisits.py, poses only on 05 to 07, relocaliser range measured on KITTI 00): verification works to
  d* = 2.5 m and yaw* = 10 deg by its registered criterion (1 m, 3 deg; 0 to 2.5 m: 86 % of 92 queries, 2.5 to 5 m:
  74 % of 53). That criterion sits below the ground truth's own error at revisits (chapter 25: up to 2.25 m), so d*
  is conservative; with that tolerance added (post hoc, not used) every bin to 10 m passes and d* would be 15 m.
  yaw* = 10 deg is set by the sample (2 queries in 10 to 20 deg), not by a failure. Place recognition put a correct
  frame in the top 3 for 141 of 141 queries, but in a database that excluded the last 100 frames, which
  relocalise() does not do (rule 3: not like with like; F1r2 records c*'s real rank instead)
- Gap length L = 15 (lost at 8 of 10 KITTI 00 places with the 9e3ad17 prediction), N = 125 frames. Qualifying
  revisits: 05 at 1311, 2432, 2581; 06 at 833; 07 at 1054. Five, the number F1r used; if all pass, the 95 % upper
  bound on the failure rate is 45 %. (A Fisher comparison with F1r's 0 of 4 written here earlier is withdrawn: F1r ran
  another gap prediction, see the finding below)
- First F1r2 smoke (07): smoke criteria B, S1 to S3 and W1 passed, but neither 07 gap lost tracking (114 and 46
  inliers after the gap): the premise of F1r2 (a gap loses tracking) may not hold on 05 to 07. Test (ground truth
  only, scratch pred_err.py): the constant-velocity prediction's error across the gap does not separate lost from
  tracked places on KITTI 00 (lost at 0.5 m and 3.3 deg on a straight, tracked at 1.8 m and 13 deg in a turn), so
  loss cannot be predicted from the poses; it was not used to change L
- Tracker code (task 4): f1r2.py gives step() every frame index and asserts v_gap = L + 1 after each gap (9e3ad17's
  path); the smoke's B check shows indices change nothing without a gap (0.0 m). slamkit's working tree has
  uncommitted edits by others (lie.py, vo.py and more): 07 frames 0 to 139 with 60 to 74 dropped give a trajectory
  identical to HEAD's slamkit (git archive) to 0.0 m. validate.py's F1 and F1r ran through system.run, which passes
  no index: their gaps were bridged by the one-frame velocity, the pre-9e3ad17 behaviour. Their results stand as
  measured for that tracker

## Finding: F1 and F1r ran the gap prediction from before commit 9e3ad17

- validate.py runs every configuration through `system.run`, which calls `step` without a frame index, so a dropped
  window looks like one frame: the prediction across F1's and F1r's gaps was the plain one-frame motion. Since 9e3ad17
  `step(k=...)` raises the motion to the frames elapsed. F1 (retired) and F1r (failed) are results for the old
  prediction and stand as measured; they are not re-scored, and F1r's 0 of 4 is not used as a comparison arm for F1r2.
  Evidence: `system.run` (slamkit/system.py line 465) passes no `k`. At F1r's gap 579 the same 15 frames dropped, with
  relocalisation off, lost tracking in F1r (no index) and kept it with 30 inliers in revisits.py's probe (index
  given; the probe's map holds only the 60 frames before the gap, so this is one place and not a controlled pair)
- Status: open, for the owner

## Review of 2026-12-21, and the gap length measured

- 07 is excluded from judging: F1r2s's scoring was changed after its smoke. 07 is the derivation and smoke sequence
- Premise by construction (gapL.py, written before its run; full run PASS, controls: no gap tracked with 175 to 542
  matches at every place, another sequence's frame < 50 matches with every map). Six places that are not revisits
  (05: 200, 367, 701, 1706, 2041; 06: 200; 06 has no second place 150 frames apart, so 6, not the 10 written). At
  L = 15 tracking held at 4 of 6 places with 51 to 96 matches to the pre-gap keyframes: a short gap is bridged or
  re-found from the recent map, which is correct behaviour and is what happened on 07. At L = 30 every place is lost
  and the most matches any pre-gap keyframe has is 36 (< 50). L* = 30, so N = 110 + 30 = 140
- With L = 30 and N = 140: test frames 05 1311, 1401, 1491, 2432, 2581 and 06 833, 923, 1013 (8, in 4 stretches).
  If all pass, the 95 % upper bound on the failure rate is 31 % (8 trials) or 53 % (4 stretches). Answers whether it
  relocalises at a revisit, not how often
- Place recognition: revisits.py's 141 of 141 queried a database without the last 100 frames; relocalise() queries
  every keyframe. F1r2 records c*'s rank in the real query at every test frame; both are reported
- Hours: 0.5 for the review and gapL.py (about 10 min of compute)

## F1r2 registered (2026-12-21, after the owner's direction), before its full run

- Design as in f1r2.py's docstring: 05 and 06, L = 30 (gapL.py), 8 test gaps, one known-fail gap per sequence; runs
  nogap, gaps, noreloc, oracle; statistic the pose of the frame after the gap relative to c* against the ground truth;
  bound the 95th percentile no-gap floor (latest keyframe at least d* behind, frames at least 2 L from every gap)
  plus chapter 25's ground-truth error at revisits (2.25 m, 1.68 deg); premise at least 3 gaps lost in noreloc; pass
  when every lost gap is relocalised within the bound; known-pass (oracle) and known-fail controls in the same run.
  Its result stands whatever it is. No threshold was changed
- Smoke (07, registered design): SMOKE PASS (B 0.0 m; S1 c* 2.28 m from t; S2 94 m; S3; S4 asserted; W1 none).
  F1r2 (smoke) FAIL as reported: 07's 30-frame gap before 1054 was still tracked (error across it 0.10 m), because
  the car moved 7.7 m across it, against 16 to 33 m at gapL's places. The shadow at 1054: the bag of words ranked c*
  (frame 0) first and its 3 candidates were all on the earlier pass (frames 0, 10, 20); relocalise() would have
  verified frame 10's keyframe with 66 inliers, 0.32 m and 0.32 deg from the ground truth. Known-fail 619: c* rank 26,
  15 matches, rejected at matching. Ground-truth check before the full run (poses only): the 8 test gaps span 13.7
  to 43.5 m, the two shortest in 67 and 69 deg turns, so loss is expected at all; the premise check stays as written

## F1r2 (full run, 2026-12-21): FAIL, 6 of 8 revisit gaps relocalised; the 2 failures traced

- Run at load about 190 (threads at 1; 8 jobs, the longest 16 min). Bound 2.45 m, 1.94 deg (no-gap 95th percentile
  0.20 m, 0.26 deg over 2449 frames, plus the ground truth's 2.25 m, 1.68 deg). Premise held: 8 of 8 gaps lost
  without relocalisation. Relocalised within the bound: 6 of 8 (05 1401, 1491, 2432, 2581; 06 923, 1013), errors
  0.03 to 0.33 m and 0.06 to 0.35 deg, each against an earlier-pass keyframe, c* ranked 0 or 1 by the bag of words.
  Not relocalised: 05 1311 and 06 833. Controls: noreloc exceeded the bound at all 8 (2.7 to 114 m); no known-fail
  gap relocalised (c* rank 460 and 12, 14 and 8 matches); the known-pass oracle failed at the same 2 gaps, so the
  check fails on its control as well as on the pass condition. S1 to S4 and W1 passed
- One-factor reading of the 2 failures (diag inside relocalise): place recognition did not miss them: at 06 833 c*
  (frame 0) ranked first, at 05 1311 a within-range keyframe (555) was among the 3 candidates. Both stopped at
  matching: 45 and 20 descriptor matches against the 50 needed; PnP never ran. No point was culled (alive = total).
  The oracle at 05 1311 picked c* by distance alone (frame 546, 2.14 m but 18.5 deg away, outside yaw*): a
  mis-specified control there; S1 checked distance only. Recorded, not changed
- Test that found the cause (diag_reloc.py; raw ORB features match 272 at 05 1311/555 and 497 at 06 833/0, so the
  images agree): the same map matched to frame t with its point descriptors as stored and as they were when each
  point was made. Failures: 52 -> 107 (05) and 21 -> 96 (06); successes: 137 -> 200 and 149 -> 179. Tracking replaces
  every matched point's descriptor with the latest observation (system.py `M.D[loc[im]] = desc[ik]`; 100 % of the
  points of these keyframes were overwritten), so a point keeps the look of the last frame that tracked it, not of
  the keyframe; returning to a place from the keyframe's viewpoint finds fewer matches. ORB-SLAM keeps the most
  representative descriptor of all observations instead (MapPoint::ComputeDistinctiveDescriptors). Not fixed:
  slamkit is not edited here; diag_reloc.py is the failing test for a slamkit issue. Capture check: points made at
  the last frame equal at creation where any were made (2 of 4 cases; the other 2 made none at that frame)
- What F1r2 shows: with a real revisit and a gap that removes the recent map, the relocaliser finds the earlier pass
  and its pose is within 0.33 m; it failed where the stored descriptors had drifted from the place's appearance.
  F1 and F1r are not compared with it (different gap prediction)
- Hours: about 2.5 h wall-clock today including two discarded 07 smokes (65 min each at load 100); no commits
- Status: F1r2 open (FAIL stands); for the owner
