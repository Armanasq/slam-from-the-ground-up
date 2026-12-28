# Chapter 16 ledger

One entry per failed check or finding. Hours
are wall-clock.

## 2026-12-22 review: text corrections (no code, check or result changed)

- Map-point culling: the text said a point with three observations (one stereo keyframe, one monocular) survives.
  `LocalMapping.cc` lines 356 and 367 remove it with stereo (`Observations() <= 3`). `system.cull_points` and its test
  were right already
- Gauge of the essential graph: the paper holds the loop keyframe (PDF page 17), ORB-SLAM3's code the map's first
  keyframe (`Optimizer.cc` 1558). The text gave the code's lines for the paper's choice
- "As ORB-SLAM3 does when it merges maps" is true for monocular maps only (`LoopClosing.cc` 1641 to 1695, 1717)
- `ThDepth` is 35 for KITTI 00 to 02 only, 40 for the others
- The exercise cannot detect a wrong `propagate`. On `data/ex_loop.json`, starts from the left correction, the right one,
  its inverse and no correction all converge to an ATE of 1.8010 m and a cost of 2.658e-3 in 18 iterations. The text told
  the reader that a disagreement would show a right-hand correction. Text corrected; `exercise.py` still needs a direct
  test of the propagated poses. Status: open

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

## Own error: F1's bound and A3's premise were set without measuring their inputs

- The answerability rule asks for the instrument floor before a check is built. F1's 1 deg was not compared with the
  tracker's error over the same frames (0.58 deg), and A3 assumed ORB-SLAM's point observation counts without counting
  them in this map. Spent on them: the full run's two configurations each (about 20 min of compute) and 0.7 h of
  diagnosis; no commits. Earliest detectable: before the first full run (A3 already at the smoke run)
- Status: open

## Decision of 2026-12-20: F1 retired and replaced by F1r; A3 stays open

- Decision (2026-12-20): F1 retired (`decisions.json`): its 1 deg bound was 1.7 times the tracker's own 0.58 deg
  over the same pair with every frame present, and one gap decided it. A3 stays open. `results.json` keeps F1 as
  measured. Triage checked against the code before acting: agreed. Commit 4b2fcb0 (constant-velocity prediction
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
  four revisit stretches and F1 uses one
- Own error: F1r was built without checking its premise on the ground truth, a ten-line test
  that runs in a second. Spent: one smoke (3 min of compute) and one full run (42 min, 15 jobs); no commits.
  Detectable at: writing F1r, before the smoke
- Status: F1r open; A3 open

## Review of the interrupted work, 2026-12-21 (: F1r at actual revisits)

- Revisits (revisits.py, poses only on 05 to 07, relocaliser range measured on KITTI 00): verification works to
  d* = 2.5 m and yaw* = 10 deg by its registered criterion (1 m, 3 deg; 0 to 2.5 m: 86 % of 92 queries, 2.5 to 5 m:
  74 % of 53). That criterion sits below the ground truth's own error at revisits (chapter 25: up to 2.25 m), so d*
  is conservative; with that tolerance added (post hoc, not used) every bin to 10 m passes and d* would be 15 m.
  yaw* = 10 deg is set by the sample (2 queries in 10 to 20 deg), not by a failure. Place recognition put a correct
  frame in the top 3 for 141 of 141 queries, but in a database that excluded the last 100 frames, which
  relocalise() does not do (rule 3: not like with like; F1r2 records c*'s real rank instead)
- Gap length L = 15 (lost at 8 of 10 KITTI 00 places with the 4b2fcb0 prediction), N = 125 frames. Qualifying
  revisits: 05 at 1311, 2432, 2581; 06 at 833; 07 at 1054. Five, the number F1r used; if all pass, the 95 % upper
  bound on the failure rate is 45 %. (A Fisher comparison with F1r's 0 of 4 written here earlier is withdrawn: F1r ran
  another gap prediction, see the finding below)
- First F1r2 smoke (07): smoke criteria B, S1 to S3 and W1 passed, but neither 07 gap lost tracking (114 and 46
  inliers after the gap): the premise of F1r2 (a gap loses tracking) may not hold on 05 to 07. Test (ground truth
  only, scratch pred_err.py): the constant-velocity prediction's error across the gap does not separate lost from
  tracked places on KITTI 00 (lost at 0.5 m and 3.3 deg on a straight, tracked at 1.8 m and 13 deg in a turn), so
  loss cannot be predicted from the poses; it was not used to change L
- Tracker code (task 4): f1r2.py gives step() every frame index and asserts v_gap = L + 1 after each gap (4b2fcb0's
  path); the smoke's B check shows indices change nothing without a gap (0.0 m). slamfoundry's working tree has
  uncommitted edits by others (lie.py, vo.py and more): 07 frames 0 to 139 with 60 to 74 dropped give a trajectory
  identical to HEAD's slamfoundry (git archive) to 0.0 m. validate.py's F1 and F1r ran through system.run, which passes
  no index: their gaps were bridged by the one-frame velocity, the pre-4b2fcb0 behaviour. Their results stand as
  measured for that tracker

## Finding: F1 and F1r ran the gap prediction from before commit 4b2fcb0

- validate.py runs every configuration through `system.run`, which calls `step` without a frame index, so a dropped
  window looks like one frame: the prediction across F1's and F1r's gaps was the plain one-frame motion. Since 4b2fcb0
  `step(k=...)` raises the motion to the frames elapsed. F1 (retired) and F1r (failed) are results for the old
  prediction and stand as measured; they are not re-scored, and F1r's 0 of 4 is not used as a comparison arm for F1r2.
  Evidence: `system.run` (slamfoundry/system.py line 465) passes no `k`. At F1r's gap 579 the same 15 frames dropped, with
  relocalisation off, lost tracking in F1r (no index) and kept it with 30 inliers in revisits.py's probe (index
  given; the probe's map holds only the 60 frames before the gap, so this is one place and not a controlled pair)
- Status: open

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

## F1r2 registered (2026-12-21), before its full run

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
  slamfoundry is not edited here; diag_reloc.py is the failing test for a slamfoundry issue. Capture check: points made at
  the last frame equal at creation where any were made (2 of 4 cases; the other 2 made none at that frame)
- What F1r2 shows: with a real revisit and a gap that removes the recent map, the relocaliser finds the earlier pass
  and its pose is within 0.33 m; it failed where the stored descriptors had drifted from the place's appearance.
  F1 and F1r are not compared with it (different gap prediction)
- Hours: about 2.5 h wall-clock today including two discarded 07 smokes (65 min each at load 100); no commits
- Status: F1r2 open (FAIL stands)

## Descriptor fix in slamfoundry/system.py, and F1r3 registered (2026-12-21), before any F1r3 run

- Fix (system.py, `distinctive`, `_update_descriptors`): tracking no longer writes map-point descriptors; every
  keyframe observation's descriptor is kept (`obD`, 32 bytes per observation row, uncapped as in ORB-SLAM3), and at
  keyframe insertion each point the keyframe observed takes the descriptor with the least median Hamming distance to
  its good observations (Mur-Artal et al. 2015 sec. III-C; ORB-SLAM3 MapPoint.cc 329-403, LocalMapping.cc 323;
  culled keyframes skipped as MapPoint.cc 352). Tests: tests/test_system.py (hand example, culled-keyframe example,
  tracking leaves descriptors, diag_reloc.py as a test: 06 833 21 -> 62 matches, 05 1311 52 -> 112; controls 137 ->
  257, 149 -> 236)
- Smoke values changed by the fix (before/after on snapshots differing only in system.py): B0 FAIL (0.59 m, 88 vs 76
  keyframes; cause test: the fixed code with the old descriptor policy put back equals chapter 12 to 2.1e-13 m);
  SM1 FAIL (jump-run ATE 0.42 -> 16.9 m; cause test: the first closure's own inputs reach 0.41 m with 300 LM
  iterations, but eg_iters = 20 stops at cost 249 of 21162; before the fix it converged in 14). Not changed (no
  setting changes). More keyframes everywhere (tracking against representative, not latest, descriptors gives fewer
  inliers, so the ratio rule fires more)
- F1r3 registered: design, data, L and plan in f1r3.py's docstring. gapL.py --seq00: L* = 60, N = 170, 8 test frames
  (1573, 2448, 3294, 3414, 3534, 3654, 3774, 4452), known-fail gap 649. Its result stands whatever it is

## F1r3 (2026-12-21): smoke PASS, full PASS, 8 of 8 KITTI 00 revisit gaps relocalised within the bound

- Smoke (00 first gap 1513 and known-fail 4196; B on 07): B 0.0 m, S1 to S4, W1 PASS; the gap relocalised, 1.08 m,
  1.83 deg (no-gap run 1.09 m, 1.94 deg)
- Full (load 4.6 at start, threads at 1, 4 processes; runs 10 to 11 min): bound 2.50 m, 2.28 deg (no-gap 95th
  percentile 0.25 m, 0.60 deg over 2589 frames + 2.25 m, 1.68 deg). Premise 8 of 8 lost in noreloc. Relocalised
  within the bound 8 of 8: errors 0.15 to 1.10 m, 0.04 to 1.83 deg; 102 to 485 descriptor matches to c* +- 2.
  Controls: oracle passes all 8, known-fail 649 not relocalised, noreloc exceeds at all 8 (14.8 to 163 m). Shadow:
  bag of words within at 8 of 8. Errors are of the order of the no-gap run's own error relative to c* (map drift
  and the ground truth's error between passes), not of relocalisation
- Disclosed: 00's revisit images were read before (revisits.py d*, yaw*); F1's window 3545 lies 49 frames from the
  3474 gap. Not a rate: 95 % upper bound on the failure rate 31 % (8 gaps), 53 % (4 stretches)
- Cost (KITTI 00 frames 0-299, Settings(), one process, alternating runs, load 3 to 5): 59.3 and 65.3 ms/frame
  before, 63.4 and 69.0 after; the descriptor update itself is 0.19 ms/frame; the rest is 90 keyframes against 77.
  obD 2.4 MB at 300 frames (69 024 observation rows)
- Same defect left in place elsewhere (not owned here): vo.stereo_vo, ba.stereo_vo_ba, dynamic.py overwrite tracked
  descriptors. Open: B0 (now compares two policies) and SM1 (eg_iters = 20 too few after a 119 m jump)
- Hours: about 4 h wall-clock; no commits

## SM1's mechanism (review, 2026-12-21), one factor at a time; merge propagation added

- On the first loop closure's saved inputs (jump run 0-199 + 4400-4540), before the descriptor fix vs after:
  (a) the start is not worse: correction 118.3 m, 16.1 deg vs 118.4 m, 16.2 deg; initial cost 28 218 vs 21 162; the
  loop edge is no outlier (0.53 m, 0.68 deg vs 0.74 m, 0.96 deg against the ground truth). (b) The problem is worse
  conditioned: 174 vs 156 edges, smallest Hessian eigenvalue 5.5e-6 vs 8.8e-7 (condition 2.5e9 vs 1.3e10); 9 vs 12
  keyframes of the jumped segment start uncorrected, hanging on 4 vs 3 torn edges (nb 6 vs 4). (c) Decisive: the
  jumped segment (16 vs 17 keyframes, parent -1 after the failed relocalisation) reaches the old map only through
  the loop edge. Moving that whole component with the correction converges at iteration 0 (cost 1e-26) in both;
  moving k alone takes 95 vs 169 iterations; as run, 14 vs 105 (cap 20). The covisible-neighbour propagation is
  already ORB-SLAM3's CorrectLoop (LoopClosing.cc 1008-1009, KeyFrame.cc 421, th 15); what slamfoundry lacked is the
  merge case (MergeLocal: whole current map, LoopClosing.cc 1641-1695 monocular; 25-keyframe window, 1217 and
  1310-1330 stereo). The descriptor fix only exposed it, through a sparser graph
- Added (system.correct_loop): when k's part of the graph reaches the loop keyframe only through the new loop edge,
  the whole part is moved with k before LM (exact: the maps share no other measurement). Test
  test_merge_moves_the_whole_disconnected_map: 0 LM steps, poses exact; without the change 6 steps
- Smokes after it (predictions written before): ch16 SM1 PASS (jump ATE 0.40 m; a4 values 16.7 -> 0.40 to 0.43 m,
  covisibility edge counts of the same run), every other ch16 value bit-identical to the descriptor-only version;
  B0 still FAIL (0.59 m). ch17 PASS; p_kf and p_ate unchanged, only timing-dependent replay values moved
- Keyframes (+17 %): only the ratio rule fires (76 of 76 before, 89 of 89 after, frames 0-299). With the overwrite,
  every map descriptor is one frame old, so tracking is frame-to-frame: mean Hamming distance of tracked matches
  24.4 bits, flat with frames since the keyframe. With representative descriptors 30.9 bits, rising 28.6 -> 34.0
  from 1 to 5 frames after the keyframe; the inlier ratio at 3 frames falls 0.74 -> 0.685 and crosses tau = 0.7 a
  frame sooner (3.93 -> 3.36 frames per keyframe)
- B0, proposal (not changed): B0 compares two descriptor policies now. A re-baselined B0 would assert
  that the base configuration with the descriptor update replaced by chapter 12's overwrite equals stereo_vo_ba to
  1e-9 m (measured 2.1e-13 m, b0cause in the review), which still pins every other piece to chapter 12, and report
  the policy's effect (0.59 m, 88 vs 76 keyframes on frames 0-299) as a value, not a criterion
- Same overwrite elsewhere, not fixed: vo.py 249 stereo_vo (ch10, ch11), vo.py 387 mono_vo (ch10), ba.py 481
  stereo_vo_ba (ch12, ch16 B0), dynamic.py 234 rgbd_vo (ch29)
- F1r3, second result (code with merge propagation; registration unchanged): smoke PASS, full PASS, 8 of 8 within
  the bound; every per-gap row and the bound identical to the first result (no loop in its runs joins two
  components). First result kept as data/f1r3_run1.json (smoke/data/f1r3_run1.json)
- Hours: about 2 h more; no commits

## Full runs of 16 and 17 on a9a7953: predictions, written before running (2026-12-21)

- Against the committed results.json (2026-12-20, before the descriptor fix and the merge case). Check results:
  B0 PASS -> FAIL (k_base keyframes about 1420 against 1217, +10 to +25 %; t_err and EuRoC ATE off chapter 12's by
  more than the tolerance). Every other check keeps its result: H1, S1, O1, L1, L2, M2a-c, A1, A2, A4, C1, W1 PASS;
  A3 FAIL (no keyframe is culled in k_full, so no-culling cannot add 10 %); F1r FAIL (its gaps are turns away from
  revisits, the fix acts on descriptors of revisited places). F1 (retired) uncertain: it failed on 1.04 deg against
  1.0, so a small change can flip it either way. SM1 is a smoke-only check and is not in the full run
- Values: H1, S1, O1 (ORB-SLAM3 files), vocabularies, stretches, ground-truth error unchanged to the digit. Every
  KITTI and EuRoC run of the system moves: keyframes +10 to +25 % (k_full about 1450), loop count and frames, ATE and
  t_err within about the run-to-run spread for runs with loops (k_full ATE 1.2 to 2.5 m), larger for k_base/k_noloop
  (no loop to pull them back), covisibility edge counts, A4 rows, ex_loop, ms per frame (load now 1, was 19 to 55)
- Chapter 17: every check keeps PASS. p_kf, p_loops, p_ate, p_terr and the sw_* accuracy and keyframe values move as
  chapter 16's k_full (p_kf = k_full_kf, as committed); stage shares move toward local BA (more keyframes); replay
  drops, latencies and all ms values move with timing and load
- Process cap (rule of this task: at most 4 processes): SLAM_PROCS limits each validate.py's worker pool (default
  unchanged). The pools map independent deterministic jobs and keep order, so only timing values may change;
  checked by rerunning the smoke with the cap against the existing results.smoke.json
- Added before the full run (values only, no check): jobs k_jump and k_jump_noloop (the call site's jump run, frames
  0-199 + 4400-4540, Settings() and loops off) so the text's jump-run numbers come from results.json; predicted equal
  to the smoke's k_full/k_noloop (107 keyframes, 3 loops at 4458, 4493, 4529, ATE 0.40 m; 58.1 m), as a standalone
  run of the same code gave. validate.py also reads data/gapL*.json, f1r2.json, f1r3.json and diag_reloc*.json into
  values (no check)
- diag_reloc.py now writes data/diag_reloc.json and counts raw ORB matches. Known answer: run against slamfoundry at
  4820856 (git archive, PYTHONPATH) it reproduced the recorded counts exactly (overwritten 52, 21, 137, 149; first
  descriptors 107, 96, 200, 179) -> data/diag_reloc_overwrite.json; on a9a7953, 112, 62, 257, 236 as recorded. Raw
  ORB gave 512 and 300 against the docstring's 497 and 272. Cause, by test: the one-to-one matcher depends on which
  image is the query; with frame t as query (2000 features, 50 bits, ratio 0.8) it gives 497 and 272 exactly. The
  script keeps the earlier image as query, as the map matches do

## B0 re-baselined as B0r; predictions added before the full run (2026-12-22)

- `Settings.descriptor_policy`, "representative" (default, a9a7953) or "newest" (the
  pre-a9a7953 overwrite: tracking writes the descriptor, no representative update). Default bit-identical: the 14
  earlier tests of tests/test_system.py pass, and a smoke run of this script on the edited system.py gave every check
  line and every non-timing value equal to the smoke run on a9a7953 (results.smoke.json of 2026-12-21 16:51). Known
  answer for "newest": test_newest_policy_is_the_code_before_a9a7953 runs a9a7953^'s slamfoundry (git archive,
  PYTHONPATH) and this one on KITTI 06 frames 0 to 39: trajectory, map descriptors and keyframe frames equal bit for
  bit; "representative" differs on the same run (the test is not vacuous)
- B0r registered before its first run (docstring): base with "newest" against ba.stereo_vo_ba run in the same script,
  1e-9 m and equal keyframes, KITTI 00 and EuRoC V2_01; full run also chapter 12's 1217 keyframes and 0.049 m.
  Label: re-baselined 2026-12-21; the old B0 asserted equality with ch12's policy, which
  a9a7953 changed by design. B0 stays in validate.py; decisions.json: B0 retired, replaced by B0r
- Smoke with B0r: B0 (smoke) FAIL 0.59 m, keyframes 88 against 76 (representative); B0r (smoke) PASS, 2.1e-13 m KITTI
  (76 and 76 keyframes), 1.3e-15 m EuRoC (11 and 11). Every other check line as before
- Predictions for the full run, in addition to those of 2026-12-21: B0r PASS; k_base_newest 1217 keyframes, ATE
  8.74 m, t_err 1.12 % (the committed k_base, which ran the old policy); e_base_newest 243 keyframes, ATE 0.049 m;
  k_ch12 1217 keyframes; e_ch12 ATE 0.049 m. Policy effect (representative against newest, base configuration):
  KITTI keyframes about +17 % (about 1420), ATE changes, sign not predicted (no loop); EuRoC keyframes up, ATE within a
  few mm. New values: n_jobs 21 (14 KITTI, 7 EuRoC); jump_c1_rows_m above 100 m, jump_c1_frames_m below 3 m.
  No other check changes because of the four added jobs (independent, deterministic; only timing and load values)

## The exercise accepted a wrong propagate (2026-12-22, review)

- `exercise.py` compared only the ATE after the solve. A right-hand correction, its inverse, no correction and moving
  keyframe k alone all gave 1.801 m and "all agree"
- Fix: the propagated poses are compared with a case worked by hand, 90° turn, before the solve. All four wrong versions
  now stop with exit code 1; the reference passes
- Lesson: a test on the output of an iterative solver does not test its starting point. Test each function on its own
  output

## Full run on the representative-descriptor policy (2026-12-22): predictions against outcome

- Held: B0 FAIL and B0r PASS (1.3e-12 m KITTI, 6.7e-15 m EuRoC; 1217 and 243 keyframes), k_base 1423 keyframes (about
  1420 predicted), k_full 1452 keyframes and 1.74 m, A3 and F1r FAIL, every other check PASS, jump runs 0.40 and 58.1 m,
  jump_c1_rows_m 134, jump_c1_frames_m 0.9
- Missed: EuRoC ATE was predicted within a few mm. It moved from 0.050 to 0.030 m (full) and 0.049 to 0.064 m (base).
  EuRoC now closes 2 loops, both real (0.032 m, 0.44 deg). Single runs there spread from 0.030 to 0.128 m, so the
  text no longer ranks configurations on EuRoC
- F1 flipped to PASS (1.04 to 0.63 deg), as the prediction allowed. It stays retired: its bound sits less than a factor
  of two over the tracker's own error. tools/collect_results.py now accepts a retired check that passes, and says so
- Not predicted: k_gaps ATE 79.3 to 3.00 m, with 4 relocalisations counted in the run (0 before). F1r finds none of them within
  its bound at a gap. Where they happen was not looked at

## 2026-12-22 the theta table moved to the closure with the largest correction; identity information tested there

- Confirmed: the table `tbl-sys-theta` printed `sweep_rows[-1]`, closure 21 of 21 at frame 4525, keyframe ATE 1.77 m before and
  1.78 m after. The other rows were computed in the run and not stored, so a rerun is needed to print another one
- Change (`validate.py`, values only): the row with the largest `jump` (how far the loop measurement moves the current
  keyframe; it needs no ground truth); every closure's row goes to `data/a4_closures.json`; the same closure solved with
  rotation weights 100 and 0.01 and with loop weight 100. Known answer, asserted: weights of 1 give the closure's own
  keyframe ATE within 1e-9 m. A4 and every other check unchanged
- Read in ORB-SLAM3's source, `LoopClosing.cc` 1141 to 1164 and `Optimizer.cc` 1573 to 1600: fusion first, then one
  identity edge for every new covisible pair with 100 shared points or more. The text said its loop has one vote; ours has
- Predictions, before the smoke: the largest correction is a first closure, 9 m or so, keyframe ATE falls by metres; the four
  graphs agree there within `a4_dmax`, 0.08 m, because A4 already covers every closure. The rotation weight matters more
  than at the last closure (0.01 m there): I expect 0.1 to 1 m between 0.01 and 100, sign not predicted. Loop weight 100:
  the loop is one of about a hundred edges or more on the cycle, so its share of the disagreement is already small and
  the ATE moves by less than 0.1 m. Every check and every value outside `a4_*` as committed, timings aside
- Outcome (full run, 30 min at load 5 to 23; smoke before it: every check as before). Every check and every value outside `a4_*`
  is as committed, timings aside. The identity weights reproduce the closure within 1e-9 m
- The largest correction is closure 19, frame 4457, 9.58 m, the first on the fourth revisit stretch and not the first of the
  run as I had written. Keyframe ATE 2.79 m before; after it 1.81 (tree), 1.80 (200), 1.76 (100), 1.75 (50), 1.78 m (15).
  Four of 21 closures correct more than 1 m. A4's conclusion holds where it is tested: the spread is 0.07 m against a gain of 1 m
- Weights at that closure: rotation x 100 gives 1.77 m, x 0.01 gives 2.43 m, loops x 100 gives 1.76 m, identity 1.76 m. Held:
  0.1 to 1 m over the rotation range, less than 0.1 m for the loop weight. The effect is one-sided

## 2026-12-25 A long loop was closed only part of the way (library fault)

- `KeyframeSLAM.close` ran 20 iterations of the pose graph and applied the result without looking at `converged`. On simulated drift over the first lap of KITTI 00
  (1481 keyframes, 3.6 km) a gap of 0.7 % of the path left 8.2 to 10.2 m of error where the minimum has 0.8 to 1.1 m, and a gap of 1.7 % left 31 to 33 m
- This was already seen here, in the entry of A4 (30.78 m at one loop, gone with 200 iterations) and in SM1 ("eg_iters = 20 too few after a 119 m jump"). Both were filed under the
  iteration count, and the merge propagation made SM1 pass without the cause being known
- Cause, by test: the starting damping. The softest direction of that graph has a stiffness of 2e-10 of the diagonal; from 1e-3, falling at most threefold per
  step, about 14 of the 20 iterations pass before it can move. From 1e-12 all nine graphs converge in 3 or 4 iterations and agree with GTSAM within 2e-5 m.
  ORB-SLAM3 sets 1e-16 here (Optimizer.cc line 1514); its 20 iterations had been copied without it
- First repair 1e-9: H1 then missed its bound, 2e-9 m against 1e-9. Test over five dampings: the error of the first step is proportional to the damping (2e-12 m from 1e-12). Bound unchanged
- Safety, on 160 simulated loops with rotation gaps of 10 to 170 deg (a script run once, not kept here): from 1e-12 the final cost is never above that from 1e-3 with 500 iterations, and below it on 40
- Two references were wrong before they were right: 500 iterations from 1e-3 ended in another minimum, 97 m away, and GTSAM with its default absolute tolerance
  (1e-5, half the cost of these graphs) stopped 14 cm short
- `loop_damping.py` keeps the measurement; the event of every closure now holds `converged`, and the log says when it is false

## 2026-12-25 Full run with the new start damping: F1 failed, and one sentence of the chapter was wrong

- Full run (load 30 to 58): no other check changed its outcome. ATE 1.74 to 1.94 m, below the 1 m this chapter can resolve. F1 (retired) went from 0.15 m and 0.63 deg to 0.41 m
  and 1.51 deg, a FAIL
- Test (`damping_effects.py`, criterion written first): the same gap from five start frames with both dampings. It reproduces both recorded runs at start 0. The groups
  overlap: 0.49 to 1.49 deg before and 0.49 to 1.51 deg after, one FAIL of five in each, all ten relocalised. F1 measures the start frame, not the solver
- Own error on the way: the first version of that test ended at frame 3561. It gave neither recorded number, because the four loops closed between there and frame 3699 still
  move both ends of the gap. The known answers caught it; without them the overlap would have been accepted for the wrong quantity
- Wrong since 23 December: "trusting the rotations a hundred times less costs more than half a metre" (2.43 m against 1.76 m). The solve behind it had not converged. The same
  script: 2.48 m after 20 iterations from 1e-3, 1.85 m after 500 and after 20 from 1e-12, against 1.95 m with identity weights. Text corrected
- One closure still ends unconverged after 20 iterations: the run without relocalisation, from a jump of 261 m. The event and the log now say so
- Run once more the same morning on a quiet machine: every check and every value is the same, only the times differ (138 ms per frame against 354 ms, 11.8 min against 47 min). The chapter shows these times

## 2026-12-25 The ablation from eight start frames, and one run that went wrong

- Why: chapter 17's sweep showed the same day that one run per setting cannot carry the word "resolved"
- `ablation_starts.py`, rule written before the run, four known answers reproduced. Local BA +0.23 points (one run said +0.38), loop closing +5.58 m (+6.15), culling
  -0.08 m and -0.04 points. The three verdicts stand
- Without culling, start 5: 7.05 m against 1.64 to 1.88 m. Traced to one closure (frame 2481 to 410) by the ATE after every closure. Loop error against the ground truth 1.92 m and
  0.46 deg, 54 inliers, 18.5 m between the views
- First suspicion refuted: that closure and the next one ended unconverged at 20 iterations. Finished, the first gives the same map (2.33 m, 36 iterations)
- `loop_weight.py`: a tenth of the information on that loop gives 1.35 m, a hundredth 1.22 m, against 1.18 m before the closure. The equal weight bends the map
- A draft of the text said that no other run closes this loop. Recording the closures of all 16 runs with and without culling refuted it: starts 0 and 1 without culling close it too,
  0.70 and 0.72 m off, without harm. The full system closed 167 loops in eight runs, none between frames more than 8 m apart
- Status: open. The weights of the graph's edges are the candidate

## 2026-12-25 The rotations in the loop correction get the weight of the scene's depth

- Follows the open entry above. Hypothesis: with identity information a turn is nearly free, so loops that disagree turn the map. First on recorded closures, rule written before: of 532
  closures, 27 raised the ATE by more than 0.5 m, together by 53.5 m. Rotations weighted by 15 m: 7 and 3.7 m, no new one, at most 7 iterations. 10 and 20 m give the same picture
- Finishing the 13 solves that had stopped at 20 iterations moved the ATE by more than 0.1 m in two cases only. The cap was not the cause
- `Settings.eg_depth`: the median depth of the map, or 1 for the old weights. `loop_units.py`, 68 full runs, two known answers reproduced: all seven KITTI settings improve, full system 1.89 to 1.66 m
  (medians of 8), 500 features 7.17 to 4.56 m. **EuRoC failed the rule** with one run per flight (MH_03 +12 mm, V2_01 +9 mm, limit 5 mm). Eight starts per flight, same limits: all five pass
- One of those runs, MH_03 from frame 6, ended at 282 mm. Cause: a wrong loop (1402 to 525, 1.30 m, 6.6 deg, 63 inliers). Either weight gives 211 to 212 mm on that graph
- `Settings.loop_agree`: verifications of one loop must agree within a tenth of the depth, chosen on MH_03 alone. 96 runs: MH_03 from frame 6 46 mm, KITTI unchanged to the last bit.
  **One limit failed**: median of V2_02 +5.6 mm, limit 5.5. One run of eight, a pose 218 mm off refused at frame 906, the loop closed at 1064. All refused pairs in the changed runs but one held a pose at least 0.18 m off.
  The option is on by default all the same, a decision and not a pass: 0.1 mm over the limit on one flight, against a map bent by 24 cm on another
- Full run of this chapter: KITTI ATE 1.94 to 1.52 m, F1 passes (0.24 m, 0.61 deg), F1r, B0 and A3 fail as before. The smoke failures B0 and F1r are the same with the code of before
- With the default on, the full run again: KITTI unchanged, EuRoC V2_01 of the full system 38 to 27 mm, the same three checks fail (B0, A3, F1r)
- The sentence of the chapter that none of the weights matters came from one closure of the healthy system

## 2026-12-28 A map in several pieces says so, and the lab scores what was placed

- `KeyframeSLAM` gives one piece of a map, NaN for the frames of the others, and a warning. Before, two pieces that no loop had joined came out as one trajectory. A new piece starts after five lost frames, not one
- The lab had counted on the old behaviour in five places. A run with several pieces, and the jump runs, are now scored on the frames that hold a measured pose of the piece given out
- SM1 changed, rule written before the run: the jump run closes a loop, ATE below 3 m on the placed frames, one piece; without loop closing two pieces. It had asked for an ATE above 20 m
  without loop closing, a number that no longer exists. W1 lets the message about pieces pass, and fails if a run in several pieces does not give it
- Smoke: SM1 (0.43 m, one piece; two without loop closing) and W1 pass. B0 and F1r (smoke) fail as they did before the change. F1r: the gap's two sides end in pieces that nothing joined, so its error is NaN, which passes no bound
- Full run: every check passes or fails as before (B0, A3, F1r fail). KITTI and EuRoC errors of the full system and the ablations are the same. EuRoC runs have 109 keyframes fewer, one for each lost frame, which no longer becomes one
- F1r fails by more: worst excess 57 deg instead of 2.9, and frames relocalised in the gap run 0 instead of 2. Looked like a loss, so traced (125 frames around each of the four gaps, both versions, every query of the
  recogniser): no version finds the old map at any gap. The old ones, two frames after 2981 and two after 2115, matched keyframe 26 or 27, the first ones of the new piece, just started and lost again. The angle is the predicted pose
  of the first lost frame, which was a keyframe before and moved with the map when a later loop joined the pieces
