# Chapter 17 ledger

One entry per failed check or finding. Hours
are wall-clock.

## 2026-12-25 One run per setting could not answer the question of the sweep

- Found when the chapter ran again on a quiet machine: 1000 features went from "+2.30 m, resolved" to "+0.53 m, unresolved". Three full runs with small changes of the
  program between them had 2.70, 4.04 and 2.47 m
- Cause: the resolution floor came from two runs of the base system. A weakened system scatters more: from eight start frames the base gives 1.79 to 2.20 m, 1000
  features 2.41 to 3.99 m, 500 features 4.11 to 19.14 m
- Test (`diag_sweep.py`, rule written before the run, six known answers reproduced): medians and an exact rank-sum test. 1000 features +0.87 m and +0.26 points,
  500 features +5.27 m and +1.21 points, ratio 0.5 +0.83 m and +0.29 points, all resolved; window 3 +0.02 m and 0.00 points, not resolved
- Changed: the table and the text of the sweep. 500 features was the only setting said to meet the budget; 1000 features does too, at 92.8 ms against the limit of 100 ms on a quiet
  machine (114.6 ms on 23 December), so with little margin
- The window of 5 left the table, because it was timed and not run from eight starts
- D3 passed in this run (0.64 m placed correctly, 30.6 m read one per frame), after failing on 23 December. Which frames are dropped decides it (`diag_spread.py`)

## 2026-12-22 review: text corrections (no code, check or result changed)

- "The second condition is what a keep-last queue of depth 1 needs": it is sufficient, not necessary.
  `profile.simulate_queue` with a 100 ms period, 50 ms frames and one frame of 190 ms drops nothing; with that frame at
  210 ms it drops one. The text now says two periods for an isolated slow frame
- "Below 1 latency stays bounded": utilisation below 1 stops the growth; it gives no bound on a run of slow frames
- The Handbook's 30 times on a graph processor is for small problems (PDF page 557); "a bundle adjustment" said more

## Smoke finding 1: the batch slows a configuration by 1.66 (design change before the full run)

- Found: first smoke run, 2026-12-19, which passed every check. The sweep ran its seven configurations in parallel
  processes (one BLAS and OpenCV thread each, 32 cores, load average 4.9 when it started and 7.9 at its end); the
  base configuration took 106.6 ms per frame there and 64.4 ms in the profile run alone over the same 200 frames
- Test that separated the causes: none beyond the ratio itself; the second smoke run, with the same batch, gave a
  ratio of 1.02, so the slowdown depends on what else the machine runs at the time
- Change: the budget is judged on times measured alone, one configuration at a time, on frames 0 to 599; the batch
  gives only accuracy. The virtual-time runs moved out of the batch; the replays went from 1000 to 600 frames to keep
  the run near 20 min. No check or threshold changed. Recorded in validate.py's docstring
- Hours: 0.1. Detectable at: writing the sweep, by timing one configuration alone and in a batch first
- Status: open

## Smoke finding 2: the queue model's prediction from the profile missed the replay's drops

- Found: first smoke run. From the profile's service times the model predicted 4 drops at KITTI's rate over frames 0
  to 149; the real replay dropped 13
- Test that found the cause: check D2, the same model fed the replay's own send and service times, reproduced the 13
  dropped frames exactly (0 frames differ). The replay's mean service time was 75.8 ms against 64.4 ms in the profile
- Cause: the service times, not the queue rule. Why they changed (the load average rose from 1.5 to 4.1; the replay
  also reads images in a second thread of the same process) was not separated by a test
- Full run: the direction reversed (prediction 95 drops at speed 1 from the profile at load up to 12, replay 30 at load 6.7); D2 again reproduced the replay's drops exactly from its own times
- Status: open (a finding; the chapter shows it in the replay section)

## Cut: two real threads for tracking and local mapping

- The `ThreadedSLAM` class left by the earlier attempt ran chapter 16's system in two Python threads sharing the map
  under one lock, swapping the tracker's fields in and out around the mapper's work. A scratch probe on KITTI 00 frames
  0 to 59 ran without error (ATE 0.45 m against 0.41 m sequential, 7 keyframes against 18), but no test could
  separate the staleness that threads cause from a race in the field swapping, and its keyframes depended on thread
  timing. It was replaced by `TwoThreadModel`, a deterministic virtual-time model whose schedule has an exact check
  (T1). Hours: 0.2
- Status: open

## D3: dropped frames are silent (full run)

- Found: full run, 2026-12-19. At speed 3 (KITTI 00 frames 0 to 599, keep-last depth 1) 197 of 600 frames (32.8 %)
  were dropped. D3 asked the ATE of the poses read one per frame to be at least 5 times the ATE with the poses placed
  at their own frames; it was 37.2 m against 16.94 m (2.2 times). The run of the same frames with nothing dropped had
  0.99 m. FAIL. The smoke run did not evaluate D3 (declared full-run only)
- First stated cause, now corrected: "gaps of several frames break the constant-velocity prediction, tracking is lost
  and relocalised", read as a property of the gaps. The fixed-gap test behind it (keep 2g, drop g; ATE 1.66, 3.82,
  5.37 m for g = 1, 3, 8) is reproduced exactly by `diag_d3.py --no-index`, but its largest ATE, 5.4 m, does not reach
  the replay's 16.9 m, and it did not separate the prediction from the gap. The premise of D3 was not wrong; the
  tracker had a defect
- Test that found the cause (`diag_gap.py`, KITTI 00 frames 0 to 299, blocks of 10 frames then g - 1 skipped). Expected
  relation, written before running: the velocity was stored per call of `step()`, which received no frame index, so
  after a gap of g frames the prediction is one frame of motion and its translation error is (g - 1) d, d the ground
  truth's distance per frame. Measured median error / median (g - 1) d: 0.787 / 0.779 m (g = 2), 2.281 / 2.378 m
  (g = 4), 5.481 / 5.547 m (g = 8), ratios 1.01, 0.96, 0.99; ATE 0.69, 2.37, 5.62 m against 0.49 m with no gap
- Cause: `KeyframeSLAM.step()` predicted with the last per-call motion whatever the number of frames elapsed, and
  `profile.run_realtime` did not pass which frame it delivered
- Fix: `step(imL, imR, k)` takes the frame index; the last motion, which spanned v_gap frames, is raised on SE(3) to
  the power (k - k_last) / v_gap (`lie.exp_se3` of the scaled `lie.log_se3`). When the gap equals v_gap, as in every
  run without drops, the stored motion is used unchanged, so chapter 16 is bit-identical: unit test
  `test_prediction_without_gaps_is_bit_identical` (fails if the power path is forced), the old and new code on KITTI 00
  frames 0 to 199 then 4400 to 4540 (two loops, one loss) give array-equal trajectories, chapter 16's smoke run gives
  every accuracy value of results.smoke.json unchanged (only timings differ), and its exercise agrees. The frame index
  is used, not the timestamp: KITTI's stamps jitter by about 1 %, which would have changed every prediction of
  chapter 16. `run_realtime` and `TwoThreadModel.step` pass the index
- After the fix: `diag_gap.py` median error / (g - 1) d 0.08, 0.07, 0.11 for g = 2, 4, 8 (criterion below 0.25 for
  g = 4, 8: pass); `diag_d3.py` ATE 0.65, 1.31, 0.69 m for g = 1, 3, 8 (before 1.66, 3.82, 5.37). Losses that remain
  are not the prediction's: with the ground-truth motion handed to the tracker (`diag_gap.py --oracle`), frame 208
  after a 4-frame gap and frame 204 after an 8-frame gap are still lost (6 and 0 matches)
- Full run 1 after the fix, 2026-12-20, load average 49 to 86 at its start from other jobs: the speed-3 replay's mean
  service time was 232.6 ms (46.8 ms on 12-19), 85.0 % of frames dropped with gaps of up to 30; D3 FAIL (64.2 m
  against 31.92 m), P1 FAIL (median 33.1 us). The load, not the fix: run alone at load 4 to 10, the same replay gave
  ATE 1.08 and 0.51 m (new code) and 5.57 and 1.06 m (old code), all with gaps of at most 8
- Full run 2, load average 3 to 7 at the replays: 126 of 600 frames dropped (21.0 %), ATE read per frame 27.3 m,
  with sequence numbers 1.20 m (22.8 times): D3 PASS. The criterion is unchanged
- Hours: 4.5 (most of it waiting for load from other jobs). Detectable at: chapter 16's `step()`, whose velocity had
  no unit of time; a gap-length run before the replay would have shown it
- Status: open

## Smoke and full runs after the D3 fix: P1 and T1 under another job's load

- Found: 2026-12-20. Two smoke runs after the fix, at load averages 175 to 325 and 71 to 99 from other jobs: P1 failed
  both (outer - wall median 41.7 and 50.2 us against 20), T1 failed the second (mapping x4: latency 49.50 s against the
  bound 40.65 s; mean mapping time 7.7 s per keyframe against 0.55 s in the passing full run). The first full run after
  the fix (load 49 to 86 at its start) failed P1 (33.1 us) and D3 (see D3)
- Test for P1 (scratch p1_ab.py): the profiler's outer - wall on frames 0 to 79 with the code before and after the fix,
  side by side at load 187 to 192: medians 54.6 and 54.4 us, so the excess is the load, not the change. P1 passed at
  load 7 in full run 2 (12.6 us) and in the smoke run at load 4
- Test for T1 (scratch t1_ab.py): mapping x4 on frames 0 to 149, old and new code, five runs at load 37 to 45; no
  keyframe was ever pushed past the queue bound and no run exceeded the bound, so the failure was not reproduced. The
  bound can only be exceeded by a keyframe forced while the queue is full (the first frame or a lost frame); that this
  happened in the failing run is a candidate, not a tested cause. T1 passed in full run 2 and in the last smoke run
- Hours: 1.5 (waiting for the load). Status: open (T1's cause in the loaded smoke run not isolated)

## Finding: chapter 16's 271 ms per frame against this chapter's 102 ms, cause not isolated

- Chapter 16 ran 13 configurations at once without limiting BLAS threads; this chapter ran one process with one
  thread per library. The separating test (scratch blas.py, KITTI 00 frames 0 to 199 alone, twice per setting, load
  average 15 to 19) gave 194 and 82 ms per frame with one BLAS thread and 130 and 89 ms with the default 32. The spread
  between repeats exceeded the difference between settings, so the cause is not isolated on this machine at that load
- Status: open

## Finding: the full run took 31 min against a target of about 20

- The machine's load average rose from 4.7 to 12 during the profile (9 min alone) and reached 18 during the parallel
  accuracy runs, from jobs outside this lab. Every timing in results.json is stored with its load average (`loads`)
- Update 2026-12-20: the full run at load 3 to 7 took 20.6 min
- Status: open

## Own error: D3's premise was set without measuring the effect of gap length

- The answerability rule asks for the expected effect against the instrument before a check is built. D3 assumed the
  tracker bridges the gaps a keep-last queue makes; chapter 16's ledger already held the evidence that it may not.
  Spent on it: the full run's replays (about 2.5 min of compute) and 0.3 h of diagnosis; no commits. Earliest
  detectable: before the first smoke run
- Correction, 2026-12-20: the entry above blamed D3's premise; the cause was a defect in the tracker's prediction
  (see D3), and with it fixed D3 passes with its criterion as written. The earlier diagnosis attributed a failure to
  the check without a test that isolated the prediction, which is the error this correction records
- Status: open

## Full run after the descriptor fix (2026-12-22)

- Every check passes, as predicted. Keyframes 1243 to 1452, loops 18 to 21, ATE 1.77 to 1.74 m
- The keyframe ratio 0.5 no longer has a resolved accuracy cost (+2.98 to +0.65 m); 1000 features now has one (+0.93 to
  +2.30 m). Text corrected
- The machine was shared: load 4.4 at the start, 23 in the sparsity timing. The accuracy values do not depend on that.
  Every time in this chapter has to be measured again on an idle machine

## 2026-12-22 the budget's second condition: what a keep-last queue needs (text; one added value; no check changed)

- Confirmed. In the last full run 1449 of 4541 frames exceed one period and 360 exceed two, so the condition counts four
  times the frames that can cost a drop on their own. On frames 0 to 599 of `data/queue.json`: 162 over one period, 58
  over two, 59 dropped by the model at depth 1
- Derived and tested: with depth d a frame is dropped if and only if some frame, in an unbounded queue, finishes after the
  (d + 1)-th arrival behind it (`tests/test_profile.py`, 1000 random queues, both outcomes seen). Lone slow frames may take two
  periods; 1.6 periods twice in a row may not
- The budget was registered before the runs and stays; so does "only 500 features meets it". `validate.py` now stores the
  model's drops and the frames over two periods of each configuration (`sw_*_drop`, `sw_*_over2`), as values. Not rerun in
  full: the machine was at load 40 to 56 and this chapter's times are waiting for an idle machine anyway
- Smoke (5 min, load 12 to 26): PASS on every check; the new counts are there for all six timed configurations. The full run waits for
  an idle machine, with the rest of this chapter's times

## 2026-12-23 D3 fails on an idle machine: one replay is one draw (diagnosis; registered before the paired test)

- Full run at load 2: 25.7 % dropped, ATE 8.13 m with sequence numbers against 29.7 m without, ratio 3.7: D3 FAIL. It passed on 2026-12-22 with 0.79 m.
- `diag_spread.py`, the same queue in virtual time with the processing time scaled by 0.70 to 1.30: nothing dropped gives 0.85 m (the stored value). With
  drops, 16 runs give 0.97 to 19.4 m, median 9.5 m, 11 of them above 6 m. All runs with one loss are below 2 m; the bad ones lose tracking two
  or three times in a row in the turn at frames 202 to 217. So D3's pass of 2026-12-22 was one favourable draw, and "D3 passes" said nothing general.
- Suspected cause: after a loss or a relocalisation `KeyframeSLAM.step` sets the velocity to zero, so the next frame is predicted as if the car stood still.
- Test, paired: the 16 recorded drop patterns replayed exactly, velocity reset (now) against kept (`Settings.keep_velocity`), on frames 0 to 599 and on two stretches
  not looked at, from 600 and from 1200. Rule, fixed now: "kept" becomes the default if on 0 to 599 its median ATE is below 2 m and at least 12 of 16 patterns
  improve, and on the other two stretches together no more patterns get worse by over 0.5 m than get better by over 0.5 m. Without drops the two must agree wherever no frame is
  lost. Otherwise the default stays and the cause remains open.
- D3's criterion is not changed.

Result (2026-12-23, `data/velocity.json`; the smoke run repeated the recorded 0.97 m exactly and the two versions agree without drops).

| frames | median ATE, reset | median ATE, kept | improved | better by > 0.5 m | worse by > 0.5 m |
|---|---:|---:|---:|---:|---:|
| 0 to 599 | 9.53 m | 2.86 m | 11 of 16 | 11 | 1 |
| 600 to 1199 | 1.36 m | 1.25 m | 11 of 16 | 4 | 0 |
| 1200 to 1799 | 2.19 m | 1.73 m | 12 of 16 | 5 | 0 |

- The rule is not met (median 2.86 m, not below 2 m; 11 improve, not 12), so the default stays. The unseen stretches meet their part.
- The frames lost in the turn are the same with both: the reset makes a loss cost more and does not cause it. Why the first frame after a gap is lost in the turn is open.
- D3 stays FAIL and open. The rest of the full run: idle machine, 22 min, mean 74.3 ms per frame; at speed 1 one frame is dropped (33 on the loaded run).

## 2026-12-25 1000 features do not meet the budget reliably, and D3 follows the draw again

- Two full runs on a quiet machine after the change of the loop correction (chapter 16): 99th percentile of 1000 features 105.8 and 116.7 ms, limit 100. Earlier runs gave 114.6 and 92.8 ms. The text had
  called this setting the choice after the one run that passed. It now says that the setting lies on the limit
- D3 failed in the first of them (155 frames dropped, 6.28 m placed correctly) and passed in the second (143 dropped, 1.16 m). Between the two only `loop_agree` changed, and no other result on KITTI 00 moved. One replay is one
  draw, as found on 23 December. The criterion is unchanged

## 2026-12-28 Pieces of map after a loss: the small ATE is the choice of frames

- `KeyframeSLAM` now gives up lost frames and starts a new piece after five. On the recorded drop patterns the median ATE fell from 9.53 to 0.39 m on frames 0 to 599, with 54 % of the frames given out
- Rule written before the paired run (`diag_pieces.py`): if the old version is within 1.25 times on the same frames, the gain is only the choice of frames. It is: 0.39 against 0.39 m, 0.51 against 0.53, 0.88 against 0.99
- The first run of the comparison loaded the new version twice, because `diag_spread.py` puts its own tree first in the path. The script now stops when the wrong one is loaded
- Known answer: 47 of 51 old runs gave the stored ATE of 23 December, four in 600 to 1199 did not, by up to 0.63 m. Not the loop correction (no loop closes in them) and not the card (the same without it): the compiled kernels. With
  `SLAMFOUNDRY_NATIVE=0` all four agree to the last digit shown. After a loss, rounding decides
- Motion over 10 tracked frames off by more than 1 m: 3.8, 0.5 and 2.4 % of the pairs before, 0.3, 0.0 and 0.7 % within a piece now
- The replays and timings of the chapter's lab (D3 among them) are from before the change and were not run again: they need an idle machine
