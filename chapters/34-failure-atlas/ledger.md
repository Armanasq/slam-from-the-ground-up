# Chapter 34 ledger

One entry per failed check: what failed, the test that found the cause, status. Checks were written in
`validate.py` on 2026-12-19 before the first run and have not been changed since. Scratch tests named here are in
`scratch/ch34-tests/` (t1.py to t3.py) and are summarised so they can be redone.

## Smoke run 1 (10 s segments), 2026-12-19

Passed: H1, H2, R1 (26.18 mm against chapter 20's 26.2 mm), R2 (45.03 mm against chapter 21's 45.0 mm), P1, P2, P3,
P4, P6, P7, B1 (33 of 48), D2. Failed: P5, P8, P9, A1, D1. No warnings were raised by the runs.

### P5 one true loop in four exceeded the chi^2 bound (smoke)

Symptom: 1 of 4 true loops above the 99 % bound (chi^2 27.3; another at 16.6, just under 16.81).
Test (t1.py): the drift of the window between the two loop keyframes, against ground truth, compared with what the
odometry noise model of the loop stage predicts (per-keyframe RMS from `faults.odo_sigma`, accumulated as white
noise). Loop 15 to 90 on segment 320: 90.9 mm and 115.8 mrad of drift against 16.1 mm and 19.9 mrad predicted; the
loops under the bound drifted 11 to 22 mm, close to the prediction.
Cause: the window's error is correlated from keyframe to keyframe (it follows the bias and tilt estimates, which
converge over the first seconds of a segment: b_a errors of up to 0.31 m/s^2 at keyframe 20, t2.py), so a white-noise
model fitted to one-step errors understates the drift over 75 keyframes by a factor of five. Open.

### P8 a 4 % focal-length error raised the IMU chi^2 by less than 1.5 times on one segment (smoke)

Symptom: ratios 1.17, 2.38, 1.83 on segments 0, 320, 640.
Test: the ratio against the segment's mean rotation rate, and the per-keyframe chi^2 increase against |w|^2.
Segment 0 (the hover at the start of V2_01) turns at 0.092 rad/s against 0.289 and 0.383 for the other two; the
increase correlates with |w|^2 at 0.54 and 0.68 on two segments and -0.18 on the third.
Cause, in part: a wrong focal length scales the rotation the camera reports (eq-atlas-focal), so its conflict with
the gyro grows with the rate, and a hovering segment barely shows it. The third segment's correlation is not
explained. Open.

### P9 a k1 error of 0.02 raised the radial residual ratio by at most 1.47 times (smoke)

Symptom: ratios 1.47, 1.15, 1.10; the prediction assumed that the injected displacement (8 px at the corner) stays in
the residual.
Test (t3.py, segment 160, 10 840 observations): regression of each observation's residual on the displacement
injected into it: slope 0.10. On the displacement relative to the track's mean displacement: slope 0.20.
Cause: the window absorbs about 90 % of a radial error. Landmarks average the displacement of their own track, and
the poses take part of the rest, so only the variation of the displacement along a track (median 0.45 px) can show.
Open: the prediction was wrong, not the code.

### A1 two faults not answerable on their ladders (smoke)

Symptom: bias_step crossed its threshold on 0, 0, 1 of 6 segments at 0.1, 0.2, 0.4 m/s^2; intrinsics on 0, 2, 4.
Test (t1.py, t2.py): the clean runs' ba_step is 0.15 to 0.88 m/s^2, because b_a starts at zero and converges over
the first seconds (error at keyframe 20 up to 0.31 m/s^2, at the end at most 0.08). The threshold (1.25 times the
largest clean value) is 1.1 m/s^2, above most of the injected steps. Intrinsics: P8 and P9.
Cause: on 10 s segments the bias estimate's own settling is as large as the step; the signature is below the clean
spread. Open (the full run decides at 30 s).

### D1 the free scale under constant velocity did not come out loose relative to the figure eight (smoke)

Symptom: median |s - 1| 1.000 at constant velocity against 0.432 for the figure eight (5 times was predicted).
Test (t2.py): the same simulations with the vision positions' noise at 0, 1 mm and 1 cm. Figure eight: |s - 1| 0.002,
0.006, 0.43 (s near 0.57 at 1 cm). Constant velocity: 0.43 without noise, then s = 0.00 at 1 mm and 1 cm.
Cause: noise in the regressor shrinks the least-squares scale towards zero (errors in variables). At 1 cm over 2 s
even the figure eight is biased by 43 %, and at constant velocity the scale collapses to zero rather than wandering.
The check's assumption that 1 cm leaves the figure eight well determined was wrong. Open.

## Full run (30 s segments), 2026-12-19

Passed: H1, H2, R1 (42.36 mm against 42.4 mm), R2 (62.26 mm against 62.3 mm), P1 (3.43 ms for 10 ms, 6.86 ms for
20 ms), P2 (0.86 ms), P3, P4, P6, P7, P8 (ratios 1.69, 1.98, 1.71; the smoke run's P8 failure did not recur at
30 s), D2. Failed: P5, P9, A1, B1, D1. No warnings in any of the 182 runs. 8.8 minutes on 30 processes.

### P5 true loops above the bound: 3 of 20 (full run)

Symptom: 15 % of true loops above the 99 % bound (median chi^2 2.98, so most are below); false loops of 0.3 m above
it on 5 of 6 segments.
Test: the smoke run's (drift between the loop's ends against the white-noise prediction), which found the drift up
to five times the model; on the held-out V2_02 the same rule gives 1 of 20 (t4.py).
Cause: as in the smoke entry, correlated drift. The loop stage's noise model is one-step RMS and has no term for
correlation. Open.

### P9 radial ratio rose 1.15 to 1.39 times for k1 off by 0.02 (full run)

Same cause as the smoke entry (t3.py): the window absorbs about 90 % of a radial displacement. Open.

### A1 the bias step is not answerable on its ladder (full run)

Symptom: ba_step crossed the threshold on 0 of 6 segments at 0.1, 0.2 and 0.4 m/s^2. Intrinsics crossed on 4, 4, 6
and the false loop on 3, 5, 6, so their m* are the largest and the middle ladder steps.
Test: the smoke run's (t2.py): clean b_a errors at keyframe 20 up to 0.31 m/s^2, converging to below 0.08; the
clean ba_step spans 0.14 to 0.88 m/s^2 (results.json thresholds: 1.105).
Cause: the bias estimate's own settling after the initialisation is larger than a 0.4 m/s^2 step, so this feature
cannot see the step on 30 s segments. The held-out runs used 0.4 to 0.8 m/s^2. Open.

### B1 blind diagnosis 21 of 48 held-out runs (44 %), predicted at least 50 % (full run)

Symptom: the time-offset, intrinsics, bias-step and moving-object runs were diagnosed as a false loop on 4, 5, 5 and
5 of 6 segments; 4 of 6 clean V2_02 runs were diagnosed as intrinsics. Texture, dropped stream and false loop: 6 of 6
each.
Test 1 (t5.py): rebuild the held-out configurations and count, in each faulted run, the true loops (no false loop
injected) above the chi^2 bound. Time offset 4 of 6 runs, intrinsics 5 of 6, bias step 5 of 6, moving object 5 of 6.
Each of those faults adds drift (held-out ATE 50 to 409 mm against 42 mm clean, one moving-object run diverged to
23 m), and the drift makes correct loops disagree with the odometry. The false-loop rule sits third in the order, so
it claims those runs.
Test 2 (t4.py): the clean V2_02 runs' radial ratio differs from the V2_01 reference by 0.24 to 0.37 on four of six
segments, against a threshold of 0.049 set on V2_01; the intrinsics rule fires on them.
Cause: the loop test detects disagreement between loop and odometry, which any drift fault produces, not a wrong
loop; and the radial feature's clean level depends on the sequence. Open.

### D1 the same failure as in the smoke run (the simulation does not depend on segment length). Open.

## Owner's ruling of 2026-12-20

P9, A1 and D1 retired, replaced by P9r, A1r and D1r, written in `validate.py` (docstring and code) before any of
their held-out runs or simulations existed. P5 and B1 get no ruling and stay open (real limits of the method).

- P9r: the radial ratio under a k1 error predicted from the along-track variation of the injected displacement, one
  absorption factor b fitted on the nine training k1 runs, bound 3 x the training RMS of log(ratio), held out on six
  new V2_02 runs at k1 0.02
- A1r: the bias step's feature taken as faulted minus clean b_a on the same segment, bound 0.5 m (P6's derivation),
  held out on 18 new V2_02 runs (three steps x six segments)
- D1r: the Fisher information of the scale in eq-align at the true camera positions (no errors-in-variables),
  constant velocity at most 1/25 of the figure eight, seeds 10 to 19
- Smoke (10 s segments): P9r, A1r, D1r pass, no warnings. P9r's smoke shows its weakness: its bound (0.32 in log
  ratio) is wide enough that "no change" (b = 0) would also have passed, so on 10 s segments it cannot see the fault.
  It was registered as written and is not changed

### Full run after the ruling (30 s segments), 2026-12-20

The other 18 checks give the same results as on 2026-12-19 (the runs are cached and deterministic). No warnings.
- P9r passes: b = 0.41 (the window leaves 41 % of the along-track variation in the residual), bound 0.136 in
  log(ratio); held-out deviations 0.014 to 0.084. "No change" would have deviated by 0.17 to 0.24, so at 30 s the
  check can see the fault, unlike in the smoke run
- A1r passes: 6 of 6 held-out segments at every step (0.1, 0.2 and 0.4 m/s^2; medians 0.08, 0.17, 0.34). The same
  feature reaches up to 1.26 (median 0.10) on the training runs of the five faults that leave the accelerometer
  alone, so it shows the step when the clean run is known but does not by itself separate a bias step from them;
  a blind diagnosis has no clean run, which is why B1 still cannot name the bias step
- D1r passes: the relative Fisher information of the scale is 6.3e-7 at constant velocity against 7.5e-3 for the
  figure eight (ratio 8.4e-5, the bound 4e-2). What is left at constant velocity comes from the lever arm between
  camera and IMU, which rotates with the body

## 2026-12-20 rerun after the slamkit IMU hold and marginalisation fixes (chapter 20's ledger): P2 and P9r FAIL

- Code changed here, no threshold or criterion: (1) `validate.py` preintegrates `sim.gyro[a:b + 1]` (two sites, D1r
  and the D1 ladder): `preint.preintegrate` now takes both keyframe stamps, n + 1 samples for n intervals.
  (2) `slamkit/faults.py::_key`: the run cache was keyed on this module's source only, so the first smoke after the
  fix reused runs made before it (R1 FAIL: 26.18 mm against chapter 20's new 18.8 mm). The key now also hashes the
  slamkit modules faults imports and vio's own (vio, preint, imu, calib, lie, datasets, graph, opt, repro, vo, pose).
  Second smoke: R1 18.81 against 18.8 mm, R2 28.23 against 28.2 mm (PASS).
- Smoke (load 34.8) and full (load 18.0, 10.8 min), full before -> after:
  - P2 median clean offset 0.86 -> -0.12 ms (range -0.19 to 0.04), PASS -> FAIL against [0.7, 2.9]. Cause: P2
    predicted chapter 21's 2.4 ms half-sample lag of the IMU integration, which the fix removed (chapter 21 C1 is now
    -0.01 ms; the same configurations gave 0.89 ms in the smoke from the runs cached before the fix and 0.17 ms after
    it). P2 stays FAIL as registered; the owner rules.
  - P9r b 0.41 -> 0.39, bound 0.136 -> 0.140, |log(meas / pred)| largest 0.084 -> 0.570 (0.140, 0.278, 0.570, 0.147,
    0.095, 0.054), PASS -> FAIL; b = 0 would still fail. Smoke also FAIL (third segment 0.935 against 0.269). Cause
    test `p9r_cause.py` (smoke's third V2_02 segment, same centred IMU hold, marginalisation A/B): exact
    marginalisation gives outer residual median 0.0082 px, ratio 0.025, half the keyframes below 1e-3 px; the
    marginalisation committed before the fix gives 0.207 px, ratio 0.504, 0.16 below 1e-3 px. The exact policy drops
    a continuing track's landmark with the oldest keyframe and restarts it from the next stereo pair, so many outer
    landmarks have one keyframe in the window and fit exactly; the radial ratio P9r models degenerates. Not adjusted.
  - A1r PASS (per-run values within 0.04 m/s^2 of before), D1r PASS (ratio 8.40e-5 -> 3.75e-5).
  - R1 42.36 -> 45.50 mm, R2 62.26 -> 60.84 mm (PASS, equal to chapters 20 and 21). P1 10 ms 3.43 -> 5.21 ms, 20 ms
    6.86 -> 10.37 ms (PASS; about half of the offset now reaches the feature, a third before). P6, P7, P8 PASS
    (P8 ratios 1.69/1.98/1.71 -> 1.95/2.60/1.97). P5, P9, A1, B1 (44 %), D1 FAIL as before; A1 intrinsics 4/4/6 ->
    1/2/4, dynamic 6/6/6 -> 1/4/6.
- Prose updated: callout, the predict-before tip, P2 and P1 paragraph, P9r paragraph, table rows.

## 2026-12-21 P2 re-examined after the centred hold (owner's direction of 2026-12-21): hypothesis false; withdrawal proposed

- P2 as registered: "clean runs carry chapter 21's zero-order-hold lag", median clean offset_ms in [0.7, 2.9] ms =
  [0.3, 1.2] x chapter 21's 2.41 ms effective offset of a forward-hold gyro integration. Its full-run result stays in
  results.json: median 0.86 ms PASS before 02608d8, -0.12 ms (range -0.19 to 0.04) FAIL after.
- Test `p2_cause.py` (criteria in its docstring, written before the run; smoke n = 20, then full n = 20, 100 x
  alpha 0.5, 5 rad/s^2). Known answer by hand: a forward hold integrates a rate ramp w = alpha t short by
  alpha T dt / 2, a lag of dt / 2 = 2.5 ms; a centred hold is exact. L1 preint at 02608d8^ 2.5000 ms in all four
  cases PASS; L2 preint now <= 2.2e-13 ms PASS; M P2's band redone with today's lag is [6.7e-14, 2.7e-13] ms, and the
  clean runs' range is 0.23 ms wide, below the 0.7 ms the band would need to resolve, PASS. Smoke and full identical,
  no warnings (run with -W error). Verdict: the hypothesis is false, not untestable: the lag it predicts no longer
  exists in the window's integrator, and the statistic could have seen it (the cached pre-fix runs gave 0.86 ms).
- No meaningful replacement: P2's only content was the lag; "clean offset = 0" would repeat chapter 21 C1 (-0.01 ms,
  sd 0.05) with another estimator, and P1 already measures offsets relative to the clean run. None is registered.
- Status: P2 stays open (FAIL) pending a change to tools/collect_results.py, which accepts only "finding" and
  "retired" (with replaced_by). Proposed to the owner, not applied:

```diff
-in decisions.json: {"<check id>": {"ruling": "finding" | "retired", "date": "YYYY-MM-DD", "reason": "...",
-"replaced_by": "<check id>" (retired only)}}. A "finding" is a failure that is a true fact about an outside reference;
-a "retired" check could not pass as written and is replaced by a check registered after the ruling. Neither counts as
-open. A ruling on a check that passes, or that is not in results.json, stops the script."""
+in decisions.json: {"<check id>": {"ruling": "finding" | "retired" | "withdrawn", "date": "YYYY-MM-DD", "reason": "...",
+"replaced_by": "<check id>" (retired only), "evidence": "<script or ledger entry>" (withdrawn only)}}. A "finding" is a
+failure that is a true fact about an outside reference; a "retired" check could not pass as written and is replaced by
+a check registered after the ruling; a "withdrawn" check's hypothesis was shown false by a test and has no meaningful
+replacement. None counts as open. A ruling on a check that passes, or that is not in results.json, stops the script."""
@@
-        assert d["ruling"] in ("finding", "retired"), f"{dec_f}: {k} has ruling {d['ruling']!r}"
+        assert d["ruling"] in ("finding", "retired", "withdrawn"), f"{dec_f}: {k} has ruling {d['ruling']!r}"
         if d["ruling"] == "retired":
             assert d.get("replaced_by") in ids, f"{dec_f}: retired {k} has no replacement check in results.json"
+        if d["ruling"] == "withdrawn":
+            assert d.get("evidence") and "replaced_by" not in d, f"{dec_f}: withdrawn {k} needs evidence and no replacement"
@@
     ret = [k for k in failed if dec.get(k, {}).get("ruling") == "retired"]
-    n_checks += len(ids); n_open += len(open_); n_find += len(find); n_ret += len(ret)
+    wd = [k for k in failed if dec.get(k, {}).get("ruling") == "withdrawn"]
+    n_checks += len(ids); n_open += len(open_); n_find += len(find); n_ret += len(ret); n_wd += len(wd)
@@
         parts.append("retired by the owner and replaced: " + ", ".join(f"{k} by {dec[k]['replaced_by']}" for k in ret))
+    if wd:
+        parts.append("withdrawn by the owner (hypothesis shown false, no replacement): " + ", ".join(wd))
@@
-n_checks = n_open = n_find = n_ret = 0
+n_checks = n_open = n_find = n_ret = n_wd = 0
@@
-          f"  checks_findings: \"{n_find}\"", f"  checks_retired: \"{n_ret}\""]
+          f"  checks_findings: \"{n_find}\"", f"  checks_retired: \"{n_ret}\"", f"  checks_withdrawn: \"{n_wd}\""]
```

  Once applied, the decisions.json entry would be: "P2": {"ruling": "withdrawn", "date": "<ruling date>", "reason":
  "predicted the 2.41 ms forward-hold lag of the IMU integration, removed in 02608d8; with the centred hold the
  derivation predicts 0 ms and the statistic resolves 0.7 ms", "evidence": "p2_cause.py; ledger.md 2026-12-21"}.

## 2026-12-21 review of the P2 proposal; rerun after 4820856

- Review: p2_cause.py's L1 and L2 are hand values (forward hold short by alpha T dt / 2, lag dt / 2 = 2.5 ms; centred
  hold exact), and the window's IMU factors do come from slamkit.preint (vio.py, pre.preintegrate), so the test
  targets the integrator P2's derivation used. Rerun (load 5.0/10.5/25.3, 32 cores, -W error): smoke and full
  identical to the entry above, verdict "false". decisions.json has no P2 entry; P2 stays open (FAIL) until the owner
  decides on the collect_results.py change proposed above (tools/ was not touched). The owner's direction of
  2026-12-21 allows retiring P2 without a replacement once the evidence holds; the tool, not the evidence, is what
  blocks it.
- Rerun after 4820856 (the run cache keys on opt.py and lie.py, so every run used was computed after it; 332 runs
  recomputed). Smoke (load 5.0/10.5/25.3 to 20.0/19.1/25.6): verdicts as recorded, no warnings. Full (load
  16.2/18.3/25.2 to 12.2/19.5/23.9, 330 s): every verdict and every non-timing value identical to HEAD; P2 -0.12 ms,
  P5, P9, A1, B1 (44 %), P9r, D1 FAIL as recorded. Timings at load 12 to 20 on 32 cores: ms_median 72, ms_p95 82,
  myst_ms_med 211, myst_ms_p95 332, minutes 5.5 (the 660 / 957 ms and 75.1 minutes in the working tree before were
  measured at load above 100). exercise.py --reference: all agree.
- Prose: the P2 paragraph shortened; the typed "0.86 ms" and "a quarter of a millisecond" removed (`AUTHORING.md`).

## 2026-12-21 ruling: P2 withdrawn

- The owner delegated the decision ("find the best answer and do it", 2026-12-21). tools/collect_results.py now accepts
  a "withdrawn" ruling (evidence required, no replacement), as proposed above; P2 is withdrawn in decisions.json. Its
  FAIL stays in results.json. Course totals after the change: 627 checks, 44 open, 1 withdrawn.

## 2026-12-22 citation and wording review (no code, check or result changed)

- Moving object: the text said it is visible at the smallest magnitude on every segment. `ans_dynamic_n` says the count
  grows over the ladder and reaches 6 of 6 only at 80 points; text corrected.
- Intrinsics never reached A1's rule (5 of 6) either; the text named only the bias step. Corrected.
- Bias step: called the largest ATE of any fault and "the most damaging". The stored medians put the moving object and
  the time offset above it. Reworded: costly and unseen, not the most costly.
- Mystery run: the text said nothing but the loop is abnormal, while its radial deviation (`myst_radial_dev`) is over the
  threshold `b1_radial_th`. Clean V2_02 runs are over it too, which is now stated.
- Loop chi²: the chi² with 6 dof belongs to the disagreement before the solve, whitened by the loop's and the odometry's
  covariance together. `slamkit/faults.py` `loop_stage` whitens the residual after the solve by the loop's covariance
  alone, which is never larger. Derivation added to the text; the gate is conservative, so P5's excess is a lower bound.
- P2 was described as proposed for withdrawal; it was withdrawn on 2026-12-21. The printed output of the hand example was
  stale (before the 2026-12-20 fixes) and was replaced by a rerun of the same snippet.

## 2026-12-22 the loop gate's statistic fixed in `slamkit/faults.py` (code bug); P5, A1 and B1 rerun

- Bug: `loop_stage` returned the loop factor's residual after the solve, whitened by the loop's covariance alone, with
  "dof 6", and `loop_test` compared it with the 6-dof bound. P5's own sentence needs a statistic with 6 dof.
- Test, written first: `tests/test_faults.py::test_loop_chi2_has_six_degrees_of_freedom_...`, one true loop per run,
  odometry noise drawn from the stated model. Before: mean 2.31 over 300 runs (6 expected, standard error 0.20), FAIL.
  After: within 4 standard errors of 6, and equal within 5 % to the cost of the solved graph (known answer for one loop).
- Fix: `chi2` is e^T (S_odo + S_loop)^-1 e before the solve, S_odo from `lie.propagate_cov` (chapter 03). The old value
  stays as `chi2_post`, reported beside it. No threshold, magnitude or criterion changed.
- Predictions, before the rerun: chi2 is at least chi2_post, so false loops are caught on at least 3, 5 and 6 of 6, and
  more than 20 % of the 20 true loops exceed the bound: P5 stays FAIL and moves away from passing. A1's false-loop row may
  reach 5 of 6 at 0.1 m, which lowers its m* and the held-out magnitudes. B1 falls or stays (44 %): more correct loops in
  drifting runs, and now perhaps in clean ones, are named false loops. Everything that reads no loop is unchanged.
- Outcome (full run, 57 min at load 50 to 130; smoke before it passed H1, H2, R1, R2). Held: false loops caught 5, 6 and
  6 of 6 (3, 5, 6 before); P5 FAIL; m* of the false loop 0.1 m (0.3 before) and with it the held-out false loops and the
  mystery run's (0.109 m, 0.327 before); B1 FAIL, 42 % (44 before): one of the harder 0.1 m loops is missed and one clean run is
  now called a false loop; every check that reads no loop has the same numbers. No check changed its verdict
- Missed: I expected more than 20 % of the true loops above the bound. It is 20.0 % (4 of 20) with either statistic; the
  median rose from 3.30 to 3.82. The four are drifted far past either bound, so P5's failure is the noise model, as the
  earlier entry said, and not the statistic. The text says so
- The times (`ms_*`, `myst_ms_*`) were measured under that load and are cached with the runs: 632 ms per keyframe against 72 ms
  on the quiet machine of 20 December. No check reads them. Remeasure on an idle machine
- Same defect elsewhere: `slamkit/exam.py` stores each run's loop chi2 from `loop_stage`, so chapter 36's stored files hold the old
  statistic. Not touched here (chapter 36 belongs to no group)
- Proposal for the noise model, not run: `docs/plan/proposals/34-P5r.md`

## 2026-12-23 full run after the IMU interval fix (`vio.imu_between`, chapter 21's ledger)

- The training ladder injects 5, 10 and 20 ms, on the 5 ms grid of the IMU, and does not change. The held-out runs draw their offset between m* and 2 m*, off the grid, and every one
  of them had lost one IMU sample per interval. Their median ATE falls from 185.0 to 101.8 mm, one of six is now named (none before), five of six go to "false loop" (six before);
  B1 goes from 20 to 21 of 48 and still fails. No verdict changed.
- The statement in chapter 36's ledger and in RECORD.md that no published number depended on the bug was wrong: the comparison behind it used on-grid offsets only.
- Text: the time offset no longer costs more than the bias step. Time per keyframe on the whole of V2_01: 51 ms on an idle machine.
