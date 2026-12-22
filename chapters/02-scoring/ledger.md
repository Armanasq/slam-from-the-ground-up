# Ledger, chapter 02

## 2026-12-17 chapter 02: S1, S4, S6b FAIL, open; S2 FAIL, closed by a library fix

All four failed in the smoke run; each cause was found by a test before anything was changed.

- S2 (one-frame RPE must equal the injected 0.01 deg drift to 1e-9 rad): error 2.2e-9 rad. Test: the chained poses
  stay orthogonal to 3e-13, and the same angles computed with atan2 have error 9.2e-17, so the cause was
  `slamkit.pose.rotation_angle` using arccos of the trace, which is ill-conditioned near zero. Fixed in the library,
  with a regression test; the criterion was not touched. Closed.
- S1 (SE(3) alignment of a half-scale copy must leave ATE > 100 m): 69.4 m in the smoke run, 96.8 m in the full run.
  Test: the residual equals half the RMS radius of the centred positions to 1e-6 (hand calculation). My 100 m bound
  was a guess, not derived, and was wrong for the full sequence too. Post hoc check P1 records the hand value.
- S4 (the ATE-minimising association offset must be -0.30 s within 0.01 s): -0.33 s (smoke), -0.27 s (full). Test:
  ATE is zero to 1e-13 for every offset from -0.33 to -0.27 s, because association with max_dt = 0.03 s pairs the same
  frames across a plateau 2 max_dt wide, and the search returns an end of it. At the plateau edge only 2304 of 4541
  frames are matched. Post hoc check P4 records the plateau.
- S6b (after the lever-arm correction T_RB = T_RS T_BS^-1, Vicon must match ground truth to ATE < 10 mm): 72.0 mm.
  Tests: both directions of T_BS leave about 4 deg and 65 mm; the implied marker-to-body transform is not constant
  (translation spread 3 to 5 cm); a wide offset scan finds the minimum at +0.215 s, where ATE is 3.2 mm after SE(3)
  alignment and 6.9 mm without alignment, with a remaining median rotation difference of 3.35 deg. The ground-truth
  file describes itself as a batch solution "including time offset estimation". My hypothesis that the lever arm was
  the only difference was false; this is a finding, and the chapter teaches it.
- Later lead on S6b (chapter 22, 2026-12-17): fitting a spline to the Vicon poses and predicting the gyroscope
  suggests the rotation in EuRoC's `vicon0/sensor.yaml` is off by about 3.3 to 3.7 deg, the size of the 3.35 deg left
  here. Not yet tested as an explanation of S6b on chapter 02's own data; S6b stays open.
- Open: S1, S4 and S6b stay failed as written. The owner may waive them and accept P1, P4 and the S6 offset scan, or
  ask for new criteria.
- Cost: about 30 minutes. Detectable before the run: S1 and S4 yes, by deriving the bound and by reasoning about
  max_dt; S6b only by running it.
- Full run of 2026-12-18: two values exported for `exercise.py` (`ex_rpe_r_dev_rad`, `ex_rpe_t_over_1m`), no check
  or estimator changed; every check had the same outcome as before.

## 2026-12-20 owner's ruling: S1 and S4 retired and replaced, S6b a finding

- S1 retired (bound guessed; the residual is half the RMS radius, P1). S1r, written before it ran: the same Sim(3)
  on EuRoC V2_02 body ground truth (not used by this chapter before); SE(3) ATE must equal |1 - s| times the RMS
  radius within 1e-6 relative. Full run: 1.055452 m against 1.055452 m, relative 2.2e-16; c = 2 to 1e-12; Sim(3)
  ATE 1.2e-13 m. PASS (smoke, first 30 s: 4.4e-16, PASS).
- S4 retired (estimate on the frame grid, pairing plateau). S4r, written before it ran: V2_02 ground truth read by
  linear interpolation, estimate every 10th row showing it 0.1234 s late plus 1 cm noise (seed 7), 1 ms search grid;
  bound 0.5 ms + 4 sigma_o with sigma_o = 0.01 / sqrt(sum |v|^2); the noise-free search must land within 0.5 ms.
  Full run: +0.124 s against +0.1234 s, bound 1.51 ms (sigma_o 0.253 ms); noise-free +0.123 s. PASS (smoke: +0.125 s,
  bound 2.41 ms, PASS).
- S6b ruled a finding: the ground truth's clock sits +0.215 s from the raw Vicon (ATE 3.2 mm there), and 3.35 deg of
  rotation remains, the size chapter 22 measures for the rotation in vicon0/sensor.yaml. The text presents it as a
  fact about EuRoC's reference files.

## 2026-12-22 review: three statements corrected (no code or result changed)

- "Umeyama's, which also estimates a scale and never returns a reflection" implied that Horn's method does neither.
  Horn (1987, unit quaternions) estimates a scale and always returns a rotation; it is the orthonormal-matrix method of
  Horn and that of Arun that Umeyama's example breaks (his p. 379).
- "RPE needs no alignment" holds for rigid alignment only. A scale does not cancel in P_i^-1 P_(i+d).
- The two causes given for the devkit's disagreement left out a third: `rotationError` takes the arccos of a
  single-precision trace. Smallest non-zero angle 4.9e-4 rad by hand; in a simulation of that formula, a true 3e-4 rad
  reads zero and a true 1e-3 rad reads 2.3 % low on average.

## 2026-12-22 `eval.associate` kept the first estimate per reference sample, not the nearest

- Defect: when several estimates fall on one reference sample, the earliest was kept. Test against brute force on random
  stamps: `tests/test_core_fixes.py`, failing before the change.
- Effect on the course: none at camera rate. On the six EuRoC sequences read (MH_01, MH_03, V1_01, V2_01, V2_02, V2_03), the camera stamps against the ground
  truth give the same pairs with `max_dt` of 2.5, 10 and 20 ms under the old and the new rule; at IMU rate one pair in some
  20000 changes, at Vicon rate at most six. KITTI scores by index. No chapter's result is rerun for it.

## 2026-12-22 the explorer's RPE under Sim(3)

- The figure said the RPE never changes with the alignment, because it drew the RPE of the unaligned estimate under all
  three choices. `validate.py` now also writes the RPE after the Sim(3) alignment, and the figure draws it. Half scale:
  rounding error at every gap, where the unscaled value is half the distance driven. No check, threshold or value in
  `results.json` changed; the checks have the same outcomes as before.
