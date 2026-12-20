# Chapter 19 ledger

Open since 2026-12-20: G2 and G3 FAIL after the centred hold (entry at the end); the owner rules. Before that, no
check had failed, in the smoke run (2026-12-17, first 10 s of the V2_01 flight) or in the full run (2026-12-17,
515 intervals). Nothing is open.

Changes after the first full run, none to a check or threshold: diagnostic values (not checks) were added for the
J_r(theta) mapping (medians over all 0.5 s intervals replaced a value from the first interval only) and for the sign
of J_r^-1 printed just below Forster et al. eq. 9. Smoke and full run were repeated after the change; both pass.

Changes after looking at the rendered page, none to a check or threshold: figure labels moved into legends (they
overlapped the curves), the tilt angle in the residual figure is read from chapter 01's results.json instead of a typed
0.54, and the interactive readout interpolates the curves in log-log the way validate.py does (it showed the nearest
grid point, 0.60 sigma at the EuRoC bias against 0.55 in the table). Smoke and full run were repeated after the change.

## 2026-12-20 centred hold in slamkit.preint.preintegrate (half-sample lag removed); G2 and G3 FAIL

- Fix: `preintegrate` held each sample forward over [t_k, t_k+1), half a sample (2.5 ms) late. It now takes n + 1
  samples (both keyframe stamps) for n intervals and holds each sample over the cell centred on its stamp: h- before
  the stamp, h+ after, H = h- + h+ (dt/2 at the two ends). Per sample: Rc = dR Exp(w h-), dp += dv H + Rc a H^2 / 2,
  dv += Rc a H, dR = dR Exp(w H). Bias Jacobians use dRc/dbg = Exp(w h-)^T dR/dbg - J_r(w h-) h-; covariance blocks
  follow the same cell; per-sample noise variance sigma^2/dt (one noise value per sample, as the sensor draws it).
- Tests, written before the fix: `tests/test_preint.py::test_preintegration_is_second_order_against_closed_form`
  (closed-form turn under constant acceleration; forward hold FAIL, lag 2.6e-4; centred PASS) and, in
  `tests/test_vio.py`, the simulated-truth order test (error ratio 2.0 under the forward hold, 4 now). Bias Jacobians
  checked by central differences (existing J1 tests and J1 below). Hand tests rewritten for the centred cells:
  Sigma_phiphi = sg^2 (T - dt/2), M2 = dt^3 (sum j^2 + (n - 1/2)^2 / 4 + 1/16), M1 = dt^2 (n(n-1)/2 + (n - 1/2)/4 + 1/8).
- validate.py: slices carry the end sample; GTSAM is fed the same hold (`gtsam_steps`: two half steps per interval,
  the second sample's specific force turned to its stamp). Halving duplicates samples (`np.repeat(..., 2, 0)[:-1]`).
  Operation counts follow the two-exponential step. H1's hand formula and B1's segments follow the new sample count.
  No threshold or criterion changed.
- Smoke (2026-12-20, V2_01 first 10 s): H1, B1, G1 (gap/bound 0.45), G4, J1, N1 PASS; G2 and G3 FAIL (7.9e-2,
  gap/bound 11.5). Work stopped until the cause was found by a test.
- Cause test `g2_cause.py` (smoke data): the end samples. The course gives an end sample variance sigma^2/dt held for
  dt/2; GTSAM treats each of its half steps as independent white noise, sigma^2/(dt/2) per half step, doubling the end
  share. With the course rewritten to GTSAM's convention (sigma^2/H per cell): G2 gap/bound 0.26 (would pass) and N1
  mean NEES at T = 0.1 s 8.47 (fails 9 +- 0.28). As committed: G2 gap/bound 11.5 (fails), N1 8.82 (passes). One of G2/G3
  or N1 must fail under the centred hold; the Monte Carlo draws one value per sample, so the course convention was kept
  and G2/G3 are left FAIL for the owner. G2's bound (10 max|w| dt) did not allow for an end-sample convention.
- Full run (2026-12-20, 515 intervals; load about 50 from other runs, not recorded at the start), before ->
  after: G2 3.9e-5 (median 2.3e-6) PASS -> 7.9e-2 (median 2.5e-2), gap/bound 16.8, halving ratio 2.00 -> 2.05, FAIL;
  G3 the same, FAIL. G1 rotation 3.6e-6 -> 1.8e-6 rad (bound 8.7e-6 -> 4.4e-6), velocity 4.1e-6 -> 2.1e-6 m/s,
  position 3.8e-7 -> 1.9e-7 m (PASS). G4 4.0e-6 -> 2.0e-6. B1 7.2e-15 -> 1.2e-14. J1 3.8e-9 -> 3.9e-9. N1 means
  8.86/9.12/8.83/9.01/9.12 -> 8.82/9.13/9.05/8.93/9.07 (PASS). N2 1767-1825 -> 1765-1827. C1 1.15 -> 1.17 %.
  R1 |r_v| 4.43 -> 4.47 cm/s; R2 median NEES at 0.5 s 1432 -> 1239; residual rotation medians 0.53/0.79/1.03/1.15/1.38
  -> 0.21/0.38/0.58/0.79/1.00 mrad (the half-sample lag was part of the ground-truth residual). F2 ratios
  0.82-0.87 -> 0.88-0.89. F5 crossings v 0.873 -> 0.833 rad/s at 0.1 s. Without J_r the gap is 4.9e-2 -> 5.6e-2
  (median 9.0e-3 -> 1.8e-2); before the fix it was 1000 times G2's gap, so J_r is still needed, but G2 no longer
  isolates it. Operation counts per sample: mean 180 -> 306, Jacobians 441 -> 486 (two exponentials per sample).
  Timing t_re_ms 29.6 -> 115.1, t_corr_us 106 -> 275: measured under load about 50, not comparable to the earlier
  quiet run; rerun on a quiet machine before quoting.
- Prose: G2/G3 paragraph, "Open checks" callout, table rows and the "When your numbers disagree" advice updated; the
  claim that J_r "makes G2 tight" withdrawn.
