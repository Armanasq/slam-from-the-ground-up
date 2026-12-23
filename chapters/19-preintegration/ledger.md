# Chapter 19 ledger

G2 and G3 FAIL since the centred hold of 2026-12-20; retired 2026-12-21 under the owner's direction and replaced by
G2r and G3r (entries at the end). Before that, no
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

## 2026-12-21 G2/G3 retired under the owner's direction; G2r, G3r registered; which convention the truth supports

- Owner's direction (2026-12-21): investigate the discrepancy under equivalent conventions, feed both an identical
  sample sequence under one stated convention, decide which convention the truth supports with the Monte Carlo and an
  analytic continuous-time trajectory, retire only on demonstrated invalidity; decision delegated on that standard.
- `g2_like.py` (criteria in its docstring before the first run; C4 added in review before its first run).
  Full run (load 99/46/34, -W error, no warnings; log g2_like.log): A hand values 7.2e-16 PASS (course and GTSAM-like
  sg^2 (T - dt/2), GTSAM-half sg^2 T); B on the already-seen smoke intervals GTSAM-like gap / bound 0.31 (9x9 and
  15x15) against 11.50 for the half-step feed; C0 the noise-free estimate's NEES against quadrature 1.4e-3 / 2.5e-4;
  C2 single interval mean NEES course 8.994 / 9.005, GTSAM-like 8.994 / 9.004 (T 0.1 / 0.5 s, 9 +- 0.09), C3
  GTSAM-half 8.625 (predicted 8.631) / 8.929; C4 chain of 10 x 20 ms intervals, 200000 draws: one-interval truth
  2.998 (3.000), course chain 3.384 (3.386), GTSAM-half chain 2.961 (2.962), 3 se 0.016. ALL PASS.
- Verdict. G2's premise (GTSAM fed half steps differs from the course only by first-order discretisation) is invalid:
  GTSAM treats every integrateMeasurement call as independent noise sigma^2/h, so an end sample presented once over
  dt/2 carries twice the course's variance; at zero rate the gap is dt / (2T - dt) and the bound 10 max|w| dt is zero
  (A). G2 and G3 retired (decisions.json), results kept. Which convention is true depends on use: for one interval the
  course's (C2, C3); for a chain sharing end samples GTSAM's is nearer (C4: the course loses sg^2 dt / 2 per keyframe,
  GTSAM over-counts sg^2 dt / 2 once). Neither models the cross-factor correlation. Not a slamkit bug; a slamkit
  option (e.g. give end samples sigma^2 dt / 2, or model the shared sample) is the owner's call, and slamkit was not
  edited (it is being refactored separately).
- G2r, G3r: GTSAM fed the course's convention (one step per cell, end-step covariances halved), G2's bound and halving
  test unchanged, on 515 held-out intervals starting 0.5 s after G2's. Caveat: the review found the G2r/G3r
  docstring and a full-run result (12:29, gap / bound 0.34) already in the working tree from the previous pass, so it
  cannot confirm that the docstring preceded that pass's first run; the rerun below changed only the label.
- Runs after the relabel (2026-12-21): smoke (load 119/101/64) G2, G3 FAIL as before, G2r / G3r gap / bound 0.30 on
  50 intervals; full (load 129/121/85 at the start, 72/70/83 at the end) G2 16.80, G3 16.79 FAIL as recorded, G2r 2.5e-3
  and G3r 2.4e-3, gap / bound 0.34 over 515 held-out intervals, halving ratio 1.99 to 2.00, PASS; every other check as
  on 2026-12-20. Timing values (t_re_ms, t_corr_us) were measured under load above 70 and are not quotable.

## 2026-12-21 review: G2r/G3r registration order established from the work log; rerun after 4820856

- Registration integrity. The previous entry could not confirm that the G2r/G3r docstring came before their first
  run. The timestamped work log settles it (times UTC): 07:36:28 g2_like.py written, 07:36:31 and 07:36:45 its smoke and full runs (part B: GTSAM-like
  gap / bound 0.31 on the already-seen smoke intervals); 07:38:13 G2r/G3r docstring and code written in one edit,
  criteria G2's unchanged (bound 10 max|w| dt, halving ratio in [1.6, 2.4]); 07:38:19 one wording fix ("disjoint" ->
  "sharing at most an end sample", the true overlap) and, in the same command, the first validate.py run containing
  G2r (smoke, 50 held-out intervals, gap / bound 0.30); 07:44:40 the first full run (515 held-out intervals). No
  earlier run of a validate.py containing G2r exists in any work log since 2026-12-20. The later edit (10:22 UTC)
  changed only the label. Verdict: the criterion was fixed before any G2r/G3r result was seen. What was known at
  registration: the same statistic on the seen smoke intervals (0.31), with the criterion G2 already had, so nothing
  was tuned; the held-out intervals had not been looked at. No penalty entry: nothing about the order is unknown.
- G2r2 on other EuRoC flights not registered: with the order established it adds no integrity, and G2r already runs on
  515 held-out intervals with gap / bound 0.34.
- The retirement of G2 and G3 rests on g2_like.py part A (hand values, relative error 7.2e-16), not on G2r's result;
  g2_like.py's criteria were written before its first run (07:36:28 written, 07:36:31 run) and C4 before its own
  (10:15:43 written, 10:15:55 run). decisions.json unchanged.
- Reruns after 4820856 (no ch19 script imports slamkit.opt; rerun anyway). g2_like.py smoke and full: identical to
  g2_like.log, ALL PASS, -W error. validate.py smoke (load 5.0/10.5/25.3 at start, 12.3/11.5/25.0 at end, 32 cores):
  G2, G3 FAIL as recorded, G2r/G3r gap / bound 0.30 on 50 intervals. Full (load 20.4/13.4/25.4 to 30.0/20.6/24.8):
  every verdict and non-timing value as on 2026-12-21; G2 16.80 / G3 16.79 FAIL as recorded; G2r 2.5e-3 and G3r
  2.4e-3, gap / bound 0.34 over 515 intervals, halving ratio 1.99 to 2.00, PASS. Timings t_re_ms 79.6, t_corr_us 183,
  ratio 436, at load 20 to 30 on 32 cores (one BLAS thread per process). exercise.py --reference: all agree.
- Prose: the convention paragraph rewritten shorter; the measured NEES values typed into the text (8.99, 8.63, 3.38,
  2.96) removed (`AUTHORING.md`: numbers only through results.json) and replaced by what they show, with the part of
  g2_like.py that shows it.

## 2026-12-22 review: three stale statements corrected in the text (no code, check or result changed)

- "Every check in this lab passed, so `ledger.md` has no open entry": false since 20 December, G2 and G3 fail and are
  retired. Rewritten.
- "Two-sample example" and its halving sequence 1.0e-7, 2.5e-8, 6.2e-9 m/s were left from the forward hold. The example
  has three samples. Rerun with `slamkit.preint` (bias change 0.01, 0.005, 0.0025 rad/s): 3.00e-7, 7.50e-8, 1.87e-8 m/s.
- "Tilt uncertainty costs g sigma_phi in velocity" lacked the time: it is per second.

## 2026-12-22 a covariance for the ground-truth residual (review item 7; post hoc values, no check or threshold changed)

- Confirmed: the text ended at "the back end has to decide" with a median NEES above 1000 at 0.5 s. RMS r_v / T per axis is
  flat from 0.1 to 0.5 s, so the error is constant within an interval, and the c that scales Sigma to a mean NEES of 9
  doubles over that range.
- Added `preint.persistent_cov` (bias Jacobians carry a constant error; test against a hand value and against 4000 draws
  integrated anew) and values `pc_*`. Order of the work: two inputs first; every 3 x 3 block passed and the joint NEES
  was above 100; the reference's common velocity error was then found in r_p - T r_v / 2 and added. Sizes come from the
  first half of the flight at 0.5 s, scores from the second half at all T. Both halves had been seen: not a test.
- Prediction for the full run (from the pilot script): needed c about 73 at 0.1 s to 147 at 0.5 s, joint mean NEES of the
  two-input covariance 398 to 137, of the three-input one 5.4 to 6.4; every existing value except timings unchanged.
- Full run (2026-12-23): needed c 73 at 0.1 s to 147 at 0.5 s; two inputs 399 to 137, three 5.4 to 6.4 against 9; the single c fitted at 0.5 s
  gives 2.6 to 5.3. As predicted. No verdict changed. The smoke (10 intervals, sizes from 5) gave 16 to 18 for the three inputs: five
  intervals of one second each are too few to set three sizes. Timings were measured at a load above 100 and are slower (t_re_ms 79.6 to 104.4,
  t_corr_us 183 to 218, ratio 436 to 479). `exercise.py --reference`: all agree.

## 2026-12-23 full run on an idle machine

Correction 33 us, re-integration 15.2 ms, ratio 455 (218 us, 104 ms and 479 on the loaded machine). Only these three values changed.
