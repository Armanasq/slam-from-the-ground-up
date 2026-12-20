# Chapter 11 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-20 L2 fixed: the harness ran ECC with its default prefilter (fix; passes on the unchanged criterion)

- Root cause, with evidence: `ecc_warp` called `cv2.findTransformECC` with its default 5 x 5 Gaussian prefilter, which
  smooths the 96 x 96 cropped template (its border included) differently from the full image it is matched against.
  Test (smoke run 3, scratch `diag_smoke3.py`, the same 20 templates): median 0.083 px at 5 x 5, 0.052 px at 3 x 3,
  0.026 px with the prefilter off; the 5 x 5 value is now recorded on every run as `l1_ecc5_med` (0.083 px).
- Fix: L2 calls ECC with gaussFiltSize 1. Criterion and threshold unchanged.
- Outcome: smoke and full run, L2 PASS, ECC median 0.0263 px, ECC against IC 0.0082 px (was FAIL, 0.0829 and
  0.0811 px). No other check changed outcome. Load average at the start: smoke (5.2, 4.8, 3.9), full (54.4, 19.3, 9.1).
- Status: fixed (owner closes).

## 2026-12-17 full runs 1 to 3: L2, L3, X2 and X2b failed, as in the smoke runs (open)

- The full runs (300 frames for the odometry; every pair-based statistic is the same as in the smoke) fail the
  same four checks with the same numbers. The causes are the ones found by the tests below: L2, ECC's default
  5 x 5 Gaussian prefilter (smoke run 3, post hoc L2b passes); L3, fine texture that cubic resampling does not
  reproduce (smoke run 2, post hoc L3b passes); X2 and X2b, one low-contrast pair of 20 whose coarse levels settle
  in a wrong minimum, with no single starting level that works for every pair (smoke runs 2 and 3). No check or
  threshold was changed. Between full runs 2 and 3 only an exercise value was added (`ex_upd`, below).
- Self-found error in the reader's lab: `exercise.py --reference` agreed, but so did a wrong `ic_update` that
  composes with W(-dp) instead of W(dp)^-1, because both converge to the same warp. Test: that variant run through
  the harness printed "all agree". Fix: one composition from fixed (p, dp) is now compared (`ex_upd`, 4.84 px
  against 5.08 px for the wrong form); the wrong form now fails. No check is affected.

## 2026-12-17 full run 1: semi-direct odometry diverged; cut from the chapter (self-found; cause not found; open)

- The semi-direct odometry (`direct.semidirect_vo`, SVO's three steps with stereo depth) ran on KITTI 00 frames
  1000 to 1299 with a median one-frame RPE of 601 mm and 180 deg, and 281 keyframes in 300 frames. No check had been
  pre-registered on it; only its numbers were to be reported. Nothing of it reached the text.
- Per-frame trace (scratch `ch11/diag_semi6.py`): steps 1 and 3 agree with ground truth to 2 to 20 mm per frame up
  to frame 1033; from 1034 the step-3 error grows (36, 80, 159, 353 mm) and feeds the next step 1 through its
  start pose and reference pixels. The ground-truth motion has nothing unusual there (0.92 m and below 0.5 deg per
  frame).
- Tests that did not find the cause: (1) Shi-Tomasi corners instead of gradient-maximum pixels (`diag_semi5.py`):
  still diverges. (2) SVO's affine warp of the keyframe patch (Forster et al. 2014 p. 4 eq. 13; 2017 p. 4), which
  the first version had left out (own error), written as `patch_align` with a known-answer test (a scaled synthetic
  image, found to 0.05 px): still diverges. (3) With the ground-truth pose, Lucas-Kanade moves corners 1.0 px
  (median) from their projections at a one-frame gap, with a common offset of (0.4, -0.7) px and no depth-scale
  term (`diag_step2b.py`), so KITTI's per-step ground truth cannot serve as a sub-pixel known answer for step 2.
  (4) Variants without step 3, and with step 1 against the keyframe (`diag_semi8.py`), also diverged, but that
  script's two error columns came out identical, so the script itself is suspect and its result is not used.
- Decision: cut the semi-direct odometry, `patch_align` and `affine_warps` from `slamkit.direct`, the run from
  `validate.py`, and the trajectory from the figure. SVO is explained in the text without a measurement of it. About
  1.5 h, no commits. The cause is open.

## 2026-12-17 smoke run 3: L2, X2 and post hoc X2b failed (causes found by tests; all three open)

- L3 failed as in run 2, and post hoc L3b passed: 0.027, 0.038, 0.066 at 0.25, 0.5 and 1 px, 0.242 at 4 px, so on
  blurred templates the step difference falls toward zero with the distance from the solution, as the derivation
  says. L4 passed with the corrected timing: 1.78 against 0.78 ms per iteration.
- L2 measured 0.083 px (ECC against p*) and 0.081 px (ECC against IC), against 0.05 px. Test (scratch
  `diag_smoke3.py`, the same 20 templates): with ECC's Gaussian prefilter at 5 x 5 (OpenCV's default, used in L2)
  the median is 0.083 px, at 3 x 3 0.052 px, switched off 0.026 px. Cause: the prefilter, applied to a 96 x 96 crop,
  changes the template near its border differently from the image it is matched against. Post hoc L2b records the
  run without the prefilter. Fixed 2026-12-20 (entry above).
- X2b (post hoc, pyramid from level 2) failed too: 0.95 against 1.00. Test (same script, all 20 pairs at contrast
  0.12, starting levels 4, 3, 2 and 1): pair 1195 fails from levels 4 and 3 and succeeds from 2 and 1; pair 1060
  succeeds from 4 and 3 and fails from 2 and 1 (0.74 m); pairs 1030, 1105 and 1270 fail only from level 1. This
  corrects the cause written for X2 after run 2 (self-correction): the coarse levels are not the problem by
  themselves. At this signal-to-noise ratio the result depends on where the pyramid starts, and no single start
  works for every pair: a short pyramid loses the 0.3 to 1 m of motion between KITTI frames, a tall one can lock
  onto noise at 77 x 23 px. Both open.

## 2026-12-17 smoke run 2: L2, L3, L4 and X2 failed (causes found by tests; L3 and X2 open, checks unchanged)

- L2 (ECC within 0.05 px of p*) measured 135.4 px. Test (scratch `diag_l2.py`): ECC on the unwarped image returns
  M = [[0.999, 0.000, 352.06], [-0.001, 0.995, 142.23]] for a crop at (352, 142), which is right, and my conversion of
  M to the course's centred parameters wrote `A @ (o - c)` where the algebra gives `A @ (c - o)`; on the identity that
  is 2 (o - c) = (-96, -96) px, a corner error of 135 px. Cause: the instrument, not ECC. Fixed in `ecc_warp`; the
  check is unchanged. The same test shows ECC with its default 5 x 5 prefilter leaves a 0.5 % scale on the identity
  (about 0.2 px at the corners), which the next run will measure against the 0.05 px bound as written.
- L3 (FA and IC steps agree within 0.1 for starts up to 1 px from the solution) measured 0.141, 0.151, 0.160 at
  0.25, 0.5 and 1 px, rising to 0.248 at 4 px. Test (scratch `diag_l3.py`, one KITTI template): 0.20 at 0.25 px with
  the affine p*, 0.22 with a pure translation, 0.05 after blurring the image by 2 px, 0.015 on an analytic smooth
  image. Cause: the floor comes from fine texture. Cubic resampling of a sharp KITTI image does not reproduce its
  finest detail, so the warped image's gradient differs from the template's even at the solution, and Baker and
  Matthews' proof assumes T(y) - I(W(y; p)) is O(dp) (pdf p. 14). Both algorithms still converge to the same warp
  (L1) equally often (L5). The 0.1 bound assumed the resampled image equals the template, which is not true for
  this texture. Post hoc L3b records the blurred-template test. Open.
- L4 (IC at least 1.5 times cheaper per iteration) measured 2.20 against 2.18 ms. Test (scratch `diag_l4.py`):
  timing 1 and 11 iterations separately gives a setup of 11.3 ms (FA) and 16.3 ms (IC) per call and 1.44 against
  0.89 ms per extra iteration. Cause: the instrument divided whole calls by 10, and the per-level setup (Scharr
  filtering of the whole 1241 x 376 image, done twice by IC, which also filtered an image it never used) outweighs
  ten iterations. The timing now subtracts the 1-iteration call; IC no longer filters I, and keeps Baker and
  Matthews' precomputed Hessian (their Fig. 4, steps 3 to 6) while every template pixel is inside the image. The
  check is unchanged.
- X2 (prediction: at contrast 0.12 with 2 grey levels of noise, direct at least as often right as features)
  measured 0.95 against 1.00: one pair of 20. Test (scratch `diag_x2.py`, pair 1195): the failure is 0.204 m and
  0.205 deg; the same pair succeeds without the noise (13 mm), and with the pyramid starting at level 2 instead of 4
  (13.5 mm); started at the true (a, b) it fails the same way. Cause: at this signal-to-noise ratio the coarsest
  levels (155 x 47 and 77 x 23 px) settle in a wrong minimum that the finer levels cannot leave. Post hoc X2b records
  the level-2 run. Open.
- Penalty entry (own error, answerability): the pre-registration says 20 pairs resolve success rates to about 0.1,
  and X1 and X2 were then written with no margin, so a one-pair difference decides them. Detectable before the first
  smoke run from the pre-registration itself. Cost about 0.2 h, no commits. The checks stand as written.
- B1 passed with the pyramid's 50 % offset beyond the largest offset tested (32 px), so its ratio is reported as
  "more than" the measured lower bound.

## 2026-12-17 smoke run 1: crashed in part A (fixed in the library before any result; no check changed)

- The first smoke run stopped in `direct.align_affine` with `LinAlgError: Singular matrix`, inside the basin trials
  (inverse compositional, one pyramid level). No check had been evaluated.
- Test: `tests/test_direct.py::test_align_affine_stops_when_the_template_leaves_the_image` starts the warp 500 px
  away, so every template pixel falls outside the image; both algorithms raised the same error. Cause: a diverged
  warp (a 32 px start without a pyramid can run away) left no pixels, and the normal equations were solved anyway.
- Fix: `align_affine` stops and returns its current warp when fewer than a tenth of the template's pixels remain
  inside the image (the trial then counts as not converged); `align_se3` stops a level when fewer than 50 residuals
  remain. The test passes.
- Found on the way: 20 worker processes each started a multi-threaded BLAS (system time 16 min in a 1 min run).
  `validate.py` now sets one BLAS thread per process. No result depends on this.
