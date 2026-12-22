# Chapter 11 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-22 X2r's loss is mostly the start, not the contrast (exploratory; X2r and X2br stay open and unchanged)

- Question: X2r starts the direct alignment at the identity pose with (a, b) = (0, 0), while the features need no start.
- Harness check first: X2r's 200 pairs and noise seeds give X2r's own numbers, direct 92.5 %, features 96.5 %,
  discordant 10 against 2, p = 0.019.
- Variants, on X2r's pairs and on 200 fresh pairs (frames 1305 to 3295, every 10th); discordant = features only / direct
  only:

  | start | X2r's pairs | fresh pairs |
  |:--|:--|:--|
  | features | 96.5 % | 95.5 % |
  | identity, (0, 0), as in X2r | 92.5 % (10/2, p 0.019) | 92.0 % (7/0, p 0.008) |
  | identity, (a, b) from the images' std and mean at level 2 | 94.0 % (7/2, p 0.09) | 93.5 % (4/0, p 0.06) |
  | true motion of the previous pair, (0, 0) | 97.5 % (0/2) | 94.0 % (3/0, p 0.13) |
  | previous motion and (a, b) from the images | 97.5 % (0/2) | 95.0 % (1/0, p 0.5) |
  | identity, full contrast | 96.0 % | 94.0 % |

- Reading: with the start that `direct_vo` always has, no difference is left that 200 pairs resolve. Limits: the previous
  motion comes from the ground truth, not from an estimate; not pre-registered; several variants were looked at.
- Text corrected: the loss is reported as that of an alignment without a prediction.

## 2026-12-22 self-found errors in the text (chapter review, fixed)

- "Gao's prediction does not hold": Gao (pdf p. 211) says the direct method works on images with edges and no corners. He
  says nothing about contrast. The prediction was the course's own.
- The inverse form on SE(3): "the forward-motion part of each point's row is seen only through the other points" is wrong. Only
  motion along the point's own ray has a zero row; a forward motion does not, except on the optical axis. The difference from
  the forwards form is the epipolar shift that motion causes in camera 2, about b / Z of a sideways motion.
- "Baker and Matthews prove that the two algorithms ...": section 3.2.5 links the inverse form to the forwards-compositional
  one; the link to the additive form is section 3.1.5 (p. 10). Both are now cited.
- "That is why DSO adds a prior": DSO does not give that reason, and sets the prior to zero when no photometric calibration is
  available. DSO's exponential gain avoids numerical trouble; it does not stop a drift from growing.
- DSO's gradient-dependent residual weight, left out by the course, was not mentioned.

## 2026-12-20 owner's ruling: L3, X2, X2b retired and replaced by L3r, X2r, X2br (L3r pass; X2r, X2br fail, open)

- Ruling (Arman, 2026-12-20): L3 retired (the 0.1 bound assumed the second image is the template exactly resampled;
  on sharp texture cubic warpAffine against Scharr gradients sampled bilinearly sets a floor of 0.14 to 0.16 at every
  eps up to 1 px); X2 and X2b retired (19/20 against 20/20 on one noise draw: one pair decides at n = 20).
  `decisions.json` records them; `results.json` keeps L3, X2, X2b as measured. Triage verified against the code
  (`slamkit/direct.py` `align_affine`: FA samples Scharr of the warped image bilinearly, IC Scharr of the template)
  and the earlier entries below; no disagreement.
- L3r, written in the docstring before its first run: rel(eps) = a + b eps; the log-log slope of the median rel from
  1 to 4 px is at least 0.5 (exactly when the second-order term at 2 px is at least the floor) and rel(4) > rel(0.25),
  on held-out band-limited templates (blur 2 px; KITTI 00 frame 1250, EuRoC V2_01_easy frame 1000). Controls required
  to come out as stated: analytic image (known pass) s >= 0.5; the same held-out templates unblurred (known fail)
  s < 0.5.
- X2r and X2br, written before their first run: exact one-sided McNemar on 200 held-out pairs (KITTI 00 frames 1300
  to 3290 every 10th, noise seed 100000 + frame), pass when p >= 0.05 and the MDE (80 % power, one-sided 5 %) from
  the measured discordant fraction is at most 0.1. MDE computed before the run from X2's discordance: 0.039 at psi
  0.05, 0.068 at psi 0.15. Controls: one-level direct against features must reject; direct against itself p = 1. The
  helper functions were checked by hand before the run: MDE 0.0391 against the normal approximation 0.0393; b = 1,
  c = 0 gives p = 0.5; b = 20, c = 0 gives 0.5^20.
- Smoke (pair statistics identical to the full run): L3r PASS, X2r FAIL, X2br FAIL. Test of the cause (scratch
  `ch11/diag_x2r.py`): the X2r instrument run on X2's own 20 pairs with X2's draw order reproduces X2 exactly (0.95
  against 1.00), so the code is X2's; on the held-out pairs the 10 direct-only failures are large (0.19 to 1.07 m or
  0.33 to 2.1 deg), not borderline; 7 of them succeed at full contrast (contrast is the cause) and 3 (frames 2360,
  2750, 3150) fail at full contrast too (the one-frame direct alignment itself). Two features-only failures are near
  the bound (0.102 m; 0.332 deg).
- Full run (load 75.7, 35.1, 19.5 at the start; 71.5, 46.6, 25.6 at X2r; 6.3 min): L3r PASS: slope 1.03 band-limited
  (rel 0.036 at 0.25 px to 0.452 at 4 px), known pass 0.66, known fail 0.37. X2r FAIL: direct 92.5 %, features
  96.5 %, discordant 10 against 2, p = 0.019, MDE 0.043. X2br FAIL: direct 83.5 %, discordant 27 against 1, p < 0.001,
  MDE 0.065. Controls as stated (one level 13 %, p = 5e-51; self p = 1). The design was answerable and gave an
  answer: at contrast 0.12 with 2 grey levels of noise, features are right more often than this direct alignment, and
  the pyramid from level 2 is worse than from level 4. Gao's prediction does not hold here. X2r and X2br stay open
  and unchanged. Other checks as before; L4 passed (3.2 times) under that load.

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
