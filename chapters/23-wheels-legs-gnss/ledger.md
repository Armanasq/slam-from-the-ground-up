# Chapter 23 ledger

## 2026-12-25 `fusion.tight_factor` drew a larger error than it claims, from five satellites on

- Found by a test whose answer is exact: the fix is linear in the noise, so its covariance follows without random draws and must be the inverse of the factor's information.
  The code drew H^+ n, the unweighted fix, and claimed the information of the weighted one. With five satellites in one geometry: variance 15.9 m^2, claimed 12.8
- Repaired: the weighted fix. Up to four satellites the weights cancel and both are the same number
- This chapter uses three satellites. Its smoke run before and after agrees in all 129 values but the run time, so the full run was not repeated

## 2026-12-23 fixes with correlated errors (review item 5): confirmed, taught, check F3 added

- Confirmed with new code: one axis, 1 m fixes correlated over 30 s, 3D RMS 1.31 m against 0.31 m with white fixes, the same
  reported variance, true over reported 18. The review had 1.33 m from 20 runs. The closed form (eq-coloured-smooth) gives 1.29 m.
- New: `fusion.coloured_smoother` (closed form), `fusion.rw_smooth` (banded batch solve), a test of both against exact variances with
  the full fix covariance, no random draws. F3's criteria were written after the pilot had shown these numbers.
- Seen in the pilot and not expected: twice the cost over its degrees of freedom is 0.38 in the overconfident case, so the usual
  cost test points the wrong way. The correlation of neighbouring fix residuals, 0.86, shows the fault.
- Prediction for the smoke and full runs (F3 does not depend on the KITTI frames, so both give the same): white 0.31 m, correlated 1.31 m,
  matched sigma 7.7 m 0.85 m with a variance ratio near 1. Every existing value unchanged except timings.
- Smoke and full run: F3 PASS, RMS 0.308, 1.295 and 0.852 m against 0.308, 1.293 and 0.849 m predicted; true over reported variance 1.00, 17.67 and
  0.99; twice the cost over its degrees of freedom 1.00, 0.37 and 0.02. No other verdict changed (the smoke fails M1, PM1 and O1 as before).

## 2026-12-17 M1 GTSAM marginals against the closed form: smoke FAIL, full-run FAIL, open

- Criterion (written before the run): scenario T (translation noise only), GTSAM Marginals at a fix node mid-way
  through the steady region and 5 frames later, translation variance per axis within 2 % of the discrete closed forms
  1/(2/P- + 1/r) and (P+ + 5 q)/2.
- Result (smoke, frames 0..2999): 0.03399 against 0.03161 m^2 (ratio 1.075) and 0.03378 against 0.03164 m^2.
- Test 1 (rotation sigma or path shape): the same graph with the odometry rotation sigma at 1e-5 and at 1e-7 rad, on
  KITTI 00 and on a straight synthetic path of the same step length. The sigma changed the ratio by 0.001; the path
  changed it (KITTI 1.075, straight 1.027). So neither the "known rotation" sigma nor a bug in the closed form explains
  most of it.
- Test 2 (orientation of the whole trajectory): the same graph with a prior that pins the orientation of pose 0
  (1e-8 rad) and leaves its position free. Ratio 1.011 at the fix node and 1.020 at the gap middle, against 1.075 and
  1.265 without the pin; the graph's orientation sigma of pose 0 without the pin is 0.85 to 1.35 mrad. Cause: the
  closed form assumes the absolute orientation is known. A graph with only relative odometry and position fixes must
  estimate the orientation of the whole trajectory from lever arms between noisy fixes, and that uncertainty times the
  distance from where the orientation is best known adds variance. It is the weak end of the gauge freedom that
  section "The end of gauge freedom" removes in rank only.
- Test 3 (the remainder after the pin): pinned orientation with the relative rotation sigma at 1e-5 and 1e-7 rad, and
  with LM tolerances of 1e-14. 1e-7 gives ratios 1.0000 at all three nodes; the LM tolerance changes nothing.
  The rest is the 1e-5 rad per frame rotation sigma, which the closed form treats as zero.
- Full run (all 4541 frames): 0.03348 against 0.03161 m^2 (ratio 1.059) at node 2920 and 1.059 at node 2925.
- Not done: the criterion, the nodes and the 2 % bound were not changed. Post hoc checks PM1 and PM2 record tests 2
  and 3.
- Cost: about 25 minutes. Detectable before the run: yes, by asking what the closed form assumes known that the graph
  does not, before writing a 2 % bound on a model comparison.

## 2026-12-17 O1 outage in scenario T: smoke FAIL, full run PASS, open

- Criterion (written before the run): real-time RMS at frame 1299 within 15 % of sqrt(3 (P+ + q t)), and smoother RMS
  at the gap middle within 15 % of sqrt(3 x smoother_gap).
- Result (smoke): real time 0.932 against 0.891 m (passes alone); smoother 0.573 against 0.495 m (ratio 1.16).
- Cause: the same as M1. The graph's own variance at the gap middle is 1.265 times the closed form with the
  orientation free and 1.020 with it pinned (M1, test 2). In a 510-frame gap the lever arm of an orientation error is
  longest, so the gap middle shows it most.
- Full run: real time 0.960 against 0.891 m, smoother 0.551 against 0.495 m (ratio 1.11), inside the bounds. On the
  full sequence the orientation is better determined (more fixes, longer lever arms), so the excess is smaller; the
  check passes for that reason, not because the closed form covers the orientation term.
- Open: O1 needs a closed form that includes the orientation uncertainty.

## 2026-12-17 PM1 (post hoc) pinned orientation: smoke FAIL, full run PASS, open

- Criterion (written after M1 failed, before PM1's first run, with M1's 2 % bound): with the orientation of pose 0
  pinned, the marginals at M1's nodes and at the gap middle within 2 % of the closed forms.
- Result (smoke): 1.0113, 1.0101 and 1.0202. The gap middle is 0.02 % over the bound. I set the bound knowing that
  test 2 had given 1.020 on the smoke frames, which is the mistake: a post hoc check built on a number already seen.
- Cause: test 3 under M1 (the 1e-5 rad relative rotation sigma). PM2 records it (ratios 1.00000 to 1.00002, smoke
  and full run).
- Full run: 1.0182, 1.0182 and 1.0187, inside the bound.
- Cost: about 5 minutes.

## 2026-12-20 decision: M1 retired and replaced by M1r

- Decision (2026-12-20), recorded in `decisions.json`; `results.json` keeps M1 as measured. The closed form
  assumes the absolute orientation known and the graph estimates it (tests 2 and 3 above).
- M1r, written in the docstring before its first run: the graph given the closed form's assumptions (orientation of
  pose 0 pinned at 1e-8 rad, relative rotation sigma 1e-7 rad, PM2's construction), a noise draw with seed 777000 that
  no run had used, and four nodes none of M1, PM1 or PM2 had looked at: the fix nodes nearest a quarter and three
  quarters through the steady region and 5 frames after each. Bound per node exp(-D / L), D the distance in frames
  to the nearest end of the sequence or of the outage and L = sqrt(R / q) = 158 frames, the edge effect the
  answerability note already used.
- Smoke (frames 0 to 2999): M1r PASS, ratios 1.00012 to 1.00021 at nodes 1970, 1975, 2320, 2325 against bounds of
  1.36 % to 1.44 %. The smoke failed M1, PM1 and O1 as before.
- Full run (4541 frames, at load averages of 200 to 400 from other jobs): M1r PASS, ratios 1.00000 at nodes 2360,
  2365, 3480, 3485 against bounds of 0.12 % to 0.13 %. M1 failed as before (1.059); O1 and PM1 passed as before.

## 2026-12-22 review: statements corrected in the text (no code, check or result changed)

- "If both wheels slip ... as on a uniformly slippery surface, s and dtheta shrink": the sign was that of encoders that
  read short (radius set too small, wheels skidding). Wheels that spin read long. `validate.py` W2 uses (1 - eps), which is
  the first case; the text now says so and gives the other sign.
- "A scale error of eps times the distance": it is eps times the straight-line distance from the start. The lab's own numbers
  show it: 0.5 % of the 3.7 km driven is 18.6 m, W2 ends 6.0 m off (w2_end_m).
- "A lever arm makes a single fix weakly informative about orientation": rotating about the antenna leaves the residual
  unchanged. Test on a five-pose chain with l = (1.0, 0.3, 0.5) m: nullity 6, 3, 1, 0 for 0, 1, 2, 3 fixes, the same as without.
- "One or two satellites still constrain the position": with a clock free at every epoch m satellites give m - 1
  directions, so one gives none. GVINS gains from one because it also estimates the clock drift rate (pdf p. 4).
