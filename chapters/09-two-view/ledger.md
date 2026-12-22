# Chapter 09 ledger

One entry per failed check or self-found error, newest first. Only the owner closes an open entry.

## 2026-12-23 the homography is estimated and decomposed; check G1 added

- Defect confirmed in part: `slamkit/camera.py` already had a normalised DLT (`homography`, used for calibration), but the chapter
  never derived or named it, took R_H's H from OpenCV, and had no RANSAC and no decomposition. The text now derives all three;
  `twoview.ransac_homography` and `twoview.decompose_homography` are new. Tests: known H, OpenCV's `decomposeHomographyMat` on
  20 planes, the hand example of the page.
- G1's criterion (P3's 0.02 bound on the same quantity) was written in the docstring before its first run.
- Prediction for smoke and full, written before either finished: G1 passes, since P3 does on the same pair; every existing value
  unchanged, since G1 uses its own generator and runs after P3.
- Smoke and full run (2026-12-23): G1 0.499 against 0.499, PASS. The full run changed no existing value or verdict. 97 % of the matches are
  inliers of H; its error on a pixel grid is 0.06 px, as OpenCV's. `exercise.py --reference`: all agree.

## 2026-12-22 the open question of full run 2 is answered: why equal singular values cost 1.5 px on stereo pairs

- Question: equalising singular values 0.45 % apart moved KITTI stereo matches from 0.12 to 1.67 px.
- Derivation: for a sideways baseline the lower right 2 x 2 block of E is [[d, -1], [1, c]]. c is a constant row offset,
  fixed by the matches; d multiplies y1 y2 <= 0.07 and is nearly free. Equal singular values need d = c, and the
  Frobenius projection moves both by |d - c|/2, so every line shifts by f |d - c|/2. For 0.45 %: 718.856 x 0.00225 =
  1.62 px, against the 1.67 px measured.
- Test: stereo pairs of KITTI 00 frames 100, 700, 1300, 1900, 2500, 3100, 3700, 4300 (270 to 697 matches within 0.5 px of a
  RANSAC F). Rank-2 fit: 0.11 to 0.16 px. After the projection, measured / f |d - c|/2 in px: 4.44/4.39, 1.08/1.03,
  2.18/2.24, 2.35/2.37, 2.63/2.61, 8.43/8.80, 0.98/0.90, 2.33/2.40. c stayed within 0.0011 of zero, |d| ran to 0.026.
- At gaps 1 and 2 on the same frames the projection costs 0.00 to 0.37 px: two different directions of E carry it.
- Status: answered. The library's guard stays; the repair would be to minimise pixel error over (R, t).

## 2026-12-22 self-found errors in the text (chapter review, fixed)

- "The Sampson distance is smaller by up to about sqrt 2": the course's distance is s / min(a, b), Sampson's is
  s / sqrt(a^2 + b^2), so the ratio is at least sqrt 2, reached when a = b, and larger near an epipole. The Sampson
  distance was used and never defined; it is now @eq-sampson.
- @eq-kappa-bound was presented as the course's own. Hartley derives it by the same interlacing argument for a 200 x 200
  image (pdf p. 4); the course's part is the general image size.

## 2026-12-20 owner's ruling and the replacement checks

- Ruling (decisions.json): C1, C2, T3 and T3c retired and replaced by C1r, C2r, T3r and T3cr, registered after the
  ruling, written in the docstring before their first run, on held-out frames (KITTI reference frames + 25, EuRoC
  reference frames - 50; EuRoC references are at least 112 frames apart, so no held-out pair overlaps an old one).
  P2 is a finding about OpenCV 4.10: `findEssentialMat` ignores `cv2.setRNGSeed` (smoke run 2 entry).
- Smoke run (2026-12-20, 3 + 3 reference frames, no warnings): every old check as before (T3b failed again on 3 bins,
  the smoke-size effect of the smoke run 3 entry). T3cr passed (2 of 3 trusted pairs kept by the depth-ratio filter);
  C1r, C2r and T3r failed. C1r: KITTI course minus OpenCV -0.022 deg and -0.25 deg (course better), EuRoC +0.256 deg
  and +1.43 deg over 2 pairs, the course worse there, as cause (2) of smoke run 2 predicts (the course's eight-match
  samples keep fewer inliers on wide-angle EuRoC matches). C2r: the EuRoC cells hold one pair each with a baseline of
  0.15 m or more, whose interval is a point (3.51 deg at gap 32). T3r: 133 points in 3 bins, as small as T3b's smoke.
  The smoke has too few pairs to decide these; the full run does, and no check was changed.
- Full run (2026-12-20, 10.4 min, no warnings): every old check gave exactly its earlier result (C1, C2, T3, T3c, P2
  fail; the rest pass). New checks: C2r passed (every cell's interval reaches below its limit). C1r, T3r and T3cr
  failed and stay open:
  - C1r: KITTI course minus OpenCV -0.019 deg (95 % to -0.004) and -0.17 deg (to -0.02) over 99 pairs, the course
    better; EuRoC +0.005 deg (95 % to +0.119) and +0.06 deg (to +0.54) over 35 pairs. The EuRoC direction is inside
    C1's 1 deg margin, the rotation interval reaches past its 0.05 deg: 35 pairs cannot show the course within 0.05 deg
    of OpenCV on EuRoC. Not tested further.
  - T3r: ratios 2.09, 0.96, 1.23, 1.30, 1.35, 1.02, 0.84 in 7 bins (1367 points), slope 0.87; only the bin of the
    smallest predicted sigma is outside [0.67, 1.5]. Untested hypothesis: there the predicted sigma is a few
    centimetres, the size of the Velodyne's own range noise, which the band does not contain (rule 2 of "Before
    writing a check"). Not tested, so not a cause.
  - T3cr: ratios 2.40, 1.50, 1.53, 1.39, 1.25, 0.89, 0.64 (961 points, 9 of 19 trusted pairs kept by the filter),
    slope 0.76. The filter removed half the trusted pairs and the near bins still sit 1.4 to 2.4 times above the
    prediction. Not tested further.

## 2026-12-17 full run 3: C1, C2, T3, T3c and P2 failed (open; the checks stand as written)

- C1 measured 0.124 deg and 0.59 deg over 96 KITTI pairs, 0.324 deg and 1.80 deg over 35 EuRoC pairs (limits
  0.05 deg and 1 deg). Cause as in smoke run 2: OpenCV returns a five-match minimal model (C1b, 178 of 178 pairs),
  the course a refit to all inliers.
- C2 passed every KITTI gap (largest 0.096 deg, 0.93 deg) and EuRoC gap 32 (0.300 deg, 1.59 deg) and failed EuRoC gap
  16 on direction: 3.06 deg against 3 deg (OpenCV 2.00 deg). Test (scratch `c2test.py`, the same 20 pairs): the
  per-pair errors run from 0.60 deg to 69 deg; the eight-point refit to OpenCV's own inliers gives a median of
  3.10 deg, so the difference from OpenCV is the refit, not the consensus set (course 66 %, OpenCV 76 % inliers).
  Frame 2224 (baseline 1 mm, no direction exists) is one of the 20, and the ground truth's own epipolar residual has
  a P90 above 2 px on 7 of the 20 pairs. The median of 20 pairs this spread cannot separate 3.06 deg from 3 deg.
- T3 (ratios 0.89 to 3.20, slope 0.78, 3618 points) and T3c (0.82 to 2.44, slope 0.80, 32 of 60 pairs) failed; the
  stereo version T3b passed (0.77 to 1.32, slope 0.90). Cause as in smoke run 3: KITTI's ground-truth pose error.
- P2 measured 0 deg for OpenCV (it ignores `cv2.setRNGSeed`, smoke run 2); P2b passed at 90 deg.
- Two pairs gave no estimate (KITTI 3268 to 3284, EuRoC 423 to 455), each with 5 inliers in 20000 samples.
- The numbers changed from the smoke runs because of the refit fix of full run 2. Status: open.
- Full runs 4 and 5 (exercise numbers and two exported keys added, no estimator changed) gave the same outcome on
  every check.

## 2026-12-17 full run 2: the eight-point refit lost the consensus on stereo pairs (library fixed; no check changed)

- The second full run stopped in the post hoc T3b code: on the KITTI stereo pairs of frames 1684, 3947 and 4174 the
  course RANSAC's best sample had 316, 660 and 292 inliers and the least-squares refit to them kept 7, 3 and 4.
- Test (frame 3947, the 713 matches whose rows agree within 1 px): the eight-point solution as a rank-2 matrix
  leaves them a median of 0.12 px from their epipolar lines (P90 0.36 px); the same matrix with its two singular
  values set equal (eq-e-project, Gao pdf p. 162; Scaramuzza and Fraundorfer pdf p. 8) leaves them 1.67 px away
  (P90 1.90 px), outside the 1 px threshold. Its singular values were 1 and 0.9955. Hartley normalisation on or off
  changes nothing (21 against 25 inliers). The rectification is not the cause: the row of a match in the left image
  against the right has a slope within 0.1 % of 1 on eight frames, with both signs.
- Fix: `ransac_essential` keeps the refit only when it keeps at least as many inliers as the best sample, otherwise
  it returns the best sample's E. Regression test `test_ransac_never_returns_fewer_inliers_than_its_best_sample`.
  Open question, not tested: why a 0.45 % difference in singular values costs 1.5 px here.

## 2026-12-17 full run 1: crashed on a pair with no consensus (handled; no check changed)

- The first full run stopped in `ransac_essential` ("5 inliers in 20000 samples") on EuRoC 423 to 455. Test: the
  pair turns by 35.7 deg; of its 46 SIFT matches 2 lie within 1 px of the ground-truth epipolar lines (4 within
  2 px). OpenCV's five-point RANSAC returned a model with 15 inliers there; the course RANSAC finds no eight that
  agree. EuRoC 1211 to 1243 (46.2 deg, 79 matches, 2 within 1 px of ground truth) refitted to 2 inliers.
- The same run warned of 0/0 in `epipolar_distance`. Test: on EuRoC 1211 to 1243, warnings raised as errors stop at
  a sample whose eight image-2 points hold six distinct locations (two matches to one keypoint). The eight-point
  solution then places the epipole on the repeated point and that match's epipolar line is zero. The distance is
  NaN and NaN is never an inlier, so no number was affected; the warning is now silenced at that call only, with
  the reason in a comment.
- Change: a pair whose RANSAC ends with fewer than eight inliers is reported as "no estimate" (listed in
  results.json, `failed_list`) and left out of the medians; the checks are unchanged.

## 2026-12-17 smoke run 3: post hoc T3b and T3c failed (causes found by tests)

- T3b (the triangulation test on KITTI stereo pairs) failed in the smoke run with ratios 1.09 and 0.75 but a slope of
  0.07 from two bins. Test: with only three frames, two bins of predicted sigma hold 30 points, and their predicted
  sigmas differ by too little to fit a slope. Binning the same 197 points by quartiles of predicted sigma (0.13 to
  0.78 m, a factor of six) gives ratios 1.18, 1.09, 0.81, 1.18. A smoke-size effect; the full run has seven times
  the points. The check is unchanged.
- T3c (the same on temporal pairs that pass chapter 08's trust test) failed with ratios 1.39 to 3.10 and slope 0.65.
  Test: the per-pair median of triangulated over Velodyne depth is 1.040, 0.983, 0.979 and 0.990 on the four
  trusted pairs, a baseline-length error of 1.0 to 2.3 cm in KITTI's ground truth. Removing it brings the middle
  bins to 1.2 and 1.3 but leaves the nearest bin at 2.6. The trust test bounds the ground truth's error across the
  epipolar lines only; an error along them (the length of t, part of the rotation) moves every triangulated depth
  and is invisible to it. On the stereo pairs, triangulated with the same code and scored against the same
  Velodyne, the formula holds, so neither the Velodyne association nor the formula is the cause.
- Status: open if the full run fails them.

## 2026-12-17 smoke run 2: C1, C2, P2 and T3 failed (causes found by tests; the checks stand as written)

Smoke run on 3 reference frames per dataset. Work stopped until each failure had a cause found by a test; the
scratch scripts are in the session scratch folder and the tests that matter are now post hoc checks in `validate.py`.

- P2 (OpenCV's translation direction over 20 RANSAC seeds, median angle > 20 deg) measured 0 deg. Test: on KITTI
  2250 to 2252, `findEssentialMat` returned bit-identical E for three values of `cv2.setRNGSeed`, and a different E
  (max entry change 0.045) when the matches were permuted. OpenCV's RANSAC sampler does not take the global seed, so
  the check measured nothing. The course RANSAC on the same pair gave 76 deg. Post hoc P2b varies OpenCV's samples by
  permuting the matches.
- C1 (course eight-point RANSAC against OpenCV five-point RANSAC, medians within 0.05 deg and 1 deg) measured
  0.155 deg and 1.71 deg on KITTI, 0.99 deg and 7.75 deg on EuRoC. Two causes, each found by a test.
  (1) OpenCV returns the E of its best minimal sample without refitting it to the inliers: on KITTI 2250 to 2252
  exactly seven matches have Sampson residuals below 1e-13 px (five sample matches and two duplicate SIFT locations;
  the next is 4.6e-4 px). The course refits the eight-point solution to all inliers, so the two estimates differ by
  roughly the error of a five-match solution. Post hoc C1b counts these exact matches on every pair.
  (2) On EuRoC 1154 to 1186 (rotation 12.8 deg, baseline 0.18 m) the course RANSAC kept 30 inliers where OpenCV kept
  140 and the ground truth has 111 matches within 1 px. Eight-match samples of noisy wide-angle matches rarely give a
  hypothesis that 1 px of the max point-to-line distance accepts; OpenCV's threshold is on the Sampson distance,
  about sqrt(2) looser for the same matches. The threshold of C1 assumed both would land on the same least-squares
  answer; that assumption was wrong.
- C2 (errors against ground truth) failed on KITTI gap 8 rotation (0.236 deg, OpenCV 0.262 deg) and EuRoC gaps 16
  and 32. Tests: (1) the ground truth's own epipolar residual (chapter 08's statistic) on the course inliers at
  KITTI gap 8 is 1.8, 5.2 and 6.1 px at P90 for the three pairs, 0.15 to 0.5 deg of rotation at f = 719 px, so the
  reference error is larger than the threshold; (2) one of the three EuRoC reference frames (2224) is the MAV at
  rest (baseline 1 mm, rotation 0.0 deg over 32 frames), where no translation direction exists; (3) the EuRoC 1154
  pair is cause (2) of C1.
- T3 (triangulated depth spread against the Velodyne, ratio to eq-tri-sigma in [0.67, 1.5]) measured ratios 1.9 to
  8.5 and slope 0.57. Test: the same code on the stereo pair of each frame (pose from the calibration, not from
  KITTI's ground truth) gave robust spreads of 1.24, 0.72 and 1.75 times the prediction, while the temporal pairs
  ranged from 1.05 (frame 4400, ground-truth residual P90 0.4 to 1.0 px) to 11 (frame 2250, P90 1.3 to 3.2 px, with
  a median error of -8 to -13 predicted sigmas). The formula holds where the pose is right; an error in KITTI's
  ground-truth pose enters as a bias per pair that the formula does not contain. Post hoc T3b (stereo) and T3c
  (temporal pairs that pass chapter 08's trust test) record this.
- Status: open (C1, C2, P2, T3 stay failed if the full run fails them). Cost: about 40 minutes. Detectable before
  the run: P2 by calling findEssentialMat twice with two seeds; T3 by the stereo run; C1 by reading OpenCV's
  RANSAC output against its own sample.

## 2026-12-17 smoke run 1: the lab crashed in RANSAC (fixed before any result)

- What failed: the first smoke run stopped with "SVD did not converge" in the final refit of
  `twoview.ransac_essential`, on KITTI 100 to 116, KITTI 4400 to 4408 and EuRoC 1154 to 1186.
- Test that found the cause: tracing the RANSAC loop on KITTI 100 to 116 (132 matches). The second sample had one
  inlier, so the adaptive sample count was computed for w = 1/132 and s = 8. Then w^s = 1.1e-17, `1 - w^s` rounds to
  exactly 1.0, `log` returns 0 and the count became minus infinity. The loop stopped after two samples and refitted
  E to a single match.
- Fix: `np.log1p(-w^s)` in `ransac_iterations`, a guard that refuses a refit on fewer than eight inliers, and the
  regression test `test_ransac_iterations_tiny_inlier_ratio`. No check was involved and no number came from the
  crashed run. Cost: 10 minutes. Detectable before the run: yes, by evaluating the formula at a small inlier ratio.

## 2026-12-17 self-found error: the midpoint triangulation lost 5e-10 of the depth (fixed)

- `tests/test_twoview.py` asked the midpoint method for points exact to 1e-9 m and got 1.05e-8 m on points 14 to
  30 m away. Test: the same rays solved by `numpy.linalg.lstsq` gave 1.2e-13 relative, the 2 x 2 normal equations
  5.2e-10. Nearly parallel rays make that system ill conditioned, and forming the normal equations squares its
  condition number. The function now solves the 3 x 2 least-squares problem by QR. The library had not yet been used.
