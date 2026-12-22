## Chapter 33: initialisation, global optimality and certificates

### Smoke run 1 crashed in the toy's certificate (2026-12-17)

- What failed: `certify.min_eigenvalue` raised ARPACK error -9999 ("could not build an Arnoldi factorization") on the
  3-pose toy, before any check was evaluated
- Test that found the cause: `scratch/ch33-fail/t_arpack.py`. The pencil (S_g, B) of the toy is 8 x 8 and B has
  rank d n = 6; ARPACK's default Krylov size is min(8, max(2k + 1, 20)) = 8, more vectors than the 6-dimensional
  B-inner-product space holds. With ncv = 6 the same call returns the four smallest eigenvalues, equal to dense
  LAPACK on the formed reduced matrix (-62.11, -13.07, 1.79, 26.56)
- Fix: `min_eigenvalue` caps ncv at d n. No check or threshold changed
- Status: fixed (a crash of the instrument, not a failed check)

### H1 fails: the certified optimum is not efficient at intel's noise (smoke run 2, 2026-12-17)

- What failed: the mean NEES per degree of freedom of intel's farthest pose over 200 Monte Carlo optima was 1.82,
  against the band [0.86, 1.15] of an efficient estimator. The translation part carries it (2.08 per dof; heading
  1.12)
- Test that found the cause: `scratch/ch33-fail/t_h1.py` reruns the same Monte Carlo with kappa and tau multiplied
  by s (noise sigma divided by sqrt(s)) and the CRLB recomputed for the same s. NEES per dof: 1.82 at s = 1, 1.07 at
  s = 100, 0.91 at s = 10^4; over all poses jointly 1.04, 1.00, 1.00. The harness (Fisher information, tangent
  frames, noise model) gives an efficient answer once the noise is small, so the excess at s = 1 belongs to the
  estimator. `scratch/ch33-fail/t_h1b.py` certified the six draws with the largest NEES (27 to 55) and six
  typical ones: all twelve are certified global optima (lam_min >= -8e-13), so the heavy tail is not wrong local
  minima. The median NEES is 2.86 against 2.37 for chi2(3): the whole distribution is wider, not only its tail
- Cause: at intel's own noise (rotation sigma 3.3 deg per edge at the median, 4.2 deg at most) the farthest pose,
  25.5 m from pose 0, has a CRLB of 16 deg in heading and 5.9 m in position. Heading errors that large enter its
  position through a map far from linear, and the maximum-likelihood estimate is efficient only in the
  small-noise limit [@carlone2026handbook, pdf pp. 190 to 191]. H1's expectation, efficiency at the real noise level,
  was wrong
- Post hoc: H1b repeats H1 with the noise sigma divided by 10
- Status: open (H1 stays failed until the course owner decides)

### K2 fails: two staircases stopped at a rank cap (smoke run 2, 2026-12-17)

- What failed: at 20 deg, 2 of 10 staircases ended without a passing certificate, both at rank 6
- Test that found the cause: `scratch/ch33-fail/t_k.py` reran the ten 20-deg instances with the cap on the
  staircase's rank raised from d + 3 = 6 to 12. All ten end certified, at ranks 5 (one), 6 (seven) and 7 (two). The
  two failures were the cap in `certify.staircase`, a limit of the instrument that Algorithm 1
  [@rosen2019sesync, pdf p. 16] does not have, not a failure of the relaxation or the certificate
- Fix: `staircase` has no cap below d n + 1. K2 and its threshold are unchanged
- Status: fixed in the instrument; K2 is re-evaluated by the full run

### K1 fails: the rounded estimate's gap at 20 deg is ten times SE-Sync's (smoke run 2, 2026-12-17)

- What failed: the mean relative gap (F(R^) - p_SDP) / p_SDP of the rounded, unrefined estimate at 20 deg was 1.4e-1
  against the band [2e-3, 5e-2] around the value read off SE-Sync's Fig. 2a (9.8e-3, pdf p. 22). At 8 deg it passed
  (3.4e-7 <= 1e-4)
- Tests:
  - `scratch/ch33-fail/t_k.py`, per instance at 20 deg: every p_SDP is certified (Theorem 7, so it is the
    relaxation's optimum, not a solver's guess); the unrefined gaps run from 4.4e-2 to 4.8e-1 (median 9.3e-2), so the
    mean is not one outlier; the fourth singular value of the relaxation's solution is 10 to 15 against 29 to 31 for
    the first three, a solution far from rank 3. The same rounded estimate refined by Newton has a mean gap of 1.4e-2
  - `scratch/ch33-fail/t_k_unique.py`: on two instances the staircase from the chordal answer at rank 3 and from a
    random point at rank 5 (SE-Sync's r0) reach the same Z = Y^T Y to 1e-11 and the same rounded cost. The optimum is
    unique, so the rounded gap is a property of the data, not of the solver's path
  - SE-Sync's own `round_solution.m` and `SE_Sync.m` (GitHub master, read; sha256 e98ba20c..., 51bae677...) do what
    `certify.round_solution` does and report the rounded estimate without refinement, as K1 assumed. The noise model
    is the same as the paper's Algorithm 4 (pdf p. 27): angle from vM(0, 2 kappa) about a uniform axis
- What is left: the instrument reproduces SE-Sync's definition on a certified, unique optimum. The difference must
  come from the data or from SE-Sync's solver tolerances: the paper does not define "nearby" for loop closures
  (pdf p. 20) and no generator is published, and SE-Sync stops its local search at a gradient norm of 1e-2 or a
  relative decrease of 1e-5 and accepts lam_min > -1e-4 (`SE_Sync.m` defaults), so its Y* need not be the exact
  optimum
  - `scratch/ch33-fail/t_k_density.py` tests the first: the same pipeline at 20 deg with loop-closure candidates
    among all 26 lattice neighbours instead of the 6 face neighbours (p_LC = 0.1 in both; 1944 edges against 1172 on
    average, five realizations each). The mean rounded gap falls from 1.75e-1 to 3.8e-4 and the rank of the relaxation's
    solution from 5 or 6 to 3 or 4. SE-Sync's 9.8e-3 lies between the two. K1's expected value depends on a detail the paper does
    not give by more than two orders of magnitude, far more than the check's factor-of-5 band
- Cause: K1 compared against a curve whose scenario cannot be reproduced from the paper; the gap at 20 deg is set
  mostly by how many loop closures the cube has. The instrument is not implicated. SE-Sync's solver tolerances are
  not tested and remain a second possible contribution
- Post hoc: K1b applies K1's bands to the rounded estimate refined by Newton
- Status: open (K1 stays failed until the course owner decides)

### G1 fails on sphere2500: GTSAM's chordal relaxation is anchored softly (full run, 2026-12-17)

- What failed: GTSAM's `InitializePose3.computeOrientationsChordal` and `certify.chordal_rotations`, given the same
  weights, differ by up to 4.3e-3 rad on sphere2500 against a threshold of 1e-8; parking-garage passed at 9.8e-9
- Test that found the cause: `scratch/ch33-fail/t_g1.py`. GTSAM's `buildLinearOrientationGraph`
  (`InitializePose3.cpp`, lines 38 to 71, read at 4.3.2) ties pose 0 to an extra anchor key, and the anchor to the
  identity by a prior of precision 1 written into the code; slamkit holds R_0 = I exactly. A numpy replica of
  GTSAM's soft-anchored system equals GTSAM's output to 7e-15 rad on sphere2500 (3e-13 on garage), so the replica is
  GTSAM's system and the 4.2 wheel behaves as the 4.3.2 source reads. The same replica with both anchor weights set
  to 1e10 equals `chordal_rotations` to 5e-11 rad (5e-14 on garage). A stiffer prior on pose 0 alone (sigma 1e-6)
  does not help (4.3e-3), because the anchor's own prior stays at precision 1
- Mechanism: the relaxed problem is homogeneous and decouples by rows, so its solution with R_0 = B is B times the
  solution with R_0 = I. A soft anchor makes B a general matrix, set by how inconsistent the graph is (SE-Sync's cost is
  1687 on sphere2500 and 1.26 on garage), and the projection onto SO(3) of B R_i is not that of R_i. The two
  estimators differ; neither implementation is wrong
- Status: open (G1 stays failed until the course owner decides)

### Owner's ruling of 2026-12-20

- G1: finding. GTSAM's soft anchor is a fact about the library, shown by the replica above; `decisions.json`
- K1: retired, replaced by K1r, written in `validate.py` before any held-out instance was run. K1r takes this book's
  own cube generator as the reference (K1's ten realizations per level) and asks whether ten new realizations per
  level (seeds 1000 deg + 10 to 19) give the same mean rounded gap, by an exact permutation test per level at
  0.01 / L (Bonferroni). The test was checked against scipy's `permutation_test` (equal p, 0.1773) and on a known pass
  and a known fail before the run
- H1: no ruling; it stays open (a real limit: the MLE is efficient only at small noise)
- Full run (2026-12-20): K1r passes. Held-out mean gaps 0, 2.6e-4, 1.4e-4, 1.4e-3, 5.2e-3, 1.4e-2, 1.0e-1, 1.1e-1 at
  4 to 20 deg against the reference's 0, 3.4e-7, 0, 1.2e-3, 1.0e-2, 3.3e-2, 4.8e-2, 1.4e-1; smallest p 0.033 (16 deg)
  against 0.01 / 8 = 0.00125; every held-out staircase certified. At 8 and 10 deg at least one held-out instance was not
  tight; one or two instances cannot reach significance (p = 1 and 0.47), the limit of a test on ten. The other
  checks give the results of 2026-12-17. No warnings

## 2026-12-22 Text errors found in the review (corrected; no check, code or result changed)

- Toy: "the cost here is close to a chi-square with 3 degrees of freedom" holds only if the noise is what the weights
  claim. The toy draws 0.05 rad and claims 0.6 rad, so its global cost is 0.0148. Now conditional.
- Cube: the 3D Langevin recipe (Handbook p. 172, SE-Sync p. 26 eq. 58, `certify.langevin`) omits the volume factor
  1 - cos(theta) of SO(3), so the rotation noise is sqrt(3) smaller than kappa claims. Test (scratch script, cube of
  side 6 at kappa for 4 degrees, 5 seeds): optimal cost over degrees of freedom 0.57 with the recipe, 1.00 with angles
  drawn from exp(2 kappa cos)(1 - cos). The comparison with SE-Sync's curve is unaffected (same recipe); intel's H1 is 2D
  and unaffected. The docstring of `certify.langevin` still calls it the isotropic Langevin distribution: open.
- 16 degrees: the text said nothing in the cost flags the wrong minimum. It is 548.3 and the correct answers span 336
  to 494, so it lies just above the range. Reworded.
- H1b tests the small-noise limit; the text presented it beside the large-sample limit as if they were one. Named.

## 2026-12-22 The 3D Langevin sampler corrected; the cube is rerun (written before the run)

- Defect: `certify.langevin` drew the 3D angle without the volume factor 1 - cos(theta), so its noise was sqrt(3) smaller
  than kappa claims (entry above). Its test compared 3D samples with the 2D second moment and so agreed with the error.
  Now the unit quaternion is drawn from the exact Bingham density by rejection; tests compare it with the quadrature of
  the density at kappa 0.3, 5, 100 and 1e5.
- Level definition: a level is an RMS angle sigma. Under the exact density E theta^2 = 3 / (2 kappa), so
  kappa = 3 / (2 sigma^2). The angles drawn keep their RMS; the rotation weights are three times larger than before,
  relative to tau = 75.
- K1 (retired), K1b, K1r and K2 keep their bands. K1r's reference and held-out sets are both redrawn, so it still
  compares like with like. SE-Sync's curve (its eq. 58 is the recipe) used rotation weights a third of the correct ones
  for the same RMS angle; the comparison K1 made is one more step away from the paper than before.
- New check K0 with its band in `validate.py`.
- Predictions: the RMS column equals the level within 2 %; K0 passes near 1.00; K2 and K1r pass; all of the toy,
  benchmark and intel results are unchanged to the last printed digit (2D noise, or no noise drawn). The direction in
  which tightness moves is not predicted: rotations and translations are now traded at another rate.

### First smoke with the new weights: crash in `min_eigenvalue` (no result; found and fixed 2026-12-23)

- ARPACK error -9999 on one of 20 cubes at 20 degrees (seed 20010, the rank-4 certificate, lambda_min -3.39, shift -10).
  K0 was not reached, so no prediction has been tested yet.
- Tests on the saved matrix: finite, symmetric; dense LAPACK fine, inertia counts agree with it; solve residual 2e-13. The
  default call failed 3 of 3 times (with two different error codes), 8 of 8 other start vectors, 4 of 5 other Krylov sizes, 3 of
  3 shifts further down. So it is the formulation: the pencil's mass matrix B is singular (0 on translations).
- Same error as the toy's in the first smoke run of the chapter, where capping ncv at dn was recorded as the cause. That was
  the trigger for that size. Fix: ARPACK on the rotation block of (S_g - sigma B)^-1, no mass matrix.
- `tests/test_certify.py::test_min_eigenvalue_with_a_far_shift` fails on the old code, passes on the new. No threshold moved.
  C3 (LAPACK against `min_eigenvalue`) keeps its bound and is evaluated again by the rerun.

### Smoke run with the fixed eigensolver (2026-12-23), and a surprise in K1

- PASS on everything but H1 (open since 2026-12-17). Predictions: RMS 8.1 and 20.3 degrees against 8 and 20 (within 2 %);
  K0 1.023 +- 0.008 at 8 degrees, inside its band but three standard errors above 1, to be compared with 4 degrees in the
  full run; K1r and K2 pass; toy, benchmarks and intel unchanged to rounding.
- Not predicted: the mean rounded gap at 20 degrees falls from 1.4e-1 to 1.1e-2, and K1, retired as failed, passes on its old
  bands (SE-Sync's curve reads 9.8e-3). The drawn RMS is the same as before; only the rotation weights changed, by 3.
- This is not a replication. SE-Sync states kappa = 16.67 for an expected RMS of 10 degrees (pdf p. 20), which is
  1 / (2 sigma^2) = 16.4 up to its eq. 63: the setting this chapter had before, which gave 1.4e-1. The setting that now matches is
  not the one the paper describes. K1 stays retired and is reported as "passes now".
- What it does change: the entry of 2026-12-17 names the number of loop closures as what mostly sets the gap. The weight ratio
  moves it by a factor of 12 as well, so there are at least two inputs that can put this cube on SE-Sync's curve, and the
  comparison identifies neither.

### Full run with the corrected sampler (2026-12-23, 24 min)

- K0 0.990 at 4 degrees, spread 0.047 (expected scatter of one realisation: sqrt(2 / 1040) = 0.044), so 1 within one standard
  error. The 1.023 at 8 degrees is 1.6 standard errors by the expected scatter.
- FAIL: G1 (finding) and H1 (open), as before. K1 passes and stays retired. K1r smallest p 0.26; K2 80 of 80, largest rank 6.
- Tight in 10 of 10 up to 12 degrees, 8 at 14, 6 at 16, 0 at 18 and 20. The old weights lost tightness from 8 degrees on.
- The wrong minimum shown in the text is now at 18 degrees, 2 % above the best, inside the range of correct costs. Text corrected.
- Toy, benchmarks and intel unchanged to rounding, as predicted. No warnings.
