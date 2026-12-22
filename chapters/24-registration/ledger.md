# Chapter 24 ledger

## 2026-12-17 R1 and R6 FAIL in the smoke run, open

Both checks were written before the first run and are left as written. Work stopped until a test found each cause.

- R1 (a known transform of scan 0, exact correspondences: NDT must land within 0.02 m and 0.1 deg): 0.022 m and
  0.017 deg. Test: with 10 times the iterations and tol 1e-13 the answer does not move (0.02221581 m both times), so
  the solver has converged; the NDT score is lower at the result (-432.55) than at the true pose (-431.95), and its
  finite-difference gradient at the true pose is not zero. The minimum of the NDT cost itself is displaced from the
  truth, because each point is scored against cell Gaussians, not against the surface it came from. My 0.02 m bound
  was a guess, not derived. Post hoc check P1 records the score comparison.
- R6 (Monte Carlo spread of the point-to-plane estimate along the weakest direction must be within 0.67 to 1.5 times
  sigma / sqrt(lambda_min)): ratio 2.29 at sigma = 0.05 m. Tests: on a synthetic planar room with exact planes the
  ratio is 1.10 (weakest) and 1.26 (strongest direction), so the formula and the code hold where the model holds.
  On the KITTI pair the change of the re-associated point-to-plane residual has a standard deviation of 1.46 sigma at
  sigma = 0.05 m and 3.3 sigma at sigma = 0.01 m: re-association against a 0.5 m-voxel target of surfaces that are not
  planes adds residual noise of its own, which the "residual noise = sigma" model leaves out. Post hoc check P6
  repeats the comparison with the measured effective noise (76 mm): ratio 1.51, which still fails its 1.5 bound and
  stays failed. Three further tests, 300 runs each, on the same pair: the robust spread (MAD) gives the same ratio as
  the standard deviation (2.16 against 2.13), so it is not a few outliers; a sandwich covariance with per-point
  residual variances predicts 4.47 mm against 7.13 mm measured, so it is not unequal noise between points; with the
  associations held fixed at the converged pose, the spread is 0.98 times sigma / sqrt(lambda_min), associating once
  with the noisy points gives 1.64, and full ICP (re-associating every iteration) gives 2.13. The prediction is exact
  for the Gauss-Newton step; the excess is added by the association step. Post hoc check P6b records the
  fixed-association ratio.
- Cost: about 20 minutes. Detectable before the run: R1 yes, by evaluating the NDT gradient at the truth once; R6
  partly, by asking what noise a re-associated residual carries.
- Open: R1 and R6 stay failed as written. The owner may waive them and accept P1 and P6, or ask for new criteria.

## 2026-12-17 full run, outcomes

- R1 and R6 fail in the full run as in the smoke run (NDT 0.022 m; R6 ratio 2.20). Nothing was changed to make them pass.
- P6 (post hoc): ratio 1.43 in the full run, 1.51 in the smoke run. It passes its bound only with more samples, so it
  is not counted as explaining R6; P6b (fixed associations, ratio 1.06) is.
- Skew: by the rule declared before the run the verdict is "undecided" (alpha* +0.43 at seam 180 deg, -0.24 at seam 0,
  gains 2.2 % and 1.1 %). After this outcome, and labelled as such, validate.py also records the residual at alpha = 1
  (+2.1 % and +4.7 % over the raw scans) and the per-pair alpha* (-0.54 to +2.52). These are reported as measurements,
  not as checks, and the verdict was not re-derived from them.
- Basin: the point-to-plane translation edge equals the largest translation in the grid (10 m); the text says so.
- Screenshot review found an unsupported sentence (successful basin runs "ended in a neighbouring minimum"; the video
  "is one of them"). The basin data show the opposite: all successful point-to-plane runs end within 0.06 deg of each
  other at 0.50 deg from ground truth, one shared minimum off the reference. The sentence was replaced by these numbers
  (new measurements basin_p2pl_re_*), smoke and full rerun, outcomes unchanged. The exercise pair (scans 0 to 1, 2)
  also lands 0.21 and 0.32 m from ground truth from either the identity or the ground-truth start; cause found
  later by a separate test (below).

Follow-up test, 2026-12-17: the exercise-pair gap is reference error, and the basin offset is ICP bias.

- The ground truth for frames 0 to 13 of KITTI 00 is a constant-velocity stretch: speed 8.294 m/s changing by at most
  0.002 m/s per frame and per-frame rotation equal to 1e-4 deg; only 3 % of the rest of the sequence is that steady.
- A stereo visual odometry using the cameras only (SIFT, stereo depth, PnP; no LiDAR) was first checked where the
  ground truth varies (frames 15 to 56: within about 1 % in |t| and 0.01 to 0.08 deg). On frames 0 to 13 it agrees
  with ICP to 3 to 9 cm and both show the car accelerating from 6.5 to 8.3 m/s, while the ground truth stays flat.
  Frame 0 to 1: VO 0.677 m, ICP 0.657 m, ground truth 0.860 m.
- Ruled out by a test each: the Velodyne frame conversion (camera and Velodyne ground-truth norms differ by 1.6 mm,
  and the VO in the camera frame shows the same shortfall), preprocessing (every variant leaves |t| between 0.64 and
  0.75 m), motion distortion (de-skewing moves the result by at most 0.03 m), the 0.205 deg vertical-angle
  correction of CT-ICP (moves it by 0.02 m). Over all 4540 consecutive pairs the median ICP error is 0.041 m; pairs 0
  and 1 are in the worst 0.6 %, and the error correlates with neither speed (r = 0.08) nor yaw rate (r = 0.10).
- The 0.50 deg basin offset on pair 1000 to 1001 has a different cause. There the VO matches ground truth to 0.008 m
  and 0.06 deg; the offset is roll about the forward axis and moves with the settings (0.24 deg with 0.2/0.3 m
  voxels, 0.25 deg with d_max 0.5 m, 0.70 deg with d_max 5 m), so it is the minimum of this ICP cost as
  preprocessed. The basin paragraph's earlier claim that the reference's error set the threshold was wrong and was
  corrected.
- Residual risk: the VO is course code checked against ground truth on frames where ICP and ground truth agree, not
  against a published VO. slamkit's conversion (eq-kitti-velo) is correct.

## 2026-12-20 Owner's ruling: R1 stays open, R6 retired and replaced by R6r

The owner ruled on 2026-12-20 (`decisions.json`): R1 is a real limit of the method and gets no ruling; R6 could not
pass as written (its prediction assumes fixed associations) and is replaced by R6r, registered after the ruling.

R1, neighbour-cell hypothesis, tested briefly as asked (a scratch script on R1's own setup: scan 0 at 1.0 m voxels,
the known transform, NDT cell 2.0 m, solved to an update below 1e-11):

| NDT variant | error |
|---|---|
| k = 2, 3 or 7 nearest cell means (slamkit uses 3) | 2.20, 2.22, 2.22 cm |
| each point scored only against the cell that contains it | 2.13 cm, 0.021 deg |
| own cell, eigenvalue floor 1e-6 instead of 0.01 | 1.20 cm |
| own cell, weights exp(-m/2) replaced by 1 (floor 0.01 or 1e-6) | 7e-14 cm |

Neighbour-cell scoring is not the cause: scoring against the point's own cell alone leaves 2.13 cm. The weights are:
with every weight 1 the cost is a sum of quadratics whose gradient at the truth is exactly zero (each cell mean is
the mean of its own points), and the solver returns the truth to 1e-13. The NDT score weights each point by
exp(-m/2), unequal within a cell, so the weighted mean no longer sits at the cell mean and the minimum moves. The
covariance floor changes the size of the shift (1.2 cm without it), not its existence. A 2 m cell of a 1 m voxel cloud
holds at most eight points, which is where unequal weights move a mean most. Also found: `slamkit.registration.ndt_step`
fails with k = 1 (cKDTree returns 1-D arrays), a latent bug, not used anywhere in the course; reported, not changed.
Status: R1 open, cause located (the score's own weighting).

R6r, written in `validate.py` before its first run: associations fixed at the converged pose, 300 noise draws of
sigma = 0.05 m per pair, held-out pairs (2005, 2006), (3005, 3006), (4005, 4006) and seeds 20261220 + k, bound
1 +- 3 / sqrt(2 * 299) = 1 +- 0.123 from the standard error of a standard deviation. Smoke and full run (the same
pairs and draws): ratios 1.054, 0.953, 0.995, PASS. The rule-8 control, noise 2 sigma against the sigma prediction,
gave 1.86 (fails, as it must). Why it is 1.86 and not 2.0 was not tested; a nonlinearity at 0.1 m noise is a
guess, and it does not touch R6r, whose draws are at 0.05 m. Status: R6 retired (`decisions.json`), R6r passes. The smoke and full runs fail only on R1, R6 and, in
the smoke, P6, with the numbers of 2026-12-17.

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- Chen and Medioni's reason for the point-to-plane distance was given as sampling offsets. Their page 3 gives slower
  convergence, caused by control points whose constraints are incompatible. Corrected; the sampling argument stays as ours.
- lambda_min(S)/N was called "the share of the normals' weight" along the weakest direction. S = H_tt minus a positive
  semidefinite term, so it is an upper-bounded quantity (at most that share), and it depends on the origin of the target
  frame. Checked on a synthetic corridor: moving the origin 50 m sideways took it from 0.041 to 0.0003 with H_tt fixed.
- "Any covariance an ICP reports as sigma^2 H^-1 is a lower bound" was stronger than one measured pair allows. Now stated
  for this pair, with Brossard et al. for the general verdict.
- The point-to-cell NDT was cited to a Handbook page that describes the cell-to-cell variant. Now cited to Magnusson.
- The text said both answers are asserted about KITTI's motion compensation. CT-ICP (p. 4) and KISS-ICP (p. 6) both state
  that the odometry scans are corrected. The "undecided" verdict of the lab stands as measured.
- The de-skew formula drops the left Jacobian on the translation; the text now says so, with its size (6 mm).
- `kb/papers/MAGNUSSON-2009/magnusson2009.pdf` was a truncated download that no reader opened; replaced by a full copy.
