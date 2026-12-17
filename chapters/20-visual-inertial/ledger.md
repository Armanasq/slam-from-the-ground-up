# Chapter 20 ledger

## Development, before validate.py existed (declared in its docstring)

D1. The FEJ MSCKF diverged near 19 s of a simulated flight. Test: the smallest eigenvalue of the covariance's
correlation matrix and the asymmetry |P - P^T| per step; the asymmetry grew exponentially from 1e-16. Cause: rounding
in Phi P Phi^T and the update is never symmetrised, and FEJ Jacobians differ from the current-estimate ones, so the
error compounds. Fix: P = (P + P^T)/2 after propagation and after every update. Closed.

D2. The sliding window diverged on V2_01 after about 8 s. Test: the cost of the accepted steps contained points with
negative depth whose residual was set to zero, and the cost fell as more points went behind the camera. Cause: a
cost that rewards dropping a point. Fix: a point behind the camera adds 1e3 to the cost and gets zero weight in the
linear system. Closed.

D3. Marginalisation policy. (a) Marginalising landmarks and deleting their remaining observations left new keyframes
with too few points. (b) An OKVIS-style drop of the oldest keyframe's measurements removed the gauge prior; the
prior's pose block was zero and the normal matrix singular (LinAlgError at the second marginalisation). Kept policy:
the oldest keyframe and every landmark it sees are marginalised with all their observations; tracks that continue are
re-created as new landmarks, so their later observations are counted again. The double counting is an approximation
named in the chapter. Closed, approximation kept.

D4. The stereo-only window's constant-velocity guess compounded into a wrong start at fast turns (V2_02). Test:
the first-iteration cost against the converged cost per keyframe. Fix: PnP-RANSAC on the stereo points gives the
initial guess. Closed.

## Smoke run 1 (2026-12-17, V2_01 first 600 frames, 15 s simulations, 16 NEES runs): FAIL

L1 and M3 (V2_01). The window's ATE was 2323 m. Test separating prior from window: with the first-keyframe prior
sigma_phi = 0.01, sigma_ba = 0.05 the ATE is 23 mm; with sigma_phi = 1e-3, sigma_ba = 0.1 it is 548 m. The b_a
sigma is the cause. During the stationary start the attitude error about horizontal axes and the accelerometer bias
enter the IMU residual as one direction (SLAM Handbook Table 11.1, p. 342: no rotation leaves them coupled), and a
0.1 m/s^2 prior lets the solver trade tilt against bias until gravity leaks into position. Fix, a configuration
change, not a check change: sigma_ba = 0.05 in SIG_EU. Smoke run 2: L1 and M3 pass (23.0 mm, ratio 1.33). Closed.

I2. Ratio of smallest singular values 8e-3 against at most 1e-6. Tests: (a) the "constant velocity" simulated truth
holds an RMS acceleration of 1.2 mm/s^2 (strapdown of a rotating body with Euler integration; the figure eight holds
1.43 m/s^2); (b) with the lever arm removed (t_BC = 0) the smallest singular value falls from 1.2e-4 to 2e-5. Cause:
the criterion assumed exactly zero acceleration and no lever arm; the simulation holds a little of both, and each
carries scale information. The scale is still lost in practice: with sensor noise the constant-velocity alignment
returns s = 1.89 against 0.998 on the figure eight. The check stays FAIL as written. Status: cause found, open.

W1. The window's position RMSE (41.2 mm) is above the MSCKF's (32.3 mm) on the same 15 s simulation. Tests: ten
LM iterations instead of four give 41.1 mm (not convergence); a 20-keyframe window gives 24.9 mm (post hoc value
w_win20_mm). Cause: the 1 s window with the D3 marginalisation loses information that the MSCKF's covariance keeps.
The check stays FAIL. Status: cause found, open.

F1. Median |s - 1| 0.122 (least-acceleration third) against 0.068 (most), ratio 1.8, needed 2. Test: the same
alignment with ground-truth poses as the visual input gives 0.085 against 0.036 (ratio 2.4) on the same 30 s, and
0.085 against 0.017 (ratio 5.1) on the 447 windows of both full sequences. Cause: stereo-VO pose noise adds a scale
error floor that does not depend on excitation, and the smoke's 30 s hold few windows. The full run decides; no
threshold changed.

ORB-SLAM3 mono-inertial (diagnostic only, not a check). Runs exit -6 or -11 with "corrupted double-linked list"
at shutdown under load about 190. Test: the saved trajectories have the row counts of a clean run (2182 and 2265
rows) and the crash comes after the save. The heap corruption's cause is not found; the trajectories are used only
as a diagnostic. Open.


Smoke run 2 (sigma_ba = 0.05): L1 and M3 pass on V2_01; I2, W1 and F1 fail as above. Smoke runs 3 and 4 (after M1's
fix and the post hoc diagnostics) give the same pattern.

## Full run 1 (2026-12-18): crashed

M1. LinAlgError "Singular matrix" in the window's landmark-block inverse on V2_02 (the smoke run covers only V2_01's
first 30 s). Test: a wrapper on np.linalg.inv printed the failing 3x3 blocks: finite, rank-deficient, entries 1e7 to
1e8 (a lone mono observation of a point close to the camera). Cause: the ridge of 1e-9 was absolute and vanished in
rounding against entries of that size. Fix: a ridge of 1e-9 (1 + trace) per block (slamkit/vio.py, _inv3). The
same window then ran V2_02 to the end. This moved the smoke's V2_01 window ATE from 23.0 to 26.2 mm. Closed.

## Full run 2 (2026-12-18)

F1 passes on the full set (ratio 2.1 on 447 windows), as the smoke-run entry predicted. Closed.

M3 V2_02. Window ATE 72.3 mm against 4 x 17.9 mm (ratio 4.04); V2_01 passes (1.27). Tests, post hoc: (a) starting
at EuRoC's accelerometer bias instead of zero gives the same ATE, so the start is not the cause; the window ends
about 0.1 m/s^2 from EuRoC's y bias whatever its start, while on V2_01 it ends close to it; (b) a 20-keyframe window
gives 63 mm (ratio 3.5), so window length explains part, as in W1; (c) the error is spread over the flight (RMS per
sixth 40 to 96 mm), not one event. The stereo-only front end alone reaches 666 mm with 12 deg RMS tilt on V2_02,
the most likely remaining cause, not yet tested. The check stays FAIL. Status: cause partly found, open.

W1 and I2 fail in the full run as in the smoke run (window 39.2 mm against MSCKF 32.2 mm; a 20-keyframe window
13.7 mm). Open, causes as above.

Cost: smoke runs about 1 min each (4 runs), full runs 3 min (crash) and 6.5 min, diagnosis about 1.5 h of
single-core tests. Earliest detection: L1/M3 and W1, I2, F1 at smoke run 1; M1 at full run 1 (not reachable by the
smoke subset); M3 V2_02 at full run 2.
