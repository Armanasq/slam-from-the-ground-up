# API reference

Written by `python tools/make_api.py` from the docstrings and from [the evidence table](maturity.md). Do not edit it.
A name is public if it does not start with `_`. Modules stand in the order of the [layers](architecture.md).

Of 57 modules, 57 have a test against an answer from outside slamfoundry, 49 a recorded run on real data and 19 a check on data held back.

- [`slamfoundry.core.frames`](#slamfoundrycoreframes)
- [`slamfoundry.core.lie`](#slamfoundrycorelie)
- [`slamfoundry.lie`](#slamfoundrylie)
- [`slamfoundry.pose`](#slamfoundrypose)
- [`slamfoundry.spline`](#slamfoundryspline)
- [`slamfoundry.core.time`](#slamfoundrycoretime)
- [`slamfoundry.types`](#slamfoundrytypes)
- [`slamfoundry.io.bag`](#slamfoundryiobag)
- [`slamfoundry.datasets`](#slamfoundrydatasets)
- [`slamfoundry.io.euroc`](#slamfoundryioeuroc)
- [`slamfoundry.io.kalibr`](#slamfoundryiokalibr)
- [`slamfoundry.io.kitti`](#slamfoundryiokitti)
- [`slamfoundry.io.tum`](#slamfoundryiotum)
- [`slamfoundry.camera`](#slamfoundrycamera)
- [`slamfoundry.exotic`](#slamfoundryexotic)
- [`slamfoundry.gnss`](#slamfoundrygnss)
- [`slamfoundry.imu`](#slamfoundryimu)
- [`slamfoundry.preint`](#slamfoundrypreint)
- [`slamfoundry.certify`](#slamfoundrycertify)
- [`slamfoundry.factors`](#slamfoundryfactors)
- [`slamfoundry.graph`](#slamfoundrygraph)
- [`slamfoundry.learned`](#slamfoundrylearned)
- [`slamfoundry.opt`](#slamfoundryopt)
- [`slamfoundry.robust`](#slamfoundryrobust)
- [`slamfoundry.solve`](#slamfoundrysolve)
- [`slamfoundry.direct`](#slamfoundrydirect)
- [`slamfoundry.features`](#slamfoundryfeatures)
- [`slamfoundry.minimal`](#slamfoundryminimal)
- [`slamfoundry.place`](#slamfoundryplace)
- [`slamfoundry.registration`](#slamfoundryregistration)
- [`slamfoundry.twoview`](#slamfoundrytwoview)
- [`slamfoundry.vo`](#slamfoundryvo)
- [`slamfoundry.assoc`](#slamfoundryassoc)
- [`slamfoundry.ba`](#slamfoundryba)
- [`slamfoundry.calib`](#slamfoundrycalib)
- [`slamfoundry.filters`](#slamfoundryfilters)
- [`slamfoundry.fusion`](#slamfoundryfusion)
- [`slamfoundry.lio`](#slamfoundrylio)
- [`slamfoundry.vio`](#slamfoundryvio)
- [`slamfoundry.dynamic`](#slamfoundrydynamic)
- [`slamfoundry.grid`](#slamfoundrygrid)
- [`slamfoundry.maps`](#slamfoundrymaps)
- [`slamfoundry.semantic`](#slamfoundrysemantic)
- [`slamfoundry.tsdf`](#slamfoundrytsdf)
- [`slamfoundry.lidar_slam`](#slamfoundrylidar_slam)
- [`slamfoundry.odometry`](#slamfoundryodometry)
- [`slamfoundry.profile`](#slamfoundryprofile)
- [`slamfoundry.system`](#slamfoundrysystem)
- [`slamfoundry.compare`](#slamfoundrycompare)
- [`slamfoundry.eval`](#slamfoundryeval)
- [`slamfoundry.exam`](#slamfoundryexam)
- [`slamfoundry.reference`](#slamfoundryreference)
- [`slamfoundry.repro`](#slamfoundryrepro)
- [`slamfoundry.score`](#slamfoundryscore)
- [`slamfoundry.stress`](#slamfoundrystress)
- [`slamfoundry.consistency`](#slamfoundryconsistency)
- [`slamfoundry.faults`](#slamfoundryfaults)

## `slamfoundry.core.frames`

`slamfoundry/core/frames.py`

- Independent answer: `tests/test_frames.py`: mpmath at 50 digits, evo
- Real data: `tests/test_frames.py`: EuRoC V1_03 Vicon
- Held back: `tests/test_frames.py`: interpolation on EuRoC V1_03

~~~~text
A transform buffer: named frames in a tree, each edge a static extrinsic or a time-indexed pose, looked up at any
stamp by interpolation, and chained through the tree (ROS tf2's job, REP 105's map/odom/base_link, as code).

Edges. Each frame has at most one parent; the edge stores T_parent_child (maps child coordinates to the parent), either
- static: one 4x4 matrix (camera-IMU extrinsics, the Vicon marker offset), or
- dynamic: strictly increasing int64 ns stamps with one pose each (ground truth, odometry).

Interpolation between the two samples that bracket a stamp t, with s = (t - t_k) / (t_k+1 - t_k):
- method="se3" (default): the SE(3) geodesic T_k Exp(s Log(T_k^-1 T_k+1)) [@barfoot2026state, pdf p. 326, eq. 8.128;
  slamfoundry.core.lie.interp]. Exact when the body moves at constant twist (constant velocity and angular rate in the body
  frame) between samples; the translation follows a helix, not a chord.
- method="so3xr3": rotation along the SO(3) geodesic (SLERP) and translation along the straight chord. This is what tf2
  and evo do (evo.core.trajectory.PoseTrajectory3D.interpolate); it is exact for constant world-frame velocity and
  constant angular rate. The two differ by O(dt^2 |omega| |v|) between samples, measured in tests/test_frames.py.

Extrapolation beyond the first or last sample is refused by default (ExtrapolationError): an estimator that asks for a
pose the data do not cover has a timing bug, and extrapolating hides it. extrapolate="hold" returns the end sample;
"twist" continues the end segment's geodesic (constant twist). Stale data: an edge may carry max_gap_ns, the longest
interval it may interpolate across, so a lookup inside a dropout raises StaleDataError instead of bridging it; and
lookup_latest(..., now, max_age_ns) refuses a "latest" transform older than max_age_ns.
~~~~

Constants: `EXTRAPOLATE = ('raise', 'hold', 'twist')`, `METHODS = ('se3', 'so3xr3')`

Also here, from elsewhere in slamfoundry: `apart` (core.time), `int_ns` (core.time), `rigid_fault` (core.pose)

### `core.frames.ExtrapolationError`

~~~~text
ExtrapolationError
    is a LookupError
~~~~

### `core.frames.StaleDataError`

~~~~text
StaleDataError
    is a LookupError
~~~~

### `core.frames.interpolate_poses`

~~~~text
interpolate_poses(stamps, T, query, method='se3', extrapolate='raise', max_gap_ns=None, name='poses')
    Poses T (N, 4, 4) at int64 stamps (N,), evaluated at int64 query stamps (any shape) -> (..., 4, 4).
~~~~

### `core.frames.TransformBuffer`

~~~~text
TransformBuffer(method='se3', extrapolate='raise')
    Frames in a tree; lookup(target, source, stamp) returns T_target_source (maps source coordinates to target).

  .set_static(parent, child, T)

  .set_dynamic(parent, child, stamps, T, max_gap_ns=None)

  .add(parent, child, stamp, T, max_gap_ns=None)
      Append one sample to a dynamic edge (streaming). Stamps must arrive in increasing order.

  .frames()

  .lookup(target, source, stamp=None, extrapolate=None)
      T_target_source at int64 stamp(s) (any shape), through the lowest common ancestor of the two frames; edges
      above it are not evaluated, so they need not cover the stamp. stamp=None is allowed when every edge on the
      path is static.

  .latest_stamp(target, source)
      The newest stamp every dynamic edge between the two frames covers (None if all are static).

  .lookup_latest(target, source, now, max_age_ns)
      (stamp, T_target_source) at the newest common stamp, refusing it with StaleDataError when it is older than
      max_age_ns at time `now` (a stream that stopped).
~~~~

## `slamfoundry.core.lie`

`slamfoundry/core/lie.py`

- Independent answer: `tests/test_core_lie.py`: SciPy, GTSAM
- Real data: none
- Held back: none

~~~~text
Matrix Lie groups for the whole of slamfoundry: SO(3), SE(3), Sim(3), SE(2) and SE_2(3), batched over leading axes.

THE CONVENTION (one, for every module; tests/test_core_lie.py checks each statement)
- Right perturbation, in the local frame: X (+) tau = X Exp(tau), Y (-) X = Log(X^-1 Y) [@sola2018micro, p. 6,
  eqs. 25-26]. A function named jr_* is the right Jacobian in that sense, jl_* the left one, and
  Jl(tau) = Ad(Exp(tau)) Jr(tau), Jr(tau) = Jl(-tau) [@sola2018micro, p. 10, eqs. 75-76].
- Tangent order: translation first, rotation after, then the rest.
    SO(3) theta (3) | SE(3) (rho, theta) (6) | Sim(3) (rho, theta, sigma) (7), scale s = exp(sigma)
    SE(2) (rho_x, rho_y, theta) (3) | SE_2(3) (rho, nu, theta) (9): position, velocity, rotation.
  GTSAM orders Pose3 tangents (omega, v): convert with slamfoundry.lie.GTSAM_PERM, never by hand.
- Elements are matrices: R (3x3); T = [[R, t], [0, 1]] (4x4); S = [[s R, t], [0, 1]] (4x4); SE(2) [[R2, t], [0, 1]]
  (3x3); SE_2(3) [[R, p, v], [0, 1, 0], [0, 0, 1]] (5x5), as Barfoot writes the extended pose [@barfoot2026state,
  pdf p. 439, eq. 9.197]. T_AB maps B coordinates to A.
- Angles from Log are in [0, pi] (SE(2): (-pi, pi]). Log is discontinuous at pi; no Jacobian of Log exists there.
- Every function takes stacks: a (..., dim) tangent or a (..., n, n) element gives (..., n, n) or (..., dim) back, and
  each slice of a stack equals the call on that slice alone, bit for bit.

PRECISION. Every closed form below divides by a power of theta and cancels near 0, so below SERIES_BELOW = 0.2 rad each
coefficient is its Taylor series to theta^8. Measured by tools/lie_precision.py (2026-12-21) over 10^4 tangents per
group, angle log-uniform in [1e-12, pi - 1e-6], against mpmath at 50 digits: worst relative error 7.4e-15 (SE_2(3),
skew part of exp near pi, beyond the float64 floor of R's entries); exp, log and Ad <= 2.6e-15 everywhere; Jacobians
and their inverses <= 4.1e-15, the worst just above 0.2 rad where the closed forms of D and E start (their eps/th^4
cancellation, damped by the th^2 they multiply). tests/test_core_lie.py asserts <= 1e-13 on fresh seeds.
~~~~

Constants: `SERIES_BELOW = 0.2`, `SO3 = Group('SO(3)', 3, exp_so3, log_so3, Ad_so3, inv_so3, jr_s...`, `SE3 = Group('SE(3)', 6, exp_se3, log_se3, Ad_se3, inv_se3, jr_s...`, `Sim3 = Group('Sim(3)', 7, exp_sim3, log_sim3, Ad_sim3, inv_sim3,...`, `SE2 = Group('SE(2)', 3, exp_se2, log_se2, Ad_se2, inv_se2, jr_s...`, `SE23 = Group('SE_2(3)', 9, exp_se23, log_se23, Ad_se23, inv_se23...`

### `core.lie.hat`

~~~~text
hat(w)
    (..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ v == cross(w, v) [@sola2018micro, p. 15, eq. 134].
~~~~

### `core.lie.vee`

~~~~text
vee(W)
    Inverse of hat for (..., 3, 3) skew-symmetric matrices.
~~~~

### `core.lie.exp_so3`

~~~~text
exp_so3(w)
    Rotation vector(s) (..., 3) to rotation matrices, Rodrigues' formula R = I + A K + B K^2 with K = hat(w),
    A = sin(th)/th, B = (1 - cos th)/th^2 [@sola2018micro, p. 15, eq. 134 (with u th = w); @barfoot2026state, pdf p. 304].
    Derivation: Exp(w) = sum K^n / n!, and K^3 = -th^2 K folds the odd and even powers into sin and cos. # eq-exp-so3
~~~~

### `core.lie.log_so3`

~~~~text
log_so3(R)
    Rotation vectors of (..., 3, 3) rotations, angle in [0, pi] [@sola2018micro, p. 15, eq. 135]. # eq-log-so3
    From R = I + sin(th) [a]x + (1 - cos th) [a]x^2: the antisymmetric part is (R - R^T)/2 = sin(th) [a]x and the trace
    gives cos th = (tr R - 1)/2, so th = atan2(|vee(.)|, cos th), accurate at every angle (arccos is not, near 0 and pi).
    Up to 90 deg: w = sin(th) a / (sin(th)/th). Beyond, sin(th) a vanishes at pi, so the axis is read from the symmetric
    part (R + R^T)/2 - cos(th) I = (1 - cos th) a a^T [@barfoot2026state, pdf p. 305, eqs. 8.24a-b], from its largest
    diagonal entry, and its sign from sin(th) a (at exactly pi either sign is right).
    Precondition: R is a rotation to rounding. Nothing here projects onto SO(3): for R = Exp(w)(I + S) with S symmetric
    of size delta (a product with a matrix printed to few digits, say), the antisymmetric part gains hat(w) S + S hat(w),
    so the result errs by O(delta) relative, where a projection would leave rounding (tests/test_core_lie.py::
    test_log_is_not_a_projection). Project first (scipy's Rotation.from_matrix does) when that can happen.
~~~~

### `core.lie.inv_so3`

~~~~text
inv_so3(R)
~~~~

### `core.lie.Ad_so3`

~~~~text
Ad_so3(R)
    Ad(R) = R [@sola2018micro, p. 15, eq. 139].
~~~~

### `core.lie.jr_so3`

~~~~text
jr_so3(w)
    Right Jacobian Jr = I - B K + C K^2, C = (th - sin th)/th^3 [@sola2018micro, p. 15, eq. 143;
    @barfoot2026state, pdf p. 318, eq. 8.82a]. Derivation: Jr = sum (-K)^n / (n+1)!, folded with K^3 = -th^2 K. # eq-jr-so3
~~~~

### `core.lie.jl_so3`

~~~~text
jl_so3(w)
    Left Jacobian Jl(w) = Jr(-w) = Jr(w)^T = I + B K + C K^2 [@sola2018micro, p. 15, eq. 145; @barfoot2026state,
    pdf p. 318, eq. 8.82b].
~~~~

### `core.lie.jr_inv_so3`

~~~~text
jr_inv_so3(w)
    Inverse right Jacobian I + K/2 + F K^2, F = 1/th^2 - (1 + cos th)/(2 th sin th) [@sola2018micro, p. 15, eq. 144;
    @barfoot2026state, pdf p. 318, eq. 8.81a, where it is (th/2) cot(th/2) I + ... ]. Singular at |w| = 2 pi, never
    reached for |w| <= pi.
~~~~

### `core.lie.jl_inv_so3`

~~~~text
jl_inv_so3(w)
    Inverse left Jacobian I - K/2 + F K^2 [@sola2018micro, p. 15, eq. 146; @barfoot2026state, pdf p. 318, eq. 8.81b].
~~~~

### `core.lie.hat_se3`

~~~~text
hat_se3(xi)
~~~~

### `core.lie.exp_se3`

~~~~text
exp_se3(xi)
    (..., 6) tangents (rho, theta) to 4x4 poses: R = Exp(theta), t = Jl(theta) rho [@sola2018micro, p. 16, eqs. 172
    and 174 (V = Jl); @barfoot2026state, pdf p. 308, eqs. 8.33-8.34]. Derivation: hat(xi)^n has rotation block K^n and
    translation K^(n-1) rho, so the translation sums to sum K^n/(n+1)! rho = Jl(theta) rho. # eq-exp-se3
~~~~

### `core.lie.log_se3`

~~~~text
log_se3(T)
    4x4 poses to (rho, theta): theta = Log(R), rho = Jl(theta)^-1 t [@sola2018micro, p. 16, eq. 173;
    @barfoot2026state, pdf p. 308, eq. 8.35]. # eq-log-se3
~~~~

### `core.lie.inv_se3`

~~~~text
inv_se3(T)
    (R, t) -> (R^T, -R^T t), without a general matrix inverse [@sola2018micro, p. 16, eq. 170]. Works on (..., 4, 4).
~~~~

### `core.lie.Ad_se3`

~~~~text
Ad_se3(T)
    [[R, t^ R], [0, R]] [@sola2018micro, p. 16, eq. 175]. Derivation: T hat(tau) T^-1 has rotation block R K R^T =
    hat(R theta) and translation R rho - (R K R^T) t = R rho + t^ R theta. # eq-ad-se3
~~~~

### `core.lie.ad_se3`

~~~~text
ad_se3(xi)
    Small adjoint [[theta^, rho^], [0, theta^]], the Lie bracket ad(a) b = [hat a, hat b]^v, so that
    Ad(Exp(xi)) = exp(ad(xi)) [@barfoot2026state, pdf p. 311, eqs. 8.45-8.50].
~~~~

### `core.lie.jl_se3`

~~~~text
jl_se3(xi)
    Left Jacobian of SE(3): [[Jl(theta), Q], [0, Jl(theta)]] [@sola2018micro, p. 17, eq. 179a;
    @barfoot2026state, pdf p. 319, eq. 8.90]. # eq-jl-se3
~~~~

### `core.lie.jl_inv_se3`

~~~~text
jl_inv_se3(xi)
    [[Jl^-1, -Jl^-1 Q Jl^-1], [0, Jl^-1]], the block-triangular inverse [@barfoot2026state, pdf p. 321, eq. 8.100b].
~~~~

### `core.lie.jr_se3`

~~~~text
jr_se3(xi)
    Right Jacobian, Jr(xi) = Jl(-xi) [@sola2018micro, p. 10, eq. 76]. GTSAM calls it Pose3::ExpmapDerivative.
~~~~

### `core.lie.jr_inv_se3`

~~~~text
jr_inv_se3(xi)
~~~~

### `core.lie.hat_sim3`

~~~~text
hat_sim3(z)
~~~~

### `core.lie.exp_sim3`

~~~~text
exp_sim3(z)
    (rho, theta, sigma) to [[e^sigma R, W rho], [0, 1]], W = sum (sigma I + theta^)^n / (n+1)! [@gao2021slam,
    pdf p. 93, eq. 3.51]: the same derivation as exp_se3 with the rotation generator sigma I + theta^. W is evaluated
    from its series, so there is no small-angle or small-scale case. # eq-exp-sim3
~~~~

### `core.lie.log_sim3`

~~~~text
log_sim3(S)
    s = det(sR)^(1/3), theta = Log(sR / s), sigma = ln s, rho = W^-1 t (the inverse of exp_sim3).
~~~~

### `core.lie.inv_sim3`

~~~~text
inv_sim3(S)
~~~~

### `core.lie.Ad_sim3`

~~~~text
Ad_sim3(S)
    [[s R, t^ R, -t], [0, R, 0], [0, 0, 1]], from (S hat(tau) S^-1)^v. # eq-ad-sim3
~~~~

### `core.lie.ad_sim3`

~~~~text
ad_sim3(z)
    ad(z) = [[theta^ + sigma I, rho^, -rho], [0, theta^, 0], [0, 0, 0]], from the Lie bracket of sim(3).
~~~~

### `core.lie.jl_sim3`

~~~~text
jl_sim3(z)
    Left Jacobian of Sim(3) from its defining series in ad(z) [@barfoot2026state, pdf p. 318, eq. 8.82b, the same
    series for any matrix Lie group].
~~~~

### `core.lie.jr_sim3`

~~~~text
jr_sim3(z)
~~~~

### `core.lie.jl_inv_sim3`

~~~~text
jl_inv_sim3(z)
~~~~

### `core.lie.jr_inv_sim3`

~~~~text
jr_inv_sim3(z)
~~~~

### `core.lie.hat_se2`

~~~~text
hat_se2(xi)
~~~~

### `core.lie.exp_se2`

~~~~text
exp_se2(xi)
    (..., 3) -> (..., 3, 3): R = Rot(theta), t = V(theta) rho, V = A I + theta B [1]x [@sola2018micro, p. 16,
    eqs. 156 and 158]. # eq-graph-expse2
~~~~

### `core.lie.log_se2`

~~~~text
log_se2(T)
    (..., 3, 3) poses to (rho, theta), theta in (-pi, pi]: rho = V(theta)^-1 t [@sola2018micro, p. 16, eq. 157], with
    V^-1 = [[A, Bt], [-Bt, A]] / (A^2 + Bt^2).
~~~~

### `core.lie.inv_se2`

~~~~text
inv_se2(T)
~~~~

### `core.lie.Ad_se2`

~~~~text
Ad_se2(T)
    [[R, -[1]x t], [0, 1]] with [1]x = [[0, -1], [1, 0]] [@sola2018micro, p. 16, eq. 159]. # eq-graph-adse2
~~~~

### `core.lie.ad_se2`

~~~~text
ad_se2(xi)
    [[theta [1]x, -[1]x rho], [0, 0]]: [hat a, hat b] has no rotation part (planar rotations commute) and translation
    theta_a [1]x rho_b - theta_b [1]x rho_a.
~~~~

### `core.lie.jr_se2`

~~~~text
jr_se2(xi)
    Right Jacobian of SE(2) [@sola2018micro, p. 16, eq. 163], the 1/theta^2 terms through the series above.
    # eq-graph-jrse2
~~~~

### `core.lie.jl_se2`

~~~~text
jl_se2(xi)
    Jl(xi) = Jr(-xi) [@sola2018micro, p. 10, eq. 76; eq. 164 written out].
~~~~

### `core.lie.jr_inv_se2`

~~~~text
jr_inv_se2(xi)
~~~~

### `core.lie.jl_inv_se2`

~~~~text
jl_inv_se2(xi)
~~~~

### `core.lie.hat_se23`

~~~~text
hat_se23(xi)
~~~~

### `core.lie.exp_se23`

~~~~text
exp_se23(xi)
    R = Exp(theta), p = Jl(theta) rho, v = Jl(theta) nu [@barfoot2026state, pdf p. 439, eq. 9.198].
~~~~

### `core.lie.log_se23`

~~~~text
log_se23(X)
~~~~

### `core.lie.inv_se23`

~~~~text
inv_se23(X)
    [[R^T, -R^T p, -R^T v], [0, 1, 0], [0, 0, 1]] [@barfoot2026state, pdf p. 440, eq. 9.201].
~~~~

### `core.lie.Ad_se23`

~~~~text
Ad_se23(X)
    [[R, 0, p^ R], [0, R, v^ R], [0, 0, R]] [@barfoot2026state, pdf p. 440, eq. 9.199].
~~~~

### `core.lie.ad_se23`

~~~~text
ad_se23(xi)
    [[theta^, 0, rho^], [0, theta^, nu^], [0, 0, theta^]] [@barfoot2026state, pdf p. 440, eq. 9.199].
~~~~

### `core.lie.jl_se23`

~~~~text
jl_se23(xi)
    [[Jl, 0, Q(rho, theta)], [0, Jl, Q(nu, theta)], [0, 0, Jl]] with Q of eq-q-se3 [@barfoot2026state, pdf p. 440,
    eq. 9.202].
~~~~

### `core.lie.jl_inv_se23`

~~~~text
jl_inv_se23(xi)
    Block-triangular inverse, as for SE(3): off-diagonal blocks -Jl^-1 Q Jl^-1.
~~~~

### `core.lie.jr_se23`

~~~~text
jr_se23(xi)
~~~~

### `core.lie.jr_inv_se23`

~~~~text
jr_inv_se23(xi)
~~~~

### `core.lie.Group`

~~~~text
Group
    is a NamedTuple
    fields: name: str; dim: int; exp: Callable; log: Callable; Ad: Callable; inv: Callable; jr: Callable; jl: Callable; jr_inv: Callable; jl_inv: Callable
~~~~

### `core.lie.plus`

~~~~text
plus(G, X, d)
    The retraction: X (+) d = X Exp(d) [@sola2018micro, p. 6, eq. 25]. # eq-plus
~~~~

### `core.lie.minus`

~~~~text
minus(G, Y, X)
    Y (-) X = Log(X^-1 Y), the tangent at X that plus() maps to Y [@sola2018micro, p. 6, eq. 26].
~~~~

### `core.lie.plus_left`

~~~~text
plus_left(G, X, d)
~~~~

### `core.lie.minus_left`

~~~~text
minus_left(G, Y, X)
~~~~

### `core.lie.interp`

~~~~text
interp(G, X0, X1, s)
    Geodesic interpolation X(s) = X0 Exp(s Log(X0^-1 X1)), s in [0, 1] (s outside extrapolates along the same
    geodesic). It equals Barfoot's (X1 X0^-1)^s X0 [@barfoot2026state, pdf p. 326, eq. 8.128], because
    X0 (X0^-1 X1)^s X0^-1 = (X1 X0^-1)^s. It is exact for motion at constant body twist: X(t) = X0 Exp(t xi) gives
    X0^-1 X1 = Exp(xi) and X(s) = X0 Exp(s xi), provided |rotation of xi| < pi so that Log returns xi itself.
    Batched: s (...) broadcasts against stacks of X0 and X1.
~~~~

### `core.lie.jac_inverse`

~~~~text
jac_inverse(G, X)
    d(X^-1)/dX = -Ad(X) [@sola2018micro, p. 10, eq. 62].
~~~~

### `core.lie.jac_compose`

~~~~text
jac_compose(G, X, Y)
    d(XY)/dX = Ad(Y^-1) and d(XY)/dY = I [@sola2018micro, p. 10, eqs. 65-66]. # eq-jac-compose
~~~~

### `core.lie.jac_act`

~~~~text
jac_act(G, X, p)
    Jacobians of the action X . p with respect to X (right perturbation) and to p. # eq-jac-act
    SO(3): R p; SE(3): R p + t; Sim(3): s R p + t. Not defined here for SE(2) or SE_2(3), which act differently.
~~~~

### `core.lie.act`

~~~~text
act(X, p)
~~~~

## `slamfoundry.lie`

`slamfoundry/core/lie_single.py`

- Independent answer: `tests/test_lie.py`: SciPy's expm, GTSAM, central differences
- Real data: course chapters 03 and 05, KITTI
- Held back: none

~~~~text
Lie groups SO(3), SE(3) and Sim(3) (chapter 03): exp, log, adjoints, Jacobians, a finite-difference tester, and
first-order uncertainty propagation.

slamfoundry 1's module, kept as it was for the chapters that use it (design C.4, rules 3-4: a v1 name goes only when its
chapter is rewritten). slamfoundry 2's batched version of everything here, with SE(2) and SE_2(3), is slamfoundry.core.lie: the
same formulas and convention, but taking norms over stacks (np.linalg.norm(.., axis=-1)) where this module takes the
norm of one vector (a BLAS dot). The two differ in the last bit of about 6 % of angles, and chapter numbers depend on
those bits, so the functions here are not aliases of core.lie (on 2026-12-21, aliasing slamfoundry 1's copies to core.lie
changed smoke numbers in 15 chapters, among them 05's LM iteration counts). tests/test_surface.py holds this module to its slamfoundry 1 outputs bit for
bit; tests/test_core_lie.py holds core.lie to mpmath.

Conventions, checked by tests/test_lie.py and chapters/03-lie-groups/validate.py:
- Perturbations are on the right, in the local frame: X (+) tau = X Exp(tau) and Y (-) X = Log(X^-1 Y), as in Sola et al.
  [@sola2018micro, eq. 51]. A Jacobian named jr_* or jac_* is a right Jacobian in that sense; jl_* is the left one.
- Tangent order: SE(3) tau = (rho, theta), translation first, as Sola, Barfoot and Gao write it. Sim(3) tau =
  (rho, theta, sigma) with scale s = exp(sigma), as Gao. GTSAM orders Pose3 tangents (omega, v), rotation first:
  convert with GTSAM_PERM, never by hand.
- Elements are 3x3 rotation matrices (SO(3)) or 4x4 matrices [[s R, t], [0, 1]] (SE(3) with s = 1, and Sim(3)).
- Angles are in [0, pi]. The Log is discontinuous at pi, so no Jacobian of Log is defined there.
~~~~

Constants: `SERIES_BELOW = 0.2`, `GTSAM_PERM = np.block([[np.zeros((3, 3)), np.eye(3)], [np.eye(3), np.z...`, `SO3 = Group('SO(3)', 3, exp_so3, log_so3, Ad_so3, lambda R: R.T...`, `SE3 = Group('SE(3)', 6, exp_se3, log_se3, Ad_se3, inv_T, jr_se3...`, `Sim3 = Group('Sim(3)', 7, exp_sim3, log_sim3, Ad_sim3, inv_sim3,...`

Also here, from elsewhere in slamfoundry: `inv_T` (core.lie)

### `lie.hat`

~~~~text
hat(w)
    (..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ v == cross(w, v).
~~~~

### `lie.vee`

~~~~text
vee(W)
    Inverse of hat for (..., 3, 3) skew-symmetric matrices.
~~~~

### `lie.exp_so3`

~~~~text
exp_so3(w)
    Rotation vector(s) (..., 3) to rotation matrices: Rodrigues' formula. # eq-exp-so3
~~~~

### `lie.log_so3`

~~~~text
log_so3(R)
    Rotation vector of R with angle in [0, pi]. # eq-log-so3
    The angle comes from atan2 of the antisymmetric and symmetric
    parts, accurate at every angle. Beyond 90 deg the axis is read
    from the symmetric part, R + R^T = 2 cos(th) I + 2 (1 - cos th) a a^T,
    because the antisymmetric part, sin(th) a, vanishes at pi.
~~~~

### `lie.jr_so3`

~~~~text
jr_so3(w)
    Right Jacobian of SO(3) [@sola2018micro, eq. 143]. # eq-jr-so3
~~~~

### `lie.jl_so3`

~~~~text
jl_so3(w)
    Left Jacobian, Jl(w) = Jr(-w) = Jr(w)^T [@sola2018micro, eq. 145].
~~~~

### `lie.jr_inv_so3`

~~~~text
jr_inv_so3(w)
    Inverse right Jacobian [@sola2018micro, eq. 144]. Singular at |w| = 2 pi, never reached for |w| <= pi.
~~~~

### `lie.jl_inv_so3`

~~~~text
jl_inv_so3(w)
~~~~

### `lie.Ad_so3`

~~~~text
Ad_so3(R)
~~~~

### `lie.hat_se3`

~~~~text
hat_se3(xi)
~~~~

### `lie.exp_se3`

~~~~text
exp_se3(xi)
    (..., 6) tangent (rho, theta) to 4x4 poses: R = Exp(theta), t = Jl(theta) rho. # eq-exp-se3
~~~~

### `lie.log_se3`

~~~~text
log_se3(T)
    4x4 pose to (rho, theta): theta = Log(R), rho = Jl(theta)^-1 t. # eq-log-se3
~~~~

### `lie.Ad_se3`

~~~~text
Ad_se3(T)
    Adjoint of SE(3) for tau = (rho, theta): [[R, t^ R], [0, R]] [@sola2018micro, eq. 175]. # eq-ad-se3
~~~~

### `lie.ad_se3`

~~~~text
ad_se3(xi)
    Small adjoint ad(xi) = [[theta^, rho^], [0, theta^]], so that Ad(Exp(xi)) = exp(ad(xi)).
~~~~

### `lie.jl_se3`

~~~~text
jl_se3(xi)
    Left Jacobian of SE(3): [[Jl(theta), Q], [0, Jl(theta)]] [@sola2018micro, eq. 179a]. # eq-jl-se3
~~~~

### `lie.jl_inv_se3`

~~~~text
jl_inv_se3(xi)
~~~~

### `lie.jr_se3`

~~~~text
jr_se3(xi)
    Right Jacobian, Jr(xi) = Jl(-xi) [@sola2018micro, eq. 76]. GTSAM calls it Pose3::ExpmapDerivative.
~~~~

### `lie.jr_inv_se3`

~~~~text
jr_inv_se3(xi)
~~~~

### `lie.hat_sim3`

~~~~text
hat_sim3(z)
~~~~

### `lie.exp_sim3`

~~~~text
exp_sim3(z)
    (rho, theta, sigma) to [[e^sigma R, W rho], [0, 1]], W = sum (sigma I + theta^)^n / (n+1)! [@gao2021slam,
    pdf p. 93, eq. 3.51]. W is evaluated from its series, so there is no small-angle or small-scale case. # eq-exp-sim3
~~~~

### `lie.log_sim3`

~~~~text
log_sim3(S)
~~~~

### `lie.inv_sim3`

~~~~text
inv_sim3(S)
~~~~

### `lie.Ad_sim3`

~~~~text
Ad_sim3(S)
    [[s R, t^ R, -t], [0, R, 0], [0, 0, 1]], from (S tau^ S^-1)^v. # eq-ad-sim3
~~~~

### `lie.ad_sim3`

~~~~text
ad_sim3(z)
    ad(z) = [[theta^ + sigma I, rho^, -rho], [0, theta^, 0], [0, 0, 0]], from the Lie bracket of sim(3).
~~~~

### `lie.jl_sim3`

~~~~text
jl_sim3(z)
    Left Jacobian of Sim(3) from its defining series in ad(z) (eq-jl-series).
~~~~

### `lie.jr_sim3`

~~~~text
jr_sim3(z)
~~~~

### `lie.jl_inv_sim3`

~~~~text
jl_inv_sim3(z)
~~~~

### `lie.jr_inv_sim3`

~~~~text
jr_inv_sim3(z)
~~~~

### `lie.Group`

~~~~text
Group
    is a NamedTuple
    fields: name: str; dim: int; exp: Callable; log: Callable; Ad: Callable; inv: Callable; jr: Callable; jl: Callable; jr_inv: Callable; jl_inv: Callable
~~~~

### `lie.plus`

~~~~text
plus(G, X, d)
    The course's retraction: X (+) d = X Exp(d). # eq-plus
~~~~

### `lie.minus`

~~~~text
minus(G, Y, X)
    Y (-) X = Log(X^-1 Y), the tangent at X that plus() maps to Y.
~~~~

### `lie.plus_left`

~~~~text
plus_left(G, X, d)
~~~~

### `lie.minus_left`

~~~~text
minus_left(G, Y, X)
~~~~

### `lie.jac_inverse`

~~~~text
jac_inverse(G, X)
    d(X^-1)/dX = -Ad(X) [@sola2018micro, eq. 62].
~~~~

### `lie.jac_compose`

~~~~text
jac_compose(G, X, Y)
    d(XY)/dX = Ad(Y^-1) and d(XY)/dY = I [@sola2018micro, eqs. 65-66]. # eq-jac-compose
~~~~

### `lie.jac_act`

~~~~text
jac_act(G, X, p)
    Jacobians of the action X . p with respect to X (right perturbation) and to p. # eq-jac-act
    SO(3): R p; SE(3): R p + t; Sim(3): s R p + t.
~~~~

### `lie.act`

~~~~text
act(X, p)
~~~~

### `lie.numdiff`

~~~~text
numdiff(f, X, plus, minus, dim, h=1e-06)
    Central-difference Jacobian of f at X.
    Column i is (f(X + h e_i) - f(X - h e_i)) / 2h, where '+' is the
    retraction plus(X, d) and '-' is minus(Y, f(X)) on the output.
    Passing the retraction makes the convention explicit: a right
    Jacobian only matches a tester that perturbs on the right.
~~~~

### `lie.propagate_cov`

~~~~text
propagate_cov(dT, Q)
    First-order covariance of T_N = T_0 prod_k dT_k Exp(n_k),
    n_k ~ N(0, Q), in the right tangent space at the noise-free end
    pose: Sigma <- Ad(dT_k^-1) Sigma Ad(dT_k^-1)^T + Q. # eq-cov-prop
~~~~

### `lie.sample_end_poses`

~~~~text
sample_end_poses(T0, dT, Q, n, rng)
    Monte Carlo of the same chain: n end poses T_0 prod_k dT_k Exp(n_k), each step's noise drawn exactly.
~~~~

## `slamfoundry.pose`

`slamfoundry/core/pose.py`

- Independent answer: `tests/test_pose.py`: SciPy
- Real data: course chapter 01, KITTI and EuRoC
- Held back: none

~~~~text
Rotations and rigid transforms (chapter 01).

Conventions used everywhere in slamfoundry:
- T_AB is a 4x4 homogeneous matrix that maps coordinates in frame B to frame A: p_A = T_AB @ p_B.
  Its translation column is the origin of B expressed in A. Composition chains names: T_AC = T_AB @ T_BC.
- Quaternions are Hamilton, scalar first: q = (w, x, y, z), as in the EuRoC files [@sola2017quaternion].
- Rotation vectors (axis times angle) are in radians.
~~~~

Also here, from elsewhere in slamfoundry: `log_so3` (core.lie_single)

### `pose.hat`

~~~~text
hat(w)
    3-vector to the skew-symmetric matrix with hat(w) @ v == cross(w, v). slamfoundry.core.lie.hat (batched).
~~~~

### `pose.carry_covariance`

~~~~text
carry_covariance(cov, d)
    cov (6, 6) of the error of a pose, position then rotation vector, both in the world's axes (as nav_msgs/Odometry has it), after the pose has moved
    on by d (3,) m in the world: A cov A^T with A = [[I, -hat(d)], [0, I]]. An error of orientation swings the rest of the path. The covariance of the
    new pose is this plus that of the step.
~~~~

### `pose.step_covariance`

~~~~text
step_covariance(xa, xb, joint)
    What the error of pose b adds to that of pose a before it: the covariance (6, 6), position and rotation in the world's axes, of e_b - A e_a with A
    as in carry_covariance. xa, xb: states with R and p; joint (2n, 2n): the covariance of their errors (phi, p, ...), a's first, n entries each, with
    R_true = R Exp(phi) and p_true = p + the rest. An error that the two share, such as where the whole path lies, cancels.
~~~~

### `pose.odometry_covariance`

~~~~text
odometry_covariance(R, v, P)
    From the error of a filter or a window to the covariances of nav_msgs/Odometry. P (9, 9 or larger) is that of (phi, p, v, ...) with R_true =
    R Exp(phi), the rest true minus estimate, in the world; R = R_world_body; v (3,) the velocity in the world. Returns (pose (6, 6): position and
    rotation in the world's axes; velocity (3,) in the body's frame; its covariance (3, 3)), all to first order.
~~~~

### `pose.rigid_fault`

~~~~text
rigid_fault(T, tol=0.005)
    What keeps T (..., 4, 4) from being rigid transforms, in words, or None. R (..., 3, 3) is judged alone. tol bounds the
    entries of R R^T - I: a rotation typed with three decimals reaches 2e-3, a scale that is wrong by 1 % gives 2e-2. NaN is
    passed over, because no comparison with it is true.
~~~~

### `pose.make_T`

~~~~text
make_T(R, t)
    T = [R, t; 0, 1] from a rotation (3, 3) and a translation (3,). Raises ValueError when R is no rotation, as after a scale
    or with a rotation vector in its place. An R of NaN, which marks a pose that was not found, is let through.
~~~~

### `pose.inv_T`

~~~~text
inv_T(T)
    Inverse of a rigid transform without a general matrix inverse: (R, t) -> (R^T, -R^T t). Works on (..., 4, 4).
    slamfoundry.core.lie.inv_se3.
~~~~

### `pose.transform`

~~~~text
transform(T, p)
    Apply T to points p of shape (N, 3).
~~~~

### `pose.rotvec_to_R`

~~~~text
rotvec_to_R(w)
    Rodrigues' formula. Below 1e-8 rad the second-order series is used, exact to machine precision there.
~~~~

### `pose.R_to_rotvec`

~~~~text
R_to_rotvec(R)
    Inverse of rotvec_to_R for angles in [0, pi]. Delegates to lie.log_so3, which is accurate at every angle
    (chapter 03 measured the arccos version this replaced: up to 1.4e-4 rad wrong just below pi).
~~~~

### `pose.quat_to_R`

~~~~text
quat_to_R(q)
    Hamilton quaternion (w, x, y, z) to rotation matrix. q need not be unit; it is normalised.
    SciPy, ROS and TUM files have w last. That order gives a valid but wrong rotation, which nothing here can
    detect: reorder with q[[3, 0, 1, 2]].
~~~~

### `pose.R_to_quat`

~~~~text
R_to_quat(R)
    Rotation matrix to Hamilton (w, x, y, z) with w >= 0. Branches on the largest diagonal term for stability.
~~~~

### `pose.euler_zyx_to_R`

~~~~text
euler_zyx_to_R(yaw, pitch, roll)
    R = Rz(yaw) Ry(pitch) Rx(roll), the aerospace yaw-pitch-roll sequence.
~~~~

### `pose.R_to_euler_zyx`

~~~~text
R_to_euler_zyx(R)
    Inverse of euler_zyx_to_R. At pitch = +-90 deg (gimbal lock) only yaw - roll or yaw + roll is defined; roll is set to 0.
~~~~

### `pose.project_to_SO3`

~~~~text
project_to_SO3(R)
    Nearest rotation in the Frobenius norm (SVD). Needed for poses stored with few digits, such as KITTI's.
~~~~

### `pose.rotation_angle`

~~~~text
rotation_angle(R)
    Angle of a rotation matrix in radians, in [0, pi].
    atan2 of the antisymmetric and symmetric parts, not arccos of the trace: near zero arccos turns a 1e-13 trace
    error into a 1e-9 rad angle error (found by the chapter 02 check S2; see LEDGER.md).
~~~~

### `pose.umeyama`

~~~~text
umeyama(X, Y, with_scale=True)
    Least-squares (c, R, t) minimising sum ||y_i - (c R x_i + t)||^2 for point sets X, Y of shape (n, m).
    Equations (34) to (43) of Umeyama [@umeyama1991]. The sign matrix S keeps R a rotation, never a reflection.
~~~~

## `slamfoundry.spline`

`slamfoundry/core/spline.py`

- Independent answer: `tests/test_spline.py`: SciPy, hand-derived matrices
- Real data: course chapter 22, EuRoC V2_01
- Held back: none

~~~~text
Cumulative B-splines on SO(3) x R^3 (chapter 22): basis, evaluation with time derivatives, least-squares fit, and
the IMU signals a trajectory implies.

Conventions, as in slamfoundry.lie: rotations R_WB (body in world), perturbations on the right, so the angular velocity
returned is the body-frame rate omega_B with R_dot = R hat(omega_B), the quantity a gyroscope measures. The rotation
spline is the right-multiplied cumulative form of Sommer et al. [@sommer2020efficient, eq. 23]; the time derivatives
use their recursions (eqs. 38 and 46). Uniform knots: segment i covers [t0 + i dt, t0 + (i + 1) dt) and uses control
points i .. i + k - 1.
~~~~

Constants: `GRAVITY = 9.81`

Also here, from elsewhere in slamfoundry: `exp_so3` (core.lie_single)

### `spline.blending_matrix`

~~~~text
blending_matrix(k=4)
    Uniform B-spline blending matrix M (k x k): p(u) = [p_i .. p_{i+k-1}] M (1, u, .., u^{k-1})^T.
    Entry formula of Sommer et al. [@sommer2020efficient, eq. 18]. # eq-blend
~~~~

### `spline.cumulative_matrix`

~~~~text
cumulative_matrix(k=4)
    Cumulative blending matrix: row j is the sum of rows j .. k-1 of M. Its first row is (1, 0, .., 0). # eq-cumulative
~~~~

### `spline.lambdas`

~~~~text
lambdas(u, k=4)
    Cumulative basis lambda_j(u) and its first and second derivatives with respect to u, each (n, k). # eq-lambda
~~~~

### `spline.log_so3_batch`

~~~~text
log_so3_batch(R)
    Rotation vectors of (..., 3, 3) rotations, vectorised, through scipy's Rotation.
    Not slamfoundry.core.lie.log_so3, and not interchangeable with it: scipy first projects the matrix onto SO(3) (through
    a unit quaternion), core.lie reads sin(th) a from the antisymmetric part and assumes an exact rotation. Chapter 22
    fits T_RB = T_RS T_BS^-1, and EuRoC's printed T_BS (vicon0/sensor.yaml) is off SO(3) by 7.4e-6, so the control
    points are too; on chapter 22's check D3 core.lie then gives an omega error of 4.6e-6 rad/s where this gives 2.8e-9
    (tests/test_core_lie.py::test_log_is_not_a_projection).
~~~~

### `spline.Spline`

~~~~text
Spline
    is a NamedTuple
    fields: t0: float; dt: float; R: np.ndarray; P: np.ndarray; k: int = 4

  .t_end
~~~~

### `spline.so3_eval`

~~~~text
so3_eval(R, t0, dt, t, k=4)
    R(t), body angular velocity omega (rad/s) and angular acceleration (rad/s^2) at times t.
    R(u) = R_i prod_j Exp(lambda_j d_j), d_j = Log(R_{i+j-1}^T R_{i+j}) [@sommer2020efficient, eq. 23];
    omega and its derivative by the recursions of their eqs. 38 and 46, with respect to u, then divided by dt, dt^2.
~~~~

### `spline.r3_eval`

~~~~text
r3_eval(P, t0, dt, t, k=4)
    Position, velocity and acceleration of the R^3 spline: p(u) = p_i + sum_j lambda_j (p_{i+j} - p_{i+j-1}).
~~~~

### `spline.evaluate`

~~~~text
evaluate(s, t)
    All of it at times t: R (n,3,3), omega_B, alpha_B, p, v, a (world).
~~~~

### `spline.predict_imu`

~~~~text
predict_imu(s, t, g=GRAVITY)
    Gyroscope and accelerometer readings the trajectory implies, without bias or noise, in the body frame:
    omega_B, and specific force R^T (a_W - g_W) with g_W = (0, 0, -g), as in slamfoundry.imu. # eq-imu-pred
~~~~

### `spline.knots_for`

~~~~text
knots_for(t, dt, k=4)
    t0 and the number of control points so that segments of length dt cover [t[0], t[-1]]. The knot range is
    centred on the data: started at t[0], a span just over a whole number of segments leaves the last segment with
    samples only near u = 0, where the last control point's weight u^3/6 vanishes and the fit is singular.
~~~~

### `spline.fit_r3`

~~~~text
fit_r3(t, p, dt, k=4)
    Least-squares control points of an R^3 spline through samples p (n, 3). Linear: normal equations.
~~~~

### `spline.fit_so3`

~~~~text
fit_so3(t, Rm, dt, k=4, iters=10, tol=1e-07, h=1e-06)
    Least-squares rotation control points: minimise sum_m |Log(Rm_m^T R(t_m))|^2 by Gauss-Newton on right
    perturbations R_c <- R_c Exp(x_c). Each control point starts at the sample nearest its centre time.
    Jacobian by central differences: control points c, c + k, c + 2k, .. never share a sample, so perturbing all of
    them at once and reading each sample's change gives k x 3 columns per pair of evaluations. The normal equations
    are banded and solved directly. Returns t0, the control points and the number of iterations used.
~~~~

### `spline.fit`

~~~~text
fit(t, T, dt, k=4)
    Spline on SO(3) x R^3 fitted to poses T (n, 4, 4) at times t (sorted, s), knot spacing dt.
~~~~

## `slamfoundry.core.time`

`slamfoundry/core/time.py`

- Independent answer: `tests/test_time.py`: digits written by hand
- Real data: `tests/test_time.py`: EuRoC V1_03 stamps
- Held back: `tests/test_time.py`: EuRoC V1_03 stamps

~~~~text
Time stamps for slamfoundry 2: int64 nanoseconds everywhere; float seconds only at input and output.

Why integers. A float64 has a 53-bit significand. Unix time in seconds (~1.4e9 for EuRoC, recorded in 2012) is
resolved only to 2^-22 s = 238 ns, and datasets.py's `stamp * 1e-9` rounds twice (1e-9 is not a float either): measured
on V2_01_easy imu0, stamps move by up to 205 ns and sample intervals by up to 178 ns (tests/test_time.py). EuRoC's nanosecond integers
themselves are multiples of 256 ns (they passed through a float64 when recorded), so they survive a float parse; text
seconds (TUM, KITTI) do not. The offset between two sensors, the quantity chapter 21 estimates, is a few milliseconds
resolved to microseconds; int64 nanoseconds hold +-292 years exactly, and the difference of two is exact.

- parse_sec(text): a decimal string of seconds ('1305031102.175304') to int64 ns, exactly, from its digits;
- to_ns(seconds) / to_sec(ns, epoch): the conversions for numbers, where float rounding is unavoidable and stated;
- shift(stamps, offset_ns): the time-offset model of chapter 21, t_reference = t_sensor + t_d, applied as integers;
- apart(a, b): |b - a| of two stamps as uint64. The difference of two int64 numbers need not fit into int64;
- int_ns(x): a stamp that someone passed in, as int64. NumPy's own casts cut a fraction off and let a large number wrap round, both
  without a word; this raises instead.
~~~~

Constants: `NS = 1000000000`

### `core.time.parse_sec`

~~~~text
parse_sec(text)
    Decimal seconds as text to int64 nanoseconds, exact for up to 9 decimals; more decimals are rounded half to
    even (sub-nanosecond digits do not exist in any dataset slamfoundry reads). Accepts scalars or iterables of strings.
~~~~

### `core.time.to_ns`

~~~~text
to_ns(seconds)
    Float seconds to int64 ns, rounded to the nearest nanosecond. Exact only if the float was: a float near 1.4e9 s
    carries 238 ns of rounding already. Use parse_sec on the text when the text exists. int64 ns end at 9.2e9 s, the year
    2262: a larger number, which is usually a stamp in ns, us or ms already, or NaN raises ValueError.
~~~~

### `core.time.to_sec`

~~~~text
to_sec(ns, epoch=0)
    int64 ns to float seconds after epoch (ns). Subtract an epoch near the data (its first stamp) before converting:
    the result then keeps full float64 precision (2e-16 relative of the elapsed time, not of 1.4e9 s).
~~~~

### `core.time.int_ns`

~~~~text
int_ns(x, what='stamps')
    x, a number or an array, as a new int64 array of nanoseconds. TypeError if it is not made of integers, OverflowError if
    one does not fit.
~~~~

### `core.time.apart`

~~~~text
apart(a, b)
    |b - a| of int64 stamps (any shapes that broadcast), ns, as uint64: exact over all of int64, where the int64 difference wraps round from
    2^63 ns on without a word.
~~~~

### `core.time.check_step`

~~~~text
check_step(stamps, stacklevel=3)
    Warn when stamps (N,) are too close together (median) to be nanoseconds, just before they are used as such: under 10 ns, as
    whole seconds are, or under 10 us when they count from an epoch (above 1e9), as Unix milliseconds are, and microseconds above 100 Hz.
    No sensor or tracker gives poses at more than 100 kHz. What it lets through: a single stamp, and milliseconds from zero, which look
    like the small numbers of a test.
~~~~

### `core.time.shift`

~~~~text
shift(stamps, offset_ns)
    The chapter 21 offset model: a sensor whose clock lags the reference by t_d stamps an event at t_sensor and the
    event happened at t_reference = t_sensor + t_d. Integers in, integers out (int64 ns), so it is exact; OverflowError where
    the sum leaves int64.
~~~~

## `slamfoundry.types`

`slamfoundry/core/types.py`

- Independent answer: `tests/test_contracts.py`: values counted by hand, SciPy
- Real data: none
- Held back: none

~~~~text
The data types that slamfoundry's readers and estimators share.

- Measurement: one reading of one sensor at one time, in one frame. stamp is int64 nanoseconds (slamfoundry.core.time):
  the time the event happened on the sensor's own clock, before any offset correction.
- Trajectory: poses T_frame_child (4x4, mapping child coordinates to `frame`) at strictly increasing int64 stamps,
  with interpolation through slamfoundry.core.frames (geodesic by default, no extrapolation unless asked). It keeps its own
  copies of both, which NumPy will not make writeable again, so what was checked stays (136 bytes per pose).
- Health: what an estimator says about its last pose, returned by its health().
~~~~

Also here, from elsewhere in slamfoundry: `check_step` (core.time), `int_ns` (core.time), `rigid_fault` (core.pose), `to_sec` (core.time)

### `types.Measurement`

~~~~text
Measurement
    fields: sensor_id: str; stamp: int; frame: str; data: Any
~~~~

### `types.one_of`

~~~~text
one_of(name, value, words)
    ValueError unless value is one of words: an option given as a word is never taken for another one.
~~~~

### `types.Health`

~~~~text
Health
    is a NamedTuple
    fields: state: str; piece: int = 0; why: str = ''
    How far the last pose of an estimator can be trusted: health() of lio.Odometry, lio.LIO, lidar_slam.LidarSLAM, system.KeyframeSLAM and
    vio.StereoInertial. An estimator knows only what it can see: a wrong pose that fits its measurements is "ok" here.
~~~~

### `types.Trajectory`

~~~~text
Trajectory
    fields: stamps: np.ndarray; T: np.ndarray; frame: str = 'world'; child: str = 'body'; meta: dict = field(default_factory=dict, compare=False)

  .seconds(epoch=None)
      Float seconds after epoch (default: this trajectory's own first stamp), at full float64 precision. Two
      trajectories compared in seconds need the same epoch; eval.associate takes care of that. Warns when the stamps are too
      close together to be nanoseconds (core.time.check_step).

  .at(stamps, method='se3', extrapolate='raise', max_gap_ns=None)
      Poses at int64 stamps, interpolated (slamfoundry.core.frames.interpolate_poses).
~~~~

## `slamfoundry.io.bag`

`slamfoundry/io/bag.py`

- Independent answer: `tests/test_bag.py`: a bag written and read by ROS 2 Humble
- Real data: `docs/known-issues.md`: a LiDAR and IMU recording, Hilti 2022 exp14
- Held back: none

~~~~text
ROS 1 and ROS 2 bags, read without ROS through the package `rosbags`, which only this module needs: the extra `bags` of slamfoundry.
A path is a .bag file (ROS 1), or the folder of a ROS 2 recording, or its .mcap or .db3 file.

Look at a recording first, then read it:

    for name, t in bag.topics(path).items():
        print(name, t)
    for m in bag.read(path, "/imu/data", "/lidar/points"):
        m.sensor_id, m.stamp, m.frame, m.data              # topic, int64 ns, frame_id, and what the table at DECODE says

Compressed, Bayer and YUV images need OpenCV as well. The transforms between the frames of the robot come from `static_transforms` and `transforms`.

Two clocks. A message carries the stamp of the sensor in its header, and the bag keeps the time at which the recorder received it. The second is
later by the time the message travelled, and with simulated time, or a device that counts from its own start, the two have nothing in common.
Stamps here are those of the header, as integers. The record time comes only when it is asked for (record=True). If the two are more
than CLOCK apart, or the header was never filled, a warning says so; a clock that is wrong by less looks like a slow message.
~~~~

Constants: `CLOCK = 1 * NS`, `BAYER = dict(rggb='BG', bggr='RG', gbrg='GR', grbg='GB')`, `YUV = {'yuv422': 'UYVY', 'uyvy': 'UYVY', 'yuv422_yuy2': 'YUY2',...`, `POINT = {1: 'i1', 2: 'u1', 3: 'i2', 4: 'u2', 5: 'i4', 6: 'u4', 7:...`, `LIVOX = ('livox_ros_driver', 'livox_ros_driver2', 'livox_interfac...`, `LIVOX_POINT = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('reflectivity', ...`, `DECODE = {'sensor_msgs/msg/Imu': _imu, 'sensor_msgs/msg/Image': _i...`

Also here, from elsewhere in slamfoundry: `Measurement` (core.types), `NS` (core.time), `TransformBuffer` (core.frames), `int_ns` (core.time), `quat_to_R` (core.pose)

### `io.bag.Topic`

~~~~text
Topic
    is a NamedTuple
    fields: type: str; messages: int; rate: float; gap: float; repeated: int; backward: int; unset: int; delay: tuple
    What `topics` finds. The times are seconds and concern the header stamps, in the order of recording; for messages without a header, the record times.
~~~~

### `io.bag.kinds`

~~~~text
kinds(path)
    {topic: message type}, without reading the messages.
~~~~

### `io.bag.topics`

~~~~text
topics(path)
    {topic: Topic} of a whole bag, which is read once from end to end. RuntimeWarning for headers that were not filled and for a clock that
    is not the recorder's, with the difference of each topic: two topics whose differences are not alike are not on one clock either.
~~~~

### `io.bag.read`

~~~~text
read(path, *names, record=False)
    The messages of these topics as Measurements, in the order of recording, which need not be the order of their stamps. DECODE lists the types.
    record=True takes the record time for the stamp. Without it a header that stays at 0 raises ValueError, and one on another clock
    than the recorder's gives a RuntimeWarning at the first message of its topic.
~~~~

### `io.bag.static_transforms`

~~~~text
static_transforms(path, name='/tf_static')
    The fixed frames of the robot as a TransformBuffer: lookup("base_link", "lidar") takes coordinates in the LiDAR to the base. A
    transform that is there again with other numbers raises ValueError.
~~~~

### `io.bag.transforms`

~~~~text
transforms(path, name='/tf', static='/tf_static')
    All frames of the robot, the moving ones of `name` and the fixed ones of `static`, as a TransformBuffer:
    lookup("map", "lidar", stamp) takes coordinates in the LiDAR to the map at that time (int64 ns, or an array of them). As tf2 does it, between
    two messages of an edge the rotation goes along the geodesic and the translation along the straight line, over any gap. A stamp before the first
    or after the last message of an edge raises ExtrapolationError, frames that are not connected LookupError. A topic that the bag has not is left
    out if it has the other. Two different transforms of one edge for one stamp, and an edge that is both fixed and moving, raise ValueError.
~~~~

### `io.bag.point_times`

~~~~text
point_times(points, stamp, field=None, unit=None)
    The time of every point, int64 ns on the clock of the header, from the points of a PointCloud2 and its stamp.

    field: by default the first there is of t, time, timestamp, offset_time. unit: ns per count, by default 1 for integers and 1e9
    (seconds) for floats. The message says neither the unit nor whether the times count from the stamp or are absolute. Values up to 1 s are taken to count from
    the stamp, larger ones to be absolute. A wrong guess shows and raises ValueError: a scan shorter than 1 ms or longer than 1 s, one that begins
    more than 1 s from its stamp, or a type too coarse for 0.1 ms. What does not show is a driver that stamps the end of a scan and counts from its start.
~~~~

## `slamfoundry.datasets`

`slamfoundry/io/datasets.py`

- Independent answer: `tests/test_io.py`: the files' own text split by hand
- Real data: course chapter 01, KITTI and EuRoC
- Held back: none

~~~~text
Readers for the course datasets. Paths come from environment variables, never from code:

    SLAM_KITTI   directory holding KITTI odometry sequences, e.g. <SLAM_KITTI>/00/poses.txt
    SLAM_EUROC   directory holding EuRoC sequences, e.g. <SLAM_EUROC>/V2_01_easy/mav0

Each reader checks the counts it can check, so a truncated or wrong file fails loudly instead of quietly.
~~~~

Constants: `yaml_T = _yaml_T`

Also here, from elsewhere in slamfoundry: `project_to_SO3` (core.pose), `quat_to_R` (core.pose)

### `datasets.kitti_dir`

~~~~text
kitti_dir(seq='00')
~~~~

### `datasets.kitti_poses`

~~~~text
kitti_poses(seq='00')
    Ground-truth poses T_0i of the left camera, (N, 4, 4). The file stores rows of a 3x4 matrix with 7 significant
    digits, so rotations are projected back onto SO(3) (changes of order 1e-7).
~~~~

### `datasets.kitti_times`

~~~~text
kitti_times(seq='00')
~~~~

### `datasets.kitti_calib`

~~~~text
kitti_calib(seq='00')
    {"P0".."P3": projection matrices (3x4, rectified), "T_cam0_velo": 4x4, the line Tr} of calib.txt.
~~~~

### `datasets.kitti_velodyne`

~~~~text
kitti_velodyne(i, seq='00')
    Scan i as (N, 4): x, y, z in metres in the Velodyne frame, and reflectance. 16 bytes per point.
~~~~

### `datasets.kitti_image`

~~~~text
kitti_image(i, cam=0, seq='00')
    Image i as float32 from 0 to 1, (h, w) for the grey cameras 0 and 1, (h, w, 3) for the colour cameras 2 and 3.
~~~~

### `datasets.euroc_dir`

~~~~text
euroc_dir(seq='V2_01_easy')
~~~~

### `datasets.euroc_groundtruth`

~~~~text
euroc_groundtruth(seq='V2_01_easy')
    Body (IMU) frame poses T_RB in the Vicon world frame R, from state_groundtruth_estimate0.
    Returns t in seconds, T (N, 4, 4), and the raw table (velocity and biases in columns 8 to 16).
~~~~

### `datasets.euroc_vicon`

~~~~text
euroc_vicon(seq='V2_01_easy')
    Raw Vicon poses T_RS of the marker frame S, and T_BS from vicon0/sensor.yaml.
~~~~

### `datasets.euroc_imu`

~~~~text
euroc_imu(seq='V2_01_easy')
    t in seconds, gyro (N, 3) in rad/s, accel (N, 3) in m/s^2, both in the IMU frame S (= body B here).
~~~~

## `slamfoundry.io.euroc`

`slamfoundry/io/euroc.py`

- Independent answer: `tests/test_io.py`: the files' own text split by hand
- Real data: `tests/test_io.py`: EuRoC V2_01
- Held back: none

~~~~text
EuRoC MAV (ASL format) as slamfoundry 2 types. Frames: "world" (the Vicon/Leica frame of the ground truth), "body" (the
IMU, B = imu0 = S of imu0/sensor.yaml), and one frame per sensor named as its folder ("cam0", "cam1", "vicon0"), with
static T_body_sensor = T_BS from its sensor.yaml [@burri2016euroc].
~~~~

Also here, from elsewhere in slamfoundry: `Measurement` (core.types), `Trajectory` (core.types), `TransformBuffer` (core.frames), `quat_to_R` (core.pose)

### `io.euroc.sequence_dir`

~~~~text
sequence_dir(seq, root=None)
    <root>/<seq>/mav0, root defaulting to $SLAM_EUROC (datasets.euroc_dir).
~~~~

### `io.euroc.groundtruth`

~~~~text
groundtruth(seq, root=None)
    state_groundtruth_estimate0: T_world_body, with velocity and biases in meta (v_W, b_w, b_a).
~~~~

### `io.euroc.vicon`

~~~~text
vicon(seq, root=None)
    vicon0/data.csv: raw T_world_vicon0 of the marker frame (the frame whose pose the motion capture measures).
~~~~

### `io.euroc.imu`

~~~~text
imu(seq, root=None)
    imu0 readings as Measurements: data = (gyro rad/s, accel m/s^2), 6 floats, in frame imu0 (= body).
~~~~

### `io.euroc.camera`

~~~~text
camera(seq, cam='cam0', root=None)
    Image Measurements: data = the PNG's path (data.csv lists stamp and file name). Checks every file exists.
~~~~

### `io.euroc.extrinsics`

~~~~text
extrinsics(seq, root=None)
    T_body_sensor for every sensor folder that has a sensor.yaml with T_BS (datasets.yaml_T).
~~~~

### `io.euroc.transforms`

~~~~text
transforms(seq, root=None, max_gap_ns=None)
    A TransformBuffer with world -> body from the ground truth and the static body -> sensor extrinsics.
~~~~

## `slamfoundry.io.kalibr`

`slamfoundry/io/kalibr.py`

- Independent answer: `tests/test_kalibr.py`: PyYAML, EuRoC's own calibration files
- Real data: `tests/test_kalibr.py`: calibration files of EuRoC and others
- Held back: none

~~~~text
Calibration files of Kalibr (github.com/ethz-asl/kalibr): camchain.yaml and camchain-imucam.yaml for the cameras, imu.yaml for the
noise of the IMU; also the variant of OpenVINS, which stores the inverse transform under another name.

Frames: B is the body, which is the IMU (imu0), and Cn is camera n: x right, y down, z forward. T_XY takes coordinates in Y to coordinates
in X. What the names in a file mean:

    T_cam_imu            T_CB, from the IMU to the camera. Kalibr writes this one
    T_imu_cam            T_BC, from the camera to the IMU. OpenVINS writes this one
    T_cn_cnm1            from camera n-1 to camera n
    timeshift_cam_imu    t_d in seconds: t_imu = t_cam + t_d, the sign of chapter 21 and of core.time.shift

`cameras` returns T_BC, whichever of the two the file holds. Any other name for a transform is refused, because its direction would be a guess.

What a file cannot tell, so that nothing here can warn of it:

- whether a transform stands under the right name. With T_cn_cnm1 beside it a wrong direction shows, since the two then disagree, and it is
  refused. With one camera, or without T_cn_cnm1, it is believed. Look at T_BC[:3, 3], the place of the camera seen from the IMU,
  and compare it with the robot
- whether the images are still the ones that were calibrated. Compare `size` with an image; one that was rectified or cropped and scaled back has the same size
- whether the driver turns the axes of the IMU, or whether it is the same IMU
- whether t_d holds today. Without a common trigger it can change at every start
- whether the noise is the continuous density, as it should be, or the standard deviation of a sample, which is sqrt(rate) times larger
~~~~

Constants: `LENSES = {('pinhole', 'radtan'): 'radtan', ('pinhole', 'equidistan...`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose), `project_to_SO3` (core.pose)

### `io.kalibr.Camera`

~~~~text
Camera
    is a NamedTuple
    fields: K: np.ndarray; dist: np.ndarray; model: str; size: tuple; T_BC: np.ndarray; T_CC0: np.ndarray; t_d: float; topic: str
~~~~

### `io.kalibr.Imu`

~~~~text
Imu
    is a NamedTuple
    fields: noise: dict; rate: float; topic: str
~~~~

### `io.kalibr.cameras`

~~~~text
cameras(path)
    {"cam0": Camera, "cam1": ...} from a camchain or camchain-imucam file. ValueError for a lens model that slamfoundry.camera does
    not have, for a transform under an unknown name, and where T_cn_cnm1 contradicts the transforms to the IMU: by over 1e-3
    (metres, or an entry of the rotation; four decimals explain no more), or by more than it would if these were inverted. Keys without a use here are named in a warning.
~~~~

### `io.kalibr.imu`

~~~~text
imu(path)
    Imu from an imu.yaml, Kalibr's input (keys at the top) or a result (below imu0). ValueError for more than one IMU, for a frame, clock or
    axes of its own (T_i_b, time_offset, and the scale and misalignment matrices, which no estimator here models), and for a noise that is not positive.
~~~~

## `slamfoundry.io.kitti`

`slamfoundry/io/kitti.py`

- Independent answer: `tests/test_io.py`: the files' own text split by hand, KITTI 00's published length
- Real data: `tests/test_io.py`: KITTI 00
- Held back: none

~~~~text
KITTI odometry as slamfoundry 2 types. Frames: "world" (the left grey camera at frame 0), "cam0" (the left grey camera,
whose poses poses.txt gives) and "velo" (the Velodyne), with static T_cam0_velo = Tr from calib.txt
[@geiger2012kitti]. Stamps are times.txt's seconds parsed exactly from their digits, as int64 ns after the sequence
start (KITTI gives no absolute time).
~~~~

Also here, from elsewhere in slamfoundry: `Measurement` (core.types), `Trajectory` (core.types), `TransformBuffer` (core.frames), `parse_sec` (core.time)

### `io.kitti.stamps`

~~~~text
stamps(seq='00')
~~~~

### `io.kitti.poses`

~~~~text
poses(seq='00')
    T_world_cam0 at every frame (datasets.kitti_poses: rotations projected onto SO(3), see there).
~~~~

### `io.kitti.velodyne`

~~~~text
velodyne(i, seq='00')
    Scan i as a Measurement: data (N, 4) x, y, z (m) and reflectance in frame velo.
~~~~

### `io.kitti.transforms`

~~~~text
transforms(seq='00')
~~~~

## `slamfoundry.io.tum`

`slamfoundry/io/tum.py`

- Independent answer: `tests/test_io.py`: a file written by hand
- Real data: none
- Held back: none

~~~~text
TUM formats as slamfoundry 2 types: the trajectory file 'time tx ty tz qx qy qz qw' (Hamilton quaternion, scalar LAST)
[@sturm2012benchmark], read and written with stamps exact to the nanosecond, and the RGB-D sequence lists.
~~~~

Also here, from elsewhere in slamfoundry: `Measurement` (core.types), `NS` (core.time), `R_to_quat` (core.pose), `Trajectory` (core.types), `check_step` (core.time), `parse_sec` (core.time), `quat_to_R` (core.pose)

### `io.tum.read_trajectory`

~~~~text
read_trajectory(path, frame='world', child='body', ns=False)
    ns: the stamps are nanoseconds, as ORB-SLAM3's SaveTrajectoryEuRoC writes them, and not seconds. That function also writes the last pose
    again, stamp and all, for each frame after tracking was lost. A line equal to the one before is left out, with a warning.
~~~~

### `io.tum.write_trajectory`

~~~~text
write_trajectory(path, traj)
    Stamps written as exact decimals (9 places), poses to 17 significant digits, so read_trajectory gives back the
    same stamps exactly and the same poses to the quaternion round trip (~1e-16).
~~~~

### `io.tum.rgbd_list`

~~~~text
rgbd_list(path, sensor)
    rgb.txt or depth.txt of a TUM RGB-D sequence: Measurements with data = the image path, which must exist.
~~~~

## `slamfoundry.camera`

`slamfoundry/sensors/camera.py`

- Independent answer: `tests/test_camera.py`: OpenCV
- Real data: course chapter 07, KITTI and EuRoC
- Held back: none

~~~~text
Camera models (chapter 07): pinhole projection with radial-tangential or equidistant distortion, the projection
Jacobian, iterative undistortion, stereo depth, and planar calibration (Zhang's closed form, then least squares).

Conventions: camera frame x right, y down, z forward. K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]] (s = skew, usually 0).
Radial-tangential coefficients in OpenCV and EuRoC order (k1, k2, p1, p2[, k3]). Equidistant (Kannala-Brandt)
coefficients (k1, k2, k3, k4), as in cv2.fisheye and ORB-SLAM3's KannalaBrandt8.
~~~~

Also here, from elsewhere in slamfoundry: `R_to_rotvec` (core.pose), `inv_T` (core.pose), `project_to_SO3` (core.pose), `rotvec_to_R` (core.pose)

### `camera.distort`

~~~~text
distort(xn, dist, model='radtan')
    Undistorted normalised coordinates (N, 2) to distorted normalised coordinates (N, 2).
~~~~

### `camera.project`

~~~~text
project(X, K, dist=(), model='radtan')
    Points (N, 3) in the camera frame to pixels (N, 2). eq-pinhole after distortion.
~~~~

### `camera.distort_jacobian`

~~~~text
distort_jacobian(xn, dist)
    d(distorted)/d(undistorted) for the radial-tangential model, (N, 2, 2).
~~~~

### `camera.project_jacobian`

~~~~text
project_jacobian(X, K, dist=(), model='radtan')
    d(pixel)/d(point) of project(), (N, 2, 3). eq-proj-jac: the chain pixel <- distorted <- normalised <- point.
~~~~

### `camera.undistort`

~~~~text
undistort(xd, dist, model='radtan', iters=20)
    Distorted normalised (N, 2) to undistorted normalised (N, 2) by Newton's method. eq-undistort-newton.
    Returns (xn, the largest remaining residual in normalised units). For the equidistant model, rays at 90 deg or
    more from the optical axis have no normalised coordinates (z = 1 is never reached) and come back as NaN; use
    unproject() for those.
~~~~

### `camera.unproject`

~~~~text
unproject(uv, K, dist=(), model='radtan')
    Pixels (N, 2) to unit bearing vectors (N, 3), the inverse of project() up to depth. Works at any angle
    the lens covers, including fisheye rays beyond 90 deg. With barrel distortion the image radius can have a largest
    value; a pixel farther out is the image of no ray and comes back as NaN. So can one just inside, on a lens far
    stronger than any on the market, when Newton's method does not find its ray.
~~~~

### `camera.pixel_to_normalised`

~~~~text
pixel_to_normalised(uv, K)
    Remove K only (no distortion): pixels (N, 2) to distorted normalised coordinates.
~~~~

### `camera.rectify_map`

~~~~text
rectify_map(K, dist, R, K_new, size, model='radtan')
    eq-rectify-map: for every pixel of an image with matrix K_new and orientation R (R takes raw camera coordinates to
    the new frame), where to sample the raw image. Float32 maps for cv2.remap. This is the forward model, not
    undistort(): each output pixel is a known ray, turned back into the raw camera and projected through its lens.
~~~~

### `camera.undistort_map`

~~~~text
undistort_map(K, dist, size, model='radtan')
    rectify_map with no rotation and the same K: the undistorted image.
~~~~

### `camera.rectifying_rotations`

~~~~text
rectifying_rotations(R10, t10)
    Rotations that rectify a side-by-side pair, from X1 = R10 X0 + t10. Returns (R0, R1, b): R0 X0 and R1 X1 have
    equal y and z and differ by b along x (eq-rectify-condition); b > 0 when camera 1 is on the right.
    The free angle, a turn of both cameras about the baseline, is set as cv2.stereoRectify sets it: half of R10 to each
    camera, then the smallest turn that puts the baseline on x.
~~~~

### `camera.stereo_from_P`

~~~~text
stereo_from_P(P_left, P_right)
    Focal length f (px) and baseline b (m) of a rectified pair from 3x4 projection matrices P = K [I | t],
    as in KITTI's calib.txt: P[0, 3] = -f * (x of the camera centre), so b = (P_left[0,3] - P_right[0,3]) / f.
~~~~

### `camera.depth_from_disparity`

~~~~text
depth_from_disparity(d, f, b)
    eq-depth-disparity: z = f b / d. Disparities <= 0 or NaN give NaN.
~~~~

### `camera.depth_sigma`

~~~~text
depth_sigma(z, f, b, sigma_d)
    eq-depth-sigma: first-order depth standard deviation from a disparity standard deviation.
~~~~

### `camera.sgbm_disparity`

~~~~text
sgbm_disparity(left, right, num_disp=128, block=5)
    Semi-global block matching (OpenCV) on 8-bit rectified images. Returns disparity in pixels, NaN where invalid.
    The settings are the course's, fixed once, not tuned on the scoring data.
~~~~

### `camera.euroc_camera`

~~~~text
euroc_camera(seq='V2_01_easy', cam='cam0')
    K, distortion, resolution and model names from an EuRoC <cam>/sensor.yaml, without a YAML dependency.
~~~~

### `camera.euroc_cameras`

~~~~text
euroc_cameras(seq='V2_01_easy')
    {"cam0": the left, "cam1": the right camera} of an EuRoC flight as io.kalibr.Camera, the form that io.kalibr.cameras reads from a file. T_CC0 of
    cam1 is T_BS1^-1 T_BS0 from the two sensor.yaml files. The cameras are triggered with the IMU, so t_d is 0.
~~~~

### `camera.homography`

~~~~text
homography(P, uv)
    DLT homography with Hartley normalisation, mapping plane points P (N, 2) to pixels uv (N, 2).
~~~~

### `camera.zhang_V`

~~~~text
zhang_V(Hs)
    Zhang's 2n x 6 system V b = 0 (Zhang 1998, eqs. 7 to 9).
~~~~

### `camera.zhang_closed_form`

~~~~text
zhang_closed_form(Hs, skew=True)
    Intrinsics K from plane homographies (eq-zhang-b, Zhang 1998, Sect. 3.1 and Appendix B).
    skew=False adds Zhang's skewless row [0, 1, 0, 0, 0, 0] b = 0. Returns None if B is not positive definite,
    which is what a degenerate set of views (for example all parallel to the image) produces.
~~~~

### `camera.zhang_extrinsics`

~~~~text
zhang_extrinsics(K, H)
    Board pose (R, t) from K and one homography (Zhang 1998, Sect. 3.1), R projected onto SO(3).
~~~~

### `camera.Calibration`

~~~~text
Calibration(n_views, n_dist=4, skew=False)
    Parameter vector for planar calibration: intrinsics (fx, fy, cx, cy[, skew], n_dist radial-tangential
    coefficients) then, per view, a rotation vector and a translation (board to camera).

  .pack(K, dist, rvecs, tvecs)

  .unpack(p)

  .residuals(p, P, uvs)
      Reprojection errors (eq-calib-cost) for board points P (M, 3) and observed pixels uvs (n_views, M, 2).

  .jacobian(p, P, uvs, rel=1e-06)
      Dense Jacobian of residuals() by central differences, accurate to about 1e-10 relative (enough to see a
      rank deficiency). Views are independent, so one parameter of every view is perturbed at once: 2 (ni + 6)
      evaluations instead of 2 n.
~~~~

### `camera.covariance`

~~~~text
covariance(J, s2=1.0)
    eq-calib-cov: s2 (J^T J)^-1, with the columns of J scaled to unit norm before inverting. Unscaled, J^T J of a
    calibration can have a condition number beyond 1e16, and a pseudo-inverse then silently drops a near-null
    direction and reports almost no variance along it (found on parallel views; see the chapter 07 ledger).
~~~~

### `camera.calibrate`

~~~~text
calibrate(P, uvs, n_dist=4, skew=False, init=None, fixed_f=None, uncertainty=True)
    Planar calibration. P: board points (M, 3) with z = 0; uvs: (n_views, M, 2) pixels.
    init: (K, dist, rvecs, tvecs) to start from; default is Zhang's closed form with zero distortion.
    fixed_f: hold fx and fy at these values (for a profile of the cost over focal length).
    The solver is scipy's least_squares; chapter 05 builds one. Returns a dict with the estimate, the RMS
    reprojection error, the parameter covariance s^2 (J^T J)^-1 and the singular values of the column-scaled J.
~~~~

## `slamfoundry.exotic`

`slamfoundry/sensors/exotic.py`

- Independent answer: `tests/test_exotic.py`: hand calculations, Monte Carlo
- Real data: course chapter 27: events made from EuRoC images (the radar is simulated)
- Held back: none

~~~~text
Radar Doppler ego-velocity and frame-interpolated events (chapter 27).

Conventions:
- A radar return has range r, azimuth az (from x towards y), elevation el (from the x-y plane towards z), all in the
  sensor frame (x forward, y left, z up), and a radial velocity vr = d(range)/dt, positive when the target recedes.
  For a static target seen from a sensor moving with velocity v, vr = -u . v, with u the unit ray (eq-doppler).
- Log intensity L of a pixel; an event fires each time L moves C away from the level memorised at the pixel's last
  event (eq-event). Polarity +1 for an increase.
~~~~

Constants: `LAMBDA = 299792458.0 / 77000000000.0`, `RADAR = dict(fov_az=np.radians(40.0), fov_el=np.radians(15.0), r_...`

### `exotic.unit_rays`

~~~~text
unit_rays(az, el)
    Unit vectors (N, 3) for azimuth and elevation in radians.
~~~~

### `exotic.doppler_ls`

~~~~text
doppler_ls(u, vr)
    Sensor velocity from radial velocities of static targets: least squares of vr = -u @ v (eq-doppler).
    u is (N, d) with d = 3, or d = 2 for a radar that measures no elevation.
~~~~

### `exotic.doppler_ransac`

~~~~text
doppler_ransac(u, vr, thresh=0.5, iters=100, rng=None)
    RANSAC over minimal sets of d returns, then least squares on the largest consensus set. At least iters sets are
    drawn, and more while a set of static returns could still have been missed with probability 1e-3, given the largest
    consensus so far (at most 100 * iters).
    Returns the velocity and the boolean inlier mask. Moving targets and ghosts end up outside the mask unless their
    radial velocity happens to match a static target's within thresh.

    ValueError means no answer: a consensus that returns with nothing static among them would also reach, an a-contrario
    test as in minimal.ransac_five_point. alpha, the chance that an unrelated return lies within thresh of a velocity, is
    taken from the spread of the Doppler values: thresh over the interquartile range of the values outside the consensus,
    or of all values where that is wider, and at most 0.5 (without that limit a sensor that stands still, whose values
    are all the same, could never be answered). The number of the sets drawn that chance would bring as far,
    sets x P(Binomial(n - d, alpha) >= k - d) for a consensus of k among n, has to be at most 1e-3. With very few static
    returns, or a small scan, that refuses right answers together with wrong ones: a sensor that stands still needs 20
    returns at d = 3. Movers that share one velocity are no chance agreement: where they are the larger group, theirs
    comes back.
~~~~

### `exotic.doppler_cov`

~~~~text
doppler_cov(az, el, v, cfg=RADAR)
    First-order covariance of doppler_ls: Doppler noise plus angle noise carried into the ray direction.
    Row variance s_i^2 = sig_vr^2 + (du/daz . v)^2 sig_az^2 + (du/del . v)^2 sig_el^2 (eq-doppler-cov),
    then the sandwich (A'A)^-1 A' S A (A'A)^-1 with A = -u.
~~~~

### `exotic.radar_scan`

~~~~text
radar_scan(P, v_s, rng, cfg=RADAR)
    Simulated radar returns from LiDAR points P (N, 3) in the sensor frame, for sensor velocity v_s (3,).
    Keeps points inside the field of view and range, draws cfg['n'] of them, turns cfg['n_movers'] clusters into
    moving objects, replaces a fraction p_outlier of Doppler values by ghosts, adds noise and folds radial velocities
    beyond vmax (aliasing). Returns measured az, el, r, vr, label (0 static, 1 mover, 2 ghost) and vr_own, each
    target's own radial speed before noise.
~~~~

### `exotic.body_rates`

~~~~text
body_rates(T, t, k)
    Velocity and angular rate of frame B at sample k, both in B, by central differences of poses T_WB (N, 4, 4)
    at times t.
~~~~

### `exotic.lin_log`

~~~~text
lin_log(I, knee=20.0)
    Log intensity of 8-bit values, linear below `knee` so that dark-pixel noise does not explode (as v2e does).
    Continuous with a continuous slope at the knee.
~~~~

### `exotic.events_from_frames`

~~~~text
events_from_frames(L, t, C, Lref=None)
    Events from log frames L (K, H, W) at times t (K,), with log intensity assumed linear in time between frames.
    Each pixel fires when L moves C from its memorised level Lref (eq-event); the level then moves by C.
    Returns x, y, t, p (sorted by time within each frame interval) and the final Lref.
    Lref starts at L[0] unless given.
~~~~

## `slamfoundry.gnss`

`slamfoundry/sensors/gnss.py`

- Independent answer: `tests/test_gnss.py`: a published example, the ellipsoid
- Real data: `docs/known-issues.md`: two KITTI raw drives, one of them FAILS
- Held back: none

~~~~text
Positions on the earth as metres in a local frame, and back.

A receiver reports latitude and longitude in degrees and a height in metres above the WGS 84 ellipsoid (not above the sea: the two differ
by up to about 100 m, and some receivers report the other). An estimator wants metres on straight axes. Local(lat, lon, h) is the frame
that touches the earth at one point: x east, y north, z up. The step between is ECEF, metres from the centre of the earth.

The axes are straight and the earth is not: at a distance d from the origin, level ground lies d^2 / 2R below z = 0, 8 m at 10 km.

Rows are (latitude, longitude, height), the order of ROS's NavSatFix and of KITTI. A file with longitude first gives places that are wrong
without any error, unless a latitude leaves +-90.
~~~~

Constants: `A = 6378137.0`, `F = 1 / 298.257223563`, `E2 = F * (2 - F)`

### `gnss.to_ecef`

~~~~text
to_ecef(llh)
    (..., 3) latitude, longitude (degrees), height (m) to ECEF (m).
~~~~

### `gnss.from_ecef`

~~~~text
from_ecef(x)
    The inverse. The latitude is a fixed point whose error shrinks about 150 times per round near the surface, so eight rounds reach
    rounding. Within some 50 km of the centre of the earth it means nothing.
~~~~

### `gnss.Local`

~~~~text
Local(lat, lon, h)
    East, north, up at one place, usually the first fix. Give every trajectory that is to share a map the same origin.

  .to_enu(llh)

  .from_enu(x)
~~~~

## `slamfoundry.imu`

`slamfoundry/sensors/imu.py`

- Independent answer: `tests/test_imu.py`: SciPy, closed-form Allan variance
- Real data: course chapter 18, EuRoC
- Held back: course chapter 18: segments of 1 s not used before; `docs/known-issues.md`: no false report on TUM-VI room 3

~~~~text
IMU models, strapdown integration and Allan deviation (chapter 18).

Measurement model, as in the SLAM Handbook eqs. 11.1 and 11.2 [@carlone2026handbook]:
    a_m = R_WB^T (a_W - g_W) + b_a + n_a        specific force in the body frame, m/s^2
    w_m = w_B + b_g + n_g                       angular rate of the body in the body frame, rad/s
with g_W = (0, 0, -GRAVITY) in a z-up world frame. Arrays of samples have shape (..., n, 3) so that several
windows can be integrated at once.

imu_faults and ImuCheck name what is wrong with the samples themselves: outside the sensor's range, a stuck axis, a gap, a jump.
~~~~

Constants: `GRAVITY = 9.81`, `OMEGA_EARTH = 7.292115e-05`

### `imu.white_discrete`

~~~~text
white_discrete(sigma_c, dt)
    Continuous white-noise density (unit/s^k per sqrt(Hz)) to the standard deviation of one sample: sigma_c / sqrt(dt).
~~~~

### `imu.walk_discrete`

~~~~text
walk_discrete(sigma_c, dt)
    Continuous random-walk density to the standard deviation of one step of the walk: sigma_c * sqrt(dt).
~~~~

### `imu.allan_deviation`

~~~~text
allan_deviation(x, fs, m=None)
    Overlapping Allan deviation of a rate signal x (n,) or (n, k), sampled at fs Hz.
    m: cluster sizes in samples (default: about 10 per decade, up to n // 9). Returns tau (s), adev, and the
    number of non-overlapping clusters n // m that each tau is built from.
~~~~

### `imu.adev_rel_error`

~~~~text
adev_rel_error(n, m)
    Relative standard deviation of an Allan-deviation estimate from n samples in clusters of m samples,
    1 / sqrt(2 (n/m - 1)) (IEEE Std 952, as given by Hou 2004, eq. 4.66).
~~~~

### `imu.ImuFault`

~~~~text
ImuFault
    is a NamedTuple
    fields: t: float; kind: str; sensor: str; axis: str; value: float
~~~~

### `imu.ImuCheck`

~~~~text
ImuCheck(gyro_range=None, acc_range=None, dt=None)
    What is wrong with IMU samples that come one by one: step returns the ImuFaults that this sample shows, each once, when it begins.

    range  a reading at 99.9 % of gyro_range (rad/s) or acc_range (m/s^2) or beyond. Both are the sensor's, from its data sheet or its
           settings; without one, nothing is said about that sensor's range
    stuck  an axis gives the same number STUCK samples in a row. A working MEMS sensor is never that still: its noise is larger than
           its last digit. Simulated data without noise is, and so is a driver that reads faster than the sensor measures
    gap    more than GAP sample spacings without a sample. dt is that spacing (s); without it, the median of the first 50, and the gaps among
           those are reported with the fiftieth
    jump   a step between two neighbouring samples by more than JUMP, (rad/s, m/s^2), on one axis. A smaller jump is not seen, and a
           hard collision can make a larger one

    Stamps must increase and the numbers be finite: imu_faults and vio.StereoInertial see to that. Only the samples are looked at: a wrong
    scale, a bias, turned axes or a wrong clock are not found.

  .step(t, gyro, acc)
      One sample: t in s, gyro (3,) in rad/s, acc (3,) in m/s^2.

  .out()
      Whether the last sample has an axis at the end of its range.

  .blind()
      (gyro, acc): whether an axis of that sensor is stuck or at the end of its range at the last sample, so that it hides the motion.
~~~~

### `imu.imu_faults`

~~~~text
imu_faults(t, gyro, acc, gyro_range=None, acc_range=None)
    Every fault in a recording: t (n,) in s, gyro (n, 3) in rad/s, acc (n, 3) in m/s^2. A list of ImuFault, empty when nothing is wrong;
    what is looked for, and what the ranges are, is in ImuCheck. ValueError for stamps that do not increase and for a NaN.
~~~~

### `imu.so3_exp`

~~~~text
so3_exp(w)
    Rodrigues' formula for rotation vectors of shape (..., 3); the series is used below 1e-8 rad.
~~~~

### `imu.strapdown_step`

~~~~text
strapdown_step(R, v, p, w, a, dt, g=GRAVITY)
    One Euler step of eq. 11.12 of the SLAM Handbook, biases already removed from w and a, held constant over dt
    with the specific force rotated by R at the start. R (..., 3, 3) is R_WB, v and p are in the world frame, w and a
    are body-frame measurements. strapdown() applies it to half intervals around each sample's stamp.
~~~~

### `imu.strapdown`

~~~~text
strapdown(R0, v0, p0, gyro, acc, dt, bg=0.0, ba=0.0, g=GRAVITY)
    Integrate n samples taken dt apart from the state (R0, v0, p0) at the first sample's stamp. A sample is the
    rate and specific force at its own stamp, held over the interval centred on that stamp (midpoint rule, O(dt^2)):
    from t_k to t_k+1 the step uses sample k for dt/2, then sample k+1 for dt/2 with its specific force rotated by R at
    t_k+1 (rotate first). A forward hold over [t_k, t_k+1) lags half a sample. gyro, acc: (..., n, 3); bg, ba:
    (..., 3) or scalars. Returns R (..., n, 3, 3), v and p (..., n, 3); index k is the state at sample k's stamp.
~~~~

### `imu.drift_prediction`

~~~~text
drift_prediction(t, bg_tilt, ba, g=GRAVITY)
    Position error of a strapdown system with a constant gyro bias bg_tilt (rad/s, the component that tilts the
    gravity vector) and a constant accelerometer bias ba (m/s^2), for small angles and a body that does not rotate:
    returns (gyro part g bg t^3 / 6, accelerometer part ba t^2 / 2).
~~~~

## `slamfoundry.preint`

`slamfoundry/sensors/preint.py`

- Independent answer: `tests/test_preint.py`: SciPy, hand-derived covariances
- Real data: course chapter 19, EuRoC
- Held back: `docs/native-kernels.md`: the kernel on EuRoC V1_03

~~~~text
IMU preintegration on the manifold (chapter 19): preintegrated rotation, velocity and position between two keyframes,
their covariance, the first-order bias Jacobians, the bias correction, and the IMU factor's residual.

Follows Forster et al. 2017 [@forster2017preintegration] and the SLAM Handbook, section 11.2 [@carlone2026handbook],
with the course's conventions (chapter 03, slamfoundry.lie): rotations are perturbed on the right, R = R_bar Exp(phi).
- Measurement model as in slamfoundry.imu: w_m = w + b_g + n_g, a_m = R^T (a_W - g_W) + b_a + n_a, g_W = (0, 0, -g).
- Noise and residual order: (phi, v, p), as Forster and the Handbook write them; biases (b_g, b_a). With a bias
  random walk the state is (phi, v, p, b_g, b_a). GTSAM orders its preintegrated vector (theta, p, v) and its
  combined state (theta, p, v, b_a, b_g); convert with GTSAM_PERM9 / GTSAM_PERM15, never by hand. GTSAM's theta is
  a rotation vector, not a right perturbation: d phi = J_r(theta) d theta (chapter 19 measures this).
- Noise densities are continuous, as in sensor.yaml; each sample's covariance is density^2 / dt (eq-white-discrete).
Arrays may carry leading batch dimensions: gyro and acc (..., n + 1, 3), biases (..., 3).
~~~~

Constants: `GTSAM_PERM9 = np.kron(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]]), _I3)`, `GTSAM_PERM15 = np.kron(np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 1...`

Also here, from elsewhere in slamfoundry: `GRAVITY` (sensors.imu), `exp_so3` (core.lie_single), `hat` (core.lie_single), `jr_so3` (core.lie_single), `log_so3` (core.lie_single)

### `preint.Preint`

~~~~text
Preint
    is a NamedTuple
    fields: dR: np.ndarray; dv: np.ndarray; dp: np.ndarray; dt: float; bg: np.ndarray; ba: np.ndarray; dR_dbg: np.ndarray; dv_dbg: np.ndarray; dv_dba: np.ndarray; dp_dbg: np.ndarray; dp_dba: np.ndarray; cov: np.ndarray
~~~~

### `preint.preintegrate`

~~~~text
preintegrate(gyro, acc, dt, bg, ba, noise=None, walk=None)
    Preintegrate the n + 1 samples taken dt apart at t_i ... t_j (both keyframe stamps included), n intervals, with
    the biases (bg, ba) held constant. A sample is the rate and specific force at its own stamp, held over the
    interval centred on it (midpoint rule, O(dt^2); a forward hold over [t_k, t_k+1) lags half a sample): sample k
    covers h- = dt/2 before its stamp and h+ = dt/2 after it, the end samples only the half inside [t_i, t_j]. One step
    per sample: rotate by Exp(w h-) to the stamp, add the specific force rotated there over H = h- + h+, rotate by
    Exp(w h+); the bias Jacobians and the covariance follow the same step (eq-cov-rec with H in place of dt).
    noise = (sigma_g, sigma_a): continuous white-noise densities (rad/s/sqrt(Hz), m/s^2/sqrt(Hz)); each sample's
    covariance is density^2 / dt (eq-white-discrete), held over H, so the 9x9 covariance of (phi, v, p) is exact for
    the samples of this interval. An end sample is shared with the neighbouring interval (half its cell in each); the
    correlation this makes between consecutive factors is ignored, as factors are independent.
    walk = (sigma_bg, sigma_ba): bias random-walk densities; gives the 15x15 covariance of (phi, v, p, b_g, b_a), with
    the bias drifting inside the interval.
~~~~

### `preint.correct`

~~~~text
correct(pim, bg, ba)
    First-order bias correction (eq-bias-update): the preintegrated (dR, dv, dp) at new biases, without
    integrating again.
~~~~

### `preint.persistent_cov`

~~~~text
persistent_cov(pim, s_rate, s_acc)
    Covariance of (phi, v, p) when, besides the white noise, an unknown rate error (std s_rate per axis, rad/s) and an
    unknown specific-force error (std s_acc, m/s^2) stay constant over the interval. A constant error enters like a
    bias, so the bias Jacobians carry it. Successive factors given this covariance are still treated as independent;
    if the graph has bias states, put the error in their prior and walk instead, or it is counted twice.
~~~~

### `preint.predict`

~~~~text
predict(Ri, vi, pi, pim, bg, ba, g=GRAVITY)
    State at keyframe j from the state at i and the bias-corrected preintegrated measurements (eq-predict).
~~~~

### `preint.residual`

~~~~text
residual(Ri, vi, pi, Rj, vj, pj, pim, bg, ba, g=GRAVITY)
    The IMU factor's residual (r_phi, r_v, r_p) between keyframes i and j at the biases (bg, ba) of keyframe i
    (eq-residual). Zero when the states agree with the bias-corrected measurements; its squared Mahalanobis norm
    under pim.cov is the factor's cost.
~~~~

## `slamfoundry.certify`

`slamfoundry/optim/certify.py`

- Independent answer: `tests/test_certify.py`: dense LAPACK, noise-free graphs
- Real data: course chapter 33, pose-graph benchmarks
- Held back: none

~~~~text
Initialisation, global optimality and certificates (chapter 33): SE-Sync's pose-graph problem written as a quadratic
form, chordal rotation initialisation, the certificate matrix of a candidate solution and its minimum eigenvalue, the
duality-gap bound that eigenvalue gives, and a small Riemannian staircase that solves the semidefinite relaxation when
the certificate fails.

Problem [@rosen2019sesync, pdf p. 8, eq. 12]: F = sum_e kappa_e ||R_j - R_i R~_e||_F^2 + tau_e ||t_j - t_i - R_i t~_e||^2,
the cost graph.SyncProblem evaluates (no factor 1/2). Here the unknowns are stacked as columns of one matrix
Y = [t_0 .. t_{n-1} | R_0 .. R_{n-1}] of shape (r, n + d n), r = d for poses and r > d for the lifted problem, and
F = tr(Y M Y^T) with M = B^T B. B has d + 1 rows per edge: d for the rotation residual, one for the translation.
~~~~

Also here, from elsewhere in slamfoundry: `SolveReport` (optim.opt), `at_minimum` (optim.opt)

### `certify.sync_edges`

~~~~text
sync_edges(factors, info, d)
    SE-Sync's data from a g2o graph: edge ends, measured rotations and translations, and its isotropic weights.
~~~~

### `certify.measurement_matrix`

~~~~text
measurement_matrix(e)
    B with F(Y) = ||Y B^T||_F^2. Edge k gives d rotation rows, column q of sqrt(kappa) (E_Rj - E_Ri R~) and one
    translation row sqrt(tau) (e_tj - e_ti - E_Ri t~)^T, so that Y applied to them gives the two residuals.
    # eq-certify-M
~~~~

### `certify.data_matrix`

~~~~text
data_matrix(e)
    M = B^T B, symmetric and positive semidefinite, (n + d n) square: a translation block (the weighted graph
    Laplacian), a rotation block (the connection Laplacian plus the translation terms) and their coupling.
~~~~

### `certify.stack`

~~~~text
stack(X)
    Poses (n, d+1, d+1) -> Y = [t | R] of shape (d, n + d n).
~~~~

### `certify.unstack`

~~~~text
unstack(Y, n)
    Y (d, n + d n) -> poses (n, d+1, d+1).
~~~~

### `certify.cost`

~~~~text
cost(M, Y)
    F = tr(Y M Y^T).
~~~~

### `certify.project_so`

~~~~text
project_so(A)
    Nearest rotation in the Frobenius norm to each (.., d, d) block: U diag(1, .., det(U V^T)) V^T. # eq-certify-project
~~~~

### `certify.chordal_rotations`

~~~~text
chordal_rotations(e)
    Chordal initialisation: minimise sum kappa ||R_j - R_i R~_ij||_F^2 over unconstrained d x d blocks with R_0 = I,
    a linear least-squares problem whose normal matrix is the connection Laplacian, then project every block onto
    SO(d). # eq-certify-chordal
    Row q of every R_i enters only the residual rows q, so the d rows share one factorisation.
~~~~

### `certify.optimal_translations`

~~~~text
optimal_translations(M, Y, n)
    Y (r, n + d n) with its rotation part set -> the same Y with the translations that minimise F for those
    rotations, t_0 = 0: M_tt T^T = -M_tR R^T. # eq-certify-t
~~~~

### `certify.from_rotations`

~~~~text
from_rotations(M, R, n)
    Rotations (n, d, d) -> Y = [t | R] with the optimal translations.
~~~~

### `certify.chordal_start`

~~~~text
chordal_start(factors, n=None)
    Start poses (n, d+1, d+1) for a pose graph, from its measurements alone: chordal rotations, then the best translations
    for them, two linear solves [@rosen2019sesync]. factors is the list (i, j, Z, L) of graph.read_g2o; pose 0 is the identity.
    It does not depend on the odometry chain, whose error grows with its length, so take it when the given start is far
    off or when a solve from it does not converge. A start is all it is: refine it with solve.solve. Every pose has to be
    connected to pose 0 by measurements. A wrong loop closure pulls on it as on any least-squares estimate.
~~~~

### `certify.multipliers`

~~~~text
multipliers(M, Y, n, d, nt=None)
    Lagrange multipliers of the constraints Y_i^T Y_i = I at a critical point: Lambda_i = Sym(Y_i^T (Y M)_i), with
    (Y M)_i the d columns of Y M that belong to rotation i [@rosen2019sesync, pdf p. 37, eq. 119]. # eq-certify-lambda
    nt: number of translation columns in Y (n, or 0 for a rotation-only problem).
~~~~

### `certify.certificate_matrix`

~~~~text
certificate_matrix(M, Y, n, d, nt=None)
    S = M - Diag(0_n, Lambda_0, .., Lambda_{n-1}). The candidate is a global optimum of the relaxation when S is
    positive semidefinite (Rosen et al., Theorem 7); the translation rows carry no multiplier. # eq-certify-S
~~~~

### `certify.min_eigenvalue`

~~~~text
min_eigenvalue(S, n, d, k=None, delta=1e-06, translations=True)
    Smallest eigenvalues of the reduced certificate S~ = S_RR - S_Rt S_tt^+ S_tR (translations eliminated, the
    matrix of Rosen et al. Theorem 7) without forming it: they are the finite eigenvalues of the pencil (S_g, B), S_g
    being S with pose 0's translation removed and B = Diag(0, I_dn). # eq-certify-mineig
    A shift sigma = -delta is moved down by factors of 10 until no eigenvalue lies below it (counted by _below). Then
    (S~ - sigma I)^-1 is positive definite, its largest eigenvalues 1 / (lambda - sigma) belong to the smallest lambda,
    and it is the rotation block of (S_g - sigma B)^-1, so ARPACK gets it as an ordinary symmetric operator. (Given the
    pencil itself, ARPACK iterates in the inner product of the singular B, does not see the translation components
    that rounding feeds in, and can stop with error -9999.) With
    translations=False, S is a rotation-only certificate (d n square) and B = I. Returns (eigenvalues ascending,
    eigenvectors of the pencil, sigma used).
~~~~

### `certify.gap_bound`

~~~~text
gap_bound(F, lam_min, n, d)
    Upper bound on F - p*_SDP, hence on F - p*_MLE: tr(Q Z) = tr(S Z) + tr(Lambda) >= lam_min tr(Z) + F for every
    feasible Z, and tr(Z) = d n. # eq-certify-gap
~~~~

### `certify.certify`

~~~~text
certify(M, Y, n, d, eta)
    Certificate of a candidate Y (translations optimal for its rotations): returns dict with F, the smallest
    eigenvalues of S~, whether lam_min >= -eta, and the gap bound.
~~~~

### `certify.dense_reduced`

~~~~text
dense_reduced(S, n)
    The reduced certificate S~ formed explicitly (dense), for checking min_eigenvalue with LAPACK on graphs of a
    few thousand poses: S_RR - S_Rt S_tt^-1 S_tR with pose 0's translation removed.
~~~~

### `certify.LiftedSync`

~~~~text
LiftedSync(e, r)
    SE-Sync's problem with each rotation replaced by Y_i = Q_i[:, :d], Q_i in SO(r), and translations in R^r: the
    Burer-Monteiro factorisation of the relaxation at rank r [@rosen2019sesync, pdf p. 15, Problem 9], as a problem
    for opt.solve. State: (T (n, r), Q (n, r, r)); pose 0 held. Tangent per pose: dt (r) and
    the so(r) coordinates of Q Cay(Omega).

  .residual(x)

  .jacobian(x)

  .retract(x, dx)

  .to_Y(x)
~~~~

### `certify.complete_so`

~~~~text
complete_so(Yi)
    Blocks Y_i (n, r, d) with orthonormal columns -> Q_i in SO(r) whose first d columns are Y_i.
~~~~

### `certify.lift_state`

~~~~text
lift_state(Y, n, d, r)
    Y (r', n + d n) with r' <= r -> the state (T, Q) of LiftedSync at rank r (zero rows appended).
~~~~

### `certify.round_solution`

~~~~text
round_solution(Y, n, d)
    Rank-d rounding [@rosen2019sesync, pdf p. 18, Algorithm 2]: the top d right singular directions of the rotation
    part, the sign that makes most blocks proper rotations, then each block projected onto SO(d). # eq-certify-round
~~~~

### `certify.staircase`

~~~~text
staircase(e, M, Y, eta, r_max=None, step0=0.01)
    The Riemannian staircase [@rosen2019sesync, pdf p. 16, Algorithm 1]: at rank r, certify; if the certificate's
    smallest eigenvalue is below -eta, add a row, step along its eigenvector until F falls, and solve the lifted
    problem with newton. Returns the certified Y, its rank r, and the
    certificate of every stair; the certificate of the last one holds a SolveReport under "report": stop "certificate",
    or "max_iter" when rank r_max is reached without one, cost the F of every stair.
~~~~

### `certify.langevin`

~~~~text
langevin(n, kappa, d, rng)
    n samples of the isotropic Langevin distribution L(I, kappa) on SO(d), density proportional to
    exp(kappa tr R). kappa may be a scalar or one value per sample. For small noise the rotation vector is Gaussian with
    variance 1 / (2 kappa) per axis.

    In 2D the angle is vonMises(0, 2 kappa). In 3D the recipe of the SLAM Handbook [@carlone2026handbook, pdf p. 172],
    the same angle about a uniform axis, leaves out the volume element 1 - cos(theta) of SO(3) and draws noise sqrt(3)
    too small. Here the unit quaternion q = (w, v) is drawn instead: tr R = 3 - 4 |v|^2, so q has the Bingham density
    exp(-4 kappa |v|^2) on the sphere, sampled by rejection from an angular central Gaussian (Kent, Ganeiber and
    Mardia, 2013, arXiv:1310.8110). Exact for every kappa >= 0.
~~~~

### `certify.cube`

~~~~text
cube(s, p_lc, kappa, tau, rng)
    SE-Sync's cube scenario [@rosen2019sesync, pdf p. 20]: a robot visits the s^3 points of a unit lattice along a
    path that sweeps rows and layers back and forth, odometry between consecutive poses, and a loop closure between
    every other pair of lattice neighbours with probability p_lc. Orientations are drawn uniformly. Measurements
    follow the generative model (6.8) of the Handbook. Returns the true poses and the edge dict of sync_edges.
~~~~

### `certify.newton`

~~~~text
newton(e, M, x, r=None, g_tol=1e-09, g_abs=0.0, max_iter=100)
    Damped Riemannian Newton on F = tr(Y M Y^T) over translations and Y_i = Q_i[:, :d], at rank r. # eq-certify-newton
    Gradient g = P^T vec(2 Y M); Hessian H = 2 P^T (I_r (x) S) P with S = M - Diag(0, Lambda(Y)) the certificate
    matrix: Gauss-Newton's Hessian is 2 P^T (I (x) M) P, the same without the multipliers. Each step solves
    (H + mu I) dx = -g with mu raised until H + mu I factors with positive pivots and the cost falls by a fraction of
    the model's prediction. Stops when max |g| <= g_tol times max |g| at the start or <= g_abs, when no damping gives
    a decrease (the cost is at rounding), after max_iter steps, when the translations are not determined, or when the cost
    or the gradient is not finite.
    Returns the state and a SolveReport (stop "gradient", "damping", "max_iter", "singular" or "not finite") with cost,
    max |g| per step (key "grad") and the number of steps (key "steps").
~~~~

## `slamfoundry.factors`

`slamfoundry/optim/factors.py`

- Independent answer: `tests/test_factors.py`: GTSAM, central differences
- Real data: `docs/native-kernels.md`: the kernel on pose graphs
- Held back: `docs/native-kernels.md`: the kernel against NumPy on three pose graphs

~~~~text
Factors: one protocol for every measurement in a least-squares problem, with its noise, its robust kernel and a
Jacobian check that every factor must pass (design C.2).

THE PROTOCOL
- `values` is a dict {variable type: stacked array}, for example {"x": poses (n, 4, 4), "p": points (P, 3)}.
- A manifold says how a type moves: a lie.Group (right perturbation, X Exp(d), tangent order of slamfoundry.core.lie: SE(3)
  is (rho, theta)) or an int n (vectors in R^n, x + d).
- A factor holds m measurements of one kind. keys = ((type, index array (m,)), ...) names the variables each one
  touches. error(*x) takes those variables already gathered, one array (m, ...) per key, and returns the raw residual
  r (m, d), prediction minus measurement, and a list of Jacobians (m, d, dim_k), all m at once. With jac=False the
  second value is None and the time to build it is saved: a trial step needs only the cost.
- linearize(values) returns r and J whitened: L r and L J with L^T L the information of the measurement.
- The kernel acts on u = |L r|, the Mahalanobis norm of a whole block, never on single rows, so its threshold is in
  sigmas of the whitened residual (chi with d degrees of freedom): opt.huber(1.345) is 1.345 sigma, not 1.345 pixels.

The cost is sum over blocks of rho(u); rho(u) = u^2 / 2 without a kernel.
~~~~

Also here, from elsewhere in slamfoundry: `L2` (optim.opt)

### `factors.dim`

~~~~text
dim(M)
~~~~

### `factors.retract`

~~~~text
retract(M, x, d)
    x (+) d for a stack: x Exp(d) on a group, x + d on R^n. # eq-plus
~~~~

### `factors.Noise`

~~~~text
Noise
    is a NamedTuple
    fields: L: np.ndarray; diag: bool = False
    Gaussian noise as its whitener L, L^T L = information = covariance^-1. L is (d, d) for all blocks or (m, d, d)
    for one each; when diag is True only the diagonal is stored, (d,) or (m, d). Units: 1 / unit of the residual.
    Breaks first when a covariance is singular (a direction measured exactly): hold the variable instead.

  .sigmas(s)
      Independent rows with standard deviations s, (d,) or (m, d), in the unit of the residual; inf gives a row no weight.
      Raises ValueError for one that is zero, negative or NaN: to know something exactly, hold the variable. 1 / sigma, a variance,
      and degrees in place of radians are valid numbers here and pass. They show after the solve, as a chi2 far from
      dof (solve.SolveReport).

  .cov(C)
      Covariance C = A A^T gives L = A^-1. Raises LinAlgError when C is not positive definite, ValueError when it is not
      symmetric. An information given as C passes.

  .info(I)
      Information I = A A^T gives L = A^T. Raises as cov does. A covariance given as I passes.

  .whiten(M)
      L M for residuals (m, d) or Jacobians (m, d, k).
~~~~

### `factors.Factor`

~~~~text
Factor(keys, noise, kernel=L2)
    Base of every factor; a subclass sets keys, noise and kernel through __init__ and writes error().

  .error(*x, jac=True)
      Raw residual (m, d) and one Jacobian (m, d, dim_k) per key (None if not jac), at the gathered variables x.

  .gather(values)

  .residual(values)

  .linearize(values)
~~~~

### `factors.Prior`

~~~~text
Prior(G, name, i, Z, noise, kernel=L2, exact=True)
    is a Factor
    r = Log(Z^-1 X_i) on group G: a measured pose. X Exp(d) gives E Exp(d), E = Z^-1 X, so dr/dX = Jr^-1(r).
    # eq-prior
    Breaks first when the rotation of E nears pi, where Log jumps. exact=False drops Jr^-1, as GTSAM 4.2 does.

  .error(X, jac=True)
~~~~

### `factors.Between`

~~~~text
Between(G, name, i, j, Z, noise, kernel=L2, exact=True)
    is a Factor
    r = Log(Z^-1 X_i^-1 X_j) on group G: a measured relative pose Z = X_i^-1 X_j (SE(2), SE(3) or Sim(3)).
    With E = Z^-1 X_i^-1 X_j, X_j Exp(d) gives E Exp(d), so dr/dX_j = Jr^-1(r); X_i Exp(d) gives
    Exp(-d) X_i^-1 X_j = X_i^-1 X_j Exp(-Ad(X_j^-1 X_i) d), so dr/dX_i = -Jr^-1(r) Ad(X_j^-1 X_i). # eq-between
    Breaks first when the rotation of E nears pi, where Log jumps. exact=False drops Jr^-1, as GTSAM 4.2 does.

  .error(Xi, Xj, jac=True)
~~~~

### `factors.Position`

~~~~text
Position(G, name, i, z, noise, kernel=L2, arm=None)
    is a Factor
    r = t_i - z: the position of a pose is measured (GNSS after conversion to the map frame, metres), for SE(2) or
    SE(3) poses T_WB = [R, t; 0, 1]. T Exp(d) moves t by R rho, so dr/d(rho, theta) = [R, 0]. # eq-position
    arm: where the antenna sits in the body (m), one place or one per row. Then r = t_i + R_i l - z, and the rotation columns are
    -R l^. Without it the antenna is taken to sit at the body's origin, and a turn of the body looks like a motion of the arm's length.

  .error(X, jac=True)
~~~~

### `factors.check_factor`

~~~~text
check_factor(f, values, manifolds)
    Largest relative error of f's Jacobians against central differences through the right retraction, one step h =
    eps^(1/3) max(1, |x|) per variable (|x| the largest entry). Blocks do not share variables here (each is gathered
    into its own copy), so all m are moved at once. The error of a column is relative to its own largest entry, or to
    1e-3 of the block's when the column is smaller than that; that floor keeps a true zero column from dividing 0 by
    rounding. A block that is all zero has nothing to be relative to, and its error is the largest difference itself. The
    method's own floor is about 1e-8, more where the residual curves within h of the point (depth near 0) or jumps
    (rotation within h of pi). A residual or Jacobian that is not finite, at the point or within h of it, gives inf.
~~~~

## `slamfoundry.graph`

`slamfoundry/optim/graph.py`

- Independent answer: `tests/test_graph.py`: SciPy, central differences
- Real data: course chapter 13, pose graphs
- Held back: none

~~~~text
Factor graphs and pose graphs (chapter 13): the group SE(2), a pose graph on SE(2) or SE(3), the g2o file format,
elimination orderings and the fill-in they cause, marginalisation as a Schur complement, and the objective SE-Sync
certifies, used as an independent check of a solution.

Conventions are those of slamfoundry.lie and slamfoundry.opt (chapters 03 and 05): right perturbations X Exp(d), tangent order
(rho, theta), residual r = Log(Z^-1 T_i^-1 T_j), whitened by L with L^T L = information. A pose graph here is a
problem object for opt.solve. Elimination is analysed at the level of poses (blocks): a graph on n poses is a list of
n Python ints used as bit sets, adj[k] having bit m set when poses k and m share a factor.
~~~~

Constants: `SE2 = lie.Group('SE(2)', 3, exp_se2, log_se2, Ad_se2, inv_se2, ...`, `RIGID = 1e-06`

Also here, from elsewhere in slamfoundry: `Ad_se2` (core.lie), `Noise` (optim.factors), `R_to_quat` (core.pose), `exp_se2` (core.lie), `inv_T` (core.pose), `inv_se2` (core.lie), `jr_se2` (core.lie), `log_se2` (core.lie), `quat_to_R` (core.pose)

### `graph.between`

~~~~text
between(G, Ti, Tj, Z, exact=True)
    r = Log(Z^-1 T_i^-1 T_j) and its right Jacobians on group G (SE2 or lie.SE3). # eq-graph-between
    T_j Exp(d) gives E Exp(d), so dr/dT_j = Jr^-1(r); T_i Exp(d) gives E Exp(-Ad(T_j^-1 T_i) d), so
    dr/dT_i = -Jr^-1(r) Ad(T_j^-1 T_i). exact=False drops Jr^-1(r), as GTSAM 4.2's BetweenFactor does.
~~~~

### `graph.PoseGraph`

~~~~text
PoseGraph(G, n, factors, priors=(), fixed=(), exact=True)
    Poses X (n, k, k) on group G (SE2 or lie.SE3); factors (i, j, Z, L); priors (i, Z, L) with r = Log(Z^-1 T_i);
    poses in `fixed` held constant. L is the whitener itself or, safer, a factors.Noise made from sigmas, a covariance
    or an information: a covariance given as L finds nearly the same poses and variances wrong by orders of magnitude, and
    only opt.question_noise and covariance can notice it, from the residuals. The problem interface of opt.PoseGraph (residual,
    jacobian, retract), for either group; every factor is the `between` above, evaluated for all factors at once.

  .layout(X)
      Each free pose a variable, for SolveReport.weakest (opt.pose_layout).

  .residual(X)

  .jacobian(X)

  .retract(X, dx)

  .covariance(X, poses, kernel=opt.L2)
      Marginal covariances (len(poses), d, d) of the poses with these numbers, at the solution X: of the right perturbation
      X Exp(d), so the translation (rho, first) is in the frame of the pose itself; R C R^T turns it into the map's. A held
      pose gets zeros. After robust.gnc give kernel=robust.fixed(w), or the rejected loops count again. Raises ValueError when nothing
      holds the graph. For hundreds of poses consistency.marginals is faster.
      Warns when chi2 is over 100 times its degrees of freedom or, beyond chance, under a hundredth of them: the stated deviations
      are then wrong by 10 or more, and the covariance with them. A wrong measurement does this, and so does a covariance or an information in
      the place of the whitener L. Simulated data without noise, residuals below 1e-5 m and rad, are let through.
~~~~

### `graph.refusal`

~~~~text
refusal(X, report, loops=(), edges=(), correction=())
    Why the poses X (n, k, k) that a pose-graph solve returned may not be applied to a map, "" when they may. report: the
    solve's opt.SolveReport. loops, edges and correction are discrepancies divided by what their noise allows, so a value
    above 1 refuses: loops, of the loop closures being added, at X; edges, of every other edge, at X; correction, of what
    the loop changes against what the odometry can have drifted. The caller has the noise model and makes these numbers.
    The conditions, in this order, the first that fails is named: finite; rotations rigid; cost not above that of the
    start; the solve arrived (report.converged) or only ran out of iterations; loops; edges; correction.
~~~~

### `graph.read_g2o`

~~~~text
read_g2o(path, rot_info='log')
    Pose graph from a g2o file. VERTEX_SE2 id x y th; EDGE_SE2 i j x y th, then the upper triangle of the 3x3
    information I11 I12 I13 I22 I23 I33. VERTEX_SE3:QUAT id x y z qx qy qz qw; EDGE_SE3:QUAT i j x y z qx qy qz qw, then
    the upper triangle of the 6x6 information in (translation, rotation) order, row by row (21 numbers). The information
    is used as the information of the residual Log(Z^-1 T_i^-1 T_j), whose tangent order (rho, theta) is the file's
    order; GTSAM's reader does the same after swapping to its (theta, rho).
    g2o itself means something else in 3D: its residual is (t, q_xyz), the vector part of the quaternion, which is half
    the rotation vector to first order (g2o edge_se3.cpp:63, isometry3d_mappings.cpp:97). Read as "log", rotation weighs
    four times what g2o gives it. rot_info="quaternion" converts the information to that of Log, exact for small
    residuals. The default stays "log", so results compare with GTSAM's and SE-Sync's. Planar files hold an angle and are
    the same either way. A line that would change the problem and is not read here (a landmark, a prior) raises; FIX and
    PARAMS lines are skipped. Returns a dict: G, n, X0 (the file's vertices, or None when it has none), factors
    (i, j, Z, L) with L^T L = information, info (m, k, k), and ids: pose k of the graph is the file's ids[k].
~~~~

### `graph.write_g2o`

~~~~text
write_g2o(path, factors, X0=None, ids=None, rot_info='log')
    The graph as a g2o file, the inverse of read_g2o: factors (i, j, Z, L) with L^T L = information, L as a matrix or a factors.Noise
    with one row, the poses X0, and ids to write pose k as ids[k] (default k). Numbers are written with all their digits.
    rot_info: "log" writes the information as it is, which is what GTSAM, SE-Sync and read_g2o expect. g2o itself takes a 3D rotation
    for half as large, so for g2o ask for "quaternion" and read it back the same way. Only relative poses have a line in this format;
    kernels, priors and which poses were held are not in the file.
~~~~

### `graph.exp_se2_params`

~~~~text
exp_se2_params(x, y, th)
    (x, y, theta) as written in g2o files (translation, heading; not a tangent vector) to a 3x3 pose.
~~~~

### `graph.odometry_chain`

~~~~text
odometry_chain(G, n, factors)
    Initial poses by composing the factors (k, k+1) from the identity: the start for a file with no vertices.
~~~~

### `graph.adjacency`

~~~~text
adjacency(n, pairs)
    Undirected graph of the information matrix: poses that share a factor are neighbours (Handbook p. 53).
~~~~

### `graph.eliminate`

~~~~text
eliminate(adj, order)
    Symbolic elimination in the given order. # eq-graph-elim
    Eliminating pose v joins all its remaining neighbours into a clique (the separator of v); the neighbours it had
    at that moment are the off-diagonal blocks of v's row of the factor. Returns the number of off-diagonal blocks of
    the factor, and the separator size of every pose in elimination order.
~~~~

### `graph.min_degree_order`

~~~~text
min_degree_order(adj, largest=False)
    Greedy minimum degree: eliminate the pose with the fewest remaining neighbours, ties to the lowest index, then
    update its neighbours' degrees. # eq-graph-mindeg
    largest=True makes the opposite choice, the most neighbours first: a deliberately bad order.
    ponytail: exact degrees with a lazy heap; approximate degrees (AMD) are what large solvers use.
~~~~

### `graph.scalar_perm`

~~~~text
scalar_perm(order, d)
    Pose order -> permutation of the d n scalar unknowns.
~~~~

### `graph.cholesky_factor`

~~~~text
cholesky_factor(H, perm)
    Sparse factor of H[perm][:, perm] in exactly that order: SuperLU with no column reordering, no off-diagonal
    pivoting and symmetric mode, which on an SPD matrix has the pattern of the Cholesky factor (chapter 05).
~~~~

### `graph.marginalize`

~~~~text
marginalize(H, b, drop)
    Marginalise the scalar unknowns `drop` out of the Gaussian with information H and vector b (cost
    1/2 x^T H x - b^T x): H' = H_kk - H_kd H_dd^-1 H_dk and b' = b_k - H_kd H_dd^-1 b_d, the Schur complement.
    # eq-graph-schur
    Returns (H', b', keep) with keep the indices that remain, in increasing order.
~~~~

### `graph.sync_weights`

~~~~text
sync_weights(info, d)
    SE-Sync's isotropic weights from g2o information matrices, as its reader computes them [@rosen2019sesync code,
    SESync_utils.cpp]: tau = d / tr(Omega_t^-1); kappa = I33 in 2D and 3 / (2 tr(Omega_R^-1)) in 3D.
~~~~

### `graph.SyncProblem`

~~~~text
SyncProblem(factors, kappa, tau, d)
    SE-Sync's maximum-likelihood problem [@rosen2019sesync, pdf p. 8, eq. 12]:
    F = sum kappa ||R_j - R_i R~_ij||_F^2 + tau ||t_j - t_i - R_i t~_ij||^2 over rotations R and translations t.
    As an opt.solve problem the cost is F / 2. Per pose the tangent is (dt, phi): t + dt and R Exp(phi). Pose 0 is
    held, which fixes the gauge.

  .residual(X)

  .cost(X)

  .jacobian(X)

  .retract(X, dx)
~~~~

## `slamfoundry.learned`

`slamfoundry/optim/learned.py`

- Independent answer: `tests/test_learned.py`: closed form, central differences
- Real data: none
- Held back: none

~~~~text
Chapter 31: differentiating through a Gauss-Newton solve, by unrolling and by the implicit function theorem.

The lower problem is weighted least squares, E(x) = 1/2 sum_i w_i r_i(x, z_i)^2, solved by Gauss-Newton. The weights w
and measurements z play the part of a network's outputs (DPVO's confidence and flow revision). An upper loss U(x*)
needs dU/dw and dU/dz through the solution x*(w, z). Three routes, each checked against the others in validate.py:
unrolled autograd through the iterations, the implicit function theorem at x*, and central finite differences.
All functions are float64 torch and work on one small problem; r(x, z) returns the residual vector.
~~~~

Constants: `torch = _lazy_module('torch')`

Also here, from elsewhere in slamfoundry: `one_of` (core.types)

### `learned.gn_solve`

~~~~text
gn_solve(res, x0, z, w, iters)
    `iters` Gauss-Newton steps from x0, every operation recorded by autograd (eq-learned-gn-step), so the result
    can be differentiated with respect to z and w by unrolling. J comes from torch.func.jacrev of the residual.
~~~~

### `learned.implicit_grad`

~~~~text
implicit_grad(res, x_star, z, w, dU_dx, hessian='exact')
    dU/dz and dU/dw at a converged x* from the implicit function theorem (eq-learned-ift).
    The stationarity condition g(x*, z, w) = 0 with g = J^T W r gives dx*/dtheta = -H^-1 dg/dtheta, so
    dU/dtheta = -q^T dg/dtheta with H^T q = dU/dx. hessian='exact' uses H = dg/dx (autograd), which includes the
    term sum_i w_i r_i d2r_i/dx2; hessian='gn' uses J^T W J, which drops it and is exact only at zero residual.
~~~~

### `learned.fd_grad`

~~~~text
fd_grad(fun, theta, h=1e-06)
    Central finite differences of a scalar fun(theta), one coordinate at a time: the independent answer.
~~~~

### `learned.range_res`

~~~~text
range_res(beacons)
    Residuals of range measurements to known 2D beacons: r_i = |x - b_i| - z_i.
~~~~

## `slamfoundry.opt`

`slamfoundry/optim/opt.py`

- Independent answer: `tests/test_opt.py`: GTSAM, NumPy least squares
- Real data: course chapter 05, KITTI pose graph
- Held back: none

~~~~text
Batch estimation (chapter 05): Gauss-Newton and Levenberg-Marquardt on manifolds, robust kernels as iteratively
reweighted least squares, a pose graph on SE(3), and covariance from the inverse Hessian.

Conventions (those of slamfoundry.lie, chapter 03):
- A problem supplies whitened residual blocks r (nb, d), so the cost is sum_i rho(|r_i|) with rho(u) = u^2 / 2 for
  plain least squares, a sparse or dense Jacobian of the stacked r with respect to the tangent of the free variables,
  and a retraction x (+) dx. For poses the retraction is the right one, T Exp(dx), tangent (rho, theta).
- Residuals are prediction minus measurement, r = Log(Z^-1 T_i^-1 T_j), so the normal equations read
  (J^T J) dx = -J^T r.
- The robust weight of a block is w(u) = rho'(u) / u, with u the Mahalanobis norm of the block [@barfoot2026state,
  pdf p. 210, eq. 5.70].
~~~~

Constants: `L2 = Kernel('L2', lambda u: 0.5 * u ** 2, lambda u: np.ones_li...`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose), `one_of` (core.types)

### `opt.Kernel`

~~~~text
Kernel
    is a NamedTuple
    fields: name: str; rho: Callable; weight: Callable
~~~~

### `opt.huber`

~~~~text
huber(k)
    rho = u^2/2 inside k, k (u - k/2) outside; w = min(1, k/u). # eq-huber
~~~~

### `opt.cauchy`

~~~~text
cauchy(c)
    rho = c^2/2 ln(1 + u^2/c^2); w = 1 / (1 + u^2/c^2). # eq-cauchy
~~~~

### `opt.geman_mcclure`

~~~~text
geman_mcclure(c)
    rho = c^2/2 u^2 / (c^2 + u^2); w = 1 / (1 + u^2/c^2)^2. # eq-gm
~~~~

### `opt.Weakest`

~~~~text
Weakest
    is a NamedTuple
    fields: sigma: float; digits: float; weak: bool; direction: np.ndarray; move: np.ndarray; carriers: list; unseen: int
    The direction that the measurements see worst, of those they see at all: SolveReport.weakest. The metric is that of the
    columns of the Jacobian scaled to unit length, H_s = D^-1/2 H D^-1/2 with D = diag(H), so metres, radians and pixels count alike.
~~~~

### `opt.extent`

~~~~text
extent(points)
    The size of a set of positions (n, d): the largest distance from their mean; inf where there is none, so nothing is larger than it.
~~~~

### `opt.pose_layout`

~~~~text
pose_layout(X, free)
    SolveReport.factor_at's layout for a pose graph, poses (n, k, k) with tangent (rho, theta): every free pose is a variable,
    its translation has the size of the graph and its rotation 1 rad.
~~~~

### `opt.SolveReport`

~~~~text
SolveReport
    is a Mapping
    fields: stop: str = 'max_iter'; converged: bool = False; cost: list = field(default_factory=list); mu: list = field(default_factory=list); accepted: int = 0; rejected: int = 0; unknowns: int = 0; held: int = 0; nullity: int = None; nullity_from: str = None; nullity_sure: bool = None; failures: list = field(default_factory=list); chi2: float = None; dof: int = None; factorisations: int = 0; finite: bool = True; singular: bool = False
    How a solve went, the same record from solve.solve, opt.solve, ba.solve, certify.newton and staircase, robust.gnc,
    calib.calibrate_rotation, vio.Window.optimize, vio.align and fusion.solve. status is the one word to read; stop and converged
    say why the iteration ended and whether the answer is at a minimum. report["cost"] is report.cost, so the histories that
    opt.solve, ba.solve, certify.newton and robust.gnc returned as dicts read as before, with their own extra keys.
    A field a solver does not fill keeps its default; only solve.solve fills nullity and chi2, and only it, certify.newton
    and ba.solve with conjugate gradients fill failures.
    nullity is the number of directions at the answer that no factor sees (6 for a 3-D map with
    nothing held, 7 with one camera): when it is not 0 the answer is one of a family, and a covariance does not exist.
    nullity_from says which test gave it, "svd" or "ldl"; nullity_sure is False when an eigenvalue sits where the LDL
    test cannot tell weak from unseen, or when the two tests disagree.
    chi2 is the sum of squared whitened residuals at the answer and dof the number of equations minus the unknowns that they
    determine. With the right noise chi2 / dof is near 1: far above, the stated noise is too small or a factor is wrong, and
    a covariance from this problem is too small with it. Both are None when a factor has a robust kernel, whose cost is no chi2.
    With rank=False the nullity is not known and dof is that of a fully determined problem. In opt.solve dof is equations minus
    free unknowns.
    weakest, a Weakest, is the direction seen worst of those seen: status says what nothing measures, weakest how little is left of
    the next. It is computed when read, of the undamped normal matrix at the answer (vio.Window: with the landmarks eliminated, so
    the variables are the keyframes). ba.solve factorises the reduced camera system there, solve.solve its last normal equations
    once more, the others the normal matrix. Reading it costs a linearisation, that factorisation and some 5 to 30 back
    substitutions: a few per cent of a solve of many iterations, but a sixth of ba.solve on a well posed problem, half of
    vio.Window.optimize, and as much as the whole of fusion.solve, whose own factor GTSAM does not give out; unseen directions add
    to it.
    None when the solve ended "not finite", when more than 32 directions are unseen, and after unpickling unless it was read before.

  .status
      The same word for the same case from every optimiser: "not finite"; else "singular" when the normal matrix at the answer
      has no inverse (nothing measures some direction, so the answer is one of a family), whatever made the iteration end; else
      stop. Where nullity is not known the test is made when status is first read: one linearisation and one factorisation.

  .normal_at(f, order='MMD_AT_PLUS_A')
      f() returns the normal matrix J^T J of the free unknowns at the answer; status asks for it and factorises it in
      SuperLU's ordering `order`.

  .factor_at(factor=None, layout=None)
      What weakest needs beyond normal_at. factor() returns (solve, D, mu) with solve(b) = (H + mu diag(D))^-1 b over the free
      unknowns, or None; without it the normal matrix is factorised. layout() returns (names, block, size): a name per variable,
      the variable of every unknown, and the size of the problem in the unit of every unknown (inf where it has none).

  .weakest
~~~~

### `opt.VectorProblem`

~~~~text
VectorProblem(residual, jacobian)
    A problem in R^n: residual(x) -> (m,) or (nb, d) whitened residuals, jacobian(x) -> (m, n). Retraction is +.

  .residual(x)

  .jacobian(x)

  .retract(x, dx)
~~~~

### `opt.at_minimum`

~~~~text
at_minimum(g, d, cost, undamped, g_tol=1e-10, dx_tol=1e-10)
    Whether a solve has arrived, judged without the damping: a step can be small only because mu is large, as it is
    after a run of rejections with a wrong Jacobian. # eq-converged
    g is the gradient, d = diag(H), cost = F, undamped(mu) the solution of (H + mu D) dx = -g for a tiny mu (it only
    keeps a free gauge solvable). True when one of three holds: max |g_i| / sqrt(d_i) <= g_tol (whitened units, so it
    does not depend on metres or radians); |dx| <= dx_tol; or the model promises less than 1e-8 of the cost,
    -g^T dx / 2 <= 1e-8 F. It trusts the Jacobian that made g: one whose wrong g is zero cannot be caught here
    (factors.check_factor does that).
~~~~

### `opt.solve`

~~~~text
solve(prob, x, method='lm', kernel=L2, max_iter=100, tau=0.001, update='nielsen', scaling='marquardt', g_tol=1e-10, dx_tol=1e-10, keep_path=False)
    Minimise sum_i rho(|r_i(x)|) by Gauss-Newton (method='gn') or Levenberg-Marquardt ('lm'). # eq-gn-step
    A kernel other than L2 makes each step a weighted least-squares step with w = rho'(u)/u evaluated at the current x
    (IRLS). LM solves (H + mu D) dx = -g with D = diag(H) ('marquardt') or I ('levenberg'). mu_0 = tau max diag(H) for D = I
    (Madsen et al. 2004, eq. 3.14); with D = diag(H) that scale is already in D, so mu_0 = tau. LM
    accepts a step only if the cost falls, and updates mu from the gain ratio by Nielsen's rule or Marquardt's x10.
    Returns x and a SolveReport: status, stop, cost after every iteration, mu, accepted steps, number of factorisations,
    singular (a factorisation failed), finite (False when the cost is not a number; if it is none at the start, x comes back
    as it was), dof (equations minus unknowns: with the L2 kernel and the right noise, twice the last cost is near it, and
    far above it when a measurement is wrong), and with keep_path the estimate after every iteration (key "x"). converged is
    at_minimum's verdict, not the size of the last damped step (it was until 2026-12-22), and it is asked for as well
    when the iterations run out.
~~~~

### `opt.hessian`

~~~~text
hessian(prob, x, kernel=L2)
    Gauss-Newton Hessian J^T W J at x (with the IRLS weights of the kernel).
~~~~

### `opt.marginal_cov`

~~~~text
marginal_cov(H, blocks, dim, joint=False)
    Diagonal blocks of H^-1 for the variables in blocks (indices into the free variables, each of size dim), by
    solving H X = E for their columns only; with joint=True the whole (len(blocks) dim)^2 joint block. # eq-cov-hinv
    A block is counted among the free variables: with pose 0 held, pose 10 is block 9. graph.PoseGraph.covariance takes the numbers of
    the poses. Raises ValueError when H is singular to rounding, as when nothing holds the graph: H_kk (H^-1)_kk is at
    least 1, and beyond 1e12 rounding has eaten most digits of the variance.
~~~~

### `opt.between_residual`

~~~~text
between_residual(Ti, Tj, Z, exact=True)
    r = Log(Z^-1 T_i^-1 T_j) and its right Jacobians with respect to T_i and T_j. # eq-between
    T_j Exp(d) turns E = Z^-1 T_i^-1 T_j into E Exp(d), so dr/dT_j = Jr^-1(r). T_i Exp(d) turns T_i^-1 T_j into
    Exp(-d) T_i^-1 T_j = T_i^-1 T_j Exp(-Ad(T_j^-1 T_i) d), so dr/dT_i = -Jr^-1(r) Ad(T_j^-1 T_i).
    exact=False drops Jr^-1(r) (I and -Ad), the approximation GTSAM 4.2's BetweenFactorPose3 uses (measured in ch05).
~~~~

### `opt.question_noise`

~~~~text
question_noise(graph, X, chi2, dof)
    Warn when the whiteners L of a pose graph look like covariances or informations, which have the same shape and hardly change the
    poses, while the variances come out wrong by orders of magnitude. chi2 and dof are those at the minimum X, without a robust kernel.
    A covariance: chi2 / dof is below 1e-4, that is, the errors are 100 times smaller than stated, and between 0.1 and 10 when L is
    read as a covariance. For a right L that takes a stated deviation above 10 m or rad as well. An information: above 100, and between
    0.1 and 10 when read as one, and L symmetric with entries off the diagonal, which a Cholesky factor never is.
    The other reading has its minimum elsewhere, so its chi2 is taken after one Gauss-Newton step with its own weights.
    What it cannot see: a diagonal information, because a wrong loop closure leaves the same trace (compare chi2 with dof),
    a covariance with deviations above about 0.2, and data without noise, where every reading gives 0.
~~~~

### `opt.PoseGraph`

~~~~text
PoseGraph(n, factors, priors=(), fixed=(), exact=True)
    Poses T_k (N, 4, 4); factors (i, j, Z, L) with L the inverse Cholesky factor of the measurement covariance
    (whitening, r_w = L r); priors (i, Z, L) with r = Log(Z^-1 T_i). Poses in `fixed` are held constant: that is
    how the gauge is fixed without a prior. The tangent of the free poses is stacked in pose order, 6 per pose. exact=False uses
    between_residual's GTSAM-style Jacobian (no Jr^-1) for the between factors. Every between factor is evaluated at
    once, with the same bits as between_residual one factor at a time.

  .layout(X)
      Each free pose a variable, for SolveReport.weakest (pose_layout).

  .whitener(cov)

  .residual(X)

  .jacobian(X)

  .retract(X, dx)
      T_k Exp(dx_k) for every free pose. # eq-plus
~~~~

### `opt.kitti_pose_graph`

~~~~text
kitti_pose_graph(T, stride=10, sig_odo=(0.05, 0.002), sig_loop=(0.1, 0.005), radius=5.0, gap=50, spacing=20, seed=0)
    A pose graph from ground-truth poses T (N, 4, 4): keyframes T[::stride], odometry between consecutive keyframes,
    and loop closures where the route revisits a place (keyframes at least `gap` apart and within `radius` m; for each
    later keyframe the nearest earlier one, then at most one closure per `spacing` keyframes). Every measurement is the
    true relative pose times Exp(n), n ~ N(0, diag(sig_t^2 x3, sig_r^2 x3)). Used by the chapter 05 lab and exercise,
    so both see the same data. Returns a dict with the true keyframes, factors (i, j, Z, L), the loop pairs, the
    covariances and the dead-reckoning start (odometry composed from the true first keyframe).
~~~~

## `slamfoundry.robust`

`slamfoundry/optim/robust.py`

- Independent answer: `tests/test_robust.py`: GTSAM, networkx, brute force
- Real data: course chapter 14, three pose graphs
- Held back: none

~~~~text
Robust back ends (chapter 14): robust kernels on loop closures only, dynamic covariance scaling, switchable
constraints, graduated non-convexity, pairwise consistency maximisation, and false loop closures injected at known rates.

Conventions are those of slamfoundry.opt and slamfoundry.graph: a pose graph is a graph.PoseGraph with factors (i, j, Z, L),
residual r = Log(Z^-1 T_i^-1 T_j) whitened by L, cost 1/2 sum rho(u) with u = |L r| the Mahalanobis norm of a block.
Here chi2 = u^2. Odometry factors (j = i + 1) are trusted; every method below acts on the loop closures only, which is
what switchable constraints, DCS, GNC with known inliers and PCM all assume (the odometry backbone).
~~~~

Constants: `LOSSES = ('tls', 'gm')`

Also here, from elsewhere in slamfoundry: `one_of` (core.types)

### `robust.dcs_scale`

~~~~text
dcs_scale(chi2, phi)
    Dynamic covariance scaling: s = min(1, 2 Phi / (Phi + chi2)); the residual is multiplied by s. # eq-robust-dcs
~~~~

### `robust.dcs`

~~~~text
dcs(phi)
    DCS as a kernel: IRLS weight s^2; rho = u^2/2 up to u^2 = Phi, then 3 Phi/2 - 2 Phi^2 / (Phi + u^2), the integral
    of u w(u), continuous at u^2 = Phi and bounded by 3 Phi / 2. # eq-robust-dcs-rho
~~~~

### `robust.on_loops`

~~~~text
on_loops(kernel, loop)
    The kernel on the blocks where `loop` is True, plain least squares on the others (odometry).
~~~~

### `robust.fixed`

~~~~text
fixed(w)
    Fixed weights w per block: the weighted least-squares problem of a GNC variable update.
~~~~

### `robust.chi2`

~~~~text
chi2(prob, X)
    Squared Mahalanobis norm of every residual block.
~~~~

### `robust.gnc_weights`

~~~~text
gnc_weights(r2, mu, c2, loss)
    Closed-form weight update of GNC [@yang2020gnc, pdf p. 4, eqs. 12 and 14], r2 and c2 in chi2 units.
    GM: w = (mu c2 / (r2 + mu c2))^2. # eq-robust-gnc-gm
    TLS: w = 1 below mu/(mu+1) c2, 0 above (mu+1)/mu c2, sqrt(c2 mu (mu+1) / r2) - mu between. # eq-robust-gnc-tls
~~~~

### `robust.gnc_mu0`

~~~~text
gnc_mu0(r2, c2, loss)
    Starting control parameter, Yang et al.'s Remark 5 as GTSAM 4.2 computes it over all factors: GM 2 max(r2)/c2;
    TLS the smallest c2 / (2 r2 - c2) over r2 > c2/2, at least 1e-6, and -1 (nothing to do) when no r2 exceeds c2/2.
~~~~

### `robust.gnc`

~~~~text
gnc(prob, X0, loop, c2, loss='tls', warm=True, mu_step=1.4, max_outer=100, rel_cost_tol=1e-05, weights_tol=0.0001, keep=False, solver=None, **solve_kw)
    Graduated non-convexity with the outlier process of `loss` on the loop closures, odometry known inliers.
    The loop and its stopping rules are those of GTSAM 4.2's GncOptimizer (GncOptimizer.h, optimize()): a first
    least-squares solve, mu from the residuals, then per outer iteration a weight update, a weighted least-squares solve,
    a stop when the relative change of the weighted cost is below rel_cost_tol, or the TLS weights are binary within
    weights_tol, or GM's mu has reached 1, and mu <- mu / mu_step (GM) or mu * mu_step (TLS).
    warm=True follows the paper: mu from the residuals after the first solve, each solve starts from the previous answer
    [@yang2020gnc, pdf pp. 3 to 4]. warm=False follows GTSAM 4.2: mu from the residuals at X0 and every solve from X0.
    Returns (X, weights, SolveReport) with mu, cost, number of weights at 1 (key "inliers") and, with keep, X and w per
    outer iteration. Its stop is the rule above that ended the loop ("cost", "weights", "mu"), "max_iter", or what the last
    inner solve could not do ("singular", "not finite", "max_iter"); converged asks both loops.
    solver: what does the weighted least-squares solves, None for opt.solve, or solve.pose_graph on a pose graph, which is
    several times faster on a large one and ends at the same minimum with other rounding. solve_kw goes to it.
~~~~

### `robust.Switchable`

~~~~text
Switchable(prob, loop, phi=1.0)
    Sünderhauf and Protzel's switchable constraints [@sunderhauf2012switchable, pdf p. 2, eq. 1] with the linear
    switch function: state (X, s), one switch s_k in [0, 1] per loop closure, loop block multiplied by s_k, and a prior
    block sqrt(Phi) (1 - s_k) with Phi = Xi^-1. Cost 1/2 sum over all blocks, an opt.solve problem.
    # eq-robust-sc

  .residual(x)

  .jacobian(x)

  .retract(x, dx)
~~~~

### `robust.odometry_prefix`

~~~~text
odometry_prefix(G, X0, odo_cov)
    Prefix sums S_m = sum_{k<m} Ad(X0_{k+1}) Sigma_k Ad(X0_{k+1})^T for the dead-reckoned chain X0 (X0_{k+1} =
    X0_k Z_k Exp(n_k), n_k ~ N(0, Sigma_k)). Noise on step k moves every later pose by Exp(Ad(X0_{k+1}) n_k) on the
    left, so the left perturbation g_q - g_p between poses p < q has covariance S_q - S_p.
~~~~

### `robust.pcm_consistency`

~~~~text
pcm_consistency(G, X0, S, loops, chunk=200000, share=False)
    Squared Mahalanobis distance of the cycle of every pair of loop closures a = (a0, a1, Za, Ca), b = (b0, b1, Zb,
    Cb), C the covariance of Z, through the odometry [@mangelson2018pcm, pdf p. 3, eq. 4; @carlone2026handbook,
    pdf p. 99, eq. 3.6]:
    E = Za (X0_a1^-1 X0_b1) Zb^-1 (X0_b0^-1 X0_a0), identity without noise. # eq-robust-pcm
    First order: E = E0 Exp(eps), eps = Ad(E0^-1 Za) n_a - Ad(D2^-1 Zb) n_b + M1 g1 + M2 g2 with D2 = X0_b0^-1 X0_a0,
    g1 = g_b1 - g_a1, g2 = g_a0 - g_b0 the odometry perturbations, M1 = Ad(D2^-1 Zb X0_b1^-1), M2 = Ad(X0_a0^-1).
    g1 and g2 are correlated where their stretches of odometry overlap. Returns the symmetric (m, m) matrix of
    eps0^T Sigma^-1 eps0 with eps0 = Log(E0) (zero diagonal). share=True: also the part of Sigma that is odometry,
    tr(Sigma^-1 Sigma_odometry) / d, per pair: 0 when the closures' own noise is all of it, 1 when the odometry is.
~~~~

### `robust.max_clique`

~~~~text
max_clique(A)
    Greedy maximum clique in the manner of Pattabiraman et al.'s heuristic, as PCM uses it [@mangelson2018pcm,
    pdf p. 4]: from each vertex, highest degree first, grow a clique by adding the candidate of highest degree and keeping
    only its neighbours as candidates; vertices whose degree cannot beat the best clique are skipped. Vertices are
    renumbered by falling degree and rows held as Python-int bit sets, as graph.eliminate does, so the candidate of
    highest degree is the lowest set bit.
    ponytail: heuristic, not exact; validate.py compares its size with networkx's exact max_weight_clique.
~~~~

### `robust.pcm`

~~~~text
pcm(G, X0, odo_cov, loops, alpha=0.99, S=None)
    Pairwise consistency maximisation on loop factors (i, j, Z, L): the largest pairwise-consistent set, gate
    chi2_d(alpha), X0 the dead-reckoned poses, odo_cov the covariance of each odometry step. Returns (accepted mask
    over loops, the consistency matrix Q).
~~~~

### `robust.inject`

~~~~text
inject(G, Xref, n_out, policy, rng, info_pool, group=20, min_gap=50)
    n_out false loop closures (i, j, Z, L), i < j, whitening L drawn from info_pool (a list of L of true loops).
    'random': i, j uniform with j - i >= min_gap; Z has a translation uniform in a 2 m square (cube for SE(3), with
    the vertical and roll and pitch zero) and a heading uniform in (-pi, pi], what a matcher could return between two
    places that look alike [@sunderhauf2012switchable, pdf p. 3, policy a].
    'group': groups of `group` successive closures (i + k, j + k) that all claim the stretch from j lies on the stretch
    from i, Z = Xref_{i+k}^-1 Xref_i Xref_j^-1 Xref_{j+k} times the loop noise: consistent with each other and with the
    odometry [@sunderhauf2012switchable, pdf p. 3, policy c].
~~~~

### `robust.precision_recall`

~~~~text
precision_recall(rejected, is_out)
    Rejection precision and recall against the known labels: positives are the rejected loop closures.
    Precision is nan when nothing was rejected; recall is nan when there are no outliers.
~~~~

## `slamfoundry.solve`

`slamfoundry/optim/solve.py`

- Independent answer: `tests/test_solve.py`: dense solve, SciPy
- Real data: `docs/native-kernels.md`: pose graphs
- Held back: `docs/native-kernels.md`: speed on three pose graphs

~~~~text
The nonlinear least-squares core (design C.2): Levenberg-Marquardt on any set of factors, normal equations with a
cached block structure, elimination of one variable type by the Schur complement, and a report that says how the solve
ended and which directions the measurements do not see.

Minimises F(x) = sum over blocks of rho(|L r|) over the variables of a Problem. Conventions are those of
slamfoundry.factors: right perturbations, whitened residuals, one kernel per factor. Unknowns are stacked type by type in
the order of `manifolds`, the eliminated type last; inside a type, variable by variable.

What it assumes, and what breaks first: the start must lie in the basin of the answer (LM is local; for a pose graph
certify.chordal_start gives a good one); residuals must be smooth along the step (not at Log's jump at pi, nor for a point
crossing the camera plane, which no factor reports); and coordinates should be near the origin, because a position at 10^6 m carries 1e-10 m of rounding.
~~~~

Also here, from elsewhere in slamfoundry: `L2` (optim.opt), `SolveReport` (optim.opt), `at_minimum` (optim.opt), `extent` (optim.opt)

### `solve.Problem`

~~~~text
Problem(manifolds, factors, fixed=None, eliminate=None)
    manifolds {type: lie.Group or int}, a list of factors, and what is held constant: fixed {type: indices}, or
    {type: (n, dim) bool mask} to hold single tangent coordinates (the scale of a monocular map). eliminate names a
    type that no factor touches twice (points, inverse depths); it is solved by the Schur complement.

  .structure(values)
      The cached block structure, rebuilt only when the number of variables changes. Factors, their keys and
      `fixed` must not be edited after the first solve: make a new Problem.

  .block_costs(values)
      rho(|L r|) of every block, factor after factor.

  .cost(values)

  .retract(values, dx)
      values (+) dx, dx a dict {type: (n, dim)}.
~~~~

### `solve.budget`

~~~~text
budget()
    Bytes that a factorisation may take where a rule chooses the form of a reduced matrix: SLAMFOUNDRY_MEMORY in GB, 4 without it. It is not
    asked how much is free, because another form rounds differently, and a result must not depend on what else runs on the machine.
~~~~

### `solve.available`

~~~~text
available()
    Bytes that this machine can still give, as Linux estimates them; inf elsewhere. What would need more is refused with a
    MemoryError before it is asked for, since Linux grants the memory and ends the process when it is used.
~~~~

### `solve.solve`

~~~~text
solve(prob, values, max_iter=100, tau=0.001, g_tol=1e-10, dx_tol=1e-10, f_tol=0.0, rank=True, sparse=None)
    Minimise prob from values; returns (values, SolveReport); read its status first. # eq-gn-step
    Each step solves (H + mu D) dx = -g with D = diag(H) (Marquardt) and mu_0 = tau. The gain ratio r is the fall of the cost
    over the fall that the model promised. After an accepted step mu falls to a tenth if r > 3/4 and to a third if r > 1/4.
    Where such a fall was too bold and steps had to be rejected, the next 4 accepted steps (then 16, 64, ...) follow Nielsen's
    careful rule [@madsen2004nlls]. That rule alone (opt.solve) leaves mu as it is at r = 1/2: on a graph of 10000 poses it stood
    at 0.3, and the cost was three times what another start reaches after 300 steps.
    A step is accepted only if the cost falls; the fall is summed block by block. Where the model promises less than 1e-9 of
    the cost, rounding decides whether it falls, and the gradient is asked instead: smaller, and the step is taken; not
    smaller, and the solve is over ("cost"). A failed factorisation or a cost that is not finite is a rejected step, recorded
    in the report, and raises mu: no step is ever invented.
    tau = 1e-3 suits a start that may be far off. Near the answer (a graph that was solved before and grew) 1e-7 saves steps.
    Stops when max |g_i| / sqrt(H_ii) <= g_tol, |dx| <= dx_tol (its units are mixed), or an accepted step lowers the
    cost by at most f_tol of it (0 runs to rounding; bundle adjustment, whose valley is flat, wants 1e-12). rank=False skips the rank test, which can cost more than the solve.
    None of these is a claim of success: heavy damping also makes dx small. `converged` is decided afterwards, on a
    fresh linearisation at the answer (opt.at_minimum).
    sparse: with prob.eliminate, the reduced matrix of the kept variables is dense or its non-zero blocks, factorised by a
    sparse Cholesky. None lets the measured rule of docs/native-kernels.md choose; True or False forces one.
~~~~

### `solve.jacobian`

~~~~text
jacobian(prob, values)
    The whitened, kernel-weighted Jacobian of all free unknowns, sparse CSR (rows, unknowns).
~~~~

### `solve.nullity`

~~~~text
nullity(prob, values, dense_below=2000)
    Number of directions in the tangent space at values that change no residual to first order: the dimension of the
    null space of J, its columns scaled to unit length so that metres, radians and pixels count alike. # eq-nullity
    Returns (nullity, "svd" or "ldl", sure).
    LDL: by Sylvester's law of inertia the negative pivots of H - sigma I, H = J^T J, count the eigenvalues below sigma.
    Rounding leaves a true zero near 1e-16 |H|, so the count is taken at sigma = 1e-14 |H|, and again at 1e-12 |H|: an
    eigenvalue between the two is a weak direction close to where H cannot tell it from an unseen one, and `sure` is
    False. (Measured: the far end of an odometry chain of 10000 poses with no closure has five such directions; the
    count at 1e-14 was still right.)
    SVD: below `dense_below` unknowns the singular values of J decide, at numpy's matrix_rank tolerance; they see
    eigenvalues of H down to 1e-26, so a long chain's weak modes are not mistaken for gauge. `sure` is then whether
    the LDL count agrees.
~~~~

### `solve.from_pose_graph`

~~~~text
from_pose_graph(g, kernel=L2)
    A graph.PoseGraph or opt.PoseGraph as a Problem with one variable type "x" (values {"x": X}): the same
    factors, noise, holds and Jacobian choice, one kernel on the relative-pose factors. opt.solve(g, X) keeps slamfoundry
    1's numbers; solve(from_pose_graph(g), {"x": X}) finds the same minimum with other rounding.
~~~~

### `solve.pose_graph`

~~~~text
pose_graph(g, X, kernel=L2, **kw)
    solve on a graph.PoseGraph or opt.PoseGraph, called as opt.solve is: poses X (n, k, k) in, (X, SolveReport) out, `kernel`
    on the relative-pose factors; other arguments are solve's. For a caller of opt.solve, or of robust.gnc (solver=pose_graph),
    that wants the compiled assembly and factorisation: the same minimum, several times sooner, other rounding. Where a graph
    is held weakly, as a long one by a single loop, the gradient reaches its rounding while the poses are still micrometres
    off. opt.solve's other arguments (method, update, scaling, keep_path) are not here. The report is solve's: dof is None
    under a kernel.
~~~~

## `slamfoundry.direct`

`slamfoundry/frontend/direct.py`

- Independent answer: `tests/test_direct.py`: rendered images with known warp and pose
- Real data: course chapter 11, KITTI 00 and EuRoC V2_02
- Held back: `docs/native-kernels.md`: the kernel against NumPy on KITTI 07

~~~~text
Direct image alignment (chapter 11): Lucas-Kanade on 2D affine warps in Baker and Matthews' forwards-additive and
inverse-compositional forms, image pyramids, sparse direct alignment of two frames on SE(3) with an affine brightness
model, and a frame-to-frame direct odometry.

Conventions (chapter 01, chapter 03): pixels (u, v) = (column, row); camera x right, y down, z forward. T21 maps a
point of camera 1 into camera 2 (X2 = R X1 + t), and an SE(3) increment acts on the right, T21 Exp(xi), xi = (rho,
theta) as slamfoundry.lie. Grey levels are floats on the 0 to 255 scale. Nothing here reads ground truth.
~~~~

Constants: `cv2 = _lazy_module('cv2')`, `PATTERN = np.array([(0, -2), (-1, -1), (1, -1), (-2, 0), (0, 0), (2...`

Also here, from elsewhere in slamfoundry: `bilinear` (frontend.features), `exp_se3` (core.lie_single), `inv_T` (core.pose), `one_of` (core.types), `project` (sensors.camera), `project_jacobian` (sensors.camera), `scharr` (frontend.features), `sgbm_disparity` (sensors.camera)

### `direct.pyramid`

~~~~text
pyramid(img, levels)
    Level 0 is img as float; level L is cv2.pyrDown applied L times, so a level-L pixel x is x * 2^L at level 0.
~~~~

### `direct.inside`

~~~~text
inside(u, shape, m=1.0)
~~~~

### `direct.affine_matrix`

~~~~text
affine_matrix(p)
    eq-lk-affine: W(x; p) = [[1 + p1, p3, p5], [p2, 1 + p4, p6]] x, as a 3 x 3 matrix (Baker and Matthews eq. 2).
~~~~

### `direct.affine_params`

~~~~text
affine_params(A)
~~~~

### `direct.warp`

~~~~text
warp(p, x)
~~~~

### `direct.affine_jacobian`

~~~~text
affine_jacobian(x)
    dW/dp at (x; p), (N, 2, 6): [[x, 0, y, 0, 1, 0], [0, x, 0, y, 0, 1]], the same for every p (Baker eq. 8).
~~~~

### `direct.ic_update`

~~~~text
ic_update(p, dp)
    eq-lk-ic-update: the warp W(x; p) o W(x; dp)^-1, composed as matrices: first undo dp, then apply p.
~~~~

### `direct.ic_step`

~~~~text
ic_step(J, r, H)
    eq-lk-ic: dp = H^-1 sum_x J(x)^T [I(W(x; p)) - T(x)], with J the steepest-descent images of the template
    (its gradient times dW/dp at p = 0) and H = J^T J, which does not depend on p (Baker and Matthews eq. 37).
~~~~

### `direct.fa_update`

~~~~text
fa_update(p, dp)
    eq-lk-fa: the additive update p + dp of the original Lucas-Kanade algorithm.
~~~~

### `direct.template_grid`

~~~~text
template_grid(center, size, L)
    Integer pixels of a size x size template centred at center (level-0 pixels), at pyramid level L; returned as
    level-L pixels x and coordinates relative to the centre, xc.
~~~~

### `direct.LevelIterations`

~~~~text
LevelIterations
    is a list
    What align_affine returns beside p: a list of the iterations per level, coarse first, which also says how the finest level ended: stop, "step"
    (below eps), "max_iter" or "lost" (the template left the image), and converged, True only for "step".
~~~~

### `direct.align_affine`

~~~~text
align_affine(T, I, center, size, p0, method='ic', levels=0, iters=50, eps=0.0001, history=None)
    Lucas-Kanade (Baker and Matthews 2004) for an affine warp of a size x size template of image T centred at
    center into image I. The warp acts on template coordinates relative to the centre: a pixel x of the template is
    seen at center + W(x - center; p) in I. method 'fa' is the forwards-additive algorithm (eq-lk-fa, gradient of I at
    the warped pixels, recomputed every iteration), 'ic' the inverse-compositional one (eq-lk-ic, gradient of T,
    Hessian computed once per level). levels > 0 runs coarse to fine on a pyramid. A level stops when the template's
    corners move less than eps pixels in a step. history (a list) receives (level, p at level 0) after each step.
    Returns p (level-0 units) and LevelIterations: the number of iterations per level, with stop and converged of the finest one, in the words of
    opt.SolveReport ("lost" is one it has not). converged says that the solve settled, not that it settled at the right place: a wrong minimum
    settles too.
~~~~

### `direct.corner_rms`

~~~~text
corner_rms(p, q, size)
    Baker and Matthews' error: RMS distance between where two warps send the template's corners (pixels).
~~~~

### `direct.ssd_surface`

~~~~text
ssd_surface(T, I, center, size, offsets, L)
    Mean squared photometric error of the template against I, for translations offsets (level-0 pixels), with
    both images at pyramid level L. The cost surface a pure-translation Lucas-Kanade descends.
~~~~

### `direct.select_points`

~~~~text
select_points(img, depth, cell=16, block=32, g_th=7.0, z_range=(0.5, 80.0), border=8)
    DSO's candidate selection without its adaptive cell size: in each cell x cell square, the pixel with the
    largest gradient magnitude, kept when it exceeds the median magnitude of its block x block region plus g_th
    (grey levels per pixel) and has a valid depth in z_range. Returns pixels (N, 2) and depths (N,).
~~~~

### `direct.backproject`

~~~~text
backproject(u, z, K)
~~~~

### `direct.pose_rows`

~~~~text
pose_rows(g, X)
    Rows g^T [I, -hat(X)] for (N, 3) row vectors g: the derivative of a scalar through the point Exp(xi) X,
    xi = (rho, theta) at 0, since -g^T hat(X) = (X x g)^T.
~~~~

### `direct.brightness_terms`

~~~~text
brightness_terms(ref, a, b)
    eq-direct-affine: the reference intensities as the current frame should see them, e^a I1 + b, and the
    derivatives of the residual r = I2(u') - e^a I1 - b with respect to a and b.
~~~~

### `direct.align_se3`

~~~~text
align_se3(I1, I2, u, z, K, T21=None, ab=(0.0, 0.0), levels=4, method='ic', brightness=True, iters=30, k=10.0, tol=1e-06, pattern=PATTERN, pyr1=None, pyr2=None)
    Sparse direct alignment (eq-direct-cost): the pose T21 and the brightness (a, b) that make the current image
    I2 at the projections of the points (pixels u of I1 with depths z, each spread over pattern) match e^a I1 + b.
    Gauss-Newton with a Huber kernel at k grey levels (IRLS), coarse to fine over levels + 1 pyramid levels; within
    a level, a step that raises the robust cost is undone and the level ends (Gao's code keeps that step instead; chapter 11, exercise 6), and it also ends when the
    step is below tol. method 'fc' takes the Jacobian from the current image at the warped points (eq-direct-jac-fc),
    'ic' from the reference image at the reference points, computed once per level (eq-direct-jac-ic). brightness
    False fixes (a, b). Returns T21, (a, b) and a dict: iterations per level, the RMS and the share of residuals
    inside the image at the end, the seconds per iteration, and lost: at the finest level fewer than 50 points were left
    in the image. stop says how the finest level ended, in the words of opt.SolveReport: "step" (below tol), "cost" (it
    fell no more), "max_iter", or "lost", which SolveReport has not. converged: True after "step", False after "max_iter"
    and "lost", and None after "cost", which is not judged: a step that raised the cost may be the noise of the images at
    the answer (steps of 0.1 mm on KITTI) or an overshoot far from it. Settled is not right: a wrong minimum settles too,
    and shows only, if at all, in a large RMS.
~~~~

### `direct.stereo_depth`

~~~~text
stereo_depth(left, right, f, b, row_offset=0.0)
    Depth map (m, NaN where unknown) from slamfoundry.camera's semi-global matcher. A rectified pair whose rows still
    disagree by row_offset pixels (EuRoC, chapter 10) has its right image shifted back by that much first.
~~~~

### `direct.direct_vo`

~~~~text
direct_vo(frames, K, b, levels=4, method='ic', brightness=True, row_offset=0.0, cell=16)
    Frame-to-frame sparse direct odometry over (left, right) uint8 pairs: every frame selects points with stereo
    depth (select_points, stereo_depth), and the next frame is aligned to it with align_se3, started from the
    previous relative motion (constant velocity) and the previous brightness. Returns T_WC (N, 4, 4) and per-frame
    statistics: a, b, RMS, share inside, iterations, points and seconds.
~~~~

## `slamfoundry.features`

`slamfoundry/frontend/features.py`

- Independent answer: `tests/test_features.py`: OpenCV, hand calculations
- Real data: course chapter 08, KITTI and EuRoC
- Held back: none

~~~~text
Features and matching (chapter 08): corner responses from the structure tensor, the FAST segment test, the
intensity-centroid orientation, a Hamming matcher with the ratio test, Lucas-Kanade tracking as Gauss-Newton, and
match labels from known epipolar geometry.

Conventions: images are 2D uint8 arrays, pixel (u, v) = (column, row) with integer values at pixel centres, as in
OpenCV. Angles of keypoints are in degrees, measured from +u towards +v (clockwise on screen), as cv2.KeyPoint.angle.
T_12 maps camera-2 coordinates into camera 1 (chapter 01): X_1 = R X_2 + t.
~~~~

Constants: `CIRCLE = np.array([(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3,...`, `POPCOUNT = np.array([bin(i).count('1') for i in range(256)], np.int32)`, `bilinear = _bilinear`, `scharr = _scharr`

### `features.gradients`

~~~~text
gradients(img)
    Sobel derivatives divided by 8, so a ramp of slope 1 grey level per pixel gives 1. Borders are reflected
    without repeating the edge pixel, OpenCV's BORDER_REFLECT_101 (scipy's "mirror").
~~~~

### `features.structure_tensor`

~~~~text
structure_tensor(img, block=3)
    eq-structure-tensor: sums of gx^2, gx gy and gy^2 over a block x block window around each pixel (unweighted).
    Units: grey levels^2 per pixel^2. OpenCV's cornerMinEigenVal on 8-bit images equals min_eig of this times
    OPENCV_SCALE(block); cornerHarris equals harris() times OPENCV_SCALE(block)^2.
~~~~

### `features.OPENCV_SCALE`

~~~~text
OPENCV_SCALE(block)
    OpenCV scales its 3x3 Sobel by 1 / (4 block) and 8-bit input by 1 / 255: derivative = 2 g / (block 255).
~~~~

### `features.min_eig`

~~~~text
min_eig(A, B, C)
    eq-min-eig: the smaller eigenvalue of [[A, B], [B, C]] (Shi and Tomasi's criterion).
~~~~

### `features.harris`

~~~~text
harris(A, B, C, k=0.04)
    eq-harris: det - k trace^2 of [[A, B], [B, C]].
~~~~

### `features.shi_tomasi`

~~~~text
shi_tomasi(img, n=2000, quality=0.01, min_dist=7.0, block=3)
    Corners by the smaller eigenvalue, selected as OpenCV's goodFeaturesToTrack does: responses at or below
    quality x the best are dropped, the rest must be 3x3 local maxima (image border excluded), then the strongest are
    kept greedily, each at least min_dist from those already kept. Returns (N, 2) pixels (u, v) and responses.
~~~~

### `features.fast_mask`

~~~~text
fast_mask(img, t=20, n=9)
    eq-fast: the segment test without non-maximum suppression. True where at least n contiguous circle pixels are
    all brighter than I_p + t or all darker than I_p - t. Pixels within 3 of the border are False.
~~~~

### `features.ic_angle`

~~~~text
ic_angle(img, pts, r=15, swap=False)
    eq-ic-angle: orientation atan2(m01, m10) of the intensity centroid over a disc of radius r around each
    integer pixel, in degrees in [0, 360). swap=True reproduces the moment names exchanged, as in the listing
    printed in Gao and Zhang (pdf p. 155), which gives 90 deg minus the angle.
~~~~

### `features.grid_select`

~~~~text
grid_select(pts, response, shape, n, cell=40)
    Spread keypoints over the image: rank them within cells of cell x cell pixels, then keep the best of every
    cell, then the second best of every cell, and so on until n are kept. Returns the indices kept.
~~~~

### `features.hamming`

~~~~text
hamming(d1, d2)
    eq-hamming: (N1, N2) number of differing bits between rows of two uint8 descriptor arrays.
~~~~

### `features.knn`

~~~~text
knn(D, k=2)
    The k nearest columns of every row of a distance matrix: indices (N, k) and distances (N, k). Of equal distances
    the lower column comes first.
~~~~

### `features.nearest`

~~~~text
nearest(d1, d2, k=2)
    knn(hamming(d1, d2), k): the k nearest descriptors of d2 for every one of d1, indices (int64) and distances
    (int32) of shape (N1, k). Of equal distances the lower row of d2 comes first. With fewer than k rows in d2, as many
    columns as d2 has rows. The (N1, N2) matrix is never held: the kernels keep the two best of each row (k <= 2), and
    the NumPy code takes 128 rows of d1 at a time.
~~~~

### `features.ratio_test`

~~~~text
ratio_test(dist, r=0.8)
    eq-ratio: keep a match when its nearest distance is below r times the second nearest (Lowe 2004).
~~~~

### `features.mutual`

~~~~text
mutual(idx12, idx21)
    Cross-check: True where the nearest neighbour of i in image 2 has i as its own nearest neighbour in image 1.
~~~~

### `features.klt`

~~~~text
klt(I1, I2, pts, win=21, levels=3, iters=30, eps=0.01, guess=None)
    Pyramidal Lucas-Kanade by Gauss-Newton on the photometric error (eq-klt-gn), with the Jacobian taken from the
    first image so the 2x2 normal matrix H is computed once per level (the inverse form; Gao and Zhang, pdf p. 198).
    Returns tracked pixels (N, 2), the smaller eigenvalue of H at level 0 divided by the window area, and the
    number of iterations used at level 0.
~~~~

### `features.track`

~~~~text
track(I1, I2, pts, win=21, levels=3, fb=1.0)
    OpenCV's pyramidal Lucas-Kanade forward, then backward from the result: a point is kept when both directions
    succeed and the backward track returns within fb pixels of where it started.
~~~~

### `features.fundamental`

~~~~text
fundamental(T_12, K1, K2)
    eq-essential: F with u1^T F u2 = 0 for undistorted pixels, from the motion X_1 = R X_2 + t. The translation is
    normalised: only its direction enters the epipolar constraint.
~~~~

### `features.epipolar_distance`

~~~~text
epipolar_distance(F, u1, u2)
    eq-epi-dist: the larger of the two point-to-epipolar-line distances, in pixels, for (N, 2) pixel pairs.
~~~~

### `features.euroc_camera_poses`

~~~~text
euroc_camera_poses(seq='V2_01_easy', cam='cam0')
    Camera poses T_RC at the camera's image times: ground-truth body poses interpolated (slerp for rotation,
    linear for position) and composed with T_BC from <cam>/sensor.yaml. Returns times (s), image paths, T_RC
    (N, 4, 4) and a mask of images inside the ground-truth time span.
~~~~

## `slamfoundry.minimal`

`slamfoundry/frontend/minimal.py`

- Independent answer: `tests/test_minimal.py`: OpenCV, known poses
- Real data: `docs/known-issues.md`: pairs of KITTI 00 and 05
- Held back: none

~~~~text
Minimal solvers: the relative pose of two calibrated cameras from five matches and the pose of one camera from three known points, each
for many samples at once, and a RANSAC driver around each.

Conventions as in slamfoundry.twoview: x are normalised coordinates, T_12 maps camera-2 coordinates into camera 1, E = [t]x R and
x_1^T E x_2 = 0. For a known map X are points in the world and the pose is T_CW, X_C = R X_W + t.

Why fewer matches: RANSAC needs a sample without a wrong match, and that takes about w^-5 samples of five against w^-8 of eight
when a fraction w is right. Five points also determine E where eight do not: on a plane the eight equations have rank six. The price is
that five matches fit something in any pair of images, related or not, so the drivers here ask whether chance would do as well
(false_alarms) before they answer.
~~~~

Constants: `ROUNDS = (3, 3, 20)`

Also here, from elsewhere in slamfoundry: `L2` (optim.opt), `cauchy` (optim.opt), `hat` (core.pose), `make_T` (core.pose), `solve` (optim.opt)

### `minimal.five_point`

~~~~text
five_point(x1, x2)
    Every essential matrix through five matches, for S samples at once: x1, x2 (S, 5, 2) or one sample (5, 2). Returns E (M, 3, 3) of unit norm
    and the sample (M,) each belongs to: 0 to 10 per sample, about four on average, in no order. All five matches satisfy x_1^T E x_2 = 0 and E
    satisfies its own two constraints to rounding.

    The five equations leave E = x E0 + y E1 + z E2 + w E3 (Nister 2004). Its ten cubic constraints, with w = 1, express every cubic
    monomial by the ten lower ones, so multiplying by x is a 10 x 10 matrix whose eigenvectors hold the solutions (Stewenius, Engels and
    Nister 2006). Gauss-Newton steps on the cubics then remove what elimination and eigenvalues lost.

    Points of one plane are no special case for the solver, but a plane seen twice has two poses that explain it entirely unless some
    points are nearer to camera 1 and others to camera 2 (Nister, sec. 4). Both are among the solutions; twoview.decompose_homography
    gives the pair in closed form.
    Without translation any t fits, so there are infinitely many: what comes back then has the right rotation and an arbitrary t, or is empty. A sample
    that repeats a match has too few equations and gives nothing. The solver does not test for points behind a camera.
~~~~

### `minimal.p3p`

~~~~text
p3p(x, X)
    Every pose of a camera that sees three known points where it sees them, for S samples at once: x (S, 3, 2) normalised, X (S, 3, 3)
    in the world, or one sample. Returns T_CW (M, 4, 4) and the sample (M,) each belongs to: at most four per sample, all with the three points
    in front of the camera. A fourth point picks the right one.

    Follows Persson and Nordberg (Lambda Twist, 2018). The distances d of the points along their unit rays satisfy
    d_i^2 + d_j^2 - 2 b_ij d_i d_j = |X_i - X_j|^2. Two combinations of the three equations have no constant term. In the pencil of the
    two there is a pair of planes, found from one root of a cubic; each plane cuts one cone in two lines, and a line gives d up to scale.
    Gauss-Newton on the three equations then removes the rounding. Unlike them this uses the two null directions of a plane as its basis, so that no division can fail.

    Three points on a line leave the turn about that line free, and three on one ray leave a distance free: such samples give nothing.
    Near the cylinder through the three points around their circumcentre two solutions meet, and a small error in x moves the pose far.
~~~~

### `minimal.false_alarms`

~~~~text
false_alarms(k, n, s, models, alpha)
    log10 of how many models with k inliers among n matches to expect if the matches had nothing to do with each other: each sample of s gives
    up to `models` models, and an unrelated match is an inlier with probability alpha: models C(n, k) C(k, s) alpha^(k - s).
    Above 0 a consensus proves nothing. The idea is Moisan and Stival's (2004), here with a fixed threshold and a measured alpha.
~~~~

### `minimal.RelativeProblem`

~~~~text
RelativeProblem(x1, x2, K)
    Signed Sampson distances (pixels) of matches in normalised coordinates, for slamfoundry.opt.solve. The state is T_12 with |t| = 1. Its
    five directions: a turn R Exp(theta) and a move of t in the plane across it.

  .residual(T)

  .jacobian(T)

  .retract(T, d)
~~~~

### `minimal.refine_essential`

~~~~text
refine_essential(T12, x1, x2, K, kernel=L2, iters=20)
    T_12 with |t| = 1 that minimises the kernel's cost of the matches' Sampson distances (pixels), from T12, by Levenberg-Marquardt. Unlike a
    refit by eight points it stays among the essential matrices, and it works on a plane.
~~~~

### `minimal.ransac_five_point`

~~~~text
ransac_five_point(x1, x2, K, thr=1.0, p=0.999, max_iter=2000, rng=None)
    E from matches in normalised coordinates (N, 2), some of them wrong: five_point inside RANSAC, then refine_essential with a Cauchy
    kernel at thr on the matches within 3 thr, so that the pose hardly depends on the samples drawn. A drop-in for
    twoview.ransac_essential: the same arguments in the same units, and the same returns E, inlier mask, samples drawn;
    twoview.relative_pose turns E and the inliers into T_12.

    An inlier has both epipolar distances within thr pixels and lies in front of both cameras. A match whose rays differ by less than thr
    pixels once the rotation is removed is as good as at infinity, where the sign of its depth is noise, and counts as in front.

    ValueError means no answer: fewer than six matches, or a consensus that unrelated matches would also reach (false_alarms, on distinct
    keypoints, one expected in 1000 image pairs). An answer is not always a full one, and then a RuntimeWarning says which:
    no translation shows (the rotation that fits the inliers' rays best leaves a median twoview.derotated_parallax under thr):
    t is arbitrary, and R is what a fit against an arbitrary t gives;
    two poses of a plane keep the same number of inliers at 3 thr, as where all its points are nearer to one camera, and one of them
    comes back: twoview.ransac_homography and decompose_homography give both. Where a point or two tell the two apart, noise can still
    pick the wrong one without a warning.
~~~~

### `minimal.ransac_p3p`

~~~~text
ransac_p3p(X, u, K, thr=2.0, p=0.999, max_iter=2000, rng=None)
    T_CW from world points X (N, 3) and the pixels u (N, 2) where a pinhole K sees them, some of the pairs wrong: p3p inside RANSAC, then
    least squares with a Cauchy kernel at thr on the pairs within 3 thr. Returns T_CW, inlier mask, samples drawn.

    An inlier lies in front of the camera and projects within thr pixels. ValueError means no answer: fewer than four pairs, or a consensus
    that unrelated pairs would also reach (false_alarms, on distinct points). Points of one plane are no problem. Points of one line give no pose,
    and neither do points so far away, compared with their spread, that thr pixels hide the translation: the pose then comes back with a large
    error, which the inverse of J^T J of twoview.PnPProblem shows.
~~~~

## `slamfoundry.place`

`slamfoundry/frontend/place.py`

- Independent answer: `tests/test_place.py`: hand calculations, DBoW2's score written out
- Real data: course chapter 15, KITTI 00
- Held back: `docs/native-kernels.md`: the kernel against NumPy on KITTI 07

~~~~text
Place recognition (chapter 15): revisit labels from ground-truth positions, a vocabulary of binary words built by
k-medians on ORB descriptors, tf-idf bag-of-words vectors and the L1 score, the normalised score with islands and
temporal consistency, Scan Context for LiDAR, precision-recall curves, and anchoring a second session.

Conventions: descriptors are uint8 arrays (N, 32), 256 bits, as cv2.ORB returns them. A bag-of-words vector is a dense
float array over the W words, L1-normalised. Frames are indices into one sequence; a query i only searches frames
j <= i - gap. Scan Context rows are rings (near to far), columns are sectors counter-clockwise from the sensor's +x axis.
~~~~

Also here, from elsewhere in slamfoundry: `POPCOUNT` (frontend.features), `hamming` (frontend.features)

### `place.revisit_labels`

~~~~text
revisit_labels(p, radius=4.0, gap=100)
    Ground-truth revisits: has[i] is True when some frame j <= i - gap lies within `radius` m of frame i.
    p: (N, 3) positions. Returns has (N,) and the nearest such distance (inf when none).
~~~~

### `place.kmedians`

~~~~text
kmedians(D, k, rng, iters=10)
    k-medians in Hamming space with k-means++ seeding, as DBoW2 clusters binary descriptors. Returns centres (k', 32)
    and the label of every descriptor; k' < k when D has fewer than k distinct rows.
~~~~

### `place.Vocabulary`

~~~~text
Vocabulary(D, k=10, L=4, rng=None, iters=10)
    A tree of k branches and L levels built by k-medians, node by node (DBoW2); its leaves are the words. idf of a
    word is log(n / n_i) with n training descriptors in all and n_i in the word (Gao's eq. 10.5). # eq-bow-idf
    For system.KeyframeSLAM it is a place recogniser. Any object with W, describe and scores can take its place there.

  .transform(D)
      Word id of every descriptor: from the root, the child with the smallest Hamming distance, down to a leaf.

  .describe(image, desc)
      The vector (W,) that stands for an image: here the bag of words of its descriptors. The image itself is not used.

  .scores(v, V)
      How alike v (W,) is to every row of V (n, W), larger is more: DBoW2's L1 score, as a sum of minima (eq-bow-min).

  .save(path)
      Write the vocabulary to one .npz file: numbers only, no pickle, under exactly this name. A file already there is replaced only
      once the new one is complete.

  .load(path)
      The vocabulary that save() wrote. A file that is damaged or is no vocabulary raises ValueError with its name. Loading runs no code
      from the file.
~~~~

### `place.bow`

~~~~text
bow(words, idf)
    tf-idf vector of one image from the word ids of its descriptors, L1-normalised. tf = n_iA / n_A (Gao's eq.
    10.6), weight = tf idf (eq. 10.7). # eq-bow-tfidf
~~~~

### `place.l1_score`

~~~~text
l1_score(a, b)
    DBoW2's score s = 1 - |a/|a| - b/|b||_1 / 2, in [0, 1]. # eq-bow-l1
~~~~

### `place.similarity_matrix`

~~~~text
similarity_matrix(V)
    All pairwise L1 scores of the L1-normalised rows of V (n, W), through the inverted index: for non-negative
    vectors of unit L1 norm, 1 - |a - b|_1 / 2 = sum_i min(a_i, b_i), so only words two images share contribute.
    # eq-bow-min
~~~~

### `place.best_match`

~~~~text
best_match(S, gap, higher=True)
    For each query i the best database frame j <= i - gap and its score; j = -1 for queries with no database.
~~~~

### `place.temporal_detector`

~~~~text
temporal_detector(S, gap, alpha, k=3, island_gap=3, min_prev=0.01)
    Gálvez-López and Tardós's detector on a similarity matrix of keyframes taken in order: normalised score
    eta = s(t, j) / s(t, t - 1) (# eq-bow-eta), matches with eta >= alpha grouped into islands of database frames
    at most island_gap apart and ranked by the sum of eta, and a loop accepted when the best island of k previous
    queries in a row overlaps (within island_gap) the one before it. Returns the accepted database frame per query
    (-1 if none) and the best island's frame per query before the temporal test.
~~~~

### `place.pr_curve`

~~~~text
pr_curve(score, correct, n_pos, higher=True)
    Precision and recall of 'accept the best match when its score passes the threshold', for every threshold.
    score, correct: one entry per query (its best match); n_pos: queries that have a true revisit. Returns thresholds,
    precision, recall, sorted from strict to loose.
~~~~

### `place.recall_at_full_precision`

~~~~text
recall_at_full_precision(precision, recall)
    Largest recall reached before the first false positive (0 when the strictest match is already wrong).
~~~~

### `place.scan_context`

~~~~text
scan_context(P, nr=20, ns=60, lmax=80.0, z_offset=0.0)
    Kim and Kim's descriptor: ring i (radial bins of lmax / nr m) by sector j (ns bins of 2 pi / ns), each bin the
    largest height z + z_offset of its points, 0 for an empty bin. # eq-sc-bin
~~~~

### `place.ring_key`

~~~~text
ring_key(sc)
    Rotation-invariant key: the share of occupied (non-zero) bins in each ring. # eq-sc-ringkey
~~~~

### `place.sc_distance`

~~~~text
sc_distance(q, c, least=None)
    d(q, c shifted by n) = 1 - (1/ns) sum_j cos(q_j, c_{j+n}) for every column shift n, by FFT along the sectors;
    an empty column has cosine 0 with everything. c may be (nr, ns) or a stack (m, nr, ns). Returns the distance at
    the best shift and that shift n* (c's column j + n* matches q's column j). # eq-sc-dist # eq-sc-shift
    An empty column then counts as a difference, so a sensor that sees 90 degrees is 0.73 away from itself. With least
    set, the mean runs over the columns that both have at that shift, and a shift with fewer than least of them is inf.
~~~~

### `place.sc_distance_loop`

~~~~text
sc_distance_loop(q, c)
    The same distance written as the paper's sums (eqs. 5 and 6), one shift at a time; for tests.
~~~~

### `place.sc_query`

~~~~text
sc_query(SC, keys, i, gap, n_cand=50)
    Two-phase search for query i among frames j <= i - gap: the n_cand nearest ring keys, then the Scan Context
    distance with column shift. Returns (j, distance, shift), or (-1, inf, 0) with no database.
~~~~

### `place.shift_to_yaw`

~~~~text
shift_to_yaw(n, ns=60)
    Yaw of the rotation about the sensor's z axis that maps candidate points into the query frame, for a column
    shift n: direction theta in the query is theta + n sectors in the candidate, so the yaw is -n sectors (wrapped to
    (-pi, pi]). tests/test_place.py checks the sign on a scan rotated by a known angle.
~~~~

### `place.verify_pair`

~~~~text
verify_pair(u1, d1, u2, d2, K, rng=None, ratio=0.8, thr=1.0, max_iter=2000)
    Geometric verification of a loop candidate from pixels (N, 2) and ORB descriptors (N, 32) of two images: the
    number of independent matches that one relative pose explains, and the number of matches. # eq-place-verify
    Ratio-test matches in which each keypoint of image 2 is used once (vo.match: the closest wins), chapter 09's
    RANSAC on E with both epipolar distances <= thr px, and of its inliers those that triangulate in front of both
    cameras. A bare inlier count fails on both points (chapter 15, V1r): a corner detected three times votes three
    times, and E does not change when a point is mirrored through the camera centre.
~~~~

### `place.anchor_from_loop`

~~~~text
anchor_from_loop(Xa_i, Z_ij, Xb_j)
    T_AB, the pose of session B's frame in session A's, from one loop between A's pose i and B's pose j:
    X_A,i Z_ij = T_AB X_B,j. # eq-place-anchor
~~~~

## `slamfoundry.registration`

`slamfoundry/frontend/registration.py`

- Independent answer: `tests/test_registration.py`: a worked example of Barfoot, known transforms
- Real data: course chapter 24, KITTI 00
- Held back: `docs/native-kernels.md`: kernels on scans, KITTI drive 0009 and TUM

~~~~text
Point cloud registration (chapter 24): point-to-point, point-to-plane and generalised ICP, NDT, the degeneracy
measure from the point-to-plane Hessian, and constant-velocity de-skewing of a spinning-LiDAR scan.

Conventions: registration returns T = T_target_source, so that target ~ T @ source (p_A = T_AB p_B, chapter 01).
Updates are xi = (rho, phi) applied on the left as T <- (Exp(phi), rho) T. At xi = 0 this has the same Jacobian as
the SE(3) exponential, so Gauss-Newton converges to the same point; it avoids needing chapter 03's SE(3) maps.
~~~~

Constants: `METHODS = ('point_to_point', 'point_to_plane', 'gicp', 'ndt')`

Also here, from elsewhere in slamfoundry: `hat` (core.pose), `inv_T` (core.pose), `make_T` (core.pose), `one_of` (core.types), `rotation_angle` (core.pose), `rotvec_to_R` (core.pose), `transform` (core.pose), `umeyama` (core.pose)

### `registration.voxel_downsample`

~~~~text
voxel_downsample(P, size)
    Centroid of the points in each occupied voxel of edge `size` (m).
~~~~

### `registration.Tree`

~~~~text
Tree
    is a cKDTree
    SciPy's k-d tree, with the same answers and everything else it can do. For points in space `query` runs compiled (tree.cpp):
    the same distances to the last bit and the same points; of several at the same squared distance it takes the lower index first,
    where SciPy takes whichever it meets first.

  .twin()
      The compiled tree over the same points, built when it is first needed. None: switched off, not built, or not 3D.

  .query(x, k=1, eps=0.0, p=2.0, distance_upper_bound=np.inf, workers=1)
~~~~

### `registration.local_covariances`

~~~~text
local_covariances(P, k=20, tree=None)
    Covariance of each point's k nearest neighbours (itself included), (N, 3, 3). tree: a k-d tree over P.
~~~~

### `registration.Cloud`

~~~~text
Cloud(P, k=20, eps=0.001)
    A point cloud with what the methods need: k-d tree, PCA normals and plane covariances (Segal et al. 2009).

  .C()
      eq-gicp-cov: diag(eps, 1, 1) in the PCA frame, made when GICP first asks.
~~~~

### `registration.associate`

~~~~text
associate(P, tree, max_dist)
    eq-nn: index pairs (i, j): target point j is the nearest to P[i], kept if closer than max_dist.
~~~~

### `registration.point_to_plane_step`

~~~~text
point_to_plane_step(P, Q, N)
    eq-p2pl-gn: one Gauss-Newton step for sum_i (n_i . (p_i - q_i))^2, where p_i is already moved by the current
    guess. Returns the update xi = (rho, phi) and the Hessian H = J^T J.
~~~~

### `registration.information_step`

~~~~text
information_step(P, Mu, M, w=None)
    Gauss-Newton step for sum_i w_i (p_i - mu_i)^T M_i (p_i - mu_i): GICP (M from two covariances) and NDT
    (M = cell information). eq-info-gn.
~~~~

### `registration.apply_update`

~~~~text
apply_update(xi, T)
~~~~

### `registration.NDTMap`

~~~~text
NDTMap(P, cell=2.0, min_pts=6, floor=0.01)
    Target as a grid of normal distributions (Biber and Strasser 2003; 3D form after Magnusson 2009): cells of
    edge `cell` with at least `min_pts` points keep a mean and an information matrix. Covariance eigenvalues are
    floored at `floor` times the largest, so flat cells stay invertible.
~~~~

### `registration.ndt_score`

~~~~text
ndt_score(P, ndt, k=3)
    The NDT score -sum exp(-m/2) over the same point-cell pairs as ndt_step (lower is better).
~~~~

### `registration.ndt_step`

~~~~text
ndt_step(P, ndt, k=3)
    One reweighted Gauss-Newton step on the NDT score -sum exp(-m/2), m = (p - mu)^T Sigma^-1 (p - mu), over the
    k nearest cell means within one cell edge. Weights exp(-m/2) give the same stationary points as the score
    (eq-ndt-irls).
~~~~

### `registration.register`

~~~~text
register(src, tgt, T0=None, method='point_to_plane', max_dist=2.0, max_iter=60, tol=1e-06, history=None)
    Align src (a Cloud) to tgt (a Cloud, or an NDTMap for method 'ndt'). Returns T_tgt_src and a dict: iterations,
    inliers, H (the last Hessian), stopped ("tol": the update fell below tol, in m and rad; "max_iter"; "too_few_pairs", or
    pairs that cannot fix a pose, such as those of a perfect floor: T is T0 itself) and weakest, from weakest_direction about the scan's
    middle: in a corridor every point is an inlier and the pose still slides along it.
    Point-to-point has no H here, so weakest is None.
~~~~

### `registration.point_to_plane_hessian`

~~~~text
point_to_plane_hessian(src, tgt, T, max_dist=2.0)
    J^T J of the point-to-plane cost at T, and the number of pairs.
~~~~

### `registration.translation_information`

~~~~text
translation_information(H)
    eq-schur: information about translation when rotation is left free, S = H_tt - H_tr H_rr^-1 H_rt.
    Returns its eigenvalues (ascending) and eigenvectors (columns).
~~~~

### `registration.weakest_direction`

~~~~text
weakest_direction(H, about=(0.0, 0.0, 0.0))
    The translation that the match holds least, with rotation left free: its information over that of the best held
    direction, and the unit vector. Near 0 the pose can slide along it; how near is too near depends on the job.
    about: the point whose translation is meant, in the frame of H. Take the middle of the scan. Seen from a point far
    away, a small rotation moves the scan as a translation does, and every direction looks free.
~~~~

### `registration.kitti_velo_relative`

~~~~text
kitti_velo_relative(T_cam, Tr, i, j)
    eq-kitti-velo: T_{V_i V_j} = Tr^-1 T_{C0 Ci}^-1 T_{C0 Cj} Tr, which maps scan j's points into scan i.
~~~~

### `registration.pose_error`

~~~~text
pose_error(T_est, T_ref)
    Translation (m) and rotation (rad) of T_ref^-1 T_est.
~~~~

### `registration.sweep_fraction`

~~~~text
sweep_fraction(P, seam_deg=180.0, ccw=True)
    Fraction of the sweep (0 to 1) at which each point was measured, from its azimuth, for a sensor whose sweep
    starts at azimuth seam_deg and turns counter-clockwise (ccw) or clockwise seen from above.
~~~~

### `registration.deskew`

~~~~text
deskew(P, s, v, w, alpha=1.0, s_ref=0.5, period=0.1)
    eq-deskew: move each point, measured at sweep fraction s, into the sensor frame at s_ref, assuming constant
    body velocity v (m/s) and angular rate w (rad/s) in the sensor frame. alpha scales the motion: 0 leaves the
    scan as it is, 1 removes one sweep of constant-velocity skew, -1 adds one.
~~~~

## `slamfoundry.twoview`

`slamfoundry/frontend/twoview.py`

- Independent answer: `tests/test_twoview.py`: OpenCV, known poses
- Real data: course chapter 09, KITTI and EuRoC
- Held back: none

~~~~text
Two-view geometry (chapter 09): the eight-point algorithm with Hartley's normalisation, RANSAC, the four
decompositions of E and the cheirality test, linear and midpoint triangulation, ORB-SLAM's H/F score, and PnP refined
by Gauss-Newton on SE(3).

Conventions (chapter 01 and slamfoundry.features): T_12 maps camera-2 coordinates into camera 1, X_1 = R X_2 + t, so the
epipolar constraint reads x_1^T E x_2 = 0 with E = [t]x R. x are normalised coordinates (N, 2) (pixels with K removed
and, for EuRoC, the distortion undone); u are pixels. OpenCV's findEssentialMat(p1, p2) solves p2^T E p1 = 0, so it is
called with the images swapped: findEssentialMat(x2, x1).

Solvers from five matches and from three known points, with their RANSAC, are in slamfoundry.minimal.
~~~~

Constants: `W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])`

Also here, from elsewhere in slamfoundry: `hat` (core.pose), `make_T` (core.pose)

### `twoview.hartley_T`

~~~~text
hartley_T(x)
    eq-hartley-T: the similarity that moves the centroid of (N, 2) points to the origin and scales their mean
    distance from it to sqrt(2) (Hartley 1997, sec. 5.1).
~~~~

### `twoview.design_matrix`

~~~~text
design_matrix(x1, x2)
    eq-eight-row: one row kron(x1~, x2~) per match, so that A vec(F) = 0 is x1~^T F x2~ = 0 (F row-major).
~~~~

### `twoview.kappa`

~~~~text
kappa(A)
    Hartley's measure of conditioning: d1 / d8 for the eigenvalues d1 >= ... >= d9 of A^T A (his sec. 4).
~~~~

### `twoview.eight_point`

~~~~text
eight_point(x1, x2, normalise=True, essential=False)
    eq-eight-point: F (or E for normalised coordinates with essential=True) with x1~^T F x2~ = 0 from N >= 8
    matches. normalise applies hartley_T to each image first. The smallest singular value is set to zero (rank 2);
    for E the two others are then set equal (eq-e-project). Returned with unit Frobenius norm.
~~~~

### `twoview.sampson`

~~~~text
sampson(F, u1, u2)
    First-order geometric (Sampson) distance, signed, in the units of u: r / sqrt(|(F u2)_12|^2 + |(F^T u1)_12|^2).
~~~~

### `twoview.ransac_iterations`

~~~~text
ransac_iterations(w, s, p=0.99)
    eq-ransac-k: samples needed so that, with probability p, at least one sample of s matches is all inliers when
    a fraction w of the matches are inliers (Fischler and Bolles 1981): k = log(1 - p) / log(1 - w^s).
~~~~

### `twoview.ransac_essential`

~~~~text
ransac_essential(x1, x2, K, thr=1.0, p=0.999, max_iter=20000, rng=None, normalise=True, score=None)
    E by the eight-point algorithm inside RANSAC. A match is an inlier when both of its epipolar distances
    (slamfoundry.features.epipolar_distance) are within thr pixels. The number of samples adapts to the best inlier
    ratio so far (eq-ransac-k); the final E is refitted to all inliers. score (optional) maps the per-match distances
    to a number to maximise in place of the inlier count. Returns E, inlier mask, samples drawn.
~~~~

### `twoview.decompose_essential`

~~~~text
decompose_essential(E)
    eq-e-decomp: the four (R, t) with E ~ [t]x R, |t| = 1: R in {U W V^T, U W^T V^T}, t = +-u3.
~~~~

### `twoview.triangulate_linear`

~~~~text
triangulate_linear(T12, x1, x2)
    eq-tri-linear: points in camera 1 from normalised coordinates, by the null vector of the 4 x 4 DLT system
    of P1 = [I | 0] and P2 = [R^T | -R^T t] (camera 2 sees X_2 = R^T (X_1 - t)).
~~~~

### `twoview.triangulate_midpoint`

~~~~text
triangulate_midpoint(T12, x1, x2)
    eq-tri-mid: the midpoint of the shortest segment between the two rays, in camera 1. Ray 1: s1 d1 from the
    origin; ray 2: t + s2 R d2. [d1, -d2] (s1, s2) = t in least squares, solved by QR: the 2 x 2 normal equations
    square the condition number of nearly parallel rays and lost 5e-10 of the depth in tests/test_twoview.py.
~~~~

### `twoview.depths`

~~~~text
depths(T12, X1)
    Depth of points (in camera 1) in camera 1 and in camera 2.
~~~~

### `twoview.relative_pose`

~~~~text
relative_pose(E, x1, x2)
    The cheirality test: of the four decompositions keep the one that puts most triangulated matches in front of
    both cameras. Returns T_12 (|t| = 1), the in-front mask, and the in-front counts of all four.
~~~~

### `twoview.depth_sigma`

~~~~text
depth_sigma(z, b_perp, f, sigma_px)
    eq-tri-sigma: first-order depth spread of a triangulated point at depth z, from two rays whose centres are
    b_perp apart across the ray, each pixel with noise sigma_px per axis: sqrt(2) z^2 sigma_px / (f b_perp).
~~~~

### `twoview.transfer_map`

~~~~text
transfer_map(H, u)
    Pixels (N, 2) moved by a homography: H u~, divided by its third coordinate.
~~~~

### `twoview.transfer_error`

~~~~text
transfer_error(H, u1, u2)
    Pixel distance between u1 and where H (u1~ ~ H u2~) puts u2.
~~~~

### `twoview.ransac_homography`

~~~~text
ransac_homography(u1, u2, thr=np.sqrt(5.991), p=0.999, max_iter=20000, rng=None)
    eq-h-dlt inside RANSAC: H with u1~ ~ H u2~ (eq-homography's order), from samples of four matches. A match is an
    inlier when the transfer error is within thr pixels in both images. H is then refitted to the inliers until they
    stop changing. Returns H, inlier mask, samples drawn.
~~~~

### `twoview.decompose_homography`

~~~~text
decompose_homography(H, x2=None)
    eq-h-planes, eq-h-pose: every (R, t/d, n) with H ~ R + (t/d) n^T, for H in normalised coordinates (K1^-1 H K2),
    X_1 = R X_2 + t and the plane n^T X_2 = d in camera 2. Four of them, in pairs (n, t) and (-n, -t). With the
    normalised inliers x2 given, only those with n^T x2~ > 0 for all of them (the plane in front of camera 2) are kept:
    two at most. A pure rotation returns one solution, with t/d = 0 and n = NaN.
~~~~

### `twoview.orb_scores`

~~~~text
orb_scores(H, F, u1, u2, sigma=1.0)
    ORB-SLAM's model scores (ORB-SLAM3 TwoViewReconstruction.cc, CheckHomography and CheckFundamental) for
    H with u2 ~ H u1 and F with u1^T F u2 = 0, in pixels: each image adds Gamma - chi2 where chi2 is below its
    threshold (5.991 for H's transfer error, 3.841 for F's point-to-line distance; Gamma = 5.991 for both).
    Returns S_H, S_F and eq-rh R_H = S_H / (S_H + S_F).
~~~~

### `twoview.rh_pure_rotation`

~~~~text
rh_pure_rotation(sigma_px, sigma=1.0, n=400000, rng=None)
    eq-rh-rot: the R_H that ORB-SLAM's score gives a pure rotation when every match is exact up to Gaussian pixel
    noise sigma_px per axis in each image (Monte Carlo of the truncated chi-square sums; H is the true homography).
    Transfer error: difference of two noisy points, 2 axes of variance 2 sigma_px^2. Line distance: 1 axis.
~~~~

### `twoview.derotated_parallax`

~~~~text
derotated_parallax(R, x1, x2, K)
    Pixel distance between each u1 and where u2 lands after the rotation alone is removed (x2 rotated into camera
    1): the part of the image motion a translation has to explain.
~~~~

### `twoview.tdir_sigma`

~~~~text
tdir_sigma(E, x1, x2, K, h=1e-07)
    Gauss-Newton spread (deg) of the translation direction, from the Sampson residuals (pixels) of the matches
    given: R = R0 Exp(dtheta), t = normalise(t0 + B dphi) with B two unit vectors across t0, numerical Jacobian,
    covariance s^2 (J^T J)^-1 with s^2 the residual variance. Returns the larger axis of the t block.
~~~~

### `twoview.PnPProblem`

~~~~text
PnPProblem(X, u, K, sigma=1.0)
    Reprojection error of world points X (N, 3) seen at pixels u (N, 2) by a pinhole K, for slamfoundry.opt.solve.
    The state is T_CW (4 x 4), retracted on the right: T Exp(d), d = (rho, theta) (chapter 03). eq-pnp-jac:
    dX_c/dd = [R, -R X^], and d pixel / d X_c is camera.project_jacobian.

  .residual(T)

  .jacobian(T)

  .retract(T, d)
~~~~

### `twoview.pnp_gauss_newton`

~~~~text
pnp_gauss_newton(T0, X, u, K, iters=20)
    Refine T_CW from T0 by Gauss-Newton on the reprojection error (Gao eq. 6.36). Returns T and the history.
~~~~

## `slamfoundry.vo`

`slamfoundry/frontend/vo.py`

- Independent answer: `tests/test_vo.py`: poses that made the data, a closed form
- Real data: course chapter 10, KITTI and EuRoC
- Held back: course chapter 10: KITTI 00 from frame 1000 on

~~~~text
Visual odometry (chapter 10): ORB features spread over the image, stereo matching on rectified rows, a local map of
3D points, tracking by PnP inside RANSAC refined by Gauss-Newton with a Huber kernel, keyframe rules, and monocular
initialisation from two views with ORB-SLAM's choice between a homography and an essential matrix.

Conventions (chapter 01, slamfoundry.twoview): poses are T_WC (camera in world) when stored, T_CW inside PnP. Camera frame
x right, y down, z forward. Pixels (u, v) = (column, row). The map holds world points X (M, 3), their ORB descriptors
and the keyframe that created them. Nothing here reads ground truth.
~~~~

Constants: `cv2 = _lazy_module('cv2', on_load=lambda m: m.setNumThreads(1))`

Also here, from elsewhere in slamfoundry: `fundamental` (frontend.features), `grid_select` (frontend.features), `huber` (optim.opt), `inv_T` (core.pose), `make_T` (core.pose), `one_of` (core.types), `solve` (optim.opt)

### `vo.orb_features`

~~~~text
orb_features(img, n=2000, cell=40)
    ORB (OpenCV, 8 levels, factor 1.2, as ORB-SLAM3's settings) on twice n FAST candidates, thinned to n spread
    over cells of cell x cell pixels (slamfoundry.features.grid_select). Returns pixels (N, 2), descriptors (N, 32) and
    the pyramid level of each keypoint, whose position is quantised to 1.2^level px.
~~~~

### `vo.match`

~~~~text
match(d1, d2, mask=None, max_dist=64, ratio=0.9)
    For each row of d1 its nearest row of d2 among those mask allows (mask (N1, N2) uint8, None = all), kept when
    its Hamming distance is at most max_dist and below ratio times the second nearest. Each d2 row is used once
    (the closest wins). Returns index arrays (i1, i2).
~~~~

### `vo.stereo`

~~~~text
stereo(ptsL, dL, imL, imR, f, b, n=2000, max_depth=40.0, row_offset=0.0)
    eq-depth-disparity on a rectified pair: right keypoints matched to left ones by descriptor within 2 rows of
    v_L + row_offset and a disparity between f b / max_depth and 1/4 of the width, then refined to sub-pixel by
    Lucas-Kanade on the right image (start at the match, no pyramid) and kept when the refined point lies within 1 row
    of v_L + row_offset and 1.5 px of the match. row_offset is the residual of the rectification (stereo_row_offset).
    Returns the left indices, their depth z (m) and disparity d (px).
~~~~

### `vo.stereo_row_offset`

~~~~text
stereo_row_offset(imL, imR, n=2000)
    The rows a rectified pair still disagrees by: the median of v_R - v_L over descriptor matches (Hamming <= 40,
    ratio 0.7, within 4 rows) refined by Lucas-Kanade on the right image. Zero for a perfect rectification, NaN without a match.
~~~~

### `vo.backproject`

~~~~text
backproject(u, z, K)
    Pixels (N, 2) at depths z (N,) to camera points (N, 3).
~~~~

### `vo.PnP`

~~~~text
PnP
    is a tv.PnPProblem
    slamfoundry.twoview.PnPProblem with the Jacobian of eq-pnp-jac vectorised: R hat(X) = hat(R X) R, so the (N, 3, 6)
    block is [R, -hat(R X) R] without a Python loop over the points.

  .residual(T)

  .jacobian(T)
~~~~

### `vo.refine_pose`

~~~~text
refine_pose(T_cw, X, u, K, sigma=1.0, k=2.0, iters=10)
    eq-vo-robust: Gauss-Newton on the reprojection error, each point's residual divided by its pixel sigma
    (1.2^level for ORB), with a Huber kernel at k sigma (IRLS, slamfoundry.opt.solve), from the RANSAC pose.
    Returns T_CW and the per-point whitened reprojection error at the result.
~~~~

### `vo.pnp_ransac`

~~~~text
pnp_ransac(X, u, K, thr=2.0, iters=300)
    P3P (OpenCV's AP3P) inside RANSAC with a pixel threshold. Returns T_CW (or None) and the inlier mask.
~~~~

### `vo.project_world`

~~~~text
project_world(Xw, T_cw, K)
~~~~

### `vo.track`

~~~~text
track(Xw, Dw, pts, desc, oct_, K, shape, T_pred, radius=15.0, thr=2.0, rematch=False)
    Track one frame against the local map (eq-vo-track): project the map with the predicted pose, match each
    projected point to the keypoints within radius pixels, PnP + RANSAC, then the robust Gauss-Newton refinement.
    If fewer than 30 points match by projection, match against the whole local map instead (no prior).
    rematch: the prediction chose which pairs could be found at all. From the refined pose, match the map again by
    projection and refine on the pairs within 8 px; match once more only while that raised the inliers by over a half (at
    most three matchings after the first). Of all these results and the one without rematch, the pose with the most
    inliers is returned, the later of two with as many: a matching from a better pose can lose pairs to the ratio test,
    where the window now holds two keypoints that look alike. Without rematch, a prediction off by more than radius loses
    every point it moves that far, and RANSAC agrees on what is left, which may be a wrong pose (EuRoC V2_02: 49 inliers,
    0.22 m off). A first pose of None stays None.
    Returns T_CW (or None), map indices and keypoint indices of the inliers, and the number of candidate matches of the
    first matching. With rematch also a fifth value: the number of inliers that the one matching from the prediction gave
    (0 when T_CW is None), which is what need_keyframe is to count then: matching again wins back the points that the
    prediction missed, and a rule that sees only the final count makes its keyframes later.
~~~~

### `vo.need_keyframe`

~~~~text
need_keyframe(rule, n_inl, n_ref, since, b_over_z=np.inf)
    eq-vo-keyframe. rule: 'every' (each frame), ('ratio', tau) (inliers below tau times those of the first frame
    tracked against the current keyframe, ORB-SLAM's rule with tau = 0.9), ('every_n', n) (a fixed frame count).
    For a single camera b_over_z (baseline to the last keyframe over the median depth of the tracked points) must
    first reach 0.02 (eq-vo-parallax): below it a new keyframe could triangulate little. Then a frame with fewer than
    50 inliers is always a keyframe.
~~~~

### `vo.LocalMap`

~~~~text
LocalMap(n_local=10)
    World points with descriptors and the keyframe that created them; local() is the set created by the last
    n keyframes (the window the tracker searches, Handbook's temporal criterion).

  .add(X, D, kf)

  .local(kf_now)
~~~~

### `vo.stereo_vo`

~~~~text
stereo_vo(frames, K, b, rule=('ratio', 0.7), n=2000, n_local=30, max_depth=None, row_offset=None, trace=None, log=None)
    Stereo VO over an iterable of rectified (left, right) uint8 images. The first frame is the origin and
    initialises the map from its stereo matches (eq-depth-disparity). Every later frame: constant-velocity
    prediction, track(), keyframe rule; a keyframe adds the stereo points of its keypoints that no map point claimed.
    A frame that cannot be tracked takes the prediction, the velocity is reset, and the frame becomes a keyframe
    (counted as lost).
    max_depth None keeps every disparity of at least 1 px (f b). row_offset None measures it on the first pair.
    trace (a list) receives the pixels of each frame's inliers, for drawing. Returns T_WC (N, 4, 4) and per-frame statistics (dict of arrays).
~~~~

### `vo.two_view_init`

~~~~text
two_view_init(u1, u2, K, rh_max=0.45)
    Monocular initialisation from matched pixels of two frames (chapter 09). Both models are fitted with RANSAC
    (OpenCV's five-point E and its homography); ORB-SLAM's score R_H = S_H / (S_H + S_F) (eq-rh, chapter 09) chooses:
    H when R_H > rh_max, else E. The pose is T_12 (frame 2 into frame 1) with |t| = 1. Returns T_12, the inlier mask
    of the chosen model, R_H and the model's name. T_12 is None when no homography decomposition is a clear winner.
~~~~

### `vo.epipolar_mask`

~~~~text
epipolar_mask(F, u1, u2, thr=2.0)
    Candidate pairs for guided matching: (N1, N2) uint8, 1 where u1 lies within thr px of the epipolar line of u2
    (u1^T F u2 = 0).
~~~~

### `vo.triangulate_pair`

~~~~text
triangulate_pair(T_w1, T_w2, u1, u2, K, min_parallax_deg=1.0, max_err=2.0)
    Points seen by two posed frames: linear triangulation (eq-tri-linear) kept when in front of both, with a
    parallax angle of at least min_parallax_deg and a reprojection error below max_err px in both. World points
    and the mask of kept matches.
~~~~

### `vo.mono_vo`

~~~~text
mono_vo(frames, K, rule=('ratio', 0.7), n=2000, n_local=30, min_flow=0.0, min_parallax_deg=1.0, log=None)
    Monocular VO over an iterable of uint8 images. Initialisation pairs the first frame of a segment with each
    later frame until the median match moves min_flow px, then calls two_view_init and triangulate_pair; |t| = 1
    fixes the segment's unit of length. Tracking is stereo_vo's; a keyframe triangulates its unclaimed keypoints
    against the previous keyframe with the known poses (epipolar distance below 2 px). A frame that cannot be tracked
    ends the segment and the next frames initialise a new one, with a new, unrelated scale.
    Returns T_WC (N, 4, 4) with NaN where no pose exists, the segment id per frame (-1 none) and statistics.
~~~~

### `vo.stereo_rectify`

~~~~text
stereo_rectify(left, right)
    Rectification of a stereo pair, two io.kalibr.Camera whose lenses are both radtan or both equidistant. right.T_CC0 gives (R, T) with
    X_cam1 = R X_cam0 + T. Returns remap tables for both cameras, the rectified K and baseline b (m, negative if the second camera sits to the left),
    and T_B_rect, the rectified left camera in the body frame (T_BC R1^T).

    radtan: OpenCV's stereoRectify with alpha = 0 (only valid pixels).

    equidistant: the pinhole image has the size of the source and its principal point at the centre. Its focal length is half the width, so that it
    is 90 deg across, or the lenses' mean focal length if that is longer, so that the centre is never shrunk. The lens may see more, and the rest is
    given up: on TUM-VI rooms 1 and 2 a track is about 0.3 px off at every angle from the axis and at either focal length tried, so a wider view is a
    larger angle off, and the error of StereoInertial grew from 90 to 107 and to 127 deg across. A focal length at which a pixel would come from
    outside the source image is raised in steps of 5 % until none does, because remap fills such pixels with black and the edge of the black is a
    strong corner. A dark rim inside the source image is not in the calibration and is not looked for.
~~~~

### `vo.euroc_rectify`

~~~~text
euroc_rectify(seq='V2_01_easy')
    stereo_rectify for EuRoC's cam0/cam1 pair (slightly converging), with the calibration of its sensor.yaml files.
~~~~

## `slamfoundry.assoc`

`slamfoundry/estimation/assoc.py`

- Independent answer: `tests/test_assoc.py`: exhaustive search, SciPy
- Real data: none
- Held back: none

~~~~text
2D landmark SLAM (chapter 06): a range-bearing simulator, EKF-SLAM, FastSLAM 1.0, data association (chi-square
gating, nearest neighbour, joint compatibility branch and bound) and the same data as a least-squares problem that
slamfoundry.opt solves.

Conventions:
- a pose is x = (x, y, theta) in the world frame, a landmark l = (lx, ly)
- odometry u = (dx, dy, dtheta) is the motion from pose k to pose k+1 in the frame of pose k, so
  x_{k+1} = x_k (+) u (eq-slam2d-motion), and u ~ N(u_true, Q) with Q diagonal in that frame
- a measurement is z = (range, bearing), the bearing relative to the heading, wrapped to [-pi, pi) (eq-slam2d-obs)
- filter innovations are measurement minus prediction (chapter 04); least-squares residuals are prediction minus
  measurement (chapter 05). Angles are wrapped in both
- the EKF-SLAM state is (robot, landmark slot 0, slot 1, ...), slots in the order landmarks were first seen
~~~~

Constants: `TAU = 2 * np.pi`

### `assoc.chi2`

~~~~text
chi2
    SciPy's chi-square quantile, looked up once per argument: it takes 0.1 ms, more than the test it is for.
~~~~

### `assoc.wrap`

~~~~text
wrap(a)
~~~~

### `assoc.compose`

~~~~text
compose(x, u)
    x (+) u: apply the body-frame motion u at pose x. Works on stacks (..., 3). # eq-slam2d-motion
~~~~

### `assoc.motion_jac`

~~~~text
motion_jac(x, u)
    Jacobians F = d(x (+) u)/dx and G = d(x (+) u)/du, both 3 x 3.
~~~~

### `assoc.between`

~~~~text
between(xa, xb)
    The motion from xa to xb in the frame of xa, the inverse of compose: compose(xa, between(xa, xb)) = xb.
~~~~

### `assoc.observe`

~~~~text
observe(x, l)
    Range and bearing of landmark l from pose x, with the Jacobians Hx (2 x 3) and Hl (2 x 2). Works on stacks
    (..., 3) and (..., 2). # eq-slam2d-obs
~~~~

### `assoc.inverse_observe`

~~~~text
inverse_observe(x, z)
    The landmark that pose x sees at z, with the Jacobians Gx (2 x 3) and Gz (2 x 2). Works on stacks.
~~~~

### `assoc.make_world`

~~~~text
make_world(n_sites=30, radius=15.0, offset=(1.5, 5.0), min_sep=3.0, twin=None, seed=0)
    Landmarks around a circular route of the given radius centred on (0, radius), so the route starts at the origin
    heading along +x. Sites lie 1.5 to 5 m inside or outside the circle and at least min_sep apart. With twin = d each
    site holds two landmarks d apart along a random direction: ambiguous on purpose. Returns (landmarks (n, 2),
    site index of each landmark).
~~~~

### `assoc.simulate`

~~~~text
simulate(L, n_steps=235, steps_per_loop=188, radius=15.0, sig_u=(0.02, 0.01, 0.4), sig_z=(0.1, 1.0), max_range=6.0, p0_sig=0.001, seed=0)
    Drive the circle in n_steps equal arcs (steps_per_loop per lap), measure odometry with noise sig_u (m, m, deg)
    per step and the range and bearing (sig_z: m, deg) of every landmark within max_range at every pose, the first
    pose included. The start is the origin, known to p0_sig (m and rad) in every axis. Returns a dict: x (K+1, 3) true
    poses, u (K, 3) measured odometry, obs: list of (ids, z) per pose, Q, R, P0, L.
~~~~

### `assoc.ekf_predict`

~~~~text
ekf_predict(mu, P, u, Q, lin=None)
    Move the robot block: O(n), because only the three robot rows and columns of P change, so P is changed in
    place (a copy alone would cost O(n^2)). lin: the pose the Jacobians are taken at (the ideal EKF passes the
    truth). # eq-ekfslam-predict
~~~~

### `assoc.ekf_update`

~~~~text
ekf_update(mu, P, z, j, R, lin=None)
    One range-bearing measurement z of landmark slot j. H has non-zero columns only for the robot and slot j, so
    P H^T takes five columns of P, O(n); the covariance update P - K S K^T touches all of P, O(n^2).
    lin: a state vector to take the Jacobians at instead of mu. Returns mu, P, innovation, S. # eq-ekfslam-update
~~~~

### `assoc.ekf_augment`

~~~~text
ekf_augment(mu, P, z, R, lin=None)
    Add a landmark first seen at z: l = g(x, z), with its covariance and its correlation with everything already in
    the state, P_lx = Gx P_rx. lin = (pose, z) to take Gx and Gz at instead of the estimate. # eq-ekfslam-augment
~~~~

### `assoc.decorrelate`

~~~~text
decorrelate(P)
    Keep the robot's 3 x 3 block and each landmark's 2 x 2 block; delete every cross-correlation.
~~~~

### `assoc.run_ekf`

~~~~text
run_ekf(sim, ideal=False, block_diag=False, update=ekf_update, stop=None, wrong=None, keep=None, assoc_fn=None)
    EKF-SLAM with known data association over a simulate() run.
    ideal: take every Jacobian at the true state (Huang et al.'s ideal EKF, a control, not an estimator).
    block_diag: delete all cross-correlations after every step (the error chapter 06 measures).
    stop: return after the prediction to pose `stop`, before its measurements are used.
    wrong: (pose k, true id, id used): use one measurement of that landmark as a measurement of another.
    keep: record the robot and the map every `keep` poses.
    assoc_fn: (mu, P, Z, R) -> slot per measurement or -1 for a new landmark, used instead of the true ids; ids then
    holds the true landmark of the measurement that created each slot.
    Returns a dict: mu, P, slot (landmark id -> slot), pose (K+1, 3), Ppose (K+1, 3, 3), frames.
~~~~

### `assoc.gate`

~~~~text
gate(nu, S, alpha=0.99)
    Squared Mahalanobis distance of an innovation and whether it lies inside the chi-square gate of probability
    alpha for its dimension. # eq-assoc-gate
~~~~

### `assoc.nearest_neighbour`

~~~~text
nearest_neighbour(mu, P, Z, R, alpha=0.99, gate_fn=gate)
    Individual compatibility nearest neighbour (Neira and Tardos's ICNN): each measurement, on its own, goes to the
    landmark slot with the smallest Mahalanobis distance among those inside the gate, or -1 if none is. Two
    measurements may pick the same landmark. # eq-assoc-nn
~~~~

### `assoc.jcbb`

~~~~text
jcbb(mu, P, Z, R, alpha=0.99, max_nodes=200000)
    Joint compatibility branch and bound (Neira and Tardos 2001): the hypothesis with the most pairings whose stacked
    innovation passes the chi-square test of its full covariance H P H^T + R (eq-assoc-jc), ties broken by the smaller
    joint distance. A landmark is used at most once per hypothesis. Candidates for each measurement are those that
    pass the individual gate, tried nearest first. Returns (slot per measurement or -1, nodes visited).
~~~~

### `assoc.run_fastslam`

~~~~text
run_fastslam(sim, M=100, seed=0, resample_below=0.5)
    FastSLAM 1.0 with known data association (Montemerlo et al. 2002): each particle samples its pose from the motion
    model, keeps one 2 x 2 EKF per landmark, and is weighted by the likelihood of the measurements under its own map.
    Resamples (systematic) when the effective sample size falls below resample_below M. Vectorised over particles.
    Returns a dict: poses (K+1, M, 3), parent (K+1, M) index of each particle's parent at the previous pose, ess
    (K+1,) before resampling, the final weights, landmark means (M, n, 2), covariances (M, n, 2, 2), seen mask and the
    pose at which each landmark was first seen.
~~~~

### `assoc.distinct_ancestors`

~~~~text
distinct_ancestors(parent)
    For the final particle set, how many distinct particles at each pose k (before resampling there) it descends
    from. parent[k] maps a particle after resampling at pose k to its index before. Returns (K+1,) counts.
~~~~

### `assoc.LandmarkGraph`

~~~~text
LandmarkGraph(sim, ids=None)
    2D landmark SLAM for slamfoundry.opt.solve: variables are the K+1 poses then the landmarks in `ids` order, stacked in
    one vector. Factors: a prior on pose 0 (P0), one odometry factor per step, r = between(x_k, x_k+1) - u, and one
    range-bearing factor per measurement, r = h(x_k, l_j) - z, each whitened by its noise. Residual blocks are padded
    to three columns so that every block is one row of the (nb, 3) array opt.solve expects.

  .split(v)

  .residual(v)

  .jacobian(v)

  .retract(v, dv)

  .dead_reckoning(sim)
      Odometry composed from the start, each landmark placed from its first measurement: the usual start.
~~~~

## `slamfoundry.ba`

`slamfoundry/estimation/ba.py`

- Independent answer: `tests/test_ba.py`: central differences, dense solve, synthetic truth
- Real data: course chapter 12, BAL, KITTI 00 and EuRoC V2_01
- Held back: course chapter 12: KITTI 00 from frame 1000 on; `docs/native-kernels.md`: BAL 49-7776

~~~~text
Bundle adjustment (chapter 12): reprojection residuals and their Jacobians, a Levenberg-Marquardt solver that
eliminates the points by the Schur complement, robust kernels, gauge fixing, a reader for the BAL problems, and local
bundle adjustment over the keyframes of chapter 10's stereo odometry.

Conventions (chapters 03, 05, 07, 10):
- A camera pose is T_CW (world to camera), retracted on the right, T Exp(d), d = (rho, theta). Points are world
  points, retracted by +. Residuals are prediction minus measurement, divided by the pixel sigma of the observation.
- Observation k is of point pj[k] by camera ci[k]. Its residual has 2 rows for a pinhole (u, v), 3 for a rectified
  stereo pair (u_L, v, u_R; a NaN u_R makes it a monocular observation with a zero third row), 2 for BAL.
- The state is State(T, X, c): T (C, 4, 4), X (P, 3), c (C, 3) the BAL intrinsics (f, k1, k2) or None.
- The cost is sum_k rho(|r_k|) with the kernels of slamfoundry.opt; all rows of one observation share one IRLS weight.
~~~~

Also here, from elsewhere in slamfoundry: `L2` (optim.opt), `SolveReport` (optim.opt), `at_minimum` (optim.opt), `extent` (optim.opt), `huber` (optim.opt), `inv_T` (core.pose), `one_of` (core.types), `project` (sensors.camera), `project_jacobian` (sensors.camera)

### `ba.State`

~~~~text
State
    is a NamedTuple
    fields: T: np.ndarray; X: np.ndarray; c: Optional[np.ndarray] = None
~~~~

### `ba.pinhole_blocks`

~~~~text
pinhole_blocks(T, X, K, z, b=None, jac=True)
    eq-ba-jac: residuals (N, d), d r / d(rho, theta) (N, d, 6) and d r / d X (N, d, 3), not whitened, for camera
    poses T (N, 4, 4) = T_CW and world points X (N, 3). The camera point is X_c = R X + t; a right perturbation moves
    it by R rho - R X^ theta (eq-pnp-jac) and a point perturbation by R dX, and both go through the projection
    Jacobian of eq-proj-jac. With b and z (N, 3) the third row is the right image's u, the left projection of
    X_c - (b, 0, 0); where z[:, 2] is NaN that row is zero. jac=False returns the residuals only.
~~~~

### `ba.bal_blocks`

~~~~text
bal_blocks(T, X, c, z, jac=True)
    BAL's camera (Agarwal et al., project page): P = R X + t, p = -P_xy / P_z, prediction f (1 + k1 |p|^2 +
    k2 |p|^4) p. Residuals (N, 2), d r / d(rho, theta, f, k1, k2) (N, 2, 9), d r / d X (N, 2, 3).
~~~~

### `ba.BA`

~~~~text
BA(ci, pj, z, sigma=1.0, K=None, b=None)
    A bundle adjustment problem: observation k of point pj[k] by camera ci[k] at z[k], pixel sigma s[k].
    K given: pinhole (z (m, 2)) or stereo (z (m, 3), baseline b). K None: BAL cameras with intrinsics in the state.

  .blocks(s)
      Whitened residuals (m, d) and Jacobian blocks (m, d, cdim), (m, d, 3) at state s.

  .residual(s)

  .retract(s, dc, dp)
      T Exp(rho, theta) for each camera (eq-plus), c + dc for BAL intrinsics, X + dp for points.
~~~~

### `ba.cost`

~~~~text
cost(prob, s, kernel=L2)
~~~~

### `ba.normal_blocks`

~~~~text
normal_blocks(prob, s, kernel=L2, n_cams=None, n_pts=None)
    The blocks of H = J^T W J and g = J^T W r: U (C, c, c) per camera, V (P, 3, 3) per point, W (m, c, 3) per
    observation, gc (C, c), gp (P, 3), with the IRLS weight of each observation (eq-ba-normal).
~~~~

### `ba.reduced_camera_matrix`

~~~~text
reduced_camera_matrix(U, V, W, ci, pj)
    eq-ba-schur: S = H_cc - H_cp H_pp^-1 H_pc (dense, C c square), with H_pp^-1 inverted one 3x3 block at a time.
    Also returns H_cp H_pp^-1 (sparse) and H_pp^-1 (P, 3, 3) for the right-hand side and the back-substitution.
~~~~

### `ba.schur_solve`

~~~~text
schur_solve(U, V, W, ci, pj, gc, gp, free)
    Solve [[H_cc, H_cp], [H_pc, H_pp]] (dc, dp) = -(gc, gp) with the camera coordinates outside `free` held at 0:
    reduce to the cameras (eq-ba-schur), solve by Cholesky, then back-substitute each point (eq-ba-back).
    The reduced matrix is scaled to a unit diagonal before the factorisation (the same solution; BAL's focal length
    and distortion differ in scale by many orders). U, V must already carry any damping. Raises LinAlgError when
    the reduced matrix is not positive definite.
~~~~

### `ba.schur_pattern`

~~~~text
schur_pattern(ci, pj, C, P)
    The blocks of S that are not zero, upper triangle: block row i holds the cameras cols[ptr[i] : ptr[i + 1]], ascending,
    i and every j > i that sees a point that camera i sees. Returns ptr (C + 1,), cols (K,).
~~~~

### `ba.schur_blocks`

~~~~text
schur_blocks(U, Vi, W, ci, pj, gc, gp, ptr, cols)
    reduced_camera_matrix and the right-hand side with S kept as the blocks of schur_pattern: blocks (K, c, c), block k
    of row i being S[i, cols[k]], and rhs (C c,) = -g_c + H_cp H_pp^-1 g_p. Vi (P, 3, 3) is H_pp^-1. Every block that the
    observations fill must be in the pattern, and every diagonal one.
~~~~

### `ba.full_hessian`

~~~~text
full_hessian(U, V, W, ci, pj)
    H as one sparse matrix (cameras first), for the full solve that the Schur step is checked and timed against.
~~~~

### `ba.free_mask`

~~~~text
free_mask(n_cams, cdim, fixed=())
    Boolean (n_cams cdim,): False for the coordinates held. fixed: camera indices, or a (n_cams, cdim) bool mask
    of held coordinates (to fix one coordinate of one camera, e.g. the scale of a monocular problem).
~~~~

### `ba.solve`

~~~~text
solve(prob, s, kernel=L2, fixed=(), method='lm', max_iter=100, tau=0.001, update='nielsen', scaling='marquardt', g_tol=1e-10, dx_tol=1e-10, keep_steps=False, sparse=None, pcg=None)
    Levenberg-Marquardt (or Gauss-Newton, method='gn') with the points eliminated by the Schur complement.
    The iteration is slamfoundry.opt.solve's, step for step: D = diag(H) ('marquardt') or I ('levenberg'), mu_0 = tau
    (marquardt) or tau max diag(H), gain ratio eq-gain, Nielsen's update, the same stopping tests. Only the linear
    solve differs. fixed: see free_mask. Returns the state and a SolveReport filled like opt.solve's; with keep_steps the
    accepted steps (dc, dp, D, mu) are kept (key "steps"), for the gauge identity of eq-ba-gauge-step. When the iterations run out,
    converged stays False without a last look: the look costs a linearisation, which local_ba would pay at every
    keyframe.

    sparse: the reduced camera matrix is kept dense, (C cdim)^2 numbers, or as its non-zero blocks, factorised by a sparse
    Cholesky. None lets the measured rule of docs/native-kernels.md choose, which keeps it dense for few cameras and where
    most cameras share points; True or False forces one. The two find the same minimum with other rounding. Block-sparse
    runs on the processor.

    pcg: S is not formed; each step is solved by preconditioned conjugate gradients to a tenth of its first residual
    (_Iterative), and the iterations end at the same minimum. None takes it from 600 camera unknowns where the
    block-sparse form does not pay or fit; while S would fit dense (12000 unknowns, less with a smaller solve.budget), the
    first solve that needs more work than half a dense factorisation hands over to the dense form. True or False forces it
    on or off. Where S cannot be kept, or with True, status cannot test for directions that nothing measures (it is the word
    of stop) and weakest is None, and failures has every step that conjugate gradients left before their tolerance. The
    report's key "products" counts the products with S.
~~~~

### `ba.FullProblem`

~~~~text
FullProblem(prob, n_cams, n_pts, fixed=())
    The same problem for slamfoundry.opt.solve, which builds the whole sparse Jacobian and factors the whole H:
    the full solve that check S4 compares the Schur solver with, iteration by iteration.

  .residual(s)

  .jacobian(s)

  .retract(s, dx)
~~~~

### `ba.Reprojection`

~~~~text
Reprojection(ci, pj, z, noise, K, b=None, kernel=L2)
    is a factors.Factor
    Pixels of world points in a pinhole camera, or in a rectified stereo pair with baseline b: pinhole_blocks as a
    factor. Variables T = T_CW (right perturbation, (rho, theta)) and X (world, metres); r in pixels, prediction minus
    measurement. Breaks first when a point reaches the camera plane (z_C <= 0): the formula still gives a pixel.

  .error(T, X, jac=True)
~~~~

### `ba.BalReprojection`

~~~~text
BalReprojection(ci, pj, z, noise, kernel=L2)
    is a factors.Factor
    bal_blocks as a factor: variables T = T_CW, c = (f, k1, k2) and X. BAL's camera looks along -z, so a visible
    point has z_C < 0. Breaks first, like Reprojection, at the camera plane.

  .error(T, c, X, jac=True)
~~~~

### `ba.to_core`

~~~~text
to_core(prob, s, kernel=L2, fixed=())
    A BA problem and its state as (solve.Problem, values) with the points eliminated; fixed as in free_mask.
    solve() above keeps slamfoundry 1's numbers; the core finds the same minimum with other rounding. Against solve()'s
    NumPy code it is about 4 times faster where many cameras see every point and equal on a sparse problem
    (tools/compare_ba.py); solve() with its compiled kernels is the faster of the two on both.
~~~~

### `ba.gauge_basis`

~~~~text
gauge_basis(prob, s, scale=True)
    The directions along which every residual is unchanged (eq-ba-gauge): a rigid motion G = Exp(eps) of the
    world, X -> G X and T_CW -> T_CW G^-1 = T_CW Exp(-eps), and with scale=True a change of scale exp(sigma),
    X -> e^sigma X and t -> e^sigma t, so rho = sigma R^T t. Columns: 6 or 7, rows: all camera then point coordinates.
~~~~

### `ba.gauge_fix`

~~~~text
gauge_fix(prob, s, scale=True)
    The smallest hold that removes the gauge (eq-ba-gauge): camera 0's pose (6 coordinates) and, with scale, the
    one translation coordinate of camera 1 that a change of scale moves most. A (C, cdim) bool mask for solve.
~~~~

### `ba.synthetic_scene`

~~~~text
synthetic_scene(n_cams=10, n_pts=400, sigma=1.0, stereo=False, outliers=0.0, seed=0, arc_deg=60.0, radius=20.0, box=10.0, noise_init=(0.2, 0.02, 0.3))
    Cameras on an arc of the given radius around a cube of points, every camera looking at the cube's centre, all
    points seen by all cameras, KITTI 00's pinhole (and its 0.54 m baseline when stereo). Pixel noise sigma (sigma=0:
    noise-free data, whitened with 1 px); a share `outliers` of the observations is replaced by a pixel offset
    uniform in +-50 px. The start perturbs every camera
    but the first two by noise_init = (m, rad, -) and every point by noise_init[2] m (Gaussian per axis).
    Returns dict(prob, truth, init, K, outlier mask).
~~~~

### `ba.read_bal`

~~~~text
read_bal(path)
    A BAL problem (bz2 text): header n_cams n_points n_obs, then (camera, point, x, y) per observation, then 9
    numbers per camera (Rodrigues r, t, f, k1, k2) and 3 per point. Returns the problem and its start state.
~~~~

### `ba.local_problem`

~~~~text
local_problem(kfT, X, ob, K, b, window=10, fix_gauge=True, lookback=40)
    The local bundle-adjustment problem of eq-ba-local, built from the current map: the last `window` keyframes
    (the Handbook's K1) and every point they see, plus, with fix_gauge, every other keyframe that sees one of those
    points (K2, held). With no K2 keyframe the oldest keyframe of the window is held. Without fix_gauge only the
    window's observations are used and nothing is held. Returns (prob, state, cams, pts, held, idx).
~~~~

### `ba.local_ba`

~~~~text
local_ba(kfT, X, ob, K, b, window=10, iters=10, k=2.0, fix_gauge=True, lookback=40)
    eq-ba-local: solve local_problem with a Huber kernel for `iters` LM iterations. Updates kfT (list of T_CW)
    and X (map points) in place, marks observations with a whitened error above the 95 % chi-square bound (2 or 3
    rows) as outliers, and returns (number of keyframes, points, observations, LM iterations, seconds).
~~~~

### `ba.stereo_vo_ba`

~~~~text
stereo_vo_ba(frames, K, b, window=10, iters=10, fix_gauge=True, rule=('ratio', 0.7), n=2000, n_local=30, max_depth=None, row_offset=None, log=None, snap=None)
    Chapter 10's stereo_vo with a local bundle adjustment after every keyframe (local_ba). Tracking, keyframes and
    the map are slamfoundry.vo's, unchanged; window=0 runs no adjustment and reproduces vo.stereo_vo. Each keyframe
    records its observations: the tracked map points and its new stereo points, with u_R where the stereo match
    exists and sigma = 1.2^level. Every frame is stored relative to the keyframe current when it was tracked, and the
    trajectory is put together at the end from the adjusted keyframes, as ORB-SLAM writes its frame trajectory.
    With snap=k, a copy of the map (keyframe poses, points, observations) as it stands before the adjustment at the
    k-th keyframe is returned in the statistics as "snap", for rebuilding that local problem.
    Returns T_WC (N, 4, 4) and statistics.
~~~~

## `slamfoundry.calib`

`slamfoundry/estimation/calib.py`

- Independent answer: `tests/test_calib.py`: simulations with exact truth, closed forms
- Real data: course chapter 21, EuRoC V2_01
- Held back: none

~~~~text
Camera-IMU calibration (chapter 21): the time offset t_d and the camera-to-body rotation R_BC estimated from gyro
and camera rotations, their information matrix (what the motion makes observable), the time-offset measurement model
of a pixel and its Jacobian, extrinsic errors injected into chapter 20's visual-inertial window, and a two-view
transfer residual to look at what an estimate leaves behind.

Conventions (chapters 01, 20; Li and Mourikis 2014, pdf p. 3):
- IMU time is the reference. An image stamped t was taken at IMU time t + t_d, so t_d > 0 means the camera stamps
  run early. Injecting an offset t_d therefore subtracts t_d from the true camera stamps.
- T_BC is the camera in the body (IMU) frame, R_WC = R_WB R_BC. The rotation estimate is R_BC = Exp(phi) R_BC0, a
  body-frame (left) perturbation of a starting value.
- A gyro sample is the rate at its own stamp; gyro_delta holds it over the interval centred on that stamp (midpoint
  rule), and simulate_rotation builds its truth the same way, so a noise-free simulation is reproduced exactly at any
  offset. slamfoundry.imu.strapdown, slamfoundry.preint and slamfoundry.vio use the same centred hold (since 2026-12-20).
~~~~

Constants: `init_from_vision = vio.init_from_vision`

Also here, from elsewhere in slamfoundry: `SolveReport` (optim.opt), `at_minimum` (optim.opt), `exp_so3` (core.lie_single), `hat` (core.lie_single), `hat_batch` (core.lie), `log_so3` (core.lie_single), `vee` (core.lie_single)

### `calib.log_batch`

~~~~text
log_batch(R)
~~~~

### `calib.gyro_delta`

~~~~text
gyro_delta(t_imu, gyro, ta, tb, bg)
    Body rotation from IMU time ta to tb (arrays of intervals), integrating (gyro - bg) with each sample held over
    the interval centred on its own stamp (edges halfway between samples; the first and last samples cover half an
    interval inside the record). A sample is the rate at its stamp, so this is the midpoint rule, O(dt^2); a forward
    hold over [t_k, t_k+1) lags the rotation by half a sample. Vectorised over intervals. eq-td-rot
~~~~

### `calib.rot_residuals`

~~~~text
rot_residuals(x, t_cam, R_WC, imu, R_BC0)
    r_k = Log(dR_gyro(t_k + td, t_k+1 + td)^T R_BC dR_C,k R_BC^T) for consecutive camera rotations, where
    x = (td, phi (3), bg (3)) and R_BC = Exp(phi) R_BC0. Returns (K - 1, 3). eq-td-rot
~~~~

### `calib.coarse_offset`

~~~~text
coarse_offset(t_cam, R_WC, imu, grid)
    Grid search for t_d on the frame-independent angular speed: |Log(dR_C)| per camera interval against the
    gyro's mean speed over the same interval shifted by t_d (needs no R_BC and no bias). Returns the grid value with
    the smallest mean squared difference, and the curve.
~~~~

### `calib.calibrate_rotation`

~~~~text
calibrate_rotation(t_cam, R_WC, imu, R_BC0, td0=0.0, bg0=None, iters=15, huber=1.5, fix_td=False)
    Gauss-Newton with a Huber weight on eq-td-rot for (td, phi, bg). t_cam (K,) camera stamps, R_WC (K, 3, 3)
    camera rotations from vision (any world frame), imu = (t, gyro, acc). Intervals whose shifted ends fall outside
    the IMU record are dropped. Returns a dict: td (s), R_BC, bg, cov (7 x 7, at the residual's own scale), info
    (J^T J / sigma^2), jtj (J^T J, for 1 rad of noise), sigma (robust residual level, rad), n (intervals), rms (rad),
    t_cam (the stamps kept) and report (a SolveReport: stop "step" or "max_iter"; status "singular" when the motion leaves an
    unknown open, and then cov is not to be read). A residual that is not finite raises.
~~~~

### `calib.marginal_info`

~~~~text
marginal_info(info, idx)
    Information left on the parameters idx after the others are eliminated (Schur complement): how well idx is
    determined when the rest are unknown too.
~~~~

### `calib.project_td`

~~~~text
project_td(K, R_WC, p_WC, w_C, v_W, X, td)
    Pixel of world point X in an image stamped t but taken at t + td, with the camera pose at t propagated to first
    order: R(t + td) = R Exp(w_C td), p(t + td) = p + v_W td (w_C the camera's angular rate in its own frame, v_W its
    velocity in the world). Returns z (2,) and dz/dtd (2,). eq-td-pixel, eq-td-jac
~~~~

### `calib.feature_velocity`

~~~~text
feature_velocity(z0, z1, dt)
    Qin and Shen's feature velocity on the image plane: (z1 - z0) / dt [@qin2018td, pdf p. 3, eq. 2].
~~~~

### `calib.perturb`

~~~~text
perturb(T_BC, axis, angle_deg=0.0, shift_m=0.0)
    T_BC with a rotation error of angle_deg about the unit body-frame axis (left) and a translation error of
    shift_m along the same axis.
~~~~

### `calib.shift_tracks`

~~~~text
shift_tracks(tracks, td)
    Inject a time offset: an image taken at IMU time t is stamped t - td.
~~~~

### `calib.run_vio`

~~~~text
run_vio(tracks, K, b, T_BC, imu, prior_sig)
    Chapter 20's tightly coupled window with the extrinsic T_BC it is given, started by init_from_vision.
    Returns keyframe times and States. ValueError for a T_BC that is turned round, by the test of vio.StereoInertial, once the body has turned
    enough to tell; a rotation that is its own inverse, and any other error of T_BC, is not found.
~~~~

### `calib.transfer_residual`

~~~~text
transfer_residual(tracks, K, b, T_BC, t_est, R_WB, p_WB, min_disp=3.0)
    For consecutive keyframes k, k+1 of tracks [(t, ids, z)] that the estimate covers: stereo points of k carried
    into k+1 with the estimated camera poses and compared with where k+1 saw them. Returns times (of k+1) and the
    median pixel error per pair: a residual that needs no landmark from the estimator.
~~~~

### `calib.simulate_rotation`

~~~~text
simulate_rotation(omega, duration, R_BC, td=0.0, imu_hz=200.0, cam_every=20, gyro_sd=0.0, cam_sd=0.0, bg=None, seed=0)
    Gyro and camera rotations for a body turning at omega(t) (body frame, rad/s), integrated with the centred hold
    of gyro_delta. Camera frames every cam_every IMU samples, stamped t_true - td. gyro_sd is the white noise per
    sample (rad/s), cam_sd the rotation noise per frame (rad). Returns imu = (t, gyro, acc=None), t_cam, R_WC.
~~~~

## `slamfoundry.filters`

`slamfoundry/estimation/filters.py`

- Independent answer: `tests/test_filters.py`: NumPy least squares, closed forms
- Real data: course chapter 04, EuRoC
- Held back: none

~~~~text
Recursive estimation (chapter 04): Kalman and information filters, the unscented transform, a particle filter's
resampling, NEES, and an error-state EKF for attitude from a gyroscope and an accelerometer.

Notation follows Barfoot [@barfoot2026state]: Q is process noise, R is measurement noise (Gao swaps the two letters).
Attitude: R_WB maps body to world; the error is local, R_true = R_est Exp(dtheta), as in Sola [@sola2017quaternion].
~~~~

Also here, from elsewhere in slamfoundry: `R_to_rotvec` (core.pose), `hat` (core.pose), `one_of` (core.types), `rotvec_to_R` (core.pose)

### `filters.kf_predict`

~~~~text
kf_predict(x, P, F, Q, u=None)
    eq-kf-predict: x = F x + u, P = F P F^T + Q.
~~~~

### `filters.kf_update`

~~~~text
kf_update(x, P, z, H, R, form='joseph')
    eq-kf-gain, eq-kf-update. form='joseph' (eq-joseph) or 'short' ((I - K H) P).
    Computes in the dtype of P, so float32 inputs show float32 round-off.
~~~~

### `filters.info_predict`

~~~~text
info_predict(eta, Y, F, Q)
    Prediction in information form (eta = P^-1 x, Y = P^-1). It needs two inverses: the information form pays
    on prediction what it saves on update.
~~~~

### `filters.info_update`

~~~~text
info_update(eta, Y, z, H, R)
    eq-info-update: Y += H^T R^-1 H, eta += H^T R^-1 z. Each measurement adds; nothing is inverted but R.
~~~~

### `filters.linear_chain`

~~~~text
linear_chain(K=100, seed=0)
    A constant-velocity chain in 1D: state (position, velocity), dt = 0.1 s, position measured at every step.
    Returns the model and a simulated run; used by the lab and by exercise.py so both see the same data.
~~~~

### `filters.batch_chain`

~~~~text
batch_chain(ch)
    The same chain as one weighted least-squares problem: stack the prior, motion and measurement residuals,
    each whitened by the Cholesky factor of its covariance. Returns (A, b) with the MAP estimate argmin |A x - b|.
~~~~

### `filters.sigma_points`

~~~~text
sigma_points(mu, P, kappa)
    2n + 1 points mu, mu +- sqrt(n + kappa) L_i with weights kappa/(n + kappa) and 1/(2(n + kappa)), L L^T = P.
~~~~

### `filters.ukf_update`

~~~~text
ukf_update(x, P, z, h, R, kappa=2.0)
    Gaussian update with the moments of h(x) from sigma points instead of a Jacobian (statistical linearisation).
~~~~

### `filters.ess`

~~~~text
ess(w)
    Effective sample size 1 / sum w_i^2 of normalised weights: N for equal weights, 1 when one particle has all.
~~~~

### `filters.systematic_resample`

~~~~text
systematic_resample(w, rng)
    Madow's systematic resampling (Barfoot, section 4.2.8): one uniform draw, M equally spaced pointers.
    Returns the indices of the chosen particles. A particle of weight w gets floor(M w) or ceil(M w) copies.
~~~~

### `filters.nees`

~~~~text
nees(e, P)
    Normalised estimation error squared e^T P^-1 e (Barfoot eq. 5.11). Works on stacks (..., n) and (..., n, n).
~~~~

### `filters.att_predict`

~~~~text
att_predict(R, bg, P, w_meas, dt, q)
    Integrate the gyro into the nominal attitude and propagate the error covariance (Sola eq. 270, attitude rows).
    q = (sigma_g per sample in rad/s, bias random walk density of gyro, of accelerometer).
~~~~

### `filters.att_update`

~~~~text
att_update(R, bg, ba, P, f_meas, sigma_f, g=9.81)
    Accelerometer as a gravity sensor: f = R^T (0, 0, g) + b_a + n (eq-gravity-meas). Returns the corrected nominal
    state, the covariance, and the normalised innovation squared.
~~~~

### `filters.flight_noise`

~~~~text
flight_noise(gyro, acc, fs, win=20)
    Noise levels for the attitude filter measured from the IMU alone (no ground truth), over a flight.
    High-pass part: each sample minus its 0.1 s (win samples) moving mean; this is rotor vibration.
    Low-frequency part of the gravity error: the 0.1 s mean of |f| about its own mean, and its 1/e correlation time
    tau. A correlated error of std s and time tau carries the information of white noise of std s sqrt(2 tau fs)
    per sample, so sigma_f = sqrt(vib^2 + s^2 2 tau fs) (eq-sigma-f). Returns sigma_g, sigma_f and the parts.
~~~~

### `filters.run_attitude`

~~~~text
run_attitude(t, gyro, acc, R0, bg0, P0, q, sigma_f, predict=att_predict, update=att_update)
    Run the error-state EKF over IMU samples; predict and update can be replaced (exercise.py does).
    Returns the attitude after each sample (N, 3, 3), the attitude covariance blocks (N, 3, 3) and the NIS (N,).
~~~~

### `filters.attitude_error`

~~~~text
attitude_error(R_est, R_true)
    dtheta with R_true = R_est Exp(dtheta), for stacks of rotations.
~~~~

## `slamfoundry.fusion`

`slamfoundry/estimation/fusion.py`

- Independent answer: `tests/test_fusion.py`: GTSAM, SciPy, circle geometry
- Real data: none: course chapter 23 takes KITTI 00's true poses and simulates wheels and GNSS
- Held back: none

~~~~text
Wheels, legs and GNSS (chapter 23): wheel and leg odometry, GNSS position factors in a GTSAM pose graph, the
closed-form error of a pose graph anchored by periodic fixes, and the rank test for gauge freedom.

Conventions: poses are 4x4 T_WB (slamfoundry.pose). Odometry noise is composed on the right, T_meas = T_rel Exp(xi), with
xi = (rotation, translation) in GTSAM's Pose3 order, so a BetweenFactorPose3 with the same sigmas is the exact model.
Time is counted in frames; q is a variance per frame, R a continuous measurement density (m^2 frame).
~~~~

Constants: `gtsam = _lazy_module('gtsam')`, `ROT_KNOWN = 1e-05`

Also here, from elsewhere in slamfoundry: `SolveReport` (optim.opt), `extent` (optim.opt)

### `fusion.diff_drive`

~~~~text
diff_drive(s_right, s_left, b, theta0=0.0)
    Planar poses (x, y, theta) from the travel of each wheel per step (m), track width b (m).
    eq-diff-drive: s = (s_R + s_L) / 2, dtheta = (s_R - s_L) / b; each step is an arc, so the position moves by the
    chord s sin(dtheta/2) / (dtheta/2) at the mean heading of the step.
~~~~

### `fusion.leg_body_velocity`

~~~~text
leg_body_velocity(omega, p_foot, J, qdot)
    eq-leg-velocity (SLAM Handbook eq. 12.21): base velocity in the base frame from one stance foot that does not
    slip. omega: base angular rate (gyro), p_foot: foot position in the base frame from forward kinematics,
    J: d p_foot / d q of that leg, qdot: its joint rates.
~~~~

### `fusion.odo_sigmas`

~~~~text
odo_sigmas(sig_t, sig_yaw)
    Pose3 sigmas (rx, ry, rz, tx, ty, tz) for KITTI's camera frame, where y is the vertical axis.
~~~~

### `fusion.noisy_odometry`

~~~~text
noisy_odometry(T, sig_t, sig_yaw, rng)
    Relative motions T_k^-1 T_k+1 of the ground truth, each composed with Exp(xi), xi ~ N(0, diag(0, sig_yaw^2, 0,
    sig_t^2 I3)): translation noise in every axis, heading noise about the vertical (camera y) axis only.
~~~~

### `fusion.gnss_fixes`

~~~~text
gnss_fixes(T, every, sigma, rng, gap=None)
    Fixes z = p + v, v ~ N(0, sigma^2 I3), at every `every`-th frame; none inside gap = (first, last + 1).
    Noise is drawn for every fix frame, gap or not, so a run with and without a gap sees the same numbers.
~~~~

### `fusion.dead_reckon`

~~~~text
dead_reckon(odo, T0)
    Chain the measured relative motions from T0. Returns (N, 4, 4).
~~~~

### `fusion.gnss_factor`

~~~~text
gnss_factor(key, z, sigma)
    eq-gnss-factor: a unary factor on the translation of one Pose3, residual t - z, isotropic sigma (m).
    It says nothing about orientation: its Jacobian with respect to the rotation part is zero.
~~~~

### `fusion.build_graph`

~~~~text
build_graph(odo, fixes, sigmas, sigma_g, T0=None, upto=None, extra=())
    Odometry chain plus GNSS fixes for poses 0..upto-1. T0: optional prior on pose 0 (sigma 1e-6), used only for
    the odometry-only graph; with fixes the graph needs no prior. extra: further factors (the tight-coupling ones).
    Initial values are dead reckoning from T0, or from the first fix with identity rotation. Returns (graph, values).
~~~~

### `fusion.solve`

~~~~text
solve(graph, values, max_iter=100, report=False)
    Levenberg-Marquardt with GTSAM's defaults; returns the poses as (N, 4, 4) in key order, and with report=True also a
    SolveReport. Its stop is read from GTSAM after the run: "max_iter", "damping" (lambda at its bound), "cost" (GTSAM's test on
    the fall of the error) or "not finite"; converged is None, because GTSAM's test is not opt.at_minimum.
~~~~

### `fusion.nullity`

~~~~text
nullity(graph, values)
    Dimension of the null space of the whitened Jacobian at `values`: the directions no factor can see.
    Rank by numpy.linalg.matrix_rank's default tolerance (largest singular value x max(M, N) x eps).
~~~~

### `fusion.tight_factor`

~~~~text
tight_factor(key, p_true, los, sigma_rho, rng, eps=1e-06)
    A linearised tight-coupling factor for pseudoranges to distant satellites with unit line-of-sight vectors los
    (m x 3) and an unknown receiver clock. Differencing against the first satellite removes the clock and leaves
    d = H p + n, H = -(u_s - u_0), Cov(n) = sigma^2 (I + 1 1^T). The factor is a GPSFactor on the weighted fix
    z = p_true + Lam^+ H^T Cov(n)^-1 n with information Lam = H^T Cov(n)^-1 H (rank m - 1, at most 3) plus eps I so that
    it can be factorised: eq-tight. With up to four satellites the weights cancel and z = p_true + H^+ n.
~~~~

### `fusion.rw_fix`

~~~~text
rw_fix(q, r, N)
    One axis, position random walk of variance q per frame, a fix of variance r every N frames (eq-rw-fix).
    Returns the steady-state filter variances before (Pm) and after (Pp) a fix, the smoother variance at a fix node,
    and the smoother variance averaged over the N frames of an interval (two-filter formula, eq-rw-smooth).
~~~~

### `fusion.smoother_gap`

~~~~text
smoother_gap(Pp, q, G, j)
    Smoother variance j frames into a gap of G frames between two fixes whose forward and backward filter
    variances are Pp (eq-gap-smooth).
~~~~

### `fusion.coloured_smoother`

~~~~text
coloured_smoother(q, r, N, tau, r_model=None)
    One axis, the smoother of rw_fix in the continuous limit, given fixes whose errors have variance r and the
    correlation exp(-|dk| / tau) over dk frames, while it assumes white fixes of variance r_model (default r). Returns
    (true error variance, variance the smoother reports): eq-coloured-smooth.
~~~~

### `fusion.rw_smooth`

~~~~text
rw_smooth(z, q, r, N, K)
    Batch smoother of a position random walk over K frames (increment variance q) from fixes z (n_fix, ...) of assumed
    variance r at frames 0, N, 2N, ...: the tridiagonal normal equations, solved as one banded system.
~~~~

### `fusion.lateral_steady`

~~~~text
lateral_steady(qc, Qa, R)
    Steady state of the lateral channel (y, u = v psi) with y' = u + w_y, u' = w_u, intensities qc and Qa, fixes of
    continuous density R (eq-are). Returns the filter covariance entries p11, p12, p22 and the smoother variance of y,
    p11/2 - p12^2/(2 p22) (eq-lat-smooth); with Qa = 0 the channel is the 1-state one, sqrt(qc R)/2.
~~~~

### `fusion.vertical_cross`

~~~~text
vertical_cross(v)
    J v = e_y x v: the horizontal displacement a small heading error about the vertical (camera y) produces.
~~~~

### `fusion.outage_variance`

~~~~text
outage_variance(p, f0, qc, sig_r, a1, lat, vbar)
    Expected squared 3D position error (m^2) of the real-time estimate at frames f0, f0+1, ... of an outage that
    starts after the fix at f0, along the true positions p (N x 3). eq-outage: along-track and vertical start at a1
    and grow by qc per frame; the lateral part starts at p11, the heading error (variance p22 / vbar^2, covariance
    p12 / vbar with the lateral error) and the heading noise injected at every later step move the position by
    psi J (p_j - p_{i+1}), the chord after the step, rotated by 90 degrees. lat: lateral_steady's dict.
~~~~

### `fusion.drift_variance`

~~~~text
drift_variance(p, qc, sig_r)
    Expected squared 3D position error of dead reckoning from an exact start (eq-drift-chord): 3 qc k from
    translation noise, plus sig_r^2 times the squared horizontal chords from every later step to frame k.
~~~~

## `slamfoundry.lio`

`slamfoundry/estimation/lio.py`

- Independent answer: `tests/test_lio.py`: LAPACK, brute force, textbook Kalman update
- Real data: course chapter 26, KITTI 00; `docs/known-issues.md`: `LIO` with an IMU on Hilti 2022 exp14
- Held back: `docs/native-kernels.md`: the kernel on KITTI 00 scans 1000 to 1149

~~~~text
LiDAR odometry and LiDAR-inertial estimation (chapter 26): constant-velocity de-skewing, a voxel local map,
scan-to-map point-to-plane registration, and the iterated Kalman update of FAST-LIO2.

Conventions as in registration.py: T_WS maps scan points into the world (map) frame, updates xi = (rho, phi) are
applied on the left, T <- (Exp(phi), rho) T. A relative motion T_delta = T_{k-1}^-1 T_k is the pose of scan k in the
frame of scan k-1.
~~~~

Constants: `PLANAR_GATE = 0.1`, `LINE_GATE = 0.05`, `FLOOR = 1e-06 * np.eye(6)`, `UNSEEN = np.diag([100.0] * 3 + [1.0] * 3)`

Also here, from elsewhere in slamfoundry: `Health` (core.types), `ImuCheck` (sensors.imu), `carry_covariance` (core.pose), `exp_se3` (core.lie_single), `exp_so3` (core.lie_single), `hat` (core.pose), `inv_T` (core.pose), `jr_so3` (core.lie_single), `log_se3` (core.lie_single), `log_so3` (core.lie_single), `njit` (core._lazy), `numba` (core._lazy), `odometry_covariance` (core.pose), `rigid_fault` (core.pose), `transform` (core.pose)

### `lio.deskew_cv`

~~~~text
deskew_cv(P, s, T_delta, alpha=1.0, s_ref=0.5)
    eq-deskew-cv: de-skew a sweep with the previous frame's motion T_delta, assuming the sweep lasts one frame
    interval. Over a fraction (s - s_ref) of the sweep the sensor moves by that fraction of the frame's twist, so the
    velocity is the translation and rotation vector of T_delta per sweep (KISS-ICP eqs. 2 to 4). alpha = -1 applies
    it in the wrong time direction.
~~~~

### `lio.skew`

~~~~text
skew(P, s, v, w, s_ref=0.5, period=0.1)
    The sensor model that eq-deskew inverts: a point p_ref (in the frame at s_ref) is measured at sweep fraction s
    from the pose (Exp(w tau), v tau), tau = (s - s_ref) period, as Exp(-w tau) (p_ref - v tau). Used to give real
    scans a known skew.
~~~~

### `lio.kitti_vertical_correction`

~~~~text
kitti_vertical_correction(P, deg=0.205)
    Raise every point's elevation by `deg` degrees: rotate it about the horizontal axis p x z. KISS-ICP's KITTI
    reader applies this to every scan (kiss_icp/datasets/kitti.py, _correct_kitti_scan, value 0.205 deg); the
    lab checks this function against it.
~~~~

### `lio.voxel_keys`

~~~~text
voxel_keys(P, size)
    One int64 for each point of P (N, 3), the same for two points exactly when they lie in one voxel of edge `size`. While every point is
    within 2^20 voxels of the origin on every axis, it holds the voxel's three indices, 21 bits each, and keys of two calls can be compared.
    Further out (map coordinates: a northing of 5000 km is 10^7 voxels of 0.5 m) it numbers the voxels within these points only.
~~~~

### `lio.keep_first_per_voxel`

~~~~text
keep_first_per_voxel(P, size, n=1, keys=None)
    The first n points (in array order) of every voxel, original coordinates kept (KISS-ICP, Sec. III-B).
~~~~

### `lio.keep_central_per_voxel`

~~~~text
keep_central_per_voxel(P, size)
    Indices, in array order, of one point per voxel of edge `size`: the one nearest the voxel's centre (of two equally near, the first). Which point
    it is does not hang on the order of the array, as keep_first_per_voxel's does.
~~~~

### `lio.LocalMap`

~~~~text
LocalMap(voxel=0.5, per_voxel=2, max_range=100.0, newest=False)
    Registered points in the world frame: at most `per_voxel` per voxel of edge `voxel`, the oldest kept, and only
    within `max_range` of the last sensor position. `tree` is a k-d tree over P, built when it is first asked for
    after an update (None before the first one). The compiled registration uses a voxel grid instead.

  .tree

  .add(Pw, origin)
~~~~

### `lio.plane_fit`

~~~~text
plane_fit(Q)
    Unit normals and centroids of k-point neighbourhoods Q (n, k, 3), by PCA: the eigenvector of the smallest
    eigenvalue of each covariance; and whether each passes eq-planar.
~~~~

### `lio.gm_weight`

~~~~text
gm_weight(r, c)
    eq-gm: Geman-McClure weight c^2 / (c^2 + r^2)^2 for iteratively reweighted least squares (unit at r = 0).
~~~~

### `lio.p2pl_weighted_step`

~~~~text
p2pl_weighted_step(P, N, C, w, o=np.zeros(3))
    eq-p2pl-w: weighted Gauss-Newton step for residuals r = n . (p - c). The update rotates about the point o
    (the sensor position), so the Jacobian rows are (n, (p - o) x n); with o = 0 this is chapter 24's eq-p2pl-jac.
    Apply the result with apply_about.
~~~~

### `lio.apply_about`

~~~~text
apply_about(xi, T)
    eq-update-about: T <- (Exp(phi), rho) applied about the sensor position t of T: R <- Exp(phi) R, t <- t + rho.
    A point p moves to Exp(phi) (p - t) + t + rho.
    R is projected back onto SO(3) (nearest rotation, by SVD): with the constant-velocity prediction
    T0 = T_k-1 (T_k-2^-1 T_k-1) and the transpose as inverse, a deviation from orthonormality roughly doubles every
    frame and, unprojected, reaches 1e-3 after about 35 frames (ledger.md, D3).
~~~~

### `lio.scan_to_map_step`

~~~~text
scan_to_map_step(P, lmap, max_dist, o, k=5, kernel=None)
    One iteration of scan-to-map registration, written for reading: P are the scan points moved into the world by
    the current guess, o the guessed sensor position. Match each point to the plane through its k nearest map points
    (all k within max_dist and passing eq-planar), weight the residuals by eq-gm, and return the Gauss-Newton update
    xi (to apply with apply_about) and the number of matches. scan_to_map runs the same arithmetic compiled.
~~~~

### `lio.scan_to_map`

~~~~text
scan_to_map(src, lmap, T0, max_dist=1.0, k=5, max_iter=50, tol=0.0001, kernel=None, keep=None)
    Register scan points src (sensor frame) to the local map from the guess T0 = T_WS: each point is matched to
    the plane through its k nearest map points, kept if all k lie within max_dist, and weighted by eq-gm with scale
    max_dist / 3. Returns T_WS and a dict: iterations, inliers, H (the Hessian), share (inliers over scan points) and
    stopped: "tol", "max_iter" (ordinary on real scans, a fifth to a third of them) or "too_few_pairs", where the matches
    cannot fix a pose and T_WS is T0 itself, share 0.
    keep: the projection that weak_directions gives, for the directions that the scan does not hold. Every step is then the least-squares step among those that are
    orthogonal to the weak directions in (rho, phi) about the sensor, a metre and a radian alike, so that the pose stays at T0 there (a constrained step, as in
    X-ICP, Tuna et al. 2024; the idea is Zhang, Kaess and Singh 2016). The H that is returned is zero along the weak directions: nothing there was measured.
~~~~

### `lio.weak_directions`

~~~~text
weak_directions(H, P, o, lmap, max_dist, least=10.0, part=0.04)
    What a registration does not hold. H: its Hessian for (rho, phi) as in scan_to_map; P: the scan's points in the world, o the sensor's position.
    Moving the pose along a direction moves every point that has neighbours in the map; H counts how much of this the planes see, in points.
    A direction is weak if they see less than `least` points' worth, or less than `part` of the matched points: noise tilts the normals, so that a corridor
    without an end seems to hold the way along it, with up to 2 % of its points at 2 cm of noise. At 5 cm it can be 7 %, and the corridor is taken for held. On
    KITTI 00 every direction has 10 % and 63 points or more. An end wall with less than `part` of the points is not used.
    lmap: a LocalMap, or anything else with the tree of the points, as a registration.Cloud.
    A turn that moves none of the points, about the line that they all lie on or about the sensor where they all are, is weak whatever H says.
    Returns the weak directions (k, 6), scaled to move the points by 1 m (rms) or to turn by 1 rad, whichever is less, and the projection (6, 6) of
    (rho, phi) onto the others.
~~~~

### `lio.registration_covariance`

~~~~text
registration_covariance(src, T, lmap, max_dist)
    Covariance (6, 6) of the pose (rho, phi), as scan_to_map updates it, from one registration of the scan points src (sensor frame) at T:
    sigma^2 (J^T W J)^-1 with the weights W of eq-gm and sigma^2 the variance that the weighted residuals show. None where fewer than 7 points match or
    the planes do not fix a pose. It takes the matches for independent and the map for exact. Both are not so, and between two halves of a scan the variance is
    some 2 times larger (KITTI 05, 06, 07). An error that every scan shares, as of the sensor's calibration, is not in it at all: see Odometry.COV_SCALE.
~~~~

### `lio.Odometry`

~~~~text
Odometry(voxel_src=1.5, voxel_merge=0.5, max_dist=1.0, first_max_dist=2.0, deskew=0.0, lmap=None, window=None, min_share=0.49, covariance=False, hold_weak=False, src_central=False)
    Scan-to-map LiDAR odometry: constant-velocity prediction, optional de-skew, registration, map update.
    window=1 turns it into scan-to-scan (the map holds only the previous scan).
    The prediction is the last motion that was measured. With the times of the scans it is scaled on SE(3) by the time since the scan before over the time that the motion
    took, so that scans that are missing do not slow it down; without them the scans are taken to be evenly spaced.
    The voxel sizes, m, are those of a street. In rooms take 0.25 for both, or too few points are left and the poses jitter.
    Three lists judge every scan. share: the matched fraction. weak: the directions of the pose that the scan does not hold (weak_directions), all six if
    it could not be registered; in a corridor the way along it. lost: whether share fell below min_share or anything is weak. A lost scan's pose is not to be
    trusted, or not along what is weak. A fourth list, slipped, is the part of lost that may have moved everything after it: the share is below min_share and has
    fallen by a fifth, or nothing matched. lidar_slam holds the odometry loosely there. jumped: the last pose is more than MAX_JUMP from the prediction. A registration can be
    wrong with a good share, and then its motion is often one that few sensors make; a fast hand makes it too, so this is a doubt that health() calls weak, and not lost. On two
    handheld recordings (Hilti 2022, exp14 and exp18) lost saw 33 of 85 wrong stretches and the two together 73, with 5 of 632 good scans in doubt. The limit was chosen on the
    first. It is not judged at the first motion of a map and after a scan that stayed out, where nothing good predicts the pose.
    hold_weak: along a weak direction the registration can follow the noise. With True such a scan is registered once more with steps along the other directions only
    (scan_to_map's keep), and the pose there is the prediction: right in a tunnel without an end, where nothing else is known. Off by default, because a direction
    with little support is not always unmeasured: with LOAM's planar points on KITTI 00, holding made the drift worse (docs/known-issues.md).
    When nothing could be registered, the pose is the prediction and the scan stays out of the map. A scan whose share is below min_share stays out too if it
    has fallen by a fifth since the last scan that went in, or lies a fifth below min(largest share in the map, min_share) (_trusted). The scan after
    one that stayed out is matched coarse to fine, and the step to it is not taken for the speed. When `patience` (3)
    such scans in a row have stayed out, the next one begins a new map and a new piece: all poses from there on may sit in the wrong place, however well
    they match each other. The old map is not mixed with the new one. It is taken up again, with its piece, if a scan matches it before any has matched
    the new one, and is dropped then.
    A map that nothing ever matched and that holds less than a scan of which nothing matches is thrown away and begins again with it: the first scan was
    blocked. A registration with more than 3 weak directions is not used: share 0, the pose is the prediction, and the scan stays out of the map.
    Until a scan with MIN_POINTS (6) registration points or more has come, step returns None and nothing is appended.
    The 0.49 lies between the scans of KITTI 00 (0.53 and more) and scans from elsewhere in the same city (0.48 and less) with the settings below; other
    sensors and settings need their own. Where no share reaches min_share from the start, the map begins anew once, and the shares are judged against one
    another from there on: every pose is still lost.
    Of the points in a voxel of voxel_src the registration takes the first in array order, or with src_central=True the one nearest the voxel's centre.
    KITTI's files run from the top beam down, so there the first is the highest beam's, and with it the rotation drifts more: on frames 2270 to
    4540 of KITTI 00, run from scan 2270, src_central=True lowers KITTI's translation error from 0.97 to 0.83 % (KISS-ICP: 0.78) and leaves the ATE.
    It also lets the share of a scan rise by some 2 points, that of a scan from elsewhere too: one of 150 reached 0.50, above min_share. Give
    step the times of the scans with it: over 16 drives, 15 of them with 10 or 30 % of the scans left out, the drift is then lower in all (0.48 to 0.51 against
    0.51 to 0.53 %) and fewer scans are lost (137 against 196), but without the times it finds its way after a gap less often. Only KITTI's HDL-64 was looked at.
    covariance=True: gather cov and step_cov for pose_covariance and twist; the poses do not change by it. A step's covariance is that of its
    registration (registration_covariance), a metre along a weak direction, UNSEEN where nothing was registered. It leaves out what all scans share,
    above all the calibration of the sensor, so COV_SCALE inflates it: on KITTI 00 (HDL-64, streets) the mean NEES per degree of freedom of the motion over 50 and 100
    scans against ORB-SLAM3 with two cameras is up to 32 (position) and 34 (rotation), an upper bound on the factor that is needed, because that
    trajectory has errors of its own. KITTI's poses are too coarse on these lengths to judge it. No other sensor was looked at.

  .health()
      types.Health of the last scan. The piece rises where the map begins anew: after `patience` scans that were refused, or where a map that nothing had
      matched is thrown away. What follows may sit in the wrong place. It falls back where the map that was set aside is taken up again.

  .step(P, s=None, src=None, t=None)
      P: one scan (N, 3) in the sensor frame; s: sweep fraction of each point (needed only to de-skew); src:
      registration points chosen elsewhere (LOAM-style features) instead of the voxel subsample. t: when the scan was
      taken, in any unit, since only ratios of differences are used; it has to be later than the one before. With t,
      s counts in intervals from the scan before to this one. A motion is scaled only between scans that both had a time.
      Returns the pose T_WS, or None while no scan has started a map (then health() says why and nothing is appended).

  .pose_covariance(k=-1)
      Covariance (6, 6) of pose k in the order and frames of nav_msgs/Odometry: position, then rotation about the axes of the odometry's frame. It
      holds what has gathered since the first pose and needs covariance=True. step_cov[k] is what scan k added, without COV_SCALE:
      pose.carry_covariance carries steps over any stretch.

  .twist(dt)
      (twist (6,), its covariance (6, 6)) over the last step, which took dt s: linear then angular velocity in the frame of the newest pose, from
      the two poses and from what the step added to the covariance. (None, None) before the second pose; it needs covariance=True.
~~~~

### `lio.ring_segments`

~~~~text
ring_segments(P)
    Index of the ring segment of every point of a KITTI scan: the files store each ring as one run of increasing
    azimuth, so a new segment starts wherever the azimuth wraps from +180 to -180 deg.
~~~~

### `lio.loam_curvature`

~~~~text
loam_curvature(P, half=5)
    eq-loam-c (Zhang and Singh 2014, eq. 1): c_i = |sum_{j in S} (X_i - X_j)| / (|S| |X_i|) over the `half`
    neighbours on each side along the same ring; NaN where S would leave the ring segment.
~~~~

### `lio.loam_planar`

~~~~text
loam_planar(P, n, sectors=4, half=5)
    About n planar points: the smallest-curvature points of each of `sectors` equal parts of every ring segment
    (LOAM, Sec. V-A: subregions, smallest c first). The occlusion and beam-parallel tests of LOAM are not applied.
~~~~

### `lio.imu_propagate`

~~~~text
imu_propagate(x, P, w_m, a_m, dt, Q, g)
    One IMU step of eq-lio-prop: the mean by eq-lio-kin (FAST-LIO2 eq. 2 without the extrinsic), the error-state
    covariance by F P F^T + G Q G^T. x = (R, p, v, bg, ba); Q (12, 12): per-step variances of gyro noise, accel
    noise (both sigma_d^2), gyro walk and accel walk.
~~~~

### `lio.boxplus`

~~~~text
boxplus(x, dx)
~~~~

### `lio.boxminus`

~~~~text
boxminus(x, y)
    x [-] y, the 15-vector dx with x = y [+] dx.
~~~~

### `lio.iekf_update`

~~~~text
iekf_update(x_pred, P_pred, residuals, max_iter=10, tol=1e-06)
    eq-iekf: the iterated update of FAST-LIO2 (Xu et al. 2022, eq. 14) for an error state on the right.
    residuals(x) returns z (m,), the Jacobian Hx (m, 15) of the residual with respect to dx at x, and the
    measurement variance R (scalar or (m,)). Each iteration solves the MAP problem eq-iekf-map linearised at x:
        K = (H^T R^-1 H + P^-1)^-1 H^T R^-1,  P = J^-1 P_pred J^-T,
        x <- x [+] (-K z - (I - K H) J^-1 (x [-] x_pred)).
    Returns x, the posterior covariance (I - K H) P, and the iteration count.
~~~~

### `lio.p2pl_rows`

~~~~text
p2pl_rows(Pw, Ps, R, lmap, max_dist, k=5)
    Point-to-plane residuals of scan points Ps (sensor frame; Pw = R Ps + p in the world) against the local map,
    and their Jacobian with respect to the error state (dtheta on the right, dp): d r / d dtheta = -n^T R [p_s]x,
    d r / d dp = n^T. Returns z, H (m, 15) and the Geman-McClure weights.
~~~~

### `lio.LIO`

~~~~text
LIO(g, Q, P0, v0=np.zeros(3), sigma=0.05, voxel_src=1.5, voxel_merge=0.5, max_dist=1.0, first_max_dist=2.0, lmap=None, min_share=0.49, T_IMU_LIDAR=None, imu_range=None, src_central=False, Q_dt=None)
    LiDAR-inertial odometry after FAST-LIO2: IMU propagation between scans (eq-lio-prop) and the iterated update
    eq-iekf against the same local map as Odometry. T_IMU_LIDAR maps the LiDAR's points into the IMU's frame; none means that the two are one.
    State, poses and map are the IMU's: the world is its frame at the first scan, gravity g is given there, and the LiDAR's pose is poses[k] @ T_IMU_LIDAR.
    A wrong one is not noticed. sigma: standard deviation of one point-to-plane residual (m).
    src_central: as in Odometry; no run with an IMU has judged it.
    share, weak, lost and slipped are Odometry's, and so is the judgement of what goes into the map and of when the map begins anew; the pose of a new
    piece is the filter's. A scan changes the state only along what it holds. Along what is weak, and in everything if fewer than six points match, the pose rests on the IMU and P
    grows as it should; there the state is good for as long as the IMU is (chapter 26, sec-lidar-lost).
    Q (12, 12): the variances of one IMU sample, gyro noise, accel noise, gyro walk, accel walk, for a sample held Q_dt s. None: Q is for the median dt
    of the first scan's samples, and stays so. A sample held longer or shorter gets less or more white noise and more or less walk, so that over T s both add
    up to the same whatever the rate.
    imu_range: (gyro in rad/s, acc in m/s^2), what the sensor can measure or, if that is less, what the vehicle can do. With it every sample is
    checked (sensors.imu.ImuCheck). At the end of the range and at a jump the last good sample is held on, and while an axis is stuck or out of range
    that sensor gets the noise ImuCheck.BLIND, so that the scans decide. imu_faults lists what was found, with the time since the first scan.
    Without it nothing is checked. An IMU made up without noise counts as stuck.

  .health()
      As of Odometry; lost when the last scan came without an IMU sample, and weak too when the IMU had a stuck axis or one out of range since the
      scan before (with imu_range only).

  .odometry()
      (covariance (6, 6) of the newest pose, twist (6,), its covariance (6, 6)) as nav_msgs/Odometry has them: the pose's in the world, the twist,
      linear then angular, in the IMU's frame. From P, the filter's own, which no real recording has judged. The twist is None before the second
      scan; its rate is the last IMU sample less the gyroscope's bias.

  .step(P, gyro=None, acc=None, dt=None)
      P: scan (N, 3) in the LiDAR's frame; gyro, acc (n, 3): IMU samples since the previous scan; dt: how long each is held, s, one number or
      n of them. They have to add up to the time between the scans. With no sample (n = 0) nothing says how the sensor moved, and no time is given to
      step from which a speed could predict it: the scan is not used, state and map stay, and health() says lost. Until a scan with MIN_POINTS
      registration points or more has come, no map is started: the IMU moves the state, None is returned and nothing is appended. An input that is not
      finite raises ValueError, and whatever raises leaves the filter and its map as they were.
~~~~

### `lio.synthetic_imu`

~~~~text
synthetic_imu(t, T_WB, n_sub, g, dens, rng)
    IMU samples a body following the poses T_WB (at times t) would measure: C2 splines through the poses (scipy
    CubicSpline on positions, RotationSpline on rotations), gyro = body rate, accel = R^T (a_W - g), plus chapter 18's
    noise model: white noise sigma / sqrt(dt) and bias random walks sigma * sqrt(dt), true biases starting at zero.
    n_sub samples per frame interval, at the start of each sub-interval. dens = (gyro, accel, gyro walk, accel walk)
    continuous densities. Returns sample times, gyro, accel (each (len(t) - 1, n_sub, ...)) and the true biases.
~~~~

## `slamfoundry.vio`

`slamfoundry/estimation/vio.py`

- Independent answer: `tests/test_vio.py`: GTSAM, finite differences, simulator truth; `tests/test_smooth.py` for `smooth`: simulator truth, rendered images, finite differences
- Real data: course chapter 20, EuRoC; `smooth`: five EuRoC flights; fisheye pairs: `docs/known-issues.md`, TUM-VI rooms 1 and 2
- Held back: `docs/msckf-diagnosis.md`: EuRoC V1_03, opened once (not `smooth`); `docs/known-issues.md`: a fisheye pair on TUM-VI rooms 3 to 6, tested once

~~~~text
Visual-inertial estimation (chapter 20): a simulator with exact truth, visual-inertial initialisation (gyro bias,
gravity, velocity, scale), a sliding-window optimiser with preintegrated IMU factors, stereo reprojection factors and
Schur marginalisation, an MSCKF with the landmark null-space projection and an optional first-estimates Jacobian (FEJ),
a loosely coupled EKF, a KLT stereo front end, the observability matrix of the linearised filter, and StereoInertial, which
joins rectification, front end, start and window into one object that takes one image pair at a time.

This file is the public module. What it holds is written in the files _vio_*.py beside it, one part each:
sim, imu, start, window, smooth, filter, tracker and live. Replacing a name here (vio.imu_between = mine) replaces it in the parts too.

Conventions (chapters 01, 03, 19):
- States are body (IMU) poses in a z-up world, R = R_WB, p = p_WB, v in the world frame; biases (b_g, b_a) as in
  slamfoundry.imu and slamfoundry.preint, g_W = (0, 0, -GRAVITY).
- The camera is a rectified stereo pair: T_BC is the left camera in the body frame, z = (u_L, v_L, u_R) in pixels,
  u_R = NaN when the point has no stereo match.
- Window: per keyframe the perturbation is (phi, p, v, b_g, b_a), 15 numbers, with R <- R Exp(phi) (right, as
  slamfoundry.lie and slamfoundry.preint) and the others additive.
- Filters (MSCKF, loose EKF): the error state is (theta, p, v, b_g, b_a) with R = Exp(theta) R_hat, a world-frame
  (left) attitude error, as Huang et al. 2014 choose it so that the propagation Jacobian is a transition matrix
  [@huang2014towards, pdf p. 4]. A clone holds (theta, p) of the body at an image time.
~~~~

Constants: `GW = np.array([0.0, 0.0, -GRAVITY])`, `BEHIND = 1000.0`, `START_SIG = (0.01,) * 3 + (0.001,) * 3 + (0.05,) * 3 + (0.005,) * 3 +...`

Also here, from elsewhere in slamfoundry: `GRAVITY` (sensors.imu), `Health` (core.types), `ImuCheck` (sensors.imu), `exp_so3` (core.lie_single), `hat` (core.lie_single), `inv_T` (core.pose), `jr_so3` (core.lie_single), `log_so3` (core.lie_single), `strapdown` (sensors.imu), `strapdown_step` (sensors.imu)

### `vio.Cam`

~~~~text
Cam
    is a NamedTuple
    fields: K: np.ndarray; b: float; T_BC: np.ndarray; sigma: float = 1.0
~~~~

### `vio.Noise`

~~~~text
Noise
    is a NamedTuple
    fields: g: float = 0.00016968; a: float = 0.002; bg: float = 1.9393e-05; ba: float = 0.003
    Continuous densities, by default those of an EuRoC sensor.yaml: white noise of the gyroscope and accelerometer, then the
    random walks of their biases. They were measured on a sensor at rest. In flight the accelerometer is noisier, and with
    these numbers the filter is overconfident: on V2_01, a = 2.0e-2 took its velocity NEES from 186 to 2.2 (3 is right) and
    the ATE from 174 to 46 mm (docs/msckf-diagnosis.md). Ten times is a round number, not a
    recommendation: check the consistency on your own data.
~~~~

### `vio.State`

~~~~text
State
    is a NamedTuple
    fields: R: np.ndarray; p: np.ndarray; v: np.ndarray; bg: np.ndarray; ba: np.ndarray
~~~~

### `vio.trajectory`

~~~~text
trajectory(t, kind='figure8')
    Analytic motion: world position, velocity, acceleration, R_WB = Rz(yaw) Ry(pitch) Rx(roll) and the body rate.
    'figure8' flies a 5 x 3 m figure eight at about 1 m/s with yaw turning 0.3 rad/s; 'const' moves at a constant
    0.5 m/s (zero acceleration) with the same rotation. The body rate is the closed form for ZYX Euler angles.
~~~~

### `vio.Sim`

~~~~text
Sim
    is a NamedTuple
    fields: t: np.ndarray; gyro: np.ndarray; acc: np.ndarray; R: np.ndarray; v: np.ndarray; p: np.ndarray; bg: np.ndarray; ba: np.ndarray; acc_w: np.ndarray; L: np.ndarray; frames: list; cam: Cam; dt: float
~~~~

### `vio.default_cam`

~~~~text
default_cam(sigma=1.0)
    EuRoC-like rectified stereo: 752 x 480, f = 460 px, 0.11 m baseline, camera looking along body x.
~~~~

### `vio.project`

~~~~text
project(cam, R, p, X)
    Stereo projection of world points X (m, 3) seen from body pose (R, p). Returns z (m, 3), the camera-frame
    points (m, 3) and their Jacobians: dz/dXc (m, 3, 3).
~~~~

### `vio.simulate`

~~~~text
simulate(duration=30.0, kind='figure8', imu_hz=200.0, cam_every=20, n_landmarks=800, noise=Noise(), sigma_px=1.0, bias=((0.01, -0.02, 0.015), (0.05, -0.04, 0.08)), walk=True, seed=0, max_depth=12.0)
    IMU and stereo camera with exact truth. The true IMU samples come from trajectory(); the true states are those
    samples integrated with slamfoundry.imu.strapdown (each sample held over the interval centred on its stamp, the
    scheme slamfoundry.preint and Filter use), so a noise-free run makes every IMU factor exactly zero at the truth. Landmarks lie on the walls, floor and ceiling of a 12 x 10 x 5 m room.
    Measured samples add the biases (a random walk at the noise densities when walk) and white noise; pixels add
    Gaussian noise sigma_px. noise=None and sigma_px=0 give noise-free data.
~~~~

### `vio.sim_state`

~~~~text
sim_state(sim, k)
~~~~

### `vio.gyro_bias`

~~~~text
gyro_bias(R_B, pims)
    Gyroscope bias from body rotations measured by vision (N, 3, 3) and the preintegrated rotations between them:
    minimise sum ||Log(dR_ij(b)^T R_i^T R_j)||^2 to first order, dR_ij(b) = dR_ij Exp(dR_dbg (b - b_bar))
    [@qin2018vinsmono, pdf p. 6]. Returns the bias (3,). Iterate (re-preintegrate) when the bias moved far.
~~~~

### `vio.align`

~~~~text
align(R_B, pc, pims, t_BC, g=None, s=None, refine=True, iters=4)
    Velocity, gravity and scale from an up-to-scale visual trajectory: body rotations R_B (N, 3, 3) and camera
    positions pc (N, 3), with the IMU preintegrated between consecutive keyframes (biases already estimated). With
    the body position p_i = s pc_i - R_i t_BC, the definitions of eq-preint-def are linear in the unknowns
    (v_0..v_{N-1}, g, s) (eq-align) [@qin2018vinsmono, pdf p. 7, eqs. 16 to 18]. g or s may be given (known).
    refine: with g unknown, re-solve with |g| = GRAVITY and a 2-parameter correction of its direction
    [@qin2018vinsmono, pdf p. 7]. Returns dict(s, g, v, sv, report): sv are the singular values of the column-scaled
    linear system, whose smallest one says how well the problem is determined; report is a SolveReport whose stop is "max_iter"
    where the correction ran its iters passes (there is no stopping test) and "step" where one linear solve was all. Its status is
    "singular" when the motion leaves an unknown open. Input that is not finite raises.
~~~~

### `vio.gravity_rotation`

~~~~text
gravity_rotation(g)
    Smallest rotation R with R g = (0, 0, -|g|): rotates a frame in which gravity is g into a z-up world.
~~~~

### `vio.init_from_vision`

~~~~text
init_from_vision(tracks, K, b, T_BC, imu, n_init=21)
    Chapter 20's initialisation (its validate.py, init_from_vision) on the first n_init keyframes: stereo-only
    window, gyro bias (eq-gyro-bias), then alignment with s = 1 (eq-align). Uses the T_BC it is given.
~~~~

### `vio.init_at_rest`

~~~~text
init_at_rest(tracks, K, imu)
    The state of a body that did not move during tracks, keyframes [(t, ids, z)] of klt_tracks over a second or so, or None if it did, or if that
    cannot be told. imu = (t, gyro, acc) must cover them. The mean of the gyro is then its bias, and the mean of the accelerometer points up.
    Of the accelerometer's bias only the part along gravity shows, as a length other than GRAVITY; the rest of it tilts the state, by 0.6 deg for
    0.1 m/s^2. Position and yaw are free and set to zero (the smallest turn that brings gravity down).

    The images decide whether the body moved: at least 15 tracks, half of them turned by less than 0.0025 rad per second of stretch since its
    first keyframe, half of the 0.005 rad/s to which the gyro's bias is wanted, and no more turn than that of the image about its
    centre, which moves the points near it too little to show. The IMU cannot decide alone: on EuRoC the accelerometer spreads
    by 1.5 m/s^2 before take-off, motors on, and by 0.4 in smooth flight at 0.4 m/s. It has to agree, though, because a view can stand still while
    the body moves: between the two halves of the stretch the gyro's mean may change by 0.01 rad/s and the accelerometer's by 0.34 m/s^2, twice 1 deg of
    gravity. A steady speed with a view that moves along is taken for rest.
    That images and IMU are both asked is also how OpenVINS starts (ov_init, StaticInitializer and InertialInitializer; GPL, read, not copied); its
    limits are 10 px and a spread of 1.5 m/s^2.
~~~~

### `vio.check_input`

~~~~text
check_input(frames, cam=None, imu=None)
    Look at the input of an estimator before it runs. IMU stamps spaced wider than the images raise, because the two
    clocks are not in the same unit, and so do stamps more than 1 s apart, which are not in seconds, and a NaN. What a robot seldom does but a wrong unit always does gives a warning: an accelerometer
    whose median is far from gravity, a gyro beyond the 35 rad/s that such sensors reach, a baseline over 2 m or under
    5 mm, or negative, as an inverted transform between the cameras makes it. An inverted extrinsic, or a clock that is late, cannot be seen here.
~~~~

### `vio.imu_steps`

~~~~text
imu_steps(t_imu, gyro, acc, t0, t1)
    The IMU between two stamps as steps (w0, a0, w1, a1, dt) that add up to exactly t1 - t0: the samples in between, and
    at a stamp that falls between two samples their linear interpolation (outside the log, its nearest sample). On the
    samples it is the samples themselves. A camera without hardware sync always needs this. eq-imu-steps
~~~~

### `vio.imu_between`

~~~~text
imu_between(t_imu, gyro, acc, t0, t1, bg, ba, noise, dt=None)
    Preintegrate the IMU from t0 to t1 (slamfoundry.preint, eq-preint; each sample held over the interval centred on its
    stamp), with covariance at the noise densities. dt defaults to the median sample spacing. If both stamps are
    samples and none is missing between them, those samples are used as they are. Otherwise the log is interpolated linearly
    at round((t1 - t0) / dt) equal steps from t0 to t1: the integral of the noise keeps its variance to first order, because
    the interpolation weights of each sample add up to one.
~~~~

### `vio.imu_residual`

~~~~text
imu_residual(Ri, vi, pi, Rj, vj, pj, pim, bg, ba)
    slamfoundry.preint.residual (eq-residual), batched with _exp and _log: (r_phi, r_v, r_p).
~~~~

### `vio.Window`

~~~~text
Window(cam, noise=Noise(), n_win=10, imu=True, huber=1.5, iters=4, min_disp=3.0, fej=None)
    Fixed-lag smoother over the last n_win keyframes (eq-window-cost): preintegrated IMU factors and bias random
    walks between consecutive keyframes, stereo reprojection factors with a Huber kernel to world landmarks, and a
    Gaussian prior left by marginalisation. Landmarks are eliminated with the Schur complement in every solve; when
    the window is full, the oldest keyframe and the landmarks it sees are marginalised into the prior (eq-schur-marg).
    imu=False gives a stereo-only window (visual odometry) on the same code. Only the images tie its keyframes to each
    other, so it marginalises only the landmarks that the newest keyframe no longer sees, and drops what the oldest keyframe
    saw of the others, which stay (see marginalize). Its global pose is a choice, not a measurement: the start's prior on
    (phi, p) is held on whichever keyframe is the oldest, and covariance() is relative to that, not to the start.

    fej: a keyframe that the prior touches keeps the point where its Jacobians are taken, the state it had when it entered
    the prior (first estimates), and landmarks are eliminated without a ridge. Without it every
    marginalisation is linearised elsewhere, and the prior gains information along global position and yaw that no
    measurement gives: 211 to 529 times that of a wide start in 20 s of simulated flight, against 1.0003 at most
    with it (tests/test_first_estimates.py). optimize must use the first estimates too: when it settled where the
    gradient of the present Jacobians is zero, the prior, which has that of the first ones, pushed the window away at every
    marginalisation, and stereo only went from 158 to 218 mm on V2_01 and from 206 to 395 mm on V2_02.
    None, the default, is on with an IMU and off without one, where six runs on each of five flights do not show which is
    better (tools/window_flights.py). fej=False is the window as it was before 28 December 2026.

    report is the SolveReport of the last optimize: it runs iters iterations without a stopping test, so stop is "max_iter" on a
    good day and converged is None; "damping" or "singular" when eight dampings of one iteration gave nothing.

  .add(t, ids, z, pim=None, x_guess=None)
      Add a keyframe at time t with tracks ids (m,) observed at z (m, 3); pim is the preintegration from the
      previous keyframe (None for the first or with imu=False). x_guess: initial state (default: IMU prediction,
      or the previous pose).

  .set_prior(sig)
      Prior on the first keyframe: sig = 15 standard deviations (phi, p, v, b_g, b_a). Fixes the gauge.

  .optimize()
      Levenberg-Marquardt on the window with the landmarks eliminated by the Schur complement (eq-ba-schur). The
      damping goes on the landmarks too: with it on the states alone, one landmark whose full step overshoots makes
      every try fail, and the whole window stays where it is (tools/window_fej.py).

  .marginalize()
      Marginalise the oldest keyframe and the landmarks it sees (eq-schur-marg): build the normal equations of
      every factor touching them at the current estimate (the old prior, the first IMU and bias factors, all
      observations of those landmarks), eliminate them with the Schur complement, and keep the result as the new
      prior over the remaining keyframes, linearised here (with fej: at their first estimates). Every observation of those landmarks is now inside the
      prior, so they leave the window with all their observations: keeping a continuing track's observations as
      factors would count them twice, once in the prior and once as factors, and make the window over-confident
      (tests/test_vio.py). A track that continues starts a new landmark from the next keyframe that sees it.

      With imu=False that cuts the window in two: the next keyframes share no landmark with the older ones, and the prior's hold on
      them goes with the last old one (on V2_01 at rest, information on the global pose from 2e3 to 8e-9 at keyframe 20, the same in
      60-digit arithmetic). So only the landmarks the newest keyframe no longer sees are marginalised; what the oldest keyframe saw of
      the others is dropped, and they stay in the window (Leutenegger et al. 2015, partial marginalisation). Then _anchored.

  .covariance(k=-1)
      Covariance (15, 15) of the error of keyframe k of the window, by default the newest, given everything the window
      has seen: the inverse of the reduced normal equations. Order (phi, p, v, b_g, b_a), with R_true = R Exp(phi) and the
      rest true minus estimate. The Huber weights count as they stand (tools/window_nees.py says what that does). With
      imu=False only phi and p mean anything.

  .joint_covariance()
      Covariance (30, 30) of the errors of the two newest keyframes, the older first, each as in covariance. It needs two keyframes. With the compiled
      kernel where there is one: the same to 1e-8 of the deviations on a window of EuRoC V2_01, in 2 ms instead of 30.

  .flush()
      The keyframes still in the window, appended to the output at the end of a run.
~~~~

### `vio.run_window`

~~~~text
run_window(frames, cam, x0, imu=None, noise=Noise(), n_win=10, prior_sig=None, iters=4, log=None, fej=None)
    Run the window over frames [(t, track ids, z)]; imu = (t, gyro, acc) or None for stereo-only. x0 is the state
    at the first keyframe, fej as in Window. Returns times (K,) and States per keyframe (the estimate when the keyframe left the
    window, a fixed-lag smoother's output).
~~~~

### `vio.smooth`

~~~~text
smooth(frames, cam, states, imu, noise=Noise(), prior_sig=None, images=None, max_iter=100)
    Adjust a whole run at once. Returns times (K,), States (K,), the points {track id: (3,)} that fit, and a SolveReport.

    frames: [(t, track ids, z (m, 3))] as for run_window, t in seconds on the IMU's clock, z = (u_L, v_L, u_R) in px of the rectified left image, u_R NaN
    without a stereo match. A track id is one point for as long as it is tracked, and must not be used for another one later.
    states: the State of every keyframe (body in a z-up world), as run_window returns them; they are the start, and the first one is held with the
    standard deviations prior_sig, 15 numbers for (phi, p, v, b_g, b_a) in rad, m, m/s, rad/s, m/s^2 (default: those of run_window). A point that
    does not fit these states is dropped before the first solve, so states that are off by more than about two pixels lose points, and far off, all.
    imu: (t, gyro (n, 3) in rad/s, acc (n, 3) in m/s^2), as for run_window. The states returned are in the frame of states[0].
    images: images(k) returns the rectified left image (uint8) of frames[k], or None where there is none; it is asked for even k only, and may be asked
    again. With it, points that the tracker lost more than 2 s before are looked for again and the run is adjusted a second time (_find says how).
    None: no search, and images in which nothing is found give the same result.
    max_iter: the most accepted steps of one solve. One core does the solving. The cost grows faster than the length: V2_02 (117 s, 1174 keyframes) takes
    under a minute and about 0.7 GB, MH_01 (184 s, 1841 keyframes) a few minutes and about 2 GB.

    A point is placed from its stereo matches of 3 px of disparity or more; a track without one is left out. Points that do not fit (median error of
    the left pixel above 2.45 sigma, or behind the camera) are dropped before the solve, after 5 steps, and after each solve until a round drops at
    most one point in 1000, in at most 8 rounds. report is that of the last solve (converged says whether it arrived), with dropped (points per round, of
    the last adjustment), settled (False if the eighth round still dropped many) and found (observations that the search added).
    ValueError: fewer than two keyframes, a state missing or not finite, no imu, no point that can be placed, and what imu_between raises for the IMU.

        times, states = vio.run_window(frames, cam, x0, imu)
        times, states, points, report = vio.smooth(frames, cam, states, imu, images=lambda k: left[k])
~~~~

### `vio.triangulate`

~~~~text
triangulate(cam, Rs, ps, z, X0, iters=8)
    Gauss-Newton for one landmark seen from body poses (Rs, ps) at z (m, 3) (mono rows where u_R is NaN). A step that
    makes the squared pixel error larger is halved until it does not. Without that, a rough depth from one small disparity
    sent up to 4 of 1000 tracks kilometres away or onto the camera (docs/msckf-diagnosis.md).
~~~~

### `vio.nullspace_project`

~~~~text
nullspace_project(Hx, Hf, r)
    Project a feature's stacked residual onto the left null space of Hf (eq-nullspace): Q2^T r and Q2^T Hx, with
    Q2 the last rows - 3 columns of the full QR factor of Hf [@mourikis2007msckf, pdf p. 4, eq. 23].
~~~~

### `vio.Filter`

~~~~text
Filter(x0, P0, noise=Noise(), cam=None, n_clones=10, fej=True, record=False, chi2_p=0.95)
    Error-state EKF over the IMU state (theta, p, v, b_g, b_a) and n_clones body-pose clones (theta, p). With fej,
    the propagation Jacobian uses the first estimates of position and velocity, and every measurement Jacobian of a
    clone uses the clone's first estimate (eq-fej) [@huang2010observability, pdf p. 2; @huang2014towards, pdf p. 4].
    Without it the filter gains information along global position and yaw that no measurement gives: 1028 to 1632
    times that of a wide start in 20 s of simulated flight, against 1.0000 with it (tests/test_first_estimates.py).
    record=True keeps the propagation Jacobians and measurement blocks for the observability matrix.

  .propagate_interval(w0, a0, w1, a1, dt)
      From the stamp of IMU sample (w0, a0) to the next one's (w1, a1), dt later: each sample held over the
      interval centred on its stamp, as slamfoundry.imu.strapdown and slamfoundry.preint hold it. One step of the filter (and
      of the observability records): the interval's Jacobian is the product of the two halves'.

  .propagate(w_m, a_m, dt, to_stamp=False)
      One sample held for dt (eq-filter-prop). Mean: the strapdown step, with the specific force rotated by R at
      the start; to_stamp: the sample's stamp is at the end of dt, so the rotation comes first and the specific
      force is rotated by R there. Covariance: P <- Phi P Phi^T + Q. Returns Phi (15 x 15).

  .update_pose(R_m, p_m, sig_th, sig_p)
      Loose coupling: a pose from visual odometry as a direct measurement of (theta, p).

  .update_position(p_m, sig_p, arm=None)
      A position fix: p_m (3,) in the world frame in metres, with standard deviation sig_p, one number or (3,). arm (3,): where the
      antenna or prism that was measured sits in the body frame, m; None is the body origin. Left out, an arm of l metres is an error of up to l
      that turns with the body. For GNSS convert to the map first (fusion). The fix enters without a gate, so an outlier goes straight into the state.

  .clone(frame)

  .camera(frame, ids, z, keep_meas=False)
      An image: clone, add observations, update with every track that ended or would lose its oldest clone,
      then drop the oldest clone when there are more than n_clones.

  .state()
~~~~

### `vio.run_msckf`

~~~~text
run_msckf(frames, cam, x0, P0, imu, noise=Noise(), n_clones=10, fej=True, record_until=None)
    MSCKF over frames [(t, ids, z)] with imu = (t, gyro, acc). Returns times, States and the 6 x 6 (theta, p)
    covariance at every frame, and the filter (with its records when record_until, in seconds, is given). filter.gate has
    the tracks offered and used at every image. A right filter uses about chi2_p of them (87 % on EuRoC V2_01); below
    half it warns, because the state is then wrong by more than P says and the poses rest on the IMU.
    fej as in Filter.
~~~~

### `vio.run_loose`

~~~~text
run_loose(poses, x0, P0, imu, noise=Noise(), sig_th=0.01, sig_p=0.02, cov=False)
    Loosely coupled EKF: IMU propagation, updated by visual-odometry body poses [(t, R, p)] in the same world. Returns
    times and States; with cov=True also the 6 x 6 (theta, p) covariance at every pose, as run_msckf does. The filter takes
    the errors of the poses as independent. Those of visual odometry are not, so the covariance is then too small.
~~~~

### `vio.obs_matrix`

~~~~text
obs_matrix(Phis, meas)
    Observability matrix M = [H_k Phi(k, 0)] of the IMU state at step 0 and the features (eq-obs-matrix)
    [@carlone2026handbook, pdf p. 340, eq. 11.50]. Phis: propagation Jacobians per IMU step (15 x 15); meas: per
    feature (id, X, [(imu step k, H_theta, H_p, H_f)]). Columns: 15 IMU-state columns, then 3 per feature.
~~~~

### `vio.null_basis`

~~~~text
null_basis(R0, p0, v0, feats)
    The four unobservable directions of the linearised VIO at a state (eq-nullspace-vio): three global
    translations and the rotation about gravity, in the filter's error order, with 3 rows per feature
    [@huang2014towards, pdf p. 3, eq. 21; @carlone2026handbook, pdf p. 340, eq. 11.51].
~~~~

### `vio.truth_records`

~~~~text
truth_records(sim, meas)
    Propagation Jacobians and measurement blocks of the same features evaluated at the true states, for the
    ideal observability matrix.
~~~~

### `vio.match_exposure`

~~~~text
match_exposure(I, J, pts, fb_thr=1.0, lk=None)
    Image J (uint8) brought to the brightness of I, for a second camera or a later frame with another exposure. Lucas-Kanade assumes equal
    brightness: an image 2 % darker already moves a quarter of the matches by more than 0.1 px, one half as bright loses nearly all.
    The mean and spread of the whole images give a first correction and first matches at pts (n, 1, 2); the patches around these, which
    show the same scene points, give the gain and offset that are used. One gain for the image: vignetting is not covered.
~~~~

### `vio.StereoTracker`

~~~~text
StereoTracker(row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, equal_exposure=True)
    The tracker of klt_tracks, one image pair at a time; klt_tracks says what it does and what the settings mean.

  .at_keyframe
      Whether the next image will be a keyframe, the only ones whose right image is used.

  .card()
      The CUDA kernel if it was asked for and does this tracker's work: not another Lucas-Kanade, nor
      equal_exposure=False, since match_exposure needs arrays. With None the pairs that differ are matched on the processor.

  .step(t, L, Rr)
      The next rectified pair (uint8), taken at t. Returns the keyframe (t, ids, z (m, 3)), or None between keyframes, where Rr may be None. L is
      kept until the next call and must not be written to.
~~~~

### `vio.klt_tracks`

~~~~text
klt_tracks(frames, row_offset, n_max=150, min_dist=25, every=2, fb_thr=1.0, log=None, equal_exposure=True)
    Feature tracks over rectified stereo frames [(t, left, right)] (uint8): Shi-Tomasi corners kept min_dist
    apart, tracked frame to frame with pyramidal Lucas-Kanade and a forward-backward check, a fundamental-matrix
    RANSAC between keyframes, and a stereo match by Lucas-Kanade from left to right whose row differs from
    row_offset (vo.stereo_row_offset measures it) by less than 1.5 px. Every `every`-th frame is a keyframe. Returns [(t, ids, z (m, 3))], u_R NaN
    where the stereo match failed. equal_exposure=False corrects the brightness before every match, in time and from left to right
    (match_exposure): use it when the cameras set their exposure separately or change it quickly. equal_exposure=None corrects only a pair whose mean or
    spread differs by more than 5 %, as StereoInertial does. StereoTracker does the same one pair at a time.
~~~~

### `vio.LiveState`

~~~~text
LiveState
    is a State
    A State with two marks from StereoInertial. lost: nothing was tracked for 0.5 s, so it is the IMU's alone, and off by metres after 10 s.
    piece: 0 from the first start, one more after every new one. Positions and yaws of two pieces have no known relation. _replace drops the marks.
~~~~

### `vio.StereoInertial`

~~~~text
StereoInertial(calibration, noise=Noise(), x0=None, prior_sig=START_SIG, every=2, equal_exposure=None, fej=True, imu_range=None, covariance=False, keep=False)
    Stereo-inertial odometry beside the sensors: give it every IMU sample and every image pair in the order of their stamps, and images returns
    the newest state. It joins what this module has (chapter 20): rectification, row offset, StereoTracker, a start, and Window.

        est = vio.StereoInertial(io.kalibr.cameras("camchain-imucam.yaml"), vio.Noise(**io.kalibr.imu("imu.yaml").noise))
        est.imu(t, gyro, acc)                 # s, rad/s, m/s^2, in the axes of the IMU
        x = est.images(t, left, right)        # a State, or None before the start

    calibration: {"cam0": the left, "cam1": the right io.kalibr.Camera}, as io.kalibr.cameras reads or camera.euroc_cameras; both lenses radtan,
    or both equidistant (vo.stereo_rectify says what is kept of a fisheye view). cam0 needs T_BC, cam1 T_CC0. Stamps are seconds; t_d of cam0 is
    added to the images' (t_imu = t_cam + t_d), and all times in here are the IMU's.

    images returns the state (body in a z-up world) at the time of the image. At a keyframe, every `every`-th image, it is the newest in the window;
    in between the IMU carries that one on. The same keyframe gets better while it is in the window: `window.out` holds (t, State) of those that have
    left it, which is what run_window returns, `window.flush()` adds the rest at the end, and `window.covariance()` is that of the newest.

    The pair's row offset (vo.stereo_row_offset) is measured on the first pair with a match. If that one has fewer than 80 matches that agree (dark,
    blurred, a bare wall), the measurement goes on over the following keyframes and there is no start until it rests on enough; the keyframes that
    waited are then given the stereo matches that the final offset allows.

    The start is looked for at every keyframe. If the body was at rest for the last second, init_at_rest gives it. If not, and there are 21 keyframes
    with at least 15 tracks each, init_from_vision gives it from the motion. The keyframes since then go into the window at once, so
    that one image takes as long as 5 others after a rest and 20 after a motion. The origin of the world is the first place of the body after a rest,
    of the left camera after a motion; the yaw is arbitrary. x0, the State at the first image pair with a stereo match, skips the search. The first
    estimate waits for 50 IMU samples in any case, which give their spacing.

    ValueError, and the image or sample is not used: stamps that do not increase, an image before the first IMU sample or one that the IMU has not
    reached yet, more than half of the IMU missing between two keyframes, an image of another size or type than calibrated, a NaN. The next good one
    goes on. A shorter gap in the IMU is bridged by interpolation with a RuntimeWarning; check_input's warnings come at the start. ValueError also for a
    T_CC0 that puts the second camera on the left, at construction, and for a T_BC that is turned round, once the body has turned enough to tell;
    states returned before that are wrong.

    Lost tracks: a keyframe sees when it shares 15 tracks, as many as a start needs, with the one before. When none did for 0.5 s, the states that
    images returns are marked `lost`. After 5 s, or at once if the IMU had a gap in that time, the window is given up and the start is looked for again:
    images returns None until there is one, and then the states of a new piece, with their number in `piece`, in a world of its own: where it lies relative to the earlier ones is not known.
    `window` is then a new one that goes on with the same `out`, in which the last 5 s of the old piece are the IMU's alone; `pieces` holds the
    time of the first keyframe of each, `ends` the last time that a piece given up saw something. A RuntimeWarning says both.
    Only the number of tracks is looked at: a view that moves with the body, or tracks on noise, is not noticed.

    The IMU's samples are checked as they come (sensors.imu.ImuCheck): imu_faults lists what was found, with the time and the reason, and a
    RuntimeWarning says it; for a gap the warning is the one above. The sample that shows a jump or a reading at the end of the range is left
    out, and the IMU is interpolated there. Only that first one: a step that stays is used from the next sample on. While an axis is stuck or
    stays at the end of its range, that sensor is given the noise ImuCheck.BLIND, as large as a motion it may hide, and the images decide; both sensors
    are given it between the two keyframes around a gap, if these share the tracks to decide with. imu_range: (gyro in rad/s, acc in m/s^2), the full
    scale of the sensor from its data sheet or settings; without it, range is not checked.

    equal_exposure: as in klt_tracks. None corrects the brightness of a pair of images only where it differs by more than 5 %.
    fej: as in Window. Mono-inertial use is untested, and an image without a right one is not taken.
    keep: keep what smooth needs, of the newest piece: the tracks of every keyframe, the left image of every second one and every IMU sample. At the
    size of EuRoC (752 x 480) that is about 190 kB per keyframe, 1.9 MB per second of flight at 10 keyframes per second, and nothing is given up before a
    new piece. smooth itself takes about 1 GB more while it runs on 1174 keyframes, and several on longer flights (vio.smooth says). The states are the same bit for bit with and without keep.
    covariance: keep what odometry gives. It costs one more solve of the window's normal equations at every keyframe.
    COV_SCALE: what odometry multiplies the variances of position and rotation by. The window takes its matches for independent and they are not, so its
    own covariance is far too small. On EuRoC V1_01, V2_01 and MH_03 the mean NEES per degree of freedom of the motion over 50 and 100 frames goes up to
    280 (position) and 240 (rotation), where 1 is meant: sigmas 17 and 15 times too small. These are upper bounds, measured against references whose own
    errors on those lengths are too large to say how much lower the truth is.

  .imu(t, gyro, acc)
      One IMU sample at t (s): gyro (3,) in rad/s and acc (3,) in m/s^2, the specific force, +9.8 upwards at rest.

  .images(t, left, right)
      One image pair, uint8 as the cameras gave it, taken at t (s) on the camera's clock. Returns the State at t, or None before the start.

  .smooth()
      The newest piece adjusted at once, with old points found again: vio.smooth on what keep=True has kept. Returns times (K,) and States (K,) of its
      keyframes, the points {track id: (3,)} and the SolveReport, in the world of the states that images returned, the first keyframe held near its
      state. None before the second keyframe of the start. Nothing of the estimator changes, so it may be asked at any time; it takes much longer than a keyframe (vio.smooth says
      how long). ValueError without keep=True.

  .odometry()
      (covariance (6, 6) of the pose that images last returned, twist (6,), its covariance (6, 6)) as nav_msgs/Odometry has them: the pose's in the
      world, the twist, linear then angular, in the IMU's frame. None before the start and without covariance=True. The pose's covariance has gathered
      since the start of the piece; between keyframes it and the twist's are carried through the IMU. The variances are multiplied by COV_SCALE, which
      was found for the pose: nothing here has judged the twist's.

  .health()
      types.Health of the last images. weak: too few tracks since a keyframe less than LOST s ago, or a stuck or saturated axis of the IMU since the
      keyframe before the last. Before the start, and after a piece was given up, there is no pose, and the piece is the one to come.
~~~~

### `vio.exercise_feature`

~~~~text
exercise_feature(d)
    One recorded feature track as (Hx, Hf, r): Hx has 6 columns per observing clone (theta, p), r is a fixed
    test vector sin(1), sin(2), ... so that the exercise needs no random numbers.
~~~~

### `vio.exercise_pims`

~~~~text
exercise_pims(d)
    Preintegrated (dR, dv, dp, dt) of the exercise's initialisation window, as Preint tuples without Jacobians.
~~~~

## `slamfoundry.dynamic`

`slamfoundry/mapping/dynamic.py`

- Independent answer: `tests/test_dynamic.py`: OpenCV, TUM's associate.py, closed forms
- Real data: course chapter 29, TUM fr3
- Held back: none

~~~~text
Dynamic scenes (chapter 29): a reader for the TUM RGB-D benchmark, RGB-D odometry built from chapter 10's tracker,
rejection of moving points by motion consistency or by person masks, and two-session change detection on occupancy maps.

Conventions are chapter 10's (slamfoundry.vo): poses are stored as T_WC, PnP works on T_CW, camera x right, y down, z
forward, pixels (u, v) = (column, row). Depth images are in metres after dividing by DEPTH_SCALE. The TUM ground truth
is the pose of the RGB optical frame in the motion-capture frame (Sturm et al. 2012, pdf p. 6), so it is T_WC as read.
Nothing here reads ground truth except the reader itself.

ponytail: the TUM reader belongs in slamfoundry.datasets; it lives here because chapters may not edit existing modules.
~~~~

Constants: `cv2 = _lazy_module('cv2')`, `K_FR3 = np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0,...`, `DEPTH_SCALE = 5000.0`, `DEPTH_C = 0.0028`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose), `one_of` (core.types), `quat_to_R` (core.pose)

### `dynamic.tum_dir`

~~~~text
tum_dir(seq)
    $SLAM_EXTRA/tum/rgbd_dataset_freiburg3_<seq>/rgbd_dataset_freiburg3_<seq>, as the .tgz extracts.
~~~~

### `dynamic.tum_list`

~~~~text
tum_list(path)
    A TUM text file: '#' lines are comments, the first column a time in seconds. Returns times (N,) and the other
    columns as a list of string lists.
~~~~

### `dynamic.tum_associate`

~~~~text
tum_associate(t1, t2, max_dt=0.02, offset=0.0)
    associate.py's rule from the TUM benchmark tools: every pair with |t1 - (t2 + offset)| < max_dt is a candidate;
    candidates are taken greedily from the smallest difference, each time used once. Returns index arrays (i1, i2)
    sorted by t1. Differs from slamfoundry.eval.associate, which pairs each estimate with its nearest reference.
~~~~

### `dynamic.tum_poses`

~~~~text
tum_poses(rows)
    Rows 'tx ty tz qx qy qz qw' (TUM order, scalar last) to T_WC (N, 4, 4).
~~~~

### `dynamic.tum_sequence`

~~~~text
tum_sequence(seq, max_dt=0.02)
    The frames of a fr3 sequence: colour images paired with depth images by tum_associate, and the ground truth.
    Returns a dict with t (colour times), rgb and depth (file paths), t_gt and T_gt (T_WC of the colour camera's
    optical centre in the motion-capture frame, from groundtruth.txt). Checks that every listed file exists.
~~~~

### `dynamic.tum_frame`

~~~~text
tum_frame(S, k)
    Frame k of tum_sequence S: grey image (uint8), colour image (H, W, 3 uint8, RGB) and depth in metres (0 = none).
~~~~

### `dynamic.depth_at`

~~~~text
depth_at(depth, pts, z_min=0.1, z_max=4.0)
    Depth (m) at keypoints (N, 2), nearest pixel; NaN where there is no reading or it lies outside [z_min, z_max].
    Sturm et al. give the depth noise as about 1 cm at 2 m and 5 cm at 4 m (pdf p. 5), hence the 4 m cap.
~~~~

### `dynamic.at`

~~~~text
at(mask, pts)
    Value of a boolean image at keypoints (N, 2), nearest pixel.
~~~~

### `dynamic.chi2_threshold`

~~~~text
chi2_threshold(alpha, dof=2)
    The value a chi-square variable with dof degrees of freedom exceeds with probability alpha. For dof = 2 the
    tail is exp(-x/2), so the threshold is -2 ln(alpha): 5.99 at 0.05, 9.21 at 0.01. # eq-dyn-chi2
~~~~

### `dynamic.mc_residual`

~~~~text
mc_residual(u0, z0, u1, T10, K)
    eq-dyn-pred: pixel u0 (N, 2) of frame 0 at depth z0 (N,) moved by the ego-motion T10 (frame 0 into frame 1,
    X1 = R X0 + t) and projected into frame 1. Returns the residual u1 - u_pred (N, 2) and d u_pred / d z0 (N, 2),
    the direction a depth error moves the prediction.
~~~~

### `dynamic.mc_test`

~~~~text
mc_test(u0, z0, s0, u1, s1, T10, K, alpha=0.01)
    eq-dyn-d2: the squared Mahalanobis norm of the motion-consistency residual under the static hypothesis,
    Sigma = (s0^2 + s1^2) I + sigma_z^2 j j^T with s the keypoint's pixel sigma (1.2^level for ORB), sigma_z =
    DEPTH_C z0^2 and j = d u_pred / d z0. Returns d2 (N,) and the mask of points consistent with the ego-motion
    (d2 <= chi2_threshold(alpha, 2)).
~~~~

### `dynamic.epipolar_test`

~~~~text
epipolar_test(u0, s0, u1, s1, T10, K, alpha=0.01)
    The monocular alternative (DS-SLAM's check, Yu et al. 2018, eq. 3): distance of u1 from the epipolar line of
    u0 under T10, squared and divided by s0^2 + s1^2, against chi2 with one degree of freedom. Blind to motion
    along the line. Returns d2 and the consistent mask.
~~~~

### `dynamic.match_frames`

~~~~text
match_frames(p0, d0, p1, d1, radius=60.0)
    Frame-to-frame matches for the test: each keypoint of frame 1 against the frame-0 keypoints within radius
    pixels of its own position (vo.match, Hamming <= 64, ratio 0.9). The gate is on raw image motion, not on the
    ego-motion, so a moving point is not dropped before it is tested. Returns index arrays (i0, i1).
~~~~

### `dynamic.rgbd_vo`

~~~~text
rgbd_vo(frames, K, n=1000, n_local=30, rule=('ratio', 0.7), reject=None, alpha=0.01, n_flags=2, seed=0, log=None)
    RGB-D odometry over an iterable of (grey uint8, depth in m, person mask (bool image) or None): chapter 10's
    stereo_vo with the depth image in place of stereo matching. The first frame is the origin and starts the map; every
    later frame is tracked against the local map (vo.track: PnP in RANSAC, then Gauss-Newton with a Huber kernel); a
    keyframe adds the keypoints no map point claimed that have a depth reading. A frame that cannot be tracked takes
    the constant-velocity prediction and is counted as lost. seed sets OpenCV's RANSAC generator.

    reject: None trusts every point (the static-scene method).
      'mask'  keypoints inside the mask are dropped before tracking and never mapped
      'mc'    motion consistency: the frame is tracked, its keypoints matched to the previous frame's are tested
              against that ego-motion (mc_test at alpha); flagged keypoints are left out of a second tracking pass and
              never mapped, and a map point matched by a flagged keypoint in n_flags frames leaves the map
    Returns T_WC (N, 4, 4) and statistics: per-frame inlier counts, keyframe and lost flags, the pixels of each frame's
    tracking inliers ('inl_px'), the tested pairs of each frame ('tests': u0, z0, s0, u1, s1, d2, ok; 'mc' only), the
    number of map points removed, and every map point with the frame and pixel that created it.
~~~~

### `dynamic.person_masks`

~~~~text
person_masks(S, cache=None, device=None)
    Person masks (N, 480, 640) bool for every frame of tum_sequence S, from torchvision's DeepLabV3-ResNet101
    trained on the COCO subset with the 20 Pascal VOC classes (class 15 is person), run at the image's own size.
    Cached as packed bits in cache (a .npz path) because the network is the slow part. The weights must already be
    in torch's cache; nothing is downloaded.
~~~~

### `dynamic.grow`

~~~~text
grow(mask, px)
    A boolean image dilated (px > 0) or eroded (px < 0) by |px| pixels with a square element.
~~~~

### `dynamic.depth_cloud`

~~~~text
depth_cloud(depth, K, step=6, z_max=4.0, keep=None)
    Points (N, 3) in the camera frame from every step-th pixel with a valid depth, optionally only where keep.
~~~~

### `dynamic.session_map`

~~~~text
session_map(clouds, poses, v)
    slamfoundry.maps occupancy map of one session from camera-frame clouds and T_WC poses.
~~~~

### `dynamic.difference`

~~~~text
difference(A, B, l_free=0.0)
    Volumetric differencing of two sessions' occupancy maps (Handbook pdf pp. 453-454): for every voxel occupied in
    either, its state in the other. Returns keys of: 'persistent' occupied in both, 'appeared' occupied in B and
    seen free in A, 'disappeared' occupied in A and seen free in B, 'unconfirmed_A' and 'unconfirmed_B' occupied in
    one and not seen free in the other: never observed (absence of evidence, not evidence of absence), or free by
    less than l_free. l_free = 0 takes one crossing beam as evidence of absence; -1.2 asks for three (3 x L_FREE).
~~~~

## `slamfoundry.grid`

`slamfoundry/mapping/grid.py`

- Independent answer: `tests/test_grid.py`: GTSAM, brute force, synthetic scenes
- Real data: course chapter 25, KITTI 00
- Held back: `docs/native-kernels.md`: the kernel on scans not used before

~~~~text
2D LiDAR SLAM pieces (chapter 25): horizontal scans cut from a spinning 3D LiDAR, a dense log-odds occupancy grid,
and correlative scan matching [@olson2009correlative] with a two-level search whose coarse level is a true upper bound.

A 2D pose is (x, y, theta). se2(x, y, theta) maps scan coordinates into the map: p_M = R(theta) p_S + (x, y).
Grid cell (i, j) covers [x0 + i r, x0 + (i + 1) r) x [y0 + j r, y0 + (j + 1) r); its index is floor((p - origin) / r).
The occupancy update reuses chapter 28's beam traversal (maps.scan_update) in the plane z = 0, and its constants.
~~~~

Also here, from elsewhere in slamfoundry: `one_of` (core.types)

### `grid.ring_index`

~~~~text
ring_index(X, min_gap=500)
    Ring of every point of a KITTI Velodyne scan. The file stores one laser after another; each laser's revolution
    starts near azimuth 0 (straight ahead) and turns counter-clockwise, so the azimuth wraps from +180 to -180 deg in the
    middle of every ring. Unwrap the azimuth, then a ring is one full turn from the first point. A wrap counts only if
    it comes min_gap points after the previous one (jitter at +-180 deg can fall twice in a row).
~~~~

### `grid.ring_elevations`

~~~~text
ring_elevations(X, ring, r_far=20.0)
    Elevation of each ring in degrees: the median over its returns beyond r_far, where the few-centimetre vertical
    offset of each laser no longer shifts the apparent angle; all returns when fewer than 50 are that far.
~~~~

### `grid.scan_2d`

~~~~text
scan_2d(X, el_band=(-0.75, 0.75), r_band=(3.0, 80.0))
    A 2D scan: the returns of the rings whose elevation lies in el_band (deg), within r_band (m) of the sensor in
    the horizontal plane, projected onto the sensor's x-y plane. Returns (n, 2) points and the rings used.
~~~~

### `grid.thin`

~~~~text
thin(P, cell, rule='centroid')
    One point per occupied cell of size `cell`, to bound the cost of matching: the centroid of the cell's points,
    which does not depend on the order of the points. rule="first" keeps the first point met instead; on KITTI, whose
    rings sweep counter-clockwise, that is always the clockwise-most point of the cell, and it biases the heading
    (chapter 25 measures by how much).
~~~~

### `grid.se2`

~~~~text
se2(x, y, th)
~~~~

### `grid.se2_params`

~~~~text
se2_params(T)
~~~~

### `grid.to_2d`

~~~~text
to_2d(T4)
    (N, 4, 4) poses in a frame with z up to (N, 3) planar poses (x, y, yaw): the projection used as the 2D truth.
~~~~

### `grid.to_4x4`

~~~~text
to_4x4(xyt)
    (N, 3) planar poses to (N, 4, 4) with z = 0, so chapter 02's scoring functions apply unchanged.
~~~~

### `grid.transform`

~~~~text
transform(xyt, P)
~~~~

### `grid.compose`

~~~~text
compose(a, b)
    a (+) b for planar poses: se2(a) @ se2(b).
~~~~

### `grid.between`

~~~~text
between(a, b)
    a^-1 (+) b: pose b seen from pose a.
~~~~

### `grid.wrap`

~~~~text
wrap(a)
~~~~

### `grid.logodds`

~~~~text
logodds(p)
~~~~

### `grid.prob`

~~~~text
prob(l)
    eq-recover: the inverse of the log-odds, p = 1 - 1 / (1 + exp(l)) = 1 / (1 + exp(-l)).
~~~~

### `grid.Grid`

~~~~text
Grid(xmin, ymin, xmax, ymax, res, l_occ=maps.L_OCC, l_free=maps.L_FREE, l_min=maps.L_MIN, l_max=maps.L_MAX)
    Dense log-odds grid over a fixed box, cell size res (m). l = 0 is unknown (p = 0.5).

  .cells(pose, P)
      (hit, free) cell indices (each (k, 2)) of one scan P (n, 2) taken from pose (x, y, theta): the beam
      traversal and the one-update-per-cell rule of chapter 28, in the plane z = 0. Cells off the grid are dropped.

  .integrate(pose, P)
      eq-logodds-2d with the inverse sensor model eq-ism: l <- clamp(l + l_occ) where a beam ended,
      clamp(l + l_free) where it passed. Each cell appears once per scan, so plain indexing is enough.

  .occupied_keys()
      Packed keys (chapter 28's maps.pack, z = 0) of the cells that read occupied, for maps.iou.

  .occupied_xy()

  .save(path)
      The map as ROS's map server reads it: path (.yaml) and an image of the same name (.pgm), black occupied (l > 0), nearly white
      free (l < 0), grey unknown. The rows of the image run from the largest y down. How sure a cell is does not survive.
~~~~

### `grid.build`

~~~~text
build(poses, scans, box, res, **kw)
    Grid from planar poses (N, 3) and scans (list of (n, 2) in the scan frame).
~~~~

### `grid.Table`

~~~~text
Table(ref, res, sigma, d_max, box, pad=2)
    Olson's rasterised lookup table: the log-likelihood of a return at each cell, -min(d, d_max)^2 / (2 sigma^2)
    for d the distance to the nearest reference point (eq-table). Cells within `pad` of the edge stay at the floor, so
    indices clipped to the table read the floor.

  .index(Q)
~~~~

### `grid.bound_table`

~~~~text
bound_table(L, f, aligned=False)
    eq-bound: the coarse table for blocks of f x f translations. M[c] = max of L over the f x f box of cells that
    starts at c (Hess et al. eq. 17), so a block's coarse score bounds every score inside it. aligned=True instead
    gives each cell the maximum of the fixed f x f block it belongs to (a lower-resolution grid, as Olson describes
    it); that is not a bound for points that do not sit at the start of their block.
~~~~

### `grid.angle_step`

~~~~text
angle_step(res, d_max)
    eq-dtheta: the rotation that moves a point at range d_max by one cell (Hess et al. eq. 7).
~~~~

### `grid.correlate`

~~~~text
correlate(table, P, x0, win_xy, win_th, dth, coarse=None, aligned=False, keep_surface=False)
    Correlative scan matching (eq-csm-score): the pose in the window around x0 = (x, y, theta) that maximises the
    sum of table log-likelihoods of the scan points P (n, 2). Translations step by one table cell, rotations by dth.
    coarse=None: every pose is scored (brute force, 2D slices). coarse=f: Olson's two-level search, scoring f x f blocks
    of translations with the bound table first and opening blocks in order of their bound until the bound falls below
    the best full score (exact when the bound holds). Returns (pose, score, info).
~~~~

### `grid.local_surface`

~~~~text
local_surface(table, P, pose, dth, k=3)
    Scores on the (2k+1)^3 lattice around a lattice pose, axes (theta, x, y).
~~~~

### `grid.olson_covariance`

~~~~text
olson_covariance(S, res, dth)
    eq-olson-cov: Sigma = K / s - u u^T / s^2 over the sampled poses, each weighted by exp(score - max), with poses
    as offsets (x, y, theta) from the centre of the surface. Returns (mean offset, covariance).
~~~~

### `grid.laplace_fit`

~~~~text
laplace_fit(S, res, dth, k=1)
    eq-laplace: a quadratic fitted by least squares to the scores of the (2k+1)^3 lattice around the peak,
    score ~ c + g^T d - d^T H d / 2 in d = (x, y, theta). Returns the stationary point (the sub-cell refinement) and
    H^-1, the covariance of the Gaussian with this log-density. None when the fit is not concave.
~~~~

### `grid.match`

~~~~text
match(ref, P, x0, res=0.1, sigma=0.2, d_max=0.6, win_xy=2.0, win_th=np.radians(6.0), dth=None, coarse=8, refine=True)
    Match scan P (its own frame) against reference points ref (the frame of x0's origin), from the guess x0:
    table, two-level search, then sub-cell refinement and covariance from the score surface (eq-laplace).
    Returns pose, covariance (or None), and the search info.
~~~~

### `grid.cov_tangent`

~~~~text
cov_tangent(rel, cov)
    Covariance of a match in (x, y, theta), translation perturbed in the reference frame, converted to GTSAM's Pose2
    tangent, where the perturbation is applied on the right, T Exp(d): to first order d_xy = R(theta)^T dt (eq-cov-right).
~~~~

### `grid.pose_graph`

~~~~text
pose_graph(x0, edges, prior_sigma=1e-06, huber=None)
    Optimise planar poses with GTSAM. x0 (N, 3) initial poses; edges: list of (i, j, rel, cov, robust) with rel the
    pose of j seen from i and cov its covariance in (x, y, theta) as returned by match. Pose 0 is held by a tight
    prior. robust=True edges get a Huber kernel of width `huber` (whitened units). Returns (N, 3).
~~~~

## `slamfoundry.maps`

`slamfoundry/mapping/maps.py`

- Independent answer: `tests/test_maps.py`: Open3D, brute-force sampling
- Real data: course chapter 28, KITTI 00
- Held back: `docs/native-kernels.md`: the kernel on scans not used before

~~~~text
Voxel occupancy maps and map comparison (chapter 28).

A voxel is addressed by its integer index ijk = floor(p / v) for a point p and voxel size v, the same rule as Open3D's
VoxelGrid with a grid-aligned origin. Indices are packed into one int64 key (21 bits per axis), so a map is two sorted
arrays: keys and log-odds values. Voxels never observed are not stored; they are unknown.

The update follows OctoMap [@hornung2013octomap]: a beam endpoint adds L_OCC to its voxel, every voxel the beam
crosses adds L_FREE, the result is clamped to [L_MIN, L_MAX], and within one scan a voxel hit by any beam is not
also updated as free.
~~~~

Constants: `L_OCC = 0.85`, `L_FREE = -0.4`, `L_MIN = -2.0`, `L_MAX = 3.5`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose)

### `maps.pack`

~~~~text
pack(ijk)
    (N, 3) integer voxel indices to int64 keys. An index needs 21 bits: one outside [-2^20, 2^20) would share the key of another voxel, so it
    raises ValueError, as the kernels do. NaN and infinite indices are among them.
~~~~

### `maps.unpack`

~~~~text
unpack(keys)
~~~~

### `maps.voxel_keys`

~~~~text
voxel_keys(points, v)
~~~~

### `maps.centres`

~~~~text
centres(keys, v)
~~~~

### `maps.traverse`

~~~~text
traverse(origin, ends, v)
    Keys of every voxel that the segments from origin to each end pass through, the end voxel excluded
    (eq-dda, Amanatides and Woo's traversal). Keys repeat across rays. All rays advance together: one numpy step
    per voxel boundary crossed, so the loop runs as many times as the longest ray has crossings.
~~~~

### `maps.scan_update`

~~~~text
scan_update(origin, points, v)
    One scan's evidence: (hit keys, free keys), each unique, disjoint. One beam is cast per hit voxel, to the first
    point that fell in it; a voxel hit in this scan is not also marked free (OctoMap, pdf p. 10).
~~~~

### `maps.OccupancyMap`

~~~~text
OccupancyMap(v)
    Sparse voxel map: sorted int64 keys and float32 log-odds. Unknown voxels are absent (log-odds 0, p = 0.5).

  .integrate(hit, free)
      eq-logodds: l <- clamp(l + L_OCC) for hit voxels, clamp(l + L_FREE) for crossed voxels.

  .occupied()

  .free()

  .state(keys)
      +1 occupied, -1 free, 0 unknown, for each key.
~~~~

### `maps.build`

~~~~text
build(poses, scans, v, min_range=0.0, max_range=np.inf)
    Occupancy map from sensor poses T_MS (N, 4, 4) and scans in the sensor frame (list of (n, 3)): for each scan,
    OccupancyMap.integrate(*scan_update(...)) of its points within the range.
~~~~

### `maps.iou`

~~~~text
iou(a, b)
    Intersection over union of two key sets.
~~~~

### `maps.chamfer`

~~~~text
chamfer(A, B)
    Mean of the two one-sided mean nearest-neighbour distances between point sets A and B, the average of
    accuracy and completeness. Returns (chamfer, A->B mean, B->A mean).
~~~~

### `maps.octree_nodes`

~~~~text
octree_nodes(keys, l, depth=16)
    Inner and leaf node counts of an OctoMap-style octree holding these voxels, after pruning every node whose
    eight children are leaves with equal log-odds (a clamped free or occupied block). Unknown space has no nodes.
    Memory is then n_inner * 80 B + n_leaf * 16 B on a 64-bit machine (Hornung et al. 2013, eq. 8 and pdf p. 8).
~~~~

### `maps.sensor_poses`

~~~~text
sensor_poses(T_cam, T_cam_velo, T_ref=None)
    KITTI camera poses T_0i (N, 4, 4) to Velodyne poses in the map frame M, the Velodyne frame of T_ref
    (default: the first pose): T_MV = (T_ref T_cv)^-1 T_0i T_cv. M has z up because the Velodyne does.
~~~~

### `maps.perturb_heading`

~~~~text
perturb_heading(T, sigma, rng)
    Dead reckoning as in chapter 00: chain the true relative motions, each with a heading error drawn from
    N(0, sigma^2) radians about the KITTI camera y axis (vertical). Starts at T[0].
~~~~

## `slamfoundry.semantic`

`slamfoundry/mapping/semantic.py`

- Independent answer: `tests/test_semantic.py`: scikit-learn, SciPy, brute-force Bayes
- Real data: course chapter 30, KITTI 00 with SemanticKITTI labels
- Held back: none

~~~~text
Semantic voxel maps (chapter 30): a camera network's labels carried onto LiDAR points, fused per voxel across
frames, scored against SemanticKITTI point labels, and clustered into a small scene graph.

The course scores five classes that both label sets can express (see CLASSES). The network is torchvision's
DeepLabV3-ResNet101 with the COCO_WITH_VOC_LABELS_V1 weights: trained on a subset of COCO restricted to the 20
Pascal VOC categories plus background. It has no road, building or vegetation class, so everything that is not a
VOC object is "background" to it, and to this chapter.
~~~~

Constants: `CLASSES = ['background', 'car', 'other-vehicle', 'two-wheeler', 'pe...`, `K = len(CLASSES)`, `VOC = ['__background__', 'aeroplane', 'bicycle', 'bird', 'boat'...`, `VOC_TO_COURSE = np.array([_VOC_MAP.get(c, 0) for c in VOC])`, `SK_IDS = [0, 1, 10, 11, 13, 15, 16, 18, 20, 30, 31, 32, 40, 44, 48...`, `SK_TO_COURSE = np.zeros(260, int)`, `LABELS_URL = 'http://www.semantic-kitti.org/assets/data_odometry_label...`

Also here, from elsewhere in slamfoundry: `pack` (mapping.maps), `unpack` (mapping.maps)

### `semantic.fetch_semantickitti`

~~~~text
fetch_semantickitti(seq, dest, url=LABELS_URL)
    Download only sequence `seq`'s label files from the SemanticKITTI archive (CC BY-NC-SA, no registration)
    into dest/sequences/<seq>/labels/. The archive's members for one sequence are contiguous, so one range request
    covers them. Returns the number of files written.
~~~~

### `semantic.read_labels`

~~~~text
read_labels(path, n_points)
    A SemanticKITTI .label file: one uint32 per Velodyne point, semantic id in the lower 16 bits, instance id
    (consistent over the sequence) in the upper 16. The size must be exactly 4 bytes per point of the scan.
~~~~

### `semantic.project`

~~~~text
project(P, T_cam_velo, X, w, h, z_min=1.0)
    Velodyne points X (N, 3) into the rectified image whose 3x4 projection matrix is P: x = P T_cam0_velo X, the
    chapter-01 calibration (P2 for the left colour camera). Returns integer pixels (M, 2) and the indices of the M
    points that are in front of the camera by z_min and inside the image.
~~~~

### `semantic.Segmenter`

~~~~text
Segmenter(device=None)
    DeepLabV3-ResNet101, COCO_WITH_VOC_LABELS_V1, with the preprocessing its weights document (resize to 520 px,
    ImageNet normalisation). Returns class probabilities per pixel at the image's own size, summed into the course's
    classes: (K, H, W) float32.
~~~~

### `semantic.fuse_logprob`

~~~~text
fuse_logprob(vox, logp, n_vox)
    Per-voxel sum of log-probabilities (eq-fuse-logprob): (n_vox, K).
    Argmax: the label if views are independent, softmax = likelihood.
    They are not independent: for a confidence, divide each row by its
    number of views before the softmax (sec-semantic-calibration).
~~~~

### `semantic.fuse_counts`

~~~~text
fuse_counts(vox, labels, n_vox, k=K)
    Label counts per voxel (eq-fuse-count): (n_vox, k). Argmax: the
    posterior mode under symmetric confusion (ties: lower index).
~~~~

### `semantic.symmetric_posterior`

~~~~text
symmetric_posterior(counts, a)
    Posterior over the voxel's class with a flat prior when each observation is right with probability a and
    otherwise uniformly one of the other K - 1 classes (eq-symmetric). Returns (n_vox, K) probabilities.
~~~~

### `semantic.view_rank`

~~~~text
view_rank(vox, frame)
    For each observation, the rank of its frame among the distinct frames that observed its voxel (0 = first).
    Keeping rank < k fuses each voxel's first k views.
~~~~

### `semantic.confusion`

~~~~text
confusion(true, pred, k=K)
    Rows: true class, columns: predicted class. Observations with true < 0 are not scored.
~~~~

### `semantic.class_accuracy`

~~~~text
class_accuracy(C)
    Per-class accuracy (recall): the fraction of a class's points given that class. NaN for an absent class.
~~~~

### `semantic.class_iou`

~~~~text
class_iou(C)
~~~~

### `semantic.voxel_oracle`

~~~~text
voxel_oracle(vox, true, n_vox, k=K)
    The best any per-voxel label can do: each voxel takes the majority of its points' true labels. Returns that
    label per voxel; points with true < 0 do not vote.
~~~~

### `semantic.components`

~~~~text
components(keys)
    Connected components of a set of voxels (packed keys) under 26-connectivity. Returns a label per key.
~~~~

### `semantic.scene_graph`

~~~~text
scene_graph(obj_keys, v, traj, place_spacing=10.0, link_radius=15.0, min_voxels=10)
    A two-layer graph: object nodes from connected clusters of voxels of one class (clusters smaller than
    min_voxels dropped), place nodes sampled every place_spacing metres along the trajectory (traj: (N, 3) positions
    in the map frame), place-place edges between consecutive places, and an object-place edge from each object to
    its nearest place when that is within link_radius. Returns a dict of arrays.
~~~~

## `slamfoundry.tsdf`

`slamfoundry/mapping/tsdf.py`

- Independent answer: `tests/test_tsdf.py`: distances from formulas, Open3D's PLY reader
- Real data: `docs/native-kernels.md`: TUM fr3 and KITTI 00
- Held back: `docs/native-kernels.md`: the CUDA kernel against Open3D on TUM walking_halfsphere

~~~~text
Truncated signed distance maps: posed depth images and LiDAR scans in, distances, gradients and a triangle mesh out.

A voxel stores a distance in metres, positive in free space and negative behind the surface, and a weight. The voxel ijk
is the one of slamfoundry.maps, floor(p / v), and its value belongs to its centre. Voxels are kept in blocks of 8 x 8 x 8,
and only blocks that the truncation band of a measurement touched exist. Poses are T_WC or T_WS, camera x right, y down,
z forward, pixels (u, v) = (column, row) with whole numbers at pixel centres.

What was decided, and why:

- Distance. Every measurement is a plane through the measured point p with a unit direction m that points away from
  the sensor, and voxel centre x gets (p - x) . m. With m the camera's z axis this is depth minus z (Open3D's
  VoxelBlockGrid), with m along the beam it is the distance along the beam (voxblox). Both are projective: on a surface
  tilted by an angle a they are too large by about 1 / cos a. With m the surface normal the value is the distance to the
  tangent plane, right for a plane at any angle, and off by about (d tan a)^2 / 2R at a distance d from a sphere
  of radius R. That is the default for depth images, whose normals come from a local fit. A scan has no order to
  fit in, so it takes normals if you have them (registration.Cloud(P).N) and uses the beam otherwise
- Weight. 1 per measurement, or what you pass, say the inverse variance of the depth. With normals it is multiplied
  by cos^2 a, against the error above, and measurements beyond 80 degrees are left out. A voxel holds the weighted mean
- Truncation. A measurement says nothing about voxels more than `trunc` behind it, and `trunc` is the largest value
  stored. Take at least 3 voxels, so that the surface has neighbours on both sides, and 3 standard deviations of the
  range noise. Two surfaces of a thing thinner than `trunc` disturb each other
- Free space. In the blocks that a measurement touches, voxels in front of the surface get `trunc` at most. Free
  space farther away is not stored, and a surface that has gone stays until something is measured in its blocks
  again; maps.OccupancyMap records free space
- Never seen. Weight 0, and NaN from `query`; no triangle has a corner there

With SLAMFOUNDRY_CUDA=1 the voxels are kept on the GPU from the first image or scan of 2000 measurements on, and come back when somebody
reads them. The results are the same bit for bit. Every reading between two measurements costs a copy of the whole map, 0.6 s for each GB.

Beside the outline of an object, voxels are also seen against what is behind it. They then hold too large a value, as in
every map of this kind.

The method is Curless and Levoy's [@curless1996volumetric] and KinectFusion's [@newcombe2011kinectfusion]. Read, not copied: Open3D
(t/geometry/kernel/VoxelBlockGridImpl.h, MIT), voxblox (tsdf_integrator.cc, BSD) and vdbfusion (VDBVolume.cpp, MIT), which takes the distance
from point to voxel instead. tools/check_tsdf.py compares with Open3D on real recordings.
~~~~

Constants: `N = 8`, `COS_MIN = 0.17`, `FIT = 3`

### `tsdf.tangent_planes`

~~~~text
tangent_planes(depth, K)
    The plane at each pixel of a depth image (H, W), in metres along z: unit normals (H, W, 3) in the camera frame,
    pointing away from the camera, and the cosine of the angle between normal and viewing ray (H, W), 0 where there is no
    plane. The inverse depth of a plane is linear in the pixel, so a line fit in u and v over the measured pixels of the window is
    exact for it. Needs half of the window. Depth that is not positive and finite is not measured.
~~~~

### `tsdf.TSDF`

~~~~text
TSDF(v, trunc)
    Sparse map of voxel size v and truncation distance trunc, both in metres.

  .d
      Distances, (places, 8, 8, 8). A map on the GPU comes back for this, and goes there again with the next measurement. So change
      what you read before that, and read it again after it.

  .w
      Weights, as d.

  .integrate_depth(T_WC, K, depth, along='normal', weight=1.0)
      Adds a depth image (H, W) in metres along z, taken at T_WC (4, 4) with the pinhole matrix K. Pixels that are not
      positive and finite are skipped; set those to 0 that you do not trust. along: "normal" for the distance to the
      surface's tangent plane, "z" for depth minus z. weight: a number, or one per pixel; 0 leaves a pixel out. A voxel
      takes the pixel nearest to where its centre is seen.

  .integrate_scan(T_WS, points, normals=None, weight=1.0)
      Adds a scan, points (n, 3) in the sensor frame, taken at T_WS (4, 4). normals (n, 3), unit and of either sign, make
      the distance the one to the tangent plane; without them it is measured along the beam. weight: a number, or one
      per point; 0 leaves a point out. So does a coordinate or a normal that is not finite. A beam changes the voxels it passes
      through within trunc of its end, and those only, so rings that are farther apart than a voxel leave gaps. Take the voxels
      accordingly.

  .voxels()
      The voxels seen: keys as in maps (sorted; maps.centres gives the points), distances and weights.

  .query(points)
      Signed distance (n,) in metres at points (n, 3) in the world frame, and its gradient (n, 3), which points into free
      space and has length 1 where the distance is one. Between voxel centres both come from trilinear interpolation. NaN
      unless all eight centres around the point have been seen.

  .mesh(min_weight=0.0)
      The surface as vertices (n, 3) in the world frame and triangles (m, 3), indices counter-clockwise seen from free
      space. Marching cubes between the centres of voxels whose weight is above min_weight; a cube with another corner
      gives nothing, so the mesh ends where the map does. Everywhere else each edge belongs to two triangles.
~~~~

### `tsdf.build`

~~~~text
build(poses, scans, v, trunc, min_range=0.0, max_range=np.inf)
    TSDF from sensor poses T_WS (N, 4, 4) and scans in the sensor frame (an array (n, 3) for each pose, or anything that yields them
    in turn): integrate_scan of the points within the range. After loops have moved the poses, build the map again from the corrected
    ones, tsdf.build(slam.trajectory(), scans, v, trunc): a map that was fused with the old poses cannot be bent afterwards.
~~~~

### `tsdf.save_ply`

~~~~text
save_ply(path, vertices, triangles)
    Writes a mesh as binary PLY: x, y, z as 32-bit floats and triangles as 32-bit indices, in the order given.
~~~~

## `slamfoundry.lidar_slam`

`slamfoundry/pipeline/lidar_slam.py`

- Independent answer: `tests/test_lidar_slam.py`: a made-up town with a known path
- Real data: `docs/known-issues.md`: KITTI 00, 05, 06, 07
- Held back: `docs/known-issues.md`: KITTI 05, 06, 07, run once

~~~~text
SLAM with a LiDAR alone: odometry, loop closures between local maps, and a pose graph that drops the wrong ones.

    slam = LidarSLAM()
    for scan in scans:                     # (N, 3) in the sensor's frame, m, de-skewed if the sensor moves fast
        slam.step(scan)
    T = slam.trajectory()                  # (n, 4, 4), one pose per scan, in the frame of the first
    slam = LidarSLAM(background=True)      # the same result, the loops searched by a thread of their own: step() does not wait for them
    print(slam)                            # loops kept, and why the others were not
    slam.save("drive.npz")                 # LidarSLAM.load("drive.npz") goes on where this one stands
    vol = tsdf.build(T, scans, v=0.2, trunc=0.6)       # a map from the corrected poses (mapping.tsdf, or maps.build)

The odometry is lio.Odometry and never hears of a loop, so a wrong one cannot throw it off its track. Every `keyframe` metres a scan is kept.
Its Scan Context (place) proposes earlier keyframes. The scans around both are joined into local maps, as KISS-SLAM does
[@guadagnino2025kissslam], and registered. A loop counts if the two maps cover each other. How well it is known is taken
from the registration's Hessian: between two parallel walls a loop says nothing about the way along them, and says so (a direction that
lio.weak_directions names counts for nothing in a loop).
The graph holds the odometry between keyframes and the loops, and is solved when a trajectory is asked for, by graduated
non-convexity (robust.gnc), which drops loops that the others contradict.

With `background=True` step() runs the odometry and hands each keyframe whose local map is complete to one thread, which searches them in their order, each
with the keyframes and the lost scans of the step that handed it over: loops, poses and covariances are the same bits as without, whatever the timing.
solve(), trajectory(), save() and str() wait for the searches, as does wait(), after which `loops` and `refused` are complete. At most QUEUE keyframes
wait; step() then waits too, so none is dropped. An error of a search is raised once, by the next call of step(), health(), wait() or one of these, which
then does nothing else; that keyframe is not searched again and the map is left as it was. A process that forks, or ends, first finishes the searches.
It does not make the searches cheaper: where the drive runs faster than they do, step() still waits for them.

Where the odometry has slipped (`odometry.slipped`, or `lost` if it has no such list), no local map reaches across that step, and the graph holds it so
loosely that loops between before and after put the two parts together. Where a scan did not hold a direction of its pose (`odometry.weak`), in a
corridor the way along it, the graph holds the step as loosely along that direction alone, and a loop puts the correction there. Two maps that leave a direction
open make no loop: they fit just as well one door further on. So inside a corridor no place is found again,
and one end wall with less than 4 % of the points does not count (lio.weak_directions). A scan without points makes no keyframe.
A sensor need not see all round. Where some sector of the Scan Context has no point in any keyframe within `reach` of way of a keyframe, its
comparisons take only the sectors that both Scan Contexts have, at least SECTORS of them. This is decided along the drive, so scans may be
cut for a part of it only: where one of two keyframes sees all round and the other does not, the local map of the first is built from the
sectors that the other sees. `Settings(min_sectors=n)` compares that way everywhere, with at least n sectors. A sensor that does not see all
round finds a place again when it is seen about the same way.

What it cannot do. A place that looks the same in two parts of a building passes the overlap test, and if no other loop contradicts it, it
stays; a single loop across a lost step has nothing that could contradict it. A wrong pose that the odometry does not report as lost is taken
as a good one. A scan between two keyframes keeps its odometry to the one before it, lost or not.
~~~~

Constants: `REFUSE_P = 0.999`, `FORMAT = 1`, `QUEUE = 32`, `SECTORS = 10`

Also here, from elsewhere in slamfoundry: `Noise` (optim.factors), `hat` (core.pose), `inv_T` (core.pose), `transform` (core.pose)

### `lidar_slam.Settings`

~~~~text
Settings
    is a NamedTuple
    fields: keyframe: float = 2.0; turn: float = 0.35; reach: float = 10.0; gap: float = 50.0; lmax: float = 80.0; candidates: int = 3; max_context: float = 0.45; min_sectors: int | None = None; voxel: float = 0.5; max_dist: tuple = (6.0, 2.0, 1.0); min_overlap: float = 0.5; spacing: float = 4.0; odo_sigma: tuple = (0.0015, 0.00015); doubt: float = 5.0; loop_sigma: tuple = (0.005, 0.00025); surfaces: int = 1000
    Lengths in metres, for a street. In rooms divide them by about five, and give LidarSLAM an lio.Odometry with finer voxels.
~~~~

### `lidar_slam.Loop`

~~~~text
Loop
    is a NamedTuple
    fields: i: int; j: int; T: np.ndarray; cov: np.ndarray; overlap: float; context: float
    Keyframe i seen again from keyframe j: T is T_ij, cov its covariance (translation first, right).
~~~~

### `lidar_slam.LidarSLAM`

~~~~text
LidarSLAM(cfg=Settings(), odometry=None, background=False)

  .wait()
      Until no background search is queued: `loops` and `refused` are then those of a LidarSLAM without one. An error of a search is raised here.

  .save(path)
      Writes everything that step(), solve() and trajectory() use to one .npz file, numbers only and no pickle, under exactly this
      name; a file already there is replaced only once the new one is complete. Of the odometry it stores the attributes without a
      leading underscore and, of its local map `lmap` and of a map that it has set aside, the points and settings.

  .load(path, odometry=None, background=False)
      The LidarSLAM that save() wrote; step() goes on as if it had never stopped. odometry: a new one of the class that was
      saved, lio.Odometry() by default; background as in LidarSLAM(). Loading runs no code from the file; one that cannot be read raises ValueError.

  .step(P, t=None)
      One scan. Returns its pose by odometry; the corrected ones come from trajectory(). t: when it was taken, passed on to the odometry
      (lio.Odometry.step), which then allows for scans that are missing. None where the odometry has no pose yet (a first scan with too few points):
      that scan is not counted, and trajectory() has no pose for it.

  .health()
      types.Health of the last scan, that of the odometry. Its pieces are those of the odometry: trajectory() joins them where a loop reaches across. An odometry
      of your own needs a health() for it. why also says when the last solve did not apply a loop.

  .solve()
      Poses of the keyframes (n, 4, 4) and the weight of each loop, 0 for one that was dropped or refused. Solved anew when the loops have
      changed; keyframes that came without a loop hang on the last solve by their odometry, which is where the solver would put them.
      The newest keyframes are searched with the part of their maps that is there, and searched again when the drive goes on, so
      that asking changes nothing later. Background searches are waited for first.

      The loops are chosen with an odometry `doubt` times worse than odo_sigma, and the poses come from odo_sigma itself. An odometry
      that drifts more than it is said to would otherwise outvote right loops, all of them at once.

      A solve is applied only if _corrected lets it (graph.refusal). If not, what was applied before stays, the new loops are tried on top
      of it one at a time, and those that do not pass are dropped with their reason in `rejected`, str() and health().

  .trajectory()
      The corrected pose of every scan (n, 4, 4). A scan between two keyframes keeps its odometry to the one before it.
~~~~

## `slamfoundry.odometry`

`slamfoundry/pipeline/odometry.py`

- Independent answer: `tests/test_odometry.py`: made-up bags with known motion
- Real data: `docs/known-issues.md`: 30 s of EuRoC V2_01 written into a bag
- Held back: none

~~~~text
From a recording to a trajectory in one call: LiDAR odometry or stereo-inertial odometry over a ROS bag. Behind `slamfoundry odometry`.

    traj, notes = odometry.lidar("run1.mcap")
    traj, notes = odometry.stereo_inertial("run1", "camchain-imucam.yaml", "imu.yaml")
    io.tum.write_trajectory("run1.txt", traj)

A topic that is not named is taken from the bag if there is only one of its type. notes holds what a reader of the result should know, in words.
The estimators are lio.Odometry and vio.StereoInertial; what they cannot do stands there and in docs/known-issues.md.
~~~~

Constants: `VOXELS = (1.5, 0.75, 0.5, 0.25)`, `LEAST = 1000`, `SAME = NS // 1000`, `CLOUDS = ('sensor_msgs/msg/PointCloud2', *(f'{p}/msg/CustomMsg' fo...`, `IMAGES = ('sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage')`

Also here, from elsewhere in slamfoundry: `NS` (core.time), `Trajectory` (core.types)

### `odometry.lidar`

~~~~text
lidar(path, topic=None, voxel=None, nearest=0.5, farthest=100.0, limit=None, deskew=True)
    Poses of the LiDAR, T_first_now, one per scan of topic. voxel: lio.Odometry's voxel_src in m, or None to choose it by the points it leaves.
    Points outside nearest to farthest (m) and without a return are left out. Where the points carry their time, the scan is put together as seen from the
    middle of the sweep, by the motion of the scan before, and the pose has that time; otherwise it has the stamp of the message. deskew=False: the points are
    corrected already, by the driver say, and their times are not used.
~~~~

### `odometry.stereo_inertial`

~~~~text
stereo_inertial(path, cameras, noise, left=None, right=None, imu=None, limit=None)
    Poses of the IMU, T_world_imu with z up, at the keyframes. cameras: Kalibr's camchain with T_cam_imu, whose cam0 is the left camera; noise:
    Kalibr's imu.yaml. left, right, imu: topics; by default the rostopic of the two files.
    When nothing was tracked for 5 s the estimator starts again, in a world that has no known relation to the one before. The poses are those of the piece with
    the most keyframes; notes says what was left out, and when that was.
~~~~

## `slamfoundry.profile`

`slamfoundry/pipeline/profile.py`

- Independent answer: `tests/test_profile.py`: hand values, queueing formulas
- Real data: course chapter 17, KITTI
- Held back: none

~~~~text
Running in real time (chapter 17): exclusive per-stage timing, a bounded frame queue (modelled and run with a real
producer thread), and local mapping as a second thread in virtual time with ORB-SLAM3's keyframe back-pressure.

Nothing here changes what chapter 16's system computes. The profiler wraps functions from outside (monkeypatching)
and unwrap() restores them; TwoThreadModel only decides which keyframes local mapping would have refused.
~~~~

Constants: `STAGES = ('features', 'track', 'relocalise', 'stereo', 'covisibili...`, `POLICIES = ('drop_oldest', 'drop_newest')`

Also here, from elsewhere in slamfoundry: `one_of` (core.types)

### `profile.Profiler`

~~~~text
Profiler(clock=time.perf_counter)
    Exclusive per-stage times, one row per frame and per lane. A stage that runs inside another pauses it, so the
    stages of a frame never count the same interval twice (eq-rt-exclusive); time inside a frame but outside every
    stage goes to "other". Every interval between two clock reads is charged to exactly one stage, so the stages of a
    row sum to its "wall" up to floating-point rounding. Rows: rows[lane] is a list of dicts {stage: s, "wall": s}.

  .frame(lane='main', **tags)

  .stage(name)

  .wrap(owner, attr, name)
      Replace owner.attr (a module function or a method) by a timed copy; unwrap() restores every one.

  .unwrap()

  .table(lane='main')
      {stage: array of seconds per frame} for one lane, every stage present in every row (0 where absent).
~~~~

### `profile.instrument`

~~~~text
instrument(prof, slam_cls=system.KeyframeSLAM)
    Wrap the stages of chapter 16's system (names in STAGES). "mapping" is what _new_keyframe does outside its
    named sub-stages (adding points and observations); loop closing runs inside it, as in system.py. Returns prof.
~~~~

### `profile.clock_step`

~~~~text
clock_step(clock=time.perf_counter, n=200000)
    The smallest nonzero difference between two successive reads of clock, over n reads: the resolution a busy
    loop can see, to compare with time.get_clock_info's declared resolution.
~~~~

### `profile.busy`

~~~~text
busy(seconds, clock=time.perf_counter)
    Spin until `seconds` have passed on clock; returns the time actually spent (never less than seconds).
~~~~

### `profile.timer_overhead`

~~~~text
timer_overhead(clock=time.perf_counter, n=100000)
    Seconds one Profiler.stage costs, measured from outside: n empty stages inside one frame, minus an empty loop.
~~~~

### `profile.simulate_queue`

~~~~text
simulate_queue(arrive, service, depth=None, policy='drop_oldest')
    One consumer taking items from a queue in arrival order. arrive: arrival times (s), non-decreasing; service:
    the time each item takes once started. depth: items that may wait besides the one being served (None:
    unbounded). An item that arrives to a full queue either pushes out the oldest waiting item ('drop_oldest', ROS 2's
    keep-last history) or is discarded itself ('drop_newest'). Returns (start, finish, dropped); start and finish are
    NaN for dropped items. eq-rt-drop gives the count for constant service times.
~~~~

### `profile.seq_gaps`

~~~~text
seq_gaps(seq)
    Frames missing between consecutive received sequence numbers: the drop count a receiver can see (eq-rt-gap).
    Returns (count, positions in seq after which a gap opens).
~~~~

### `profile.fit_power`

~~~~text
fit_power(x, y)
    Slope and factor of log y against log x: y ~ c x^slope.
~~~~

### `profile.KeyframeQueue`

~~~~text
KeyframeQueue(max_queue=3)
    The local-mapping thread in virtual time. A keyframe offered at time t is accepted when the mapper is idle, or
    busy with fewer than max_queue keyframes waiting; otherwise it is refused and tracking asks again at its next frame
    (ORB-SLAM3 stereo, Tracking.cc lines 3191 to 3209; the InterruptBA signal of line 3197 has no counterpart here).
    Accepted keyframes are served one at a time in order (eq-rt-lindley).

  .waiting(t)
      Keyframes accepted before t that the mapper has not started at t (ORB-SLAM3's KeyframesInQueue).

  .accepts(t)

  .push(t, service)

  .latency()
~~~~

### `profile.TwoThreadModel`

~~~~text
TwoThreadModel(*a, period=0.1, max_queue=3, slow=1.0, clock=time.perf_counter, **k)
    is a system.KeyframeSLAM
    Chapter 16's system run one frame after the other, with a virtual clock that says what two threads would have
    done: frame k arrives at k * period; tracking (the step without the keyframe) starts when the frame has arrived and
    the previous one is done; a keyframe the rule asks for is offered to a KeyframeQueue at the time tracking reached
    the decision, and its measured mapping time (times `slow`, to model a slower mapping core) is queued there. A
    refused keyframe is not made, as in ORB-SLAM3. Differences from real threads: tracking always sees the map with
    every accepted keyframe in it (no staleness), and loop closing counts as mapping time.

  .step(imL, imR=None, k=None, depth=None)

  .frame_times()
      (arrive, start, done) per frame in virtual seconds.
~~~~

### `profile.run_realtime`

~~~~text
run_realtime(slam, load, n, stamps, depth=1, policy='drop_oldest', prof=None, speed=1.0)
    Replay n frames at their timestamps (s) through a bounded frame queue into slam.step, as a camera driver would.
    A producer thread loads frame k with load(k) and puts it on the queue at (stamps[k] - stamps[0]) / speed; the
    caller's thread takes the oldest waiting frame and tracks it. depth=None: unbounded, nothing dropped. The tracker
    is given each frame's index, as a camera driver's header carries it, so its motion prediction spans the frames
    dropped since the last one; its output still has one pose per tracked frame and nothing that marks a gap. Returns a dict: sent (time each
    frame was put on the queue, all n), seq (frame indices tracked, in order), dropped (the producer's own list),
    start, finish (per tracked frame, s from the start) and the wall time.
~~~~

## `slamfoundry.system`

`slamfoundry/pipeline/system.py`

- Independent answer: `tests/test_system.py`: hand values, numerical differences
- Real data: course chapter 16, KITTI and EuRoC
- Held back: none

~~~~text
A keyframe SLAM system (chapter 16): chapter 12's tracking and local bundle adjustment, chapter 15's place
recognition and relocalisation, and ORB-SLAM's covisibility graph, keyframe and map-point culling, essential graph and
loop correction, run one after the other in a single Python loop.

Conventions (chapters 10, 12, 13): keyframe poses are stored as T_CW (world to camera) in `kfT`, as chapter 12's local
BA wants them; the pose graph works on T_WC (camera in world), residual Log(Z^-1 T_i^-1 T_j) of slamfoundry.graph. Map
point p was created by keyframe M.kf[p] - 1 (chapter 10's LocalMap counts keyframes from 1). Observation rows are
chapter 12's ba._Obs: keyframe, point, (u_L, v, u_R) with u_R NaN for a monocular observation, sigma = 1.2^level.
Nothing here reads ground truth.
~~~~

Constants: `FORMAT = 1`

Also here, from elsewhere in slamfoundry: `Health` (core.types), `inv_T` (core.pose), `rotation_angle` (core.pose)

### `system.Settings`

~~~~text
Settings
    is a NamedTuple
    fields: window: int = 10; iters: int = 5; rule: tuple = ('ratio', 0.7); n: int = 2000; n_local: int = 30; loops: bool = True; cull: bool = True; reloc: bool = True; theta: float = 100; theta_conn: int = 15; theta_score: int = 30; n_cand: int = 3; min_inliers: int = 50; n_consistent: int = 3; cooldown: int = 10; eg_iters: int = 20; th_depth: float = 35.0; cull_ratio: float = 0.9; cull_obs: int = 3; found_ratio: float = 0.25; sweep: tuple = (); descriptor_policy: str = 'representative'; keep_velocity: bool = False; eg_depth: float | None = None; loop_agree: float = 0.1; grace: int = 5; min_seed: int = 100; drift: tuple = (0.05, 0.05); rematch: bool = False
    Every number the system uses, with its source. ORB-SLAM's numbers are cited in the chapter.
~~~~

### `system.covisibility`

~~~~text
covisibility(kf, pt, n_kf, n_pts)
    Covisibility weights: W[a, b] = number of map points observed by both keyframes a and b (a != b), from the
    observation rows (keyframe kf[r] sees point pt[r]). W = A A^T with A the keyframe-by-point incidence matrix.
~~~~

### `system.essential_edges`

~~~~text
essential_edges(W, parent, active, theta)
    The essential graph's edges between active keyframes: the spanning tree (keyframe, parent) and every covisibility
    edge of weight >= theta (theta = inf: the tree alone). Loop edges are added by the caller. Returns sorted pairs.
~~~~

### `system.pose_graph`

~~~~text
pose_graph(X0, edges, fixed, iters=20, depth=1.0)
    Pose-graph optimisation of eq-sys-graph on SE(3), from X0, edges (i, j, Z), the poses in `fixed` held. Every edge
    has the same information, and a rotation error of 1 rad costs as much as a translation error of `depth` metres: it
    moves a scene point at that depth by that much. depth=1 is identity information, ORB-SLAM's choice, with which two
    loops that disagree by a metre bend the map. Returns the solved poses (n, 4, 4) and the LM history. The damping starts at
    1e-12 (ORB-SLAM3 sets 1e-16 here, Optimizer.cc line 1514): a long chain bends as a whole with a stiffness far below 1e-3 of the diagonal, opt.solve's usual start, and
    the damping falls only threefold per step, so 20 iterations ended before the far side of a long loop had moved.
~~~~

### `system.correct_loop`

~~~~text
correct_loop(Twc, Twc_meas, edges, loops, loop_kf, neighbours, T_k_new, k, iters=20, depth=1.0)
    Loop correction (eq-sys-propagate, then eq-sys-graph). Twc: keyframe poses before the correction (n, 4, 4).
    edges: (i, j) pairs measured by Twc_meas (the poses before the correction); loops: (i, j, Z) loop edges including
    the new one. The current keyframe k gets its corrected pose T_k_new; each neighbour i of k is moved with it,
    T_i' = T_k_new T_k^-1 T_i, as the start (ORB-SLAM3 LoopClosing::CorrectLoop, src/LoopClosing.cc lines 1008-1009:
    the current keyframe and its covisible keyframes, weight >= 15, src/KeyFrame.cc line 421). A merge, where k's part
    of the graph reaches the loop keyframe only through the new loop edge (a map started after a failed
    relocalisation), moves that whole part with k: the two maps share no other measurement, so this rigid move
    satisfies every edge inside k's part (ORB-SLAM3 LoopClosing::MergeLocal moves the whole current map, lines
    1641-1695, monocular; a 25-keyframe covisibility window for stereo, lines 1217 and 1310-1330). The loop keyframe
    is held, and one keyframe in every part of the graph not connected to it. depth: see pose_graph. Returns the solved
    poses and the LM history.
~~~~

### `system.loop_refusal`

~~~~text
loop_refusal(Twc, X, report, edges, loops, linked, depth, loop_agree=0.1, drift=(0.05, 0.05), n_new=1)
    Why the poses X that correct_loop made from Twc may not be applied, "" when they may (graph.refusal). edges: the
    (i, j) pairs that Twc measured; loops: (i, j, Z), the n_new new ones last. linked: the odometry reaches from one end of the new
    loop to the other. depth: median depth of the scene, m.

    The noise model. A relative pose measured once is known to loop_agree of the depth, and to loop_agree rad: two
    verifications of one loop may differ by that much (Settings.loop_agree). A stretch of odometry adds drift[0] m and
    drift[1] deg for every metre of way between its two keyframes, the way being that along the keyframes. So an essential
    edge is allowed both, with its own way. pose_graph gives every edge the same information, a loop like any other, so the
    new loop is allowed what an essential edge of the median way is; an earlier loop that, or what it was off by before this
    solve if that is more. The change of the pose of one end of the new loop against the other, the correction, is allowed
    both with the way round; where nothing links the two ends (two pieces, two maps, frames lost on the way) there is no way
    round and it is not judged. loop_agree = inf: no noise model, only graph.refusal's conditions on the numbers.
    What passes although wrong: an error smaller than the drift of a long way round. What is refused although right: any loop over a
    stretch where the tracker has slipped by more, which it does not notice itself; see loops_agree.
~~~~

### `system.loops_agree`

~~~~text
loops_agree(Twc, one, two, depth, loop_agree=0.1, drift=(0.05, 0.05))
    Do two loops (i, j, Z) that loop_refusal refused for the size of their correction say the same about the odometry? Then it is the
    odometry that has slipped between their ends, and not both loops that are wrong. Twc: the poses before either.
    Round the ring of the two loops, the way from one to the other at both of their ends, the poses have to close within what loop_refusal
    allows for that way, and each correction has to be more than that, or the agreement would say nothing. Two loops that take the
    same two places for one another, which look alike, agree too: the caller has to see that they are of different places.
~~~~

### `system.redundant_keyframe`

~~~~text
redundant_keyframe(levels_kf, close, levels_others, cull_ratio=0.9, cull_obs=3)
    ORB-SLAM3's keyframe culling test (LocalMapping::KeyFrameCulling) for one keyframe. levels_kf (m,): pyramid level
    of each of its map points in it; close (m,): the point has a stereo depth below th_depth baselines there (only
    those count); levels_others: list of m arrays, the levels at which the other keyframes see each point. A point is
    redundant when more than cull_obs others see it at a level <= its own + 1; the keyframe is redundant when more than
    cull_ratio of its close points are.
~~~~

### `system.cull_points`

~~~~text
cull_points(first_kf, n_kf_now, n_obs, found, visible, found_ratio=0.25)
    ORB-SLAM3's recent map-point culling (LocalMapping::MapPointCulling) for points created by the last three
    keyframes: bad when found / visible < found_ratio, or when two or more keyframes have passed since creation and
    the point has at most 3 observations, a stereo observation counting 2. Returns a bool mask of points to cull.
~~~~

### `system.distinctive`

~~~~text
distinctive(D, grp)
    A map point's representative descriptor: of the descriptors it was observed with in keyframes, the one with the
    least median Hamming distance to them all (Mur-Artal et al. 2015, sec. III-C, PDF p. 5, "whose hamming distance is
    minimum with respect to all other associated descriptors"; made precise in ORB-SLAM3 v1.0, src/MapPoint.cc lines
    329-403, MapPoint::ComputeDistinctiveDescriptors: the row of distances includes the zero to itself, the median is
    sorted[(N - 1) // 2], and a tie keeps the first). D (m, 32) uint8; grp (m,) the point of each row, sorted.
    Returns the row of each point's representative, in np.unique(grp) order.
~~~~

### `system.KeyframeSLAM`

~~~~text
KeyframeSLAM(K, b, voc, cfg=Settings(), max_depth=None, row_offset=None, log=None)
    The state of the map and the three loops. One call to step() per stereo frame; trajectory() at the end.
    A map can be in several pieces: when tracking is lost and the place is not recognised, a new piece starts, and nothing measures where
    it lies relative to the older ones until a loop joins them. Poses of two pieces are in two different worlds. pieces() says to which
    piece each frame belongs, and a piece is named by its first keyframe, so a map in one piece is piece 0.
    voc: the place recogniser, a place.Vocabulary or any object with W, the length of its vectors, describe(image, desc) -> (W,) and
    scores(v, V) -> (n,), larger for places more alike; image is the left image and desc its ORB descriptors. None: no loops, no
    relocalisation.

  .kf_pose_wc(k)
      T_WC of keyframe k; a culled keyframe rides on its parent (eq-sys-cull-pose).

  .active()

  .kf_pieces()
      The piece of every keyframe. The links are the spanning tree and the loops: a loop that joined two pieces has moved one into the
      world of the other.

  .pieces()
      The piece of every frame, -1 for a lost frame, whose pose is only a prediction.

  .health()
      types.Health of the last frame. A lost frame has the piece in which it was predicted; the first frame of a new piece is "ok", and why says so.

  .relocalise(pts, desc, oc)
      The place recogniser asked for every active keyframe, the n_cand best verified by _verify.

  .localise(im)
      Where in the map was this image taken? im: one left image (rows, columns) uint8, rectified as the images of the map were: their
      K is used. Returns T_WC, the camera in the map's world, as trajectory() gives it, the number of map points that agree with
      it within 2 px at the finest pyramid level, and the piece of the map in whose world the pose is; (None, 0, None) when the image is
      not found. Relocalisation as step() does it after a loss: the n_cand keyframes with the most similar words, each verified by
      geometry, at least min_inliers points. No motion is assumed, and nothing in the map changes.
      One mistake goes unnoticed: an image of the same size with another K.

  .step(imL, imR=None, k=None, depth=None)
      Track one frame: a stereo pair, or the left image with depth, the distance along the optical axis in metres at every pixel
      of it, from a depth camera or a network; 0 or NaN where there is none. The baseline is then the user's to choose: a depth z
      weighs as a disparity f b / z known to a pixel, and points beyond max_depth (f b by default) are left out.
      k: the frame's index in the camera's sequence (default: the frame after the last one).
      The constant-velocity prediction spans the k - k_last frames elapsed: the last motion, which spanned v_gap
      frames, raised to the power (k - k_last) / v_gap on SE(3). With no frame skipped the power is 1
      and the last motion is used as it is.
      A frame that neither tracking nor relocalisation can place is lost: it keeps the predicted pose and adds nothing to the map,
      and the next frame is searched in the same map. After `grace` lost frames, one with min_seed stereo points starts a new piece
      of map at its predicted pose. Without relocalisation (reloc=False) this is chapter 10's odometry, in which every lost frame
      is a keyframe at the predicted pose.

  .close(k, l, T_cw_new, n_inl)
      Correct the loop between the current keyframe k and the loop keyframe l, with k's pose T_CW measured against
      l's map. Moves keyframes (essential graph) and map points (with their creating keyframe).
      All or nothing: everything is computed first and applied only if loop_refusal lets it. Returns "" when it did, else
      why not; then the map is as it was, the loop is dropped, and events, log and health() say why. A failure while
      computing is such a refusal too, with a warning.
      A loop refused only because its correction is more than the odometry can have drifted is kept in `held`. When a second one of another
      place is refused for the same and agrees with it (loops_agree), the odometry has slipped, and both are applied.

  .join(other)
      Put another map, of the same camera and vocabulary, into this one. Every keyframe of `other` is looked up in this map as
      relocalise() looks up a lost frame. Where n_consistent of them agree on where the other map lies (loop_agree), it is moved there
      and each of them becomes a loop edge. Returns how many agree. 0: they were not made in the same place, or it was not recognised,
      and nothing has changed.
      The frames and keyframes of `other` are appended, as if its run had followed this one, and the next step() goes on from its last
      frame. The world is this map's. Points that both maps have are not merged. A piece of `other` that is not found stays a piece of
      its own. `other` is not changed.
      All or nothing: a correction that close() refuses, or a failure on the way, leaves this map as it was, returns 0 and
      is recorded in events, log and health().

  .save(path)
      Write the map to one .npz file: numbers only, no pickle, under exactly this name. It holds everything step(), localise() and
      trajectory() use, the calibration, the settings and the vocabulary: without the very same tree the words of the keyframes mean
      nothing, and it is 0.4 MB of the 9.6 of a flight of EuRoC. A place recogniser that is no Vocabulary is not in it, only its vectors
      are, and load() has to be given it. Not in it either: `log`, and what stats() keeps for figures (closures, events, snaps, timing).
      The names and types of the arrays are in _ARRAYS, readable with np.load: point_X in metres in the world,
      kf_T_cw world to camera. Each piece of the map has a world of its own: kf_piece and frame_piece name it for every keyframe and
      frame, as kf_pieces() and pieces() do. They are for readers of the file, load() works them out again.
      A map already at `path` is replaced only once the new one is complete.

  .load(path, voc=None, **kw)
      The map that save() wrote. step() goes on from it as if the run had never stopped, localise() asks it. voc: the place
      recogniser, if the map was made with one that is no place.Vocabulary, which the file brings along. kw: arguments of the
      constructor that are not in the file, `log` and those a subclass adds. A file that is damaged, is no map or has another format
      raises ValueError with its name. A map in several pieces is loaded as such: ask pieces(). Loading runs no code from the file.

  .trajectory(piece=None)
      T_WC of every frame, put together from its reference keyframe as ORB-SLAM writes its frame trajectory. A lost frame has the
      pose that was predicted for it. In a map of several pieces the poses are those of one piece, and every frame that hangs on
      another is NaN: `piece` names it as pieces() does, and without it the piece with the most frames is taken, with a warning.
      T[s.pieces() == p] of T = s.trajectory(p) is what the piece p has measured.

  .stats()
~~~~

### `system.run`

~~~~text
run(frames, K, b, voc, cfg=Settings(), log=None, max_depth=None, row_offset=None, snap_every=0)
    The system over an iterable of rectified stereo pairs. Returns T_WC (N, 4, 4), as KeyframeSLAM.trajectory gives it, and
    statistics, with the piece of map of every frame as "piece"; with snap_every
    the keyframe positions every snap_every frames are kept in stats["snaps"] (for a video of the map).
~~~~

### `system.Sim3Graph`

~~~~text
Sim3Graph(n, factors, fixed=())
    Poses S_k in Sim(3) (camera in world, scale on the translation), factors (i, j, Z, L) with residual
    r = Log(Z^-1 S_i^-1 S_j) (eq-sys-sim3) and the right Jacobians of slamfoundry.graph.between; poses in `fixed` held.
    A problem object for opt.solve.

  .residual(X)

  .jacobian(X)

  .retract(X, dx)
~~~~

## `slamfoundry.compare`

`slamfoundry/evaluation/compare.py`

- Independent answer: `tests/test_compare.py`: p-values counted by hand and by SciPy
- Real data: `docs/known-issues.md`: ORB-SLAM3 runs on three EuRoC sequences
- Held back: none

~~~~text
Is system A better than system B? A table of medians always names a winner; this module also says when the runs do not.

    r = compare(A, B, refs)               A, B: {sequence: [run, ...]}, a run being types.Trajectory or None; refs: {sequence: Trajectory}
    r = compare(A, B, refs, error="ate_deg")    on another error of score.score, see ERRORS; the default is the ATE of positions
    r = judge(errors_A, errors_B)         the same from numbers you have: {sequence: [error, ...]}, np.inf for a failed run
    print(r)

or from files: python -m slamfoundry compare runs/ --ref ref/. The answer is one of the two systems or CANNOT TELL, with the reason and
what would settle it.

The test. If the systems were alike, each sequence's runs could have come from either, so the labels are shuffled among the runs of each sequence, and
p is the share of all shuffles that separate the two at least as far as the true labels do. "Far" is the difference of the mean ranks,
averaged over the sequences: a failed run needs no number then, it ranks last, and one wild run counts as one. All shuffles are counted, none are drawn.
With one run per system and sequence there is nothing to shuffle within a sequence. The ratios of the errors are ranked across sequences and
their signs flipped (Wilcoxon's signed ranks); the claim is then about sequences like these, no longer about these ones.

With runs of one sequence only, the answer is about that recording: its runs are draws of it, not independent recordings, and the
verdict says "on this recording".

Two consequences are arithmetic: three runs each on one sequence never give p below 0.10, and one run each needs six sequences.

What counts as a run. A run is evidence by being independent of the others, and a system that gives the same output every time has
been run once however often it was started. So compare counts the runs of a system on a sequence as one where they are all one
trajectory to the last bit, and says so; where one system repeats itself and no run of the other gave a trajectory, those count as
one too. What is not recognised as a copy counts as a run of its own: runs that differ in any digit (sums of threads or a graphics
card are enough for that), equal runs among unequal ones, and runs without a trajectory against a system that varies, which carry
nothing to tell a crash that repeats itself from three crashes. judge and p_value see numbers only, and equal numbers are no sign
of one run repeated (errors are rounded, counts are whole): each counts, and judge notes where all of a system's are equal. One run
against ten that vary is a weak test (p is at least 2/11); that the ten all lie above one number is another test, not made here.

A run is scored at the moments it has a pose of, so two runs of unequal density are judged at different moments. compare flags that in the
verdict where the numbers of scored poses of a sequence's runs differ by more than a tenth; it does not interpolate, and it does not see two
runs with as many poses at different moments.

One error at a time. The verdict is on the error asked for and on nothing else: the default, the ATE of positions, is the same for a run with
right positions and every attitude wrong. Where the attitudes of a run are far from the reference's (score.turned_text), the verdict says so.

What it cannot do. It takes the runs it counts as independent and made alike: the same machine, the same load, the same settings. It
does not know which sensor a trajectory is of: a run of the camera scored against a reference of the IMU carries the distance between
the two as error. Files name no frame, so nothing is checked there; names that a caller's Trajectory objects give are compared.
It judges the error it is given. Of the reference it asks one thing: do the runs of both systems say that its clock is off? A run is a
second sensor, and an offset that two systems share is not the fault of one. Its positions are not checked, see slamfoundry.reference.
With a registry, a CSV file of what each sequence was used for (read_registry), it says whether the verdict rests on data used for
development.
~~~~

Constants: `LEVEL = 0.05`, `POWER = 0.8`, `SIMS = 2000`, `SEEN = 0.02`, `AGREE = 0.005`, `MOST = 50`, `UNEVEN = 1.1`, `USES = ('development', 'held-out')`, `ERRORS = {'ate_m': 'ATE translation, m: positions after the alignm...`

Also here, from elsewhere in slamfoundry: `turned_text` (evaluation.score)

### `compare.Verdict`

~~~~text
Verdict
    fields: answer: str; p: float; ratio: float; detectable: float; needed: int = None; why: str = ''; names: tuple = ('A', 'B'); single: bool = False; errors: tuple = (); notes: list = field(default_factory=list); copies: bool = False; uneven: bool = False; what: str = ''; turned: tuple = ()
    answer: 'A', 'B' or 'cannot tell', with names in `names`. ratio: error of A over that of B, medians per sequence, geometric mean over the sequences where
    both are finite. detectable: the ratio (above 1) these runs would have shown four times in five; needed: runs per system and sequence, or
    sequences with one run each, that would show the ratio found, None if more than MOST.
~~~~

### `compare.p_value`

~~~~text
p_value(A, B)
    Two-sided exact p. A and B: one array of errors per sequence; np.inf is a failed run. Every number counts as a run.
~~~~

### `compare.read_registry`

~~~~text
read_registry(path)
    The rows [{column: text}] of a registry: a CSV file with a line per use of a sequence, columns sequence, use (development: it
    was looked at to design, tune or choose; held-out: it was only measured on), and, for a reader, by (who opened it), date and note.
~~~~

### `compare.judge`

~~~~text
judge(A, B, names=('A', 'B'), registry=None)
    The verdict on errors {sequence: [one per run]}, smaller being better, np.inf for a failed run. Both need the same sequences.
    An error of 0 is an error: the test ranks it first. The ratio of the errors is from the sequences that have one, where the medians are
    finite and either both above 0 or both 0: no number says how many times 0 goes into a positive error.
    registry: the file of read_registry, for a note on what the sequences were used for.
~~~~

### `compare.score`

~~~~text
score(ref, run, align='se3', max_dt=0.01, clock=0.0, cover=0.9, error='ate_m')
    (error, share of the reference covered, what is wrong or ''). The error is the ATE's RMSE, or another of ERRORS; np.inf for a run that is None, has fewer than
    three poses on the reference's clock, or covers less than `cover` of its seconds: a run that stops early would otherwise look good.
    The share is of seconds that hold a pose, not of samples: a reference at 200 Hz and a run at 20 Hz can cover all of it, and so can a run
    with one pose a second, whose error is then from those moments only. Two trajectories that name different moving frames are scored, with a
    warning. clock: seconds added to the run's stamps.
~~~~

### `compare.late`

~~~~text
late(ref, runs)
    By how much the reference's stamps are late, s, and its sigma, from the runs [Trajectory or None, ...] of one system: the median of the first
    three that tell. Runs of one system share its errors: their clocks differ by under 1 ms, and more of them do not make sigma smaller. (nan, inf) where no run turns enough to tell.
~~~~

### `compare.compare`

~~~~text
compare(A, B, refs, names=('A', 'B'), align='se3', max_dt=0.01, cover=0.9, clock=0.0, registry=None, error='ate_m')
    The verdict on trajectories: A and B {sequence: [Trajectory or None, ...]}, refs {sequence: Trajectory}. align as in eval.align.
    error: the one error the verdict is about, a name of ERRORS. It names what is compared and nothing else is in the verdict.
    clock: by how much the reference's clock may be wrong, s. All runs are scored again with it early and late by that much, and a verdict that does
    not survive both is withdrawn. So is one that does not survive the clock that the runs of both systems give the reference.
    Whole poses are paired and none is interpolated: an offset below half the time between two poses changes no score, and its error stays in all.
    registry: the file of read_registry, for a note on what the sequences were used for.
~~~~

## `slamfoundry.eval`

`slamfoundry/evaluation/eval.py`

- Independent answer: `tests/test_eval.py`: evo, a worked example of Umeyama
- Real data: course chapter 02, KITTI and EuRoC
- Held back: none

~~~~text
Trajectory scoring (chapter 02): association, alignment, ATE, RPE and the KITTI segment metric.

Trajectories are arrays of 4x4 poses T_WB(i) (body in world) with timestamps in seconds.
~~~~

Constants: `MODES = ('se3', 'sim3', 'yaw', 'none')`

Also here, from elsewhere in slamfoundry: `NS` (core.time), `apart` (core.time), `check_step` (core.time), `inv_T` (core.pose), `rotation_angle` (core.pose), `shift` (core.time), `to_ns` (core.time), `umeyama` (core.pose)

### `eval.associate`

~~~~text
associate(t_ref, t_est, max_dt, offset=0.0)
    Pair estimate times (shifted by offset) with reference times that are at most max_dt away, each used at most once. Every estimate takes its
    nearest reference time. Of several with the same nearest one, the closest keeps it (of equals the first), and the others are paired with
    reference times that are nobody's nearest: as many of them as can be, and of those pairings the least sum of |dt|. An estimate that has its
    nearest time is never moved off it, even where that would make room for one pair more: one pose too many at the end of a run could then move
    every pair of the run by one. Returns index arrays (i_ref, i_est), in increasing time.
    Both inputs must be sorted. The nearest-neighbour rule follows the TUM benchmark tools [@sturm2012benchmark].
    max_dt and offset have the unit of the times. Two types.Trajectory objects can be given instead: their integer stamps are
    compared, and max_dt and offset are in seconds. Warns when nothing matches because of the clocks or the units.
~~~~

### `eval.yaw_align`

~~~~text
yaw_align(X, Y)
    Rotation about z only, plus translation: the 4-DoF alignment for visual-inertial runs, where gravity
    makes roll and pitch observable. The z residual does not depend on the yaw, so the yaw solves a 2D problem.
~~~~

### `eval.align`

~~~~text
align(T_ref, T_est, mode='se3')
    Return T_est moved into the reference frame, and the (c, R, t) used.
    mode: 'se3' (rotation and translation), 'sim3' (plus scale), 'yaw' (4-DoF), 'none'.
    The fit uses positions only, as in the TUM and evo tools.
~~~~

### `eval.ate`

~~~~text
ate(T_ref, T_est)
    Absolute trajectory error: per-pose position error (m) after alignment, and its RMSE.
~~~~

### `eval.rpe`

~~~~text
rpe(T_ref, T_est, delta=1)
    Relative pose error over a fixed frame gap: E_i = (Q_i^-1 Q_{i+d})^-1 (P_i^-1 P_{i+d}).
    Returns translation errors (m) and rotation errors (rad). Independent of any global alignment.
~~~~

### `eval.path_length`

~~~~text
path_length(T)
~~~~

### `eval.kitti_segment_errors`

~~~~text
kitti_segment_errors(T_gt, T_est, lengths=(100, 200, 300, 400, 500, 600, 700, 800), step=10)
    The KITTI odometry metric, re-implemented from the devkit's evaluate_odometry.cpp [@geiger2012kitti]:
    for every 10th first frame and each length L, the last frame is the first one whose ground-truth path distance
    exceeds L; the error of the relative pose over that segment is divided by L.
    Returns an array of rows (first_frame, L, t_err per metre, r_err in rad per metre), with no row if the path is too short.
~~~~

### `eval.kitti_score`

~~~~text
kitti_score(T_gt, T_est)
    Mean translation error (fraction of distance) and mean rotation error (rad/m) over all segments, the two
    numbers the devkit writes to stats.txt. Multiply by 100 for percent; by 180/pi * 100 for deg per 100 m.
~~~~

## `slamfoundry.exam`

`slamfoundry/evaluation/exam.py`

- Independent answer: `tests/test_exam.py`: GTSAM, a published hash
- Real data: course chapter 36, EuRoC
- Held back: none

~~~~text
The exam's graders (chapter 36).

Each grader takes a reader's answer, computes its own reference from public data where it can (the EuRoC ground
truth, GTSAM's optimum of a pose graph) and from the answer key where the answer must stay secret (task 1's time base
and scale, task 4's fault labels), and returns rows (quantity, yours, reference, tolerance, ok). Tolerances come from
chapters/36-exam/tolerances.json, written before any attempt. The key lives outside the repository; the repository
holds only a salted SHA-256 of each task's part of it, and `open_key` refuses a key that does not match.

    rows = grade_task2(read_poses("task2_poses.txt"), read_edges(g2o), *task2_reference(read_edges(g2o)), tol["task2"])
    print(table(rows)); passed = all(r["ok"] for r in rows)
~~~~

Constants: `RUN_KEYS = ('t', 'R', 'p', 'v', 'bg', 'ba', 'n_tracks', 'n_stereo', ...`, `KINDS = ('none', 'scale change', 'position jump', 'time offset ch...`

Also here, from elsewhere in slamfoundry: `R_to_quat` (core.pose), `quat_to_R` (core.pose)

### `exam.digest`

~~~~text
digest(part, salt)
    Salted SHA-256 of one task's part of the key, over its canonical JSON (sorted keys, no spaces).
~~~~

### `exam.open_key`

~~~~text
open_key(path, committed)
    The answer key at `path`, after checking each task's part against the committed digests.
~~~~

### `exam.read_tum`

~~~~text
read_tum(path)
    TUM trajectory 't x y z qx qy qz qw' (quaternion scalar last) to t (n,) and T (n, 4, 4).
~~~~

### `exam.write_tum`

~~~~text
write_tum(path, t, T)
~~~~

### `exam.save_run`

~~~~text
save_run(path, o)
    A faults.run output as task 4 hands it out: the logged outputs only. No configuration, no ground truth, and
    the loop factors without the flag that marks an injected one.
~~~~

### `exam.load_run`

~~~~text
load_run(path)
    A task 4 run as the dict slamfoundry.faults.signature reads.
~~~~

### `exam.row`

~~~~text
row(name, yours, ref, tol, ok)
~~~~

### `exam.table`

~~~~text
table(rows)
~~~~

### `exam.task1_reference`

~~~~text
task1_reference(t_est, T_est, t_gt, T_gt, epoch, max_dt=0.01)
    The estimate on the ground truth's clock (t + epoch), Sim(3)-aligned: scale c (metres per estimate unit),
    ATE RMSE (m) and the number of pairs. slamfoundry.repro.score, the course's scorer.
~~~~

### `exam.distance_flown`

~~~~text
distance_flown(t, t_gt, T_gt)
    Ground-truth path length (m) from the first ground-truth sample to time(s) t on the ground truth's clock: the
    length of the polyline through the ground-truth positions (200 Hz), linearly interpolated in time between samples,
    held at the ends outside them. Task 1 scores the hidden time by it: a scale change shows only in proportion to
    the distance flown after it.
~~~~

### `exam.grade_task1`

~~~~text
grade_task1(ans, key, t_est, T_est, t_gt, T_gt, tol)
    ans: the reader's task1.json; key: the key's task1 part; tol: tolerances.json's task1 part. The kind of the hidden
    defect is stated in the task since 2026-12-22 and not graded. The time's error is the ground-truth distance flown
    between it and the key's (distance_flown, on the key's epoch), against tol['hidden_time_m'].
~~~~

### `exam.read_edges`

~~~~text
read_edges(path)
    EDGE_SE2 lines of a g2o file: i, j (m,), z (m, 3) as (x, y, theta), information (m, 3, 3).
~~~~

### `exam.wrap`

~~~~text
wrap(a)
~~~~

### `exam.spec_residual`

~~~~text
spec_residual(x, e)
    The specification's residual of every edge, e_ij = (dx, dy, wrap(dtheta)) of Z_ij^-1 X_i^-1 X_j, where X is a
    pose (x, y, theta). It is the error g2o's EDGE_SE2 and GTSAM's BetweenFactorPose2 compute.
~~~~

### `exam.spec_cost`

~~~~text
spec_cost(x, e)
    F(X) = sum e^T Omega e over all edges.
~~~~

### `exam.odometry_start`

~~~~text
odometry_start(e, n)
    The specification's start: pose 0 at the origin, each next pose the previous composed with edge (k, k+1).
~~~~

### `exam.spec_jacobian`

~~~~text
spec_jacobian(x, e)
    Jacobian of the whitened residual L e (L^T L = information) with respect to the poses 1..n-1 (pose 0 held),
    poses perturbed additively in (x, y, theta). Sparse, (3m, 3(n-1)).
~~~~

### `exam.task2_reference`

~~~~text
task2_reference(e, max_iter=500)
    The minimum of the specification's cost from the specification's start: GTSAM 4's Levenberg-Marquardt first
    (pose 0 held by a 1e-6 prior), then Gauss-Newton with the exact Jacobian (spec_jacobian) until no step exceeds
    1e-12. GTSAM alone stops short: its BetweenFactorPose2 leaves the Jacobian of its local coordinates out (the
    chapter 13 finding for Pose3), so its fixed point is not the minimum of F. Returns x* (n, 3), F(x*) and GTSAM's
    own answer, which validate.py uses as a known wrong answer.
~~~~

### `exam.gauge_align`

~~~~text
gauge_align(x, x_ref)
    x moved rigidly so that its pose 0 equals x_ref's (the specification holds pose 0; this forgives a reader who
    held another pose or none).
~~~~

### `exam.grade_task2`

~~~~text
grade_task2(x, e, x_ref, F_ref, tol)
~~~~

### `exam.grade_task3`

~~~~text
grade_task3(t, T, mode, t_gt, T_gt, tol)
    ATE RMSE of the reader's trajectory against the ground truth, paired within 10 ms and aligned in SE(3) (Sim(3)
    for a monocular visual-only answer), and the share of the flight it covers.
~~~~

### `exam.grade_task4`

~~~~text
grade_task4(ans, labels, tol)
~~~~

### `exam.passed`

~~~~text
passed(rows, task)
    Task 4 passes on its count row; every other task needs every row.
~~~~

## `slamfoundry.reference`

`slamfoundry/evaluation/reference.py`

- Independent answer: `tests/test_reference.py`: made-up recordings with a known clock and scale
- Real data: `docs/known-issues.md`: EuRoC V1_03 and TUM-VI, first checks FAILED
- Held back: `docs/known-issues.md`: TUM-VI room3, after repairs

~~~~text
Is a reference trajectory fit to judge others? Its clock, its frame and the length of its steps, checked against a second sensor.

A score against a reference is taken as the error of the system. Part of it can be the reference's own: a clock that runs
late, poses of another sensor's frame, a stretch where it is simply wrong. EuRoC's Vicon stamps are 11 ms late on V1_01 and
0.21 s early on V2_01 (chapter 21), and KITTI 00's poses are a fifth too long over the first frames (docs/known-issues.md).

    against_gyro(t_ref, R_ref, t_imu, gyro)          clock, rotation, and the ratio of the turn angles
    against_poses(t_ref, T_ref, t, T)                clock, rotation, and stretches with wrong step lengths

Both return a Report: print it, or read `faults` (what is wrong) and `unknown` (what these data cannot tell). The method is
one regression. Over a window of time, the rotation of the reference and that of the sensor differ only by the fixed rotation
between the two frames, the clock offset, and for a gyroscope its bias and scale. A window's difference is linear in small
errors of these, so all come from one robust least-squares fit, each with a sigma. A window is 0.2 s long or two poses of the
reference. Against poses a second fit takes windows of 1 s, shorter where fewer than 20 would fit one after the other, and is
reported where it gives the clock less than half the sigma of the first. How much the turn rate changes within 0.2 s is little
more than the noise of a rotation read at 10 Hz, so with an error of its own in each pose the long windows pin the clock two to
five times better. The error of an odometry that walks grows with the window, and there they gain nothing. sigma is taken from the scatter of the
windows and not from a stated noise (the sandwich estimate), and `shows` is the smallest error that would have been
noticed four times in five. The rotation's sigma holds 0.1 deg more, UNSEEN: between pieces of one EuRoC flight the frame moves by that much, which the scatter within a piece cannot show.

What it cannot do. It finds a difference between two sensors and cannot say which of them is wrong; a third one can. A gyroscope says nothing
about positions, and neither check sees a drift that builds up slowly, for that is what the second sensor does as well.
Without turns there is no clock and no rotation to find, and about an axis that was the only one turned around the rotation
is open. If the reference was made with the second sensor, as EuRoC's state_groundtruth was with the IMU, the
check says less than its sigma claims.
~~~~

Constants: `LEVEL = 0.01 / 4`, `SURE = norm.isf(LEVEL / 2)`, `BLIND = (0.05, np.radians(5))`, `LEAST = (0.002, np.radians(1), 0.01)`, `LONG = 1.0`, `UNSEEN = np.radians(0.1)`

### `reference.Report`

~~~~text
Report
    fields: clock: float = np.nan; clock_sigma: float = np.inf; drift: float = np.nan; drift_sigma: float = np.inf; middle: float = np.nan; covers: float = 0.0; rotation: np.ndarray = None; off: np.ndarray = field(default_factory=lambda : np.full(3, np.nan)); off_sigma: np.ndarray = field(default_factory=lambda : np.full(3, np.inf)); ratio: float = np.nan; ratio_sigma: float = np.inf; stretches: list = field(default_factory=list); windows: int = 0; faults: list = field(default_factory=list); unknown: list = field(default_factory=list)
    clock: stamps of the reference minus stamps of the sensor for the same moment, s, in the middle of what both cover; at(t) gives it for any
    stamp t of the sensor. drift: how much it grows per second, because two clocks never run at the same speed. rotation: R_sensor_ref, vectors of the
    reference's body frame into the sensor's. off: the rotation vector from the stated rotation to that one, in the sensor's axes, rad. ratio:
    turn angles of the reference over those of the gyroscope, or its step lengths over those of the other trajectory. The
    _sigma of each has the same unit. stretches: (from, to, length in the reference, length by the sensor), s of the sensor's clock and m.

  .at(t)
      The clock at stamps t of the sensor.

  .shows
      The smallest clock error (s), rotation error (rad, about the worst axis) and error of the ratio that these data show.
~~~~

### `reference.against_gyro`

~~~~text
against_gyro(t_ref, R_ref, t_imu, gyro, R_imu_ref=np.eye(3), clock=0.0, span=2.0)
    The reference's orientations R_ref (n, 3, 3), body to world, at t_ref (s) against a gyroscope (m, 3), rad/s, at t_imu (s).
    R_imu_ref and clock are what you believe: the rotation from the reference's body frame into the IMU's, and how late the
    reference's stamps are. The offset is searched within span seconds of 0. Both stamps count from one origin.
~~~~

### `reference.against_poses`

~~~~text
against_poses(t_ref, T_ref, t, T, R_sensor_ref=np.eye(3), clock=0.0, span=2.0)
    The reference's poses T_ref (n, 4, 4) at t_ref (s) against another trajectory T (m, 4, 4) at t (s), from a sensor that
    the reference was not made with: LiDAR odometry, visual odometry. World frames may differ. R_sensor_ref and clock are what you
    believe, as in against_gyro. The distance between the two sensors is fitted, not needed. A trajectory of unknown scale can be given: ratio is then its scale.
~~~~

## `slamfoundry.repro`

`slamfoundry/evaluation/repro.py`

- Independent answer: `tests/test_repro.py`: answers worked out by hand
- Real data: course chapter 35, ORB-SLAM3 runs
- Held back: none

~~~~text
Reproducing a reported number (chapter 35): read a trajectory written by ORB-SLAM3, score it the way the paper
says it scored its own runs, and apply a verdict rule that was written down before the runs.

The scorer is slamfoundry.eval (chapter 02); this module adds only the reader, the per-run score and the verdict.
~~~~

Also here, from elsewhere in slamfoundry: `quat_to_R` (core.pose)

### `repro.read_orbslam3_euroc`

~~~~text
read_orbslam3_euroc(path)
    A file from ORB-SLAM3's System::SaveTrajectoryEuRoC: one row per tracked frame,
    'stamp_ns tx ty tz qx qy qz qw'. The quaternion is scalar-last (TUM order), unlike EuRoC's own csv, which puts
    w first. Visual-inertial modes write the IMU body pose T_WB; pure visual modes write the left camera T_WC.
    Returns t in seconds and T (N, 4, 4).
~~~~

### `repro.score`

~~~~text
score(t_gt, T_gt, t_est, T_est, mode='se3', max_dt=0.01, offset=0.0)
    ATE RMSE of one run after pairing by time and aligning with `mode` (see slamfoundry.eval.align).
    Returns a dict: ate (m), pairs, scale (the Sim(3) scale c, also when mode is not sim3), errors, indices.
~~~~

### `repro.verdict`

~~~~text
verdict(paper, runs, factor=1.5)
    The pre-registered rule of chapter 35. `runs` holds one ATE per run, np.inf for a failed run.
    Reproduced when the paper's value lies inside [min, max] of the runs and the median of the runs is within
    `factor` of the paper's value. If the true median of the runs were the paper's value, the chance that all n
    runs fall on one side of it is 2 * 0.5**n (0.002 for n = 10).
~~~~

### `repro.median_variance`

~~~~text
median_variance(n)
    Variance of the median of n standard normal draws, from 200 000 simulated sets (to about 0.5 %).
~~~~

### `repro.compare`

~~~~text
compare(paper, runs, n_paper=10, factor=1.5, level=0.05)
    How many times larger is our error than the paper's, q, when the paper gives only the median of its n_paper runs? The estimate
    is median(runs) / paper, and it scatters because both medians do. If the logarithm of the error is Gaussian, log q has the
    standard deviation s sqrt(v(n) + v(n_paper)), with s that of log(runs) and v = median_variance. s comes from n runs, so the bounds
    use Student's t with n - 1 degrees of freedom. Runs that fall into groups break the formula, because their median can jump the
    gap; so both medians are also drawn 2000 times from our own runs, and the wider bounds count. Each is wrong with probability `level`,
    about. The answer is 'reproduced' if q is
    below `factor`, else 'worse' if q is above 1, else 'cannot tell'. A failed run (np.inf) has no logarithm: the answer is then
    'worse' if the median is infinite, else 'cannot tell'.
~~~~

## `slamfoundry.score`

`slamfoundry/evaluation/score.py`

- Independent answer: `tests/test_score.py`: evo, errors counted by hand
- Real data: none
- Held back: none

~~~~text
How good is one estimate: ATE, RPE and the KITTI score, how much of the reference it covers, and whether the reference holds.

    r = score(ref, est)          ref, est: types.Trajectory, or two arrays (n, 4, 4) of equal length, paired one to one
    print(r)

or from files: python -m slamfoundry score ref.csv est.txt. `table` writes one row per estimate, `plot` the path and the error
over time. A comparison of two systems over repeated runs is slamfoundry.compare.

Two more questions, asked on their own: `losses(ref, est)`, how often the estimate was lost and how long it took to come back,
and `offsets(ref, est)`, how the error depends on a time offset between the two (--losses and --offset of the command).

The alignment fits positions, and ATE translation, the KITTI translation error aside, says nothing of attitudes: a median attitude error
above 30 deg is warned of, as of a wrong body frame.

The errors are those of the matched poses, and an estimate with fewer poses is judged at fewer moments. So the report says how many of the
reference's poses in the covered seconds have one, and warns when the estimate's poses lie far apart, or are missing here and there at its own
step: taking the bad poses out of a file lowers its errors and must not pass unseen.

The numbers are those of eval.py. Errors are in metres and degrees, std is that of the population. The relative error over d
frames is taken from every pose i to pose i + d of the matched ones. Over L metres, the partner of i is the pose whose distance
along the reference's path is nearest to L further, and pairs more than a tenth of L off are left out. Both are what evo does
with --all_pairs --pairs_from_reference [@grupp2017evo], so the two can be checked against each other. On KITTI's files the
two differ by up to 5e-6 m in the relative error: the rotations there have 7 digits, evo uses them as they are and the nearest
rotation is used here. With the same rotations they agree to 1e-12.
~~~~

Constants: `STATS = ('rmse', 'mean', 'median', 'std', 'min', 'max')`, `ERRORS = {'ate_m': 'ATE translation m', 'ate_deg': 'ATE rotation d...`, `FULL = 90`, `SPARSE = 5`, `APART = 0.25`, `HOLES = 0.05`, `TURNED = 30`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose), `project_to_SO3` (core.pose), `rigid_fault` (core.pose), `rotation_angle` (core.pose)

### `score.turned_text`

~~~~text
turned_text(median_deg)
    What to say of a median attitude error, or "" when there is nothing to say.
~~~~

### `score.kitti_file`

~~~~text
kitti_file(path)
    The poses (n, 4, 4) of a KITTI pose file, 12 numbers on a line, or None for a file of another kind. Such a file has no
    stamps. Its few digits are made up for by taking the nearest rotation.
~~~~

### `score.pairs`

~~~~text
pairs(T_ref, delta, metres)
    The index pairs (i, j) of the relative error: delta frames apart, or delta metres of the reference's path apart.
~~~~

### `score.Score`

~~~~text
Score
    fields: matched: int; of: tuple; cover: float; gap: tuple; scale: float; length: float; errors: dict; rpe_pairs: int; delta: str; align: str; kitti: tuple = None; segments: int = 0; reference: str = ''; timed: bool = True; name: str = 'estimate'; x: np.ndarray = field(default=None, repr=False); ref: np.ndarray = field(default=None, repr=False); ref_x: np.ndarray = field(default=None, repr=False); T_ref: np.ndarray = field(default=None, repr=False); T_est: np.ndarray = field(default=None, repr=False); e: np.ndarray = field(default=None, repr=False); in_cover: int = 0; warnings: list = field(default_factory=list)
    errors: {"ate_m": {"rmse": .., ...}, "ate_deg", "rpe_m", "rpe_deg"}, the last two missing if no pair is delta apart.
    cover: per cent of the reference's seconds that hold a matched pose, as compare counts them. gap: (length, from, to) of the
    longest stretch without one, s after the reference's first pose. kitti: (per cent, deg per 100 m), None where the path is
    not long enough. in_cover: the reference's poses in the seconds that hold a matched one, of which `matched` have an estimate. warnings: what
    to say of the estimate's density (with stamps) and of attitudes that are far off (turned_text). x, T_ref, T_est, e: time (or frame),
    matched poses, the estimate aligned, position errors, for a figure.
~~~~

### `score.score`

~~~~text
score(ref, est, align='se3', delta=1, metres=False, max_diff=0.01)
    The Score of est against ref. Trajectories are paired by their stamps, within max_diff seconds; arrays of poses are
    paired one to one and must be equally long. align as in eval.align. delta: frames, or metres of path if metres.
~~~~

### `score.losses`

~~~~text
losses(ref, est, lost=None, gap=1.0, align='se3', max_diff=0.01)
    How often the estimate was lost, both arguments types.Trajectory. A loss is a stretch of the reference longer than `gap`
    seconds without a trusted pose of the estimate, from the last pose before it to the first after it. A pose is not trusted
    where `lost`, one bool per pose of the estimate, is True (lio.Odometry.lost, KeyframeSLAM.pieces() < 0). Give a `gap` above
    the step of a sparse trajectory, such as keyframes.

    count, losses [{from_s, to_s, length_s, recovered}]: times in s after the reference's first pose; the last one is not
    recovered if the reference ends before a pose comes. recover_median_s and recover_max_s are over those that were.
    start_s: time before the first pose, if longer than gap; it is no loss. lost_share: the share of the reference's time in
    losses and in that start. longest_gap_s: the longest stretch without a pose, however short gap is. pieces: the runs of poses
    between the losses, each aligned to the reference on its own, because a system that started again may have started a world of
    its own: {from_s, to_s, poses, matched, length_m, ate_m}, ate_m None with fewer than three matched poses. pieces_ate_m is
    their RMSE over all matched poses. An alignment per piece hides the drift between pieces, and a short piece has a small
    error by construction.
~~~~

### `score.losses_text`

~~~~text
losses_text(r)
~~~~

### `score.offsets`

~~~~text
offsets(ref, est, align='se3', span=0.05, step=0.001)
    The ATE of est against ref, both types.Trajectory, with from -span to +span seconds added to the estimate's stamps, in
    steps of `step`. The reference's position is read off at the shifted time, linearly between its two poses, so offsets far
    below its own step can be told: with every other pose of KITTI 00 as the reference (5 Hz) and the rest as the estimate, 0
    and 20 ms put in are found to 1 ms, and the straight line itself costs 1.2 cm of ATE. Poses whose span reaches past the
    reference's ends or into a hole of it (a step above 5 of its usual ones and above 0.1 s) are left out,
    so that every offset is scored on the same poses.

    offset_s: the seconds to add to the estimate's stamps that give the least error; positive: they are early. None where the
    error does not change with the offset (standing still, or a straight line at constant speed, where the alignment takes the
    shift up). rmse, rmse_0: the error there and at 0. at_edge: the least is at an end of the range, so it may be further out.
    warning, also given by the warnings module: what to think of an offset that is not 0. A small one with rmse close to
    rmse_0 is within the noise of the estimate; the two numbers are there to tell.
~~~~

### `score.offsets_text`

~~~~text
offsets_text(r)
~~~~

### `score.to_json`

~~~~text
to_json(data, path=None)
    data, of dicts, lists, numbers and arrays, as JSON text, also written to path. JSON has no infinity: an infinite number
    is the string "inf" or "-inf", and NaN is null.
~~~~

### `score.rows`

~~~~text
rows(results)
    [{column: value}] of Scores, or of (name, why it failed) pairs.
~~~~

### `score.table`

~~~~text
table(results, path)
    One row per estimate: every column of rows() to .csv with all digits; to .md and .tex the rmse of each error, the
    cover, the KITTI score and why one failed, which fits a page.
~~~~

### `score.plot`

~~~~text
plot(results, path)
    A row per estimate: the path seen from above, coloured by the position error, and that error over time, grey where
    there is no pose. Needs Matplotlib (the extra `labs`). The file's kind follows its ending: .pdf, .png, .svg.
~~~~

## `slamfoundry.stress`

`slamfoundry/evaluation/stress.py`

- Independent answer: `tests/test_stress.py`: made-up recordings with faults counted by hand
- Real data: none
- Held back: none

~~~~text
Does a system survive a bad recording? Faults are put into a recording, any system runs on each, and the table says what it
made of them: the error, the losses and what broke.

    r = stress(system, recording, ref, seed=0)      system(recording) -> types.Trajectory, or (Trajectory, lost: one bool per pose)
    print(r); r.json("stress.json")

A recording is {stream: (stamps, data)}: int64 ns, strictly increasing, and as many items. The faults know three streams: "image",
an array or a tuple of arrays per item (left, right); "scan", an (n, 3+) array of points per item; "imu", any sample. The system
is called once per case and has to start afresh each time. ref is the reference as a Trajectory, stamps on the recording's clock.

    black        the images are all zero for `size` seconds
    dropped      every stream but the IMU loses its items for `size` seconds
    blocked      for `size` seconds every point of a scan is 0.5 m from the sensor, as with something over it
    imu_gap      the IMU's samples of `size` seconds are missing
    time_offset  the IMU's stamps are all `size` seconds later, against the other streams

The place of a fault is drawn from the seed, in the middle half of the recording, so the same seed gives the same faults. The time
a fault takes away counts as the system's too: after `dropped` there is no pose for `size` seconds, which longer than `gap` is a
loss. An offset between the clocks of one sensor and the reference is another question, answered by score.offsets.

A system whose map breaks into pieces, each in a world of its own, gives the poses of every piece and leaves out the lost
frames: ate_m then carries the breaks, pieces_ate_m scores each stretch between losses on its own. A KeyframeSLAM s whose
s.trajectory() gives one piece and NaN for the rest would show the others as lost.

For another system, give a function of the recording: kiss_icp here runs KISS-ICP [@vizzo2023kiss] on the scans. Stored runs
of a system, such as ORB-SLAM3's trajectory files, need no adapter: score and compare read them.

From the command line: python -m slamfoundry stress module:function, the function giving (system, recording, ref).
~~~~

Constants: `SIZES = {'black': 2.0, 'dropped': 1.0, 'blocked': 2.0, 'imu_gap':...`, `NEEDS = {'black': 'image', 'blocked': 'scan', 'imu_gap': 'imu', '...`

Also here, from elsewhere in slamfoundry: `Trajectory` (core.types)

### `stress.inject`

~~~~text
inject(recording, fault, size=None, seed=0)
    (the recording with one fault, the fault's onset in s after the recording's first stamp or None, the number of items it
    changed or took). size in seconds, default SIZES[fault]. The caller's recording is left as it is.
~~~~

### `stress.Stress`

~~~~text
Stress
    fields: rows: list; seed: int; gap: float; align: str
    rows: one dict per case, the clean recording first. fault, size (s), onset_s, frames_hit; poses given; ate_m, cover_percent
    (score.score, lost poses left out); losses, lost_share, longest_gap_s, pieces_ate_m (score.losses); error: what the system raised or why
    there is no score, else "". A value that could not be had is None.

  .json(path=None)
~~~~

### `stress.stress`

~~~~text
stress(system, recording, ref, faults=None, seed=0, align='se3', gap=1.0)
    The Stress of system on the clean recording and with each fault in turn. faults: names, or (name, size in s), default all
    that the recording's streams allow. gap as in score.losses.
~~~~

### `stress.kiss_icp`

~~~~text
kiss_icp(recording, max_range=100.0, voxel=None)
    KISS-ICP (its own package, pip install kiss-icp) on the recording's scans: the Trajectory of the sensor, one pose per scan,
    the first the identity. The scans carry no time per point, so none is de-skewed. One thread, so that the same scans give the
    same poses. voxel: m, default max_range / 100 as KISS-ICP chooses it.
~~~~

## `slamfoundry.consistency`

`slamfoundry/diagnostics/consistency.py`

- Independent answer: `tests/test_consistency.py`: closed forms, Monte Carlo
- Real data: course chapter 32, EuRoC V2_01
- Held back: none

~~~~text
Consistency of an estimator's covariance (chapter 32): NEES and NIS with chi-square bounds and the smallest
inflation a test can detect, the exact expected NEES of a linear filter whose model is wrong, recovery of marginal
covariances from the Cholesky factor of a solved graph, and an MSCKF run that keeps the velocity covariance.

Conventions: the error is e = x_est - x_true (Barfoot's e_hat, eq. 5.9); the covariance P is the estimator's own.
A graph's information matrix is H = R^T R with R upper triangular (Kaess and Dellaert, eq. 3).
~~~~

Also here, from elsewhere in slamfoundry: `nees` (estimation.filters)

### `consistency.nis`

~~~~text
nis(nu, S)
    Normalised innovation squared nu^T S^-1 nu (Barfoot eq. 5.14): the same formula as nees, on an innovation.
~~~~

### `consistency.band`

~~~~text
band(n, d, p=0.95)
    Two-sided band, probability p, on the MEAN of n independent NEES values of dimension d: the sum is chi2(n d)
    (Barfoot eq. 5.13), so the mean lies in chi2.ppf((1 -+ p) / 2, n d) / n. # eq-nees-band
~~~~

### `consistency.mde`

~~~~text
mde(n, d, p=0.95, power=0.8)
    Smallest variance factor lambda the band of `band(n, d, p)` detects with the given power, when the true error
    covariance is lambda P: the mean NEES is then lambda chi2(n d) / n, so it leaves the top of the band with
    probability `power` once lambda >= hi / chi2.ppf(1 - power, n d), and the bottom once
    lambda <= lo / chi2.ppf(power, n d). Returns (overconfident factor > 1, over-conservative factor < 1). # eq-nees-mde
~~~~

### `consistency.gauge_info`

~~~~text
gauge_info(P, N, P0, N0)
    How much information an estimator has gained along directions that its sensors cannot measure: the largest eigenvalue of
    G0^-1/2 G G0^-1/2 with G = N^T P^-1 N. P is the covariance of the newest state and N (d, k) the unmeasurable directions at the
    point where that state is linearised; P0 and N0 are those of the start. For an inertial camera they are the position and the
    yaw (vio.null_basis). At most 1 for a consistent estimator; above 1 it claims to know what it never saw, whatever its NEES
    says: a start with a small covariance hides the fault from both. # eq-gauge-info
~~~~

### `consistency.expected_nees`

~~~~text
expected_nees(F, H, Q, R, P0, A, C, Qt, Rt, T, S0, mu0, xhat0, measure)
    A Kalman filter with model (F, H, Q, R, P0) runs on a truth y_k = A y_{k-1} + w, w ~ N(0, Qt), measured as
    z = C y + n, n ~ N(0, Rt), at the steps where measure[k] is True; T maps the truth to the filter's state.
    The stacked vector s = (x_hat, y) is linear and Gaussian, so its mean and covariance propagate exactly:
        predict  s <- diag(F, A) s + (0, w)
        update   x_hat <- (I - K H) x_hat + K C y + K n          (K from the model, not the truth)
    and the error e = x_hat - T y has mean m and covariance Sigma, so E[NEES] = tr(P^-1 Sigma) + m^T P^-1 m.
    # eq-nees-expected
    y_0 ~ N(mu0, S0); x_hat_0 is fixed. Returns per step: the filter's P, the true error covariance Sigma, the error
    mean m, E[NEES], and E[NIS] at the measured steps (NaN elsewhere).
~~~~

### `consistency.cov_from_factor`

~~~~text
cov_from_factor(R)
    Entries of Sigma = (R^T R)^-1 on the pattern of the upper-triangular factor R (sparse), and nothing else
    (Kaess and Dellaert, eqs. 6 and 7, after Golub and Plemmons). Rows are processed from the last to the first;
    row i needs Sigma on J x J, J the columns right of i where row i of R is nonzero, and those entries lie on the
    pattern because J is a clique of the filled graph, so they were computed earlier: # eq-cov-recursion
        sigma_ij = -(1 / r_ii) sum_{k in J} r_ik sigma_kj                 for j in J
        sigma_ii =  (1 / r_ii) (1 / r_ii - sum_{k in J} r_ik sigma_ki)
    The closure holds for the symbolic fill; H and R are stored without their exact zeros, so a hole can appear, and
    off_pattern fills it by the same recursion. Returns an n x n array, NaN where nothing was needed. ponytail: dense storage for the n^2 slots, written only on the
    pattern; a dict of rows is the upgrade when n^2 floats no longer fit.
~~~~

### `consistency.sqrt_factor`

~~~~text
sqrt_factor(H)
    Upper-triangular R with R^T R = H[p][:, p], and the fill-reducing order p (SuperLU's minimum degree on
    H + H^T, the ordering opt._solve uses). With symmetric mode and no off-diagonal pivoting the factor of an SPD
    matrix is L U with U = D L^T, so R = D^(-1/2) U.
~~~~

### `consistency.off_pattern`

~~~~text
off_pattern(Sg, R, i, l)
    One entry sigma_il off the pattern, by the same row recursion (Kaess and Dellaert, pdf p. 3: entries where R is
    zero "can easily be calculated" the same way): sigma_il = -(1 / r_ii) sum_{j in J(i)} r_ij sigma_jl, recursing
    into any sigma_jl not yet known. Writes into Sg (both triangles) and returns the value.
~~~~

### `consistency.marginals`

~~~~text
marginals(H, blocks, dim)
    Diagonal blocks (dim x dim) of H^-1 for the variables in blocks, from the sparse factor and cov_from_factor:
    the sparse alternative to opt.marginal_cov's column solves. A block can have entries off the pattern when H holds
    exact zeros inside it (a pose seen by one factor with a diagonal noise model); those come from off_pattern.
    Returns (list of blocks, number of entries on the pattern, number computed off it).
~~~~

### `consistency.run_msckf_cov`

~~~~text
run_msckf_cov(frames, cam, x0, P0, imu, noise, n_clones=10, fej=True)
    slamfoundry.vio.run_msckf, keeping the 15 x 15 IMU-state covariance (theta, p, v, b_g, b_a) at every frame instead
    of the 6 x 6 pose block, so the velocity NEES can be computed. ponytail: a copy of run_msckf's loop because that
    function returns P[:6, :6] only; fold into vio when that module may change.
~~~~

## `slamfoundry.faults`

`slamfoundry/diagnostics/faults.py`

- Independent answer: `tests/test_faults.py`: hand answers
- Real data: course chapter 34, EuRoC V2_01 and V2_02
- Held back: course chapter 34: the runs on V2_02

~~~~text
Fault injection and signature reports (chapter 34).

One system, chapter 20's stereo-inertial sliding window on EuRoC, run on a segment of keyframes with one fault
injected into its inputs. A run returns the outputs a deployed system would log (keyframe states, per-keyframe
residuals, the IMU factor's chi^2, track counts, keyframe spacing, processing time, the loop factors of a pose-graph
stage) and, kept apart, its error against ground truth. `signature` reduces those outputs to a few numbers without
ground truth; `diagnose` names the fault from them with fixed thresholds.

    cfg = segment("V2_01_easy", k0=100, n=300)
    out = run(inject(cfg, "time_offset", 0.010, seed=3))
    sig = signature(out); label = diagnose(sig, thresholds)

Chapter 36 reuses this module for its task 4.
~~~~

Constants: `FAULTS = ['clean', 'time_offset', 'intrinsics', 'bias_step', 'dyna...`, `SIG_EU = [0.01] * 3 + [0.001] * 3 + [0.05] * 3 + [0.005] * 3 + [0....`, `SIG_LOOP = np.r_[np.full(3, 0.01), np.full(3, 0.02)]`, `NEW_ID = 10000000`, `ORDER = [('dropped', 'gap', 1), ('texture', 'tracks_min', -1), ('...`

Also here, from elsewhere in slamfoundry: `inv_T` (core.pose)

### `faults.frontend`

~~~~text
frontend(seq)
    Chapter 20's front end on a whole EuRoC sequence (vio.klt_tracks on rectified stereo), cached on disk.
    Returns tracks [(t, ids, z)], K, b, T_BC (rectified left camera in the body).
~~~~

### `faults.segment`

~~~~text
segment(seq, k0=0, n=None)
    A clean run configuration: keyframes k0 .. k0+n of seq (n None: to the end).
~~~~

### `faults.inject`

~~~~text
inject(run_config, fault, magnitude, seed=0)
    The run configuration with one fault. Magnitudes: time_offset s; intrinsics a relative focal-length error
    (seed even) or a k1 error (seed odd); bias_step m/s^2 on the accelerometer; dynamic the number of object points;
    texture the fraction of the image width left; dropped the gap in s; false_loop the loop's translation error in
    m. The seed places the fault in the segment (onset, axis, object, loop pair).
~~~~

### `faults.apply`

~~~~text
apply(cfg, fe, imu, gt)
    The inputs of one run with its fault applied: tracks, imu, the K the estimator uses, and a description of
    the fault in keyframe indices (for figures; the signature never reads it).
~~~~

### `faults.LoggedWindow`

~~~~text
LoggedWindow(*a, **k)
    is a vio.Window
    vio.Window that records, for each keyframe as it leaves the window, the residuals of its observations at
    the final estimate, and the processing time of every add().

  .add(t, ids, z, pim=None, x_guess=None)

  .marginalize()

  .flush()
~~~~

### `faults.run_window_logged`

~~~~text
run_window_logged(frames, cam, x0, imu, prior_sig, noise=vio.Noise(), n_win=10)
    vio.run_window with LoggedWindow; the same steps in the same order.
~~~~

### `faults.loop_stage`

~~~~text
loop_stage(t, Tw, gt, cfg, sig_odo, gap_s=5.0, radius=0.5, max_loops=6)
    Pose graph over the keyframes: odometry factors from consecutive estimated poses (sigma sig_odo: rad, m),
    loop factors where the ground-truth positions come within `radius` m more than gap_s apart (measured from ground
    truth with SIG_LOOP noise: a place recognition that is right), plus one false loop if the fault says so.
    Returns the loop factors with, for each:
      chi2       e^T (S_odo + S_loop)^-1 e of the disagreement e = Log(Z^-1 T_i^-1 T_j) between loop and odometry
                 before the solve, S_odo the odometry's covariance propagated from i to j (lie.propagate_cov): chi^2
                 with 6 dof when both noises are the stated ones # eq-atlas-loopgate
      chi2_post  the loop factor's own residual after the solve, whitened by S_loop alone; never above chi2 for a
                 single loop, and not chi^2 with 6 dof. It was the gate until 2026-12-22 (chapter 34, ledger)
      cost       the solved graph's sum of squares; for a single loop, chi2 to first order
~~~~

### `faults.run`

~~~~text
run(cfg, sig_odo=(0.002, 0.005), cache=True)
    Run one configuration. Returns a dict of standard outputs (per keyframe: t, R, p, v, bg, ba, n_tracks,
    n_stereo, new_frac, res_px, res_in, res_out, out_frac, rot_a, rot_B, imu_chi2, w_cam (gyro rate in the camera
    frame minus the estimated bias), ms; and loops) and, under 'truth', what needs ground truth (ate_m, err_m, info).
    The estimator's part is cached under $SLAM_EXTRA/ch34_cache by configuration and the source of this module; the
    loop stage runs every time, with sig_odo (rad, m per keyframe) as its odometry noise.
~~~~

### `faults.gyro_at`

~~~~text
gyro_at(t_imu, gyro, t, half=0.0051)
    Mean gyro sample within `half` s of t; the nearest sample if there is none (an image stamped outside the log).
~~~~

### `faults.odo_sigma`

~~~~text
odo_sigma(runs)
    Per-keyframe odometry noise (rad, m) for the loop stage: the RMS over clean runs of the relative-pose error
    between consecutive keyframes against ground truth, per axis.
~~~~

### `faults.hp`

~~~~text
hp(x, half=4)
    x minus its centred moving average over 2 half + 1 samples (edges: the available samples).
~~~~

### `faults.offset_estimate`

~~~~text
offset_estimate(rot_a, rot_B, w_cam, skip=20)
    eq-atlas-offset: the time offset that best explains the per-keyframe rotational residual by the high-passed
    camera rate, d = sum w^T a / sum w^T B w (s). a = sum J^T r, B = sum J^T J over a keyframe's observations, with J
    the flow of a small camera rotation (eq-atlas-rotflow).
~~~~

### `faults.loop_test`

~~~~text
loop_test(chi2_values, dof=6, p=0.99)
    True for each loop factor whose chi^2 (loop_stage's innovation test) exceeds the chi^2 bound (dof, p).
~~~~

### `faults.signature`

~~~~text
signature(o, skip=20)
    Numbers from a run's outputs alone (no ground truth, no knowledge of the fault). skip: keyframes of the
    initialisation left out.
~~~~

### `faults.features`

~~~~text
features(sig, ref)
    Signature plus the two features measured against a clean reference: |offset - ref| and |radial - ref|.
~~~~

### `faults.fit_thresholds`

~~~~text
fit_thresholds(clean_sigs, margin=1.25)
    Thresholds from clean runs only: for a feature that grows with its fault, margin times the largest clean
    value; for track counts, the smallest clean value over the margin. The false-loop feature keeps its chi^2 bound
    (1.0). Also returns the clean reference for offset and radial.
~~~~

### `faults.diagnose`

~~~~text
diagnose(sig, model)
    The first rule in ORDER whose feature crosses its threshold names the fault; none: clean.
~~~~
