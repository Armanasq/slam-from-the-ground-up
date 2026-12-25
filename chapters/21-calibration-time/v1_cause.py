# Run: set -a; source .env.local; set +a; python chapters/21-calibration-time/v1_cause.py   (about 15 min)
"""Cause of the chapter 21 V1 FAIL (Vicon rotations against the gyro, t_d 0.2116 s against 0.2140 +- 0.002 s).
Is it the solver (a start-dependent stop on a flat cost) or the cost itself? Solve (td, phi, bg) from starts 206 to
218 ms with (a) Huber with its scale frozen at the first iteration, (b) plain least squares, (c) Huber with one fixed
scale for both basins, and compare the cost at the two minima. Result 2026-12-20: two local minima in every variant,
about 211.3 and 213.5-213.7 ms; the lower cost is at 211.3 ms (Huber 904.8 against 906.9), and validate.py's start
(the coarse grid, 210 ms) lies in that basin. So the solver reaches the global minimum: not a solver defect."""
import numpy as np, os
from slamfoundry import calib, datasets, features as ft
print("load", os.getloadavg(), flush=True)
SEQ = "V2_01_easy"
ti, gy, ac = datasets.euroc_imu(SEQ)
t_c, _, _, _ = ft.euroc_camera_poses(SEQ)
tv, Tv, T_BS = datasets.euroc_vicon(SEQ)
mv = (tv > t_c[0] - 1) & (tv < t_c[-1] + 1)
tv_, Rv = tv[mv][::10], Tv[mv][::10, :3, :3]
imu = (ti, gy, ac); R0 = T_BS[:3, :3]
keep = (tv_ - 0.5 > ti[0]) & (tv_ + 0.5 < ti[-1]); tc, Rc = tv_[keep], Rv[keep]
f = lambda x: calib.rot_residuals(x, tc, Rc, imu, R0).ravel()
h = np.r_[1e-4, np.full(6, 1e-6)]
def solve(td0, mode, iters=40):
    x = np.r_[td0, np.zeros(6)]; sig = None
    for _ in range(iters):
        r = f(x)
        if mode == "ls": w = np.ones_like(r)
        else:
            if mode == "fixed": sig = SIG
            elif sig is None: sig = 1.4826 * np.median(np.abs(r))
            a = np.abs(r) / sig; w = np.where(a <= 1.5, 1.0, 1.5 / a)
        J = calib._jac(f, x, h); H = J.T @ (w[:, None] * J)
        dx = -np.linalg.solve(H, J.T @ (w * r)); x += dx
        if np.abs(dx).max() < 1e-10: break
    return x, sig
huber = lambda x: (lambda a: np.where(a <= 1.5, 0.5 * a**2, 1.5 * a - 1.125).sum())(np.abs(f(x)) / SIG)
for mode in ("frozen", "ls"):
    for td0 in (0.206, 0.210, 0.214, 0.218):
        x, sig = solve(td0, mode)
        print(f"{mode:6s} start {td0*1e3:.0f} ms -> {x[0]*1e3:.3f} ms  sigma {sig}", flush=True)

SIG = 6.416e-3      # the frozen scale above, the same for both basins
for td0 in (0.210, 0.214):
    x, _ = solve(td0, "fixed")
    print(f"fixed  start {td0*1e3:.0f} ms -> {x[0]*1e3:.3f} ms  huber cost {huber(x):.4f}", flush=True)
