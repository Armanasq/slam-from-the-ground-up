"""Chapter 31 lab: gradients through a Gauss-Newton solve, and DPVO's released weights scored by chapter 02's tools.

Criteria, written 2026-12-19 before the first run of this script and before any DPVO trajectory existed:
  Part 1, the differentiable solver (float64, CPU; the GPU only for M1)
  H1 the hand example: x* = weighted mean of y = (1, 3) with w = (1, 3); dx*/dw = (-0.375, 0.125) and
     dx*/dy = (0.25, 0.75) from slamfoundry.learned.implicit_grad, to 1e-12
  G1 range problem (6 beacons, noisy ranges): dU/dw and dU/dz by unrolled autograd through 30 Gauss-Newton steps
     agree with central finite differences of the converged solve (h = 1e-6), largest relative error < 1e-6
  G2 the implicit function theorem with the exact Hessian agrees with finite differences, relative error < 1e-6
  G3 the implicit gradient with the Gauss-Newton Hessian J^T W J: (a) on noise-free ranges (zero residual) it agrees
     with finite differences to 1e-8; (b) on the noisy ranges its error is more than 100 times G2's (the dropped term
     sum w_i r_i d2r_i is visible)
  G4 truncated unrolling from the detached solution, K = 1..6 steps: the autograd gradient equals the prediction of
     eq-learned-trunc, D_K = D* + M^(K-1) (D_1 - D*) with M = I - H_gn^-1 H, to 1e-9 relative
  M1 cost (CUDA, 2e5 independent range problems in one batch): peak memory of the unrolled backward pass grows
     linearly with K (R^2 of a line through K = 1, 2, 4, 8, 16 above 0.99), and the implicit gradient's peak is below
     the unrolled K = 2 peak
  Part 2, running DPVO (run_dpvo.py writes the runs; this script only scores)
  S1 the torch_scatter stand-in (compat/torch_scatter.py) against Python loops on random data: scatter_sum to 1e-12,
     scatter_softmax to 1e-12, float64
  A1 answerability, from the authors' own five runs per sequence (DPVO/logs/euroc.txt), before any run of ours: on
     each of V2_01..V2_03 their smallest and largest run lie within a factor 1.5 of their median, so run-to-run spread
     alone cannot fail the factor rule below
  F1 every run: exit 0, one row per processed frame, finite poses, timestamps equal the frame timestamps
  GT1 DPVO's ground-truth files (datasets/euroc_groundtruth) are rows of EuRoC's state_groundtruth_estimate0: every row
     matches the same timestamp, position within 1e-9 m and quaternion (w first) within 1e-9
  E1 evo 1.38 (its own association within 10 ms and Umeyama with scale, as in evaluate_euroc.py, on the authors'
     ground-truth file) gives the same Sim(3) ATE as slamfoundry within 1e-6 m with the same pairs, every EuRoC run
  R  reproduction (slamfoundry.repro.verdict, chapter 35's rule): the paper's value (DPVO Table 2, pdf p. 7: V2_01 0.057,
     V2_02 0.049, V2_03 0.211 m, median of 5) lies inside [min, max] of our runs and our median is within 1.5 times it
  K1 KITTI 00, stride 2: the same rule against DPV-SLAM's Table 2(b) value for DPVO, 113.21 m (pdf p. 12)
  K2 KITTI 00, the cause of the failure. Hypothesis, written before the runs: the failure is the scale drift of any
     monocular odometry without loop closure, not a broken motion estimate. Test: DPVO's rotation drift (KITTI segment
     metric, deg/100 m, independent of scale) is within a factor 2 of monocular ORB-SLAM3's (chapter 10's three runs,
     loop closure off), median against median
  Runs: EuRoC V2_01 10 runs (seeds 0..9), V2_02 and V2_03 5 runs each (the paper's number), 2 more runs of seed 0 on
  V2_01 (GPU nondeterminism alone); KITTI 00 3 runs. Stride 2 everywhere, the default of the authors' evaluation
  scripts. (The counts were 10, 10, 10, 3 and 5 until the first smoke run took 85 s per V2_01 run on a GPU shared
  with two other jobs; they were cut before any run was scored. With 3 KITTI runs the range covers the true median
  with probability 0.75 only, so K1 is weaker than R.)
  Smoke (--smoke): H1, G1-G4, M1, S1, A1 as above; DPVO on the whole of V2_01 (the paper's number is the known
  answer), 10 runs, F1, GT1, E1 and R on V2_01; KITTI 00's first 400 images, 5 runs, F1 only.

Replacements registered after the decision of 2026-12-20 (G3, E1, K1, R-V2_01, R-V2_02 retired; P-GT1 a
finding), written here before any of them ran and before the K1r runs existed:
  G3r the same two claims as G3 with the linear upper loss U2 = c^T x, c = (1, 2), whose gradient is not zero at the
     truth, on held-out draws: noise and weight seeds 32 to 36 (G3 and P-G3 used seed 31), same beacons and sigma.
     (a) zero residual: J^T W J implicit gradient against finite differences, relative error below 10 times the
     central-difference rounding floor eps |U2| / (h max|fd|), computed in code (eps float64, h = 1e-6 of fd_grad);
     known-pass control in the same draws: the exact-H implicit gradient is below the same bound. (b) noisy ranges
     (sigma 0.3): the J^T W J error exceeds 100 times the exact-H error. Expected ratio from the dropped term
     sum w r d2r against J^T W J, of order sigma / range = 0.3 / 3, over an fd floor near 1e-9: about 1e7, so 100
     leaves five orders of margin; the noisy J^T W J gradient is also the known-fail control for (a)'s bound.
  E1r evo 1.38 and slamfoundry given the same reference arrays (same frame, same stamps): Sim(3) ATE within 1e-6 m and
     the same number of pairs. Derivation: both are float64 RMSEs after Umeyama on the same pairs, so rounding is near
     1e-15 x ATE; one pair more or less moves the RMSE by about ATE / N, 3e-5 m at N = 2000, so 1e-6 m sees a
     different pairing and is far below the 27 mm lever-arm effect that failed E1. Data: held out, chapter 35's
     ORB-SLAM3 stereo-inertial runs on V2_01..V2_03 ($SLAM_EXTRA/orbslam3_runs/si, body trajectories, never scored
     by E1) against EuRoC's body ground truth; and every DPVO EuRoC run against T_WB T_BC handed to both tools (evo
     no longer reads the authors' file). Known-fail control: DPVO V2_01 run_00 with evo on the camera reference and
     slamfoundry on the body reference must differ by more than 1e-6 m.
  K1r KITTI 00, stride 2, 10 new runs, seeds 10 to 19 (K1 used 0 to 2, k1_cause.py 3 to 5), written by run_dpvo.py
     to kitti_00_k1r. DPV-SLAM does not say whether 113.21 m is one run or a median (pdf p. 12), so the conservative
     case, one run, is tested: 113.21 m inside the 99 % prediction interval of one new run from ours,
     mean +- t(0.995, n-1) s sqrt(1 + 1/n), and our median within 1.5 times it (chapter 35's factor). Answerability,
     computed before the runs from the six earlier runs (sd 0.67 m): half-width 3.25 x 0.67 x 1.05 = 2.3 m, so K1r
     can see a reproduction gap above about 2 % of 113 m and no smaller; the range rule with 10 runs would fail a
     true single draw 2 / 11 of the time, this one 1 %. Controls, on the same 10 runs: our own median must be inside
     (must pass) and 1.05 x 113.21 m = 118.9 m must be outside (must fail; 5.7 m > 2.3 m). Smoke: the same 10 seeds
     on the first 400 images; the controls only, as the paper has no number for that cut.
  R-V2_01r, R-V2_02r chapter 35's rule (repro.verdict) on the camera's ground truth T_WB T_BC, the reference DPVO's
     authors used (ledger entry 5). Data: the existing runs, rescored
     (no new EuRoC runs); these are the runs P-R-V2_01 and P-R-V2_02 already scored, so they are not held out.
     Answerability: if the paper's value is the median of our run distribution, all n runs fall on one side with
     probability 2 x 0.5^n, 0.002 (n = 10) and 0.06 (n = 5).
  R-V2_01r and R-V2_02r are rescoring of runs already scored, not held-out evaluation.

Held-out evaluation, registered 2026-12-21, before any DPVO run on these flights existed:
  R-MH_01, R-MH_03 EuRoC MH_01_easy and MH_03_medium ($SLAM_EXTRA/euroc, sha256 in SOURCE.yaml, reserved for this
     chapter, never seen by any earlier check). Paper: DPVO Table 2, pdf p. 7, "Ours (Default)": MH01 0.087,
     MH03 0.158 m, "the median of 5 runs". Reference: camera ground truth T_WB T_BC (cam0/sensor.yaml), as P-R; Sim(3),
     pairs within 10 ms, stride 2, default config, run_dpvo.py unchanged. Runs: 20 per flight, seeds 20 to 39, written
     to MH_01_easy and MH_03_medium under runs/ch31.
     Rule: the paper's value is itself a median of 5 runs, so it is compared with medians of 5 drawn from our runs:
     200000 resamples of 5 of our 20 ATEs with replacement (numpy seed 0); pass iff the paper's value lies within the
     0.5 % to 99.5 % quantiles of those medians and our median is within 1.5 x the paper's (chapter 35's factor).
     Answerability, computed before the runs from the authors' own 5 logged runs per flight (DPVO/logs/euroc.txt, the
     only spread known for these flights): sd 18.9 mm (MH_01), 11.8 mm (MH_03); a median of 5 normal draws has sd
     0.535 sigma, so the 99 % half-width is 2.576 x 0.535 sigma = 26 mm (30 % of 87 mm) and 16 mm (10 % of 158 mm).
     If the spread is 2.5 x larger, as K1r's was against six runs, 75 % and 26 %. That is the floor set by the paper's
     own 5 runs; more of ours cannot lower it. 20 runs make our median's sd 0.27 sigma, half the paper median's, so
     our side adds 12 % to the combined sd (n = 10: 29 %). Chapter 35's range rule is reported, not checked (with 20
     runs it widens). Controls on the same runs: our own median inside (must pass); 1.5 x the paper's value outside
     (must fail); if it lands inside, the flight cannot resolve the factor rule and its R-MH check fails.
  Smoke (--smoke): one run each of MH_01 and MH_03, whole flights, seed 90, into runs/ch31_smoke. Pass: F1; the
     camera reference T_WB T_BC equals the positions of the authors' own MH files (DPVO/datasets/euroc_groundtruth,
     an independent source) within 1e-6 m at the nearest stamp; |T_BC| = 68.9 mm (by hand from cam0/sensor.yaml);
     each run's ATE within a factor 2 of the authors' logged median (87 and 159 mm).
Run: python chapters/31-learned-slam/validate.py [--smoke]
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, learned, repro
from slamfoundry import eval as ev
from slamfoundry.pose import quat_to_R

torch.set_default_dtype(torch.float64)
R = Results(__file__)
HERE = Path(__file__).resolve().parent
T0 = time.time()
LOAD0 = os.getloadavg()                                         # M1 and fps are timing-sensitive

# =============================================================== Part 1: differentiating through Gauss-Newton

# ---- H1: the weighted mean, by hand ----
lin = lambda x, y: x[0] - y                                    # r_i = x - y_i
y_h, w_h = torch.tensor([1.0, 3.0]), torch.tensor([1.0, 3.0])
x_h = learned.gn_solve(lin, torch.zeros(1), y_h, w_h, 1)        # linear: one step lands on the minimum
gy_h, gw_h = learned.implicit_grad(lin, x_h, y_h, w_h, torch.ones(1))
h1 = max(abs(x_h.item() - 2.5), *(gw_h - torch.tensor([-0.375, 0.125])).abs(), *(gy_h - torch.tensor([0.25, 0.75])).abs())
R["h1_x"] = f"{x_h.item():.4f}"
R["h1_dw"] = ", ".join(f"{v:.4f}" for v in gw_h)
R["h1_dy"] = ", ".join(f"{v:.4f}" for v in gy_h)
R.check("H1 hand example", h1 < 1e-12, f"x* {x_h.item():.6f}, dx/dw {gw_h.tolist()}, dx/dy {gy_h.tolist()}; worst {h1:.1e}")

# ---- the range problem ----
BEAC = torch.tensor([[0.0, 0.0], [6.0, 0.0], [0.0, 5.0], [6.0, 5.0], [3.0, -2.0], [-2.0, 3.0]])
X_TRUE = torch.tensor([2.0, 1.5])
SIGMA = 0.3                                                    # m, range noise
gen = torch.Generator().manual_seed(31)
Z_CLEAN = torch.linalg.norm(X_TRUE - BEAC, dim=1)
Z = Z_CLEAN + SIGMA * torch.randn(6, generator=gen)
W = 0.5 + torch.rand(6, generator=gen)                          # the "network's" confidences
X0 = torch.tensor([4.0, 3.0])
res = learned.range_res(BEAC)
U = lambda x: 0.5 * ((x - X_TRUE) ** 2).sum()                  # upper loss: distance to the truth


def solve(z, w, iters=30):
    return learned.gn_solve(res, X0, z, w, iters)


def grads_all(z, w):
    xs = solve(z, w).detach()
    fd_z = learned.fd_grad(lambda zz: U(solve(zz, w)), z)
    fd_w = learned.fd_grad(lambda ww: U(solve(z, ww)), w)
    zq, wq = z.clone().requires_grad_(True), w.clone().requires_grad_(True)
    U(solve(zq, wq)).backward()
    ex = learned.implicit_grad(res, xs, z, w, xs - X_TRUE, "exact")
    gn = learned.implicit_grad(res, xs, z, w, xs - X_TRUE, "gn")
    fd = torch.cat([fd_z, fd_w])
    rel = lambda g: float((torch.cat(g) - fd).abs().max() / fd.abs().max())
    return xs, fd, rel((zq.grad, wq.grad)), rel(ex), rel(gn)


xs, fd, e_unroll, e_ift, e_gn = grads_all(Z, W)
_, _, _, e_ift0, e_gn0 = grads_all(Z_CLEAN, W)
ex_z, ex_w = learned.implicit_grad(res, xs, Z, W, xs - X_TRUE, "exact")   # the numbers exercise.py compares with
for i in range(6):
    R[f"ex_dz{i}"], R[f"ex_dw{i}"] = f"{ex_z[i]:.8f}", f"{ex_w[i]:.8f}"
R["g_x_star"] = f"{xs[0]:.3f}, {xs[1]:.3f}"
R["g_res_rms_m"] = f"{float(torch.sqrt((res(xs, Z) ** 2).mean())):.3f}"
R["g1_rel"], R["g2_rel"], R["g3_rel_noisy"], R["g3_rel_clean"] = (f"{e_unroll:.1e}", f"{e_ift:.1e}", f"{e_gn:.1e}",
                                                                   f"{e_gn0:.1e}")
R["g3_rel_noisy_pct"] = f"{100 * e_gn:.1f}"
R.check("G1 unrolled vs finite differences", e_unroll < 1e-6, f"largest relative error {e_unroll:.2e}")
R.check("G2 implicit (exact H) vs finite differences", e_ift < 1e-6, f"largest relative error {e_ift:.2e}")
R.check("G3 implicit with J^T W J", e_gn0 < 1e-8 and e_gn > 100 * e_ift,
        f"zero residual {e_gn0:.1e} (< 1e-8); noisy {e_gn:.2e} against G2 {e_ift:.1e} (> 100 x)")
# P-G3 (post hoc, added 2026-12-19 after G3(a) failed in the first run of this script; ledger entry 2): on noise-free
# ranges x* = x_true, so dU/dtheta of U = |x - x_true|^2 / 2 is exactly zero and G3(a)'s relative error is 0/0.
# The same comparison with the linear upper loss U2 = c^T x, c = (1, 2), whose gradient is not zero there.
c2 = torch.tensor([1.0, 2.0])
U2 = lambda x: (c2 * x).sum()
xs0 = solve(Z_CLEAN, W).detach()
fd2 = torch.cat([learned.fd_grad(lambda zz: U2(solve(zz, W)), Z_CLEAN), learned.fd_grad(lambda ww: U2(solve(Z_CLEAN, ww)), W)])
e_pg3 = float((torch.cat(learned.implicit_grad(res, xs0, Z_CLEAN, W, c2, "gn")) - fd2).abs().max() / fd2.abs().max())
R["pg3_rel"] = f"{e_pg3:.1e}"
R.check("P-G3 (post hoc) J^T W J at zero residual, U2 = c^T x", e_pg3 < 1e-8, f"relative error {e_pg3:.1e} (< 1e-8)")

# G3r (registered after the decision of 2026-12-20; docstring): U2 on held-out draws, seeds 32 to 36
g3r_a, g3r_ctl, g3r_ratio, g3r_bound, g3r_gn_noisy = [], [], [], [], []
for sd in range(32, 37):
    g_ = torch.Generator().manual_seed(sd)
    zn = Z_CLEAN + SIGMA * torch.randn(6, generator=g_)
    w_ = 0.5 + torch.rand(6, generator=g_)
    for z_, noisy in ((Z_CLEAN, False), (zn, True)):
        x_ = solve(z_, w_).detach()
        fd_ = torch.cat([learned.fd_grad(lambda zz: U2(solve(zz, w_)), z_), learned.fd_grad(lambda ww: U2(solve(z_, ww)), w_)])
        err = lambda m: float((torch.cat(learned.implicit_grad(res, x_, z_, w_, c2, m)) - fd_).abs().max() / fd_.abs().max())
        e_gn_, e_ex_ = err("gn"), err("exact")
        if noisy:
            g3r_ratio.append(e_gn_ / e_ex_)
            g3r_gn_noisy.append(e_gn_)
        else:
            bound = 10 * torch.finfo(torch.float64).eps * float(U2(x_).abs()) / (1e-6 * float(fd_.abs().max()))
            g3r_bound.append(bound); g3r_a.append(e_gn_ / bound); g3r_ctl.append(e_ex_ / bound)
g3r_ok = max(g3r_a) < 1 and max(g3r_ctl) < 1 and min(g3r_ratio) > 100 and min(g3r_gn_noisy) > max(g3r_bound)
R["g3r_bound"] = f"{max(g3r_bound):.0e}"
R["g3r_a_max"] = f"{max(a * b for a, b in zip(g3r_a, g3r_bound)):.1e}"
R["g3r_ratio_min"] = f"{min(g3r_ratio):.0e}"
R.check("G3r (registered after the decision of 2026-12-20) J^T W J, U2 = c^T x, seeds 32 to 36", g3r_ok,
        f"(a) zero residual: largest error / bound {max(g3r_a):.2f} (bound 10 x fd rounding floor, up to "
        f"{max(g3r_bound):.1e}); known-pass exact H {max(g3r_ctl):.2f}; (b) noisy: J^T W J / exact H at least "
        f"{min(g3r_ratio):.1e} (> 100); known-fail: noisy J^T W J error at least {min(g3r_gn_noisy):.1e} > bound")

# ---- G4: truncated unrolling from the detached solution (what DPVO trains through) ----
xd = xs.detach()
J = torch.func.jacrev(res)(xd, Z)
H_gn = J.T @ (W[:, None] * J)
xg = xd.clone().requires_grad_(True)
H_ex = torch.autograd.functional.hessian(lambda x: 0.5 * (W * res(x, Z) ** 2).sum(), xd)
M = torch.eye(2) - torch.linalg.solve(H_gn, H_ex)                # eq-learned-trunc
rho = float(torch.linalg.eigvals(M).abs().max())
Dstar = torch.cat(learned.implicit_grad(res, xd, Z, W, xd - X_TRUE, "exact"))
trunc, pred = [], []
for K in range(1, 7):
    zq, wq = Z.clone().requires_grad_(True), W.clone().requires_grad_(True)
    U(learned.gn_solve(res, xd, zq, wq, K)).backward()
    trunc.append(torch.cat([zq.grad, wq.grad]))
# the prediction acts on dx/dtheta; map it to dU/dtheta with dU/dx = x* - x_true (a row vector on the left)
gz1, gw1 = learned.implicit_grad(res, xd, Z, W, xd - X_TRUE, "gn")
D1 = torch.cat([gz1, gw1])
# dU/dtheta_K = (x*-x_t)^T Dx_K and Dx_K - Dx* = M^(K-1)(Dx_1 - Dx*), so dU_K - dU* = q_K^T ... computed exactly:
dxdth = lambda hess: -torch.linalg.solve(hess, torch.autograd.functional.jacobian(
    lambda th: torch.autograd.functional.jacobian(lambda x: 0.5 * (th[6:] * res(x, th[:6]) ** 2).sum(), xd,
                                                  create_graph=True), torch.cat([Z, W])))
Dx_star, Dx_1 = dxdth(H_ex), dxdth(H_gn)
g4 = 0.0
for K in range(1, 7):
    DxK = Dx_star + torch.linalg.matrix_power(M, K - 1) @ (Dx_1 - Dx_star)
    predK = (xd - X_TRUE) @ DxK
    pred.append(predK)
    g4 = max(g4, float((trunc[K - 1] - predK).abs().max() / Dstar.abs().max()))
e_trunc = [float((t - Dstar).abs().max() / Dstar.abs().max()) for t in trunc]
R["g4_rho"] = f"{rho:.3f}"
R["g4_err_k1"], R["g4_err_k2"], R["g4_err_k3"] = (f"{e_trunc[0]:.1e}", f"{e_trunc[1]:.1e}", f"{e_trunc[2]:.1e}")
R.check("G4 truncated unrolling matches eq-learned-trunc", g4 < 1e-9,
        f"largest difference {g4:.1e}; errors against exact K=1..6: " + ", ".join(f"{e:.1e}" for e in e_trunc))

# unrolled from the start X0 (attached), error against exact for K = 1..10
e_from_start = []
for K in range(1, 11):
    zq, wq = Z.clone().requires_grad_(True), W.clone().requires_grad_(True)
    U(learned.gn_solve(res, X0, zq, wq, K)).backward()
    e_from_start.append(float((torch.cat([zq.grad, wq.grad]) - Dstar).abs().max() / Dstar.abs().max()))
R["g_start_err_k2"], R["g_start_err_k4"] = f"{e_from_start[1]:.1e}", f"{e_from_start[3]:.1e}"

# ---- M1: memory and time on the GPU, a batch of independent range problems ----
def batched(n_prob, K, mode, dev):
    """Peak CUDA memory (MB) and time (ms) of dU/d(z, w) for n_prob problems at once; explicit range Jacobians."""
    g = torch.Generator(device="cpu").manual_seed(1)
    b = BEAC.to(dev)
    xt = (X_TRUE + 0.5 * torch.randn(n_prob, 2, generator=g)).to(dev)
    z0 = torch.linalg.norm(xt[:, None] - b, dim=2) + SIGMA * torch.randn(n_prob, 6, generator=g).to(dev)
    w0 = (0.5 + torch.rand(n_prob, 6, generator=g)).to(dev)
    x0 = xt + 1.0

    def step(x, z, w):
        d = x[:, None] - b
        rng = torch.linalg.norm(d, dim=2)
        Jb = d / rng[..., None]                                 # (n, 6, 2)
        r = rng - z
        H = torch.einsum("nki,nk,nkj->nij", Jb, w, Jb)
        gr = torch.einsum("nki,nk->ni", Jb, w * r)
        return x - torch.linalg.solve(H, gr[..., None])[..., 0], H, Jb, r, rng

    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    z, w = z0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    if mode == "unroll":
        x = x0
        for _ in range(K):
            x = step(x, z, w)[0]
        (0.5 * ((x - xt) ** 2).sum()).backward()
    else:                                                       # implicit: solve without a graph, then eq-learned-ift
        with torch.no_grad():
            x = x0
            for _ in range(K):
                x = step(x, z0, w0)[0]
        _, Hg, Jb, r, rng = step(x, z0, w0)
        d = x[:, None] - b
        u = d / rng[..., None]
        P = torch.eye(2, device=dev) - u[..., :, None] * u[..., None, :]
        Hex = Hg + torch.einsum("nk,nkij->nij", w0 * r / rng, P)   # + sum w r d2r/dx2
        q = torch.linalg.solve(Hex, (x - xt)[..., None])[..., 0]
        Jq = torch.einsum("nki,ni->nk", Jb, q)
        gz, gw = w0 * Jq, -r * Jq                               # -q^T dg/dz, -q^T dg/dw
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2 ** 20, 1e3 * (time.perf_counter() - t0)


m1_ok, mem = False, {}
if torch.cuda.is_available():
    dev = torch.device("cuda")
    batched(1000, 2, "unroll", dev)                             # warm-up
    Ks = [1, 2, 4, 8, 16]
    for K in Ks:
        mem[K] = batched(200_000, K, "unroll", dev)
    mem["ift"] = batched(200_000, 16, "ift", dev)
    y = np.array([mem[K][0] for K in Ks])
    A = np.vstack([Ks, np.ones(len(Ks))]).T
    coef, resid = np.linalg.lstsq(A, y, rcond=None)[:2]
    r2 = 1 - float(resid[0]) / float(((y - y.mean()) ** 2).sum())
    m1_ok = r2 > 0.99 and mem["ift"][0] < mem[2][0]
    R["m1_mb_per_iter"] = f"{coef[0]:.0f}"
    R["m1_mb_k16"], R["m1_mb_ift"] = f"{mem[16][0]:.0f}", f"{mem['ift'][0]:.0f}"
    R["m1_ms_k16"], R["m1_ms_ift"] = f"{mem[16][1]:.0f}", f"{mem['ift'][1]:.0f}"
    R["m1_r2"] = f"{r2:.4f}"
    R["gpu"] = torch.cuda.get_device_name(0)
    detail = (f"MB per iteration {coef[0]:.1f}, R^2 {r2:.4f}; K=2 {mem[2][0]:.0f} MB, K=16 {mem[16][0]:.0f} MB, "
              f"implicit {mem['ift'][0]:.0f} MB")
else:
    detail = "no CUDA device"
R.check("M1 memory of unrolling", m1_ok, detail)

# figure: gradient error against iterations, and memory
f, ax = plt.subplots(1, 2, figsize=(9, 3.4))
k = np.arange(1, 11)
ax[0].semilogy(k, np.maximum(e_from_start, 1e-17), "o-", color=C[0], label="unrolled from the start $x_0$")
ax[0].semilogy(np.arange(1, 7), np.maximum(e_trunc, 1e-17), "s--", color=C[1], label="unrolled from detached $x^*$")
ax[0].semilogy(np.arange(1, 7), e_trunc[0] * rho ** np.arange(6), ":", color=REF, label=r"$\rho^{K-1}$, eq. (truncation)")
ax[0].axhline(e_ift, color="#888888", lw=0.8)
ax[0].text(10, e_ift * 1.6, "implicit, exact H", ha="right", fontsize=8, color="#555555")
ax[0].set_xlabel("Gauss-Newton steps K"); ax[0].set_ylabel("relative gradient error"); ax[0].legend(fontsize=8)
if mem:
    ax[1].plot(Ks, [mem[K][0] for K in Ks], "o-", color=C[0], label="unrolled")
    ax[1].axhline(mem["ift"][0], ls="--", color=C[1], label="implicit (16 steps, no graph)")
    ax[1].set_xlabel("Gauss-Newton steps K"); ax[1].set_ylabel("peak GPU memory (MB)"); ax[1].legend(fontsize=8)
    ax[1].set_title("200 000 range problems at once", fontsize=9)
f.tight_layout()
R.fig(f, "gradient-cost")

# =============================================================== Part 2: DPVO
EXTRA = Path(os.environ["SLAM_EXTRA"])
DPVO = Path(os.environ.get("DPVO_DIR", EXTRA / "dpvo" / "DPVO"))
RUNS = EXTRA / "dpvo" / "runs" / ("ch31_smoke" if SMOKE else "ch31")
EUROC = ["V2_01_easy"] if SMOKE else ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]
SHORT = {"V2_01_easy": "v201", "V2_02_medium": "v202", "V2_03_difficult": "v203"}
PAPER = {"V2_01_easy": 0.057, "V2_02_medium": 0.049, "V2_03_difficult": 0.211}   # DPVO Table 2, pdf p. 7
KITTI_PAPER = 113.21                                                                # DPV-SLAM Table 2(b), pdf p. 12
NRUNS = {"V2_01_easy": 10, "V2_02_medium": 5, "V2_03_difficult": 5}

# ---- S1: the torch_scatter stand-in ----
spec = importlib.util.spec_from_file_location("ts_shim", HERE / "compat" / "torch_scatter.py")
ts = importlib.util.module_from_spec(spec); spec.loader.exec_module(ts)
g = torch.Generator().manual_seed(0)
src = torch.randn(2, 50, 3, generator=g)
idx = torch.randint(0, 7, (50,), generator=g)
ref_sum, ref_soft = torch.zeros(2, 9, 3), torch.zeros_like(src)
for i in range(50):
    ref_sum[:, idx[i]] += src[:, i]
for grp in range(9):
    sel = (idx == grp).nonzero().flatten()
    if len(sel):
        ref_soft[:, sel] = torch.softmax(src[:, sel], dim=1)
s1 = max(float((ts.scatter_sum(src, idx, dim=1, dim_size=9) - ref_sum).abs().max()),
         float((ts.scatter_softmax(src, idx, dim=1) - ref_soft).abs().max()))
R.check("S1 torch_scatter stand-in", s1 < 1e-12, f"largest difference from the loops {s1:.1e}")

# ---- A1: answerability from the authors' own runs ----
authors = {}
for line in (DPVO / "logs" / "euroc.txt").read_text().splitlines():
    if line.startswith("V2_0") and "[" in line:
        name, vals = line.split(" ", 1)
        authors[name] = [float(v) for v in vals.strip("[] ").split(",")]
a1 = []
for s in ["V2_01_easy", "V2_02_medium", "V2_03_difficult"]:
    a = np.array(authors[s]); m = np.median(a)
    a1.append(a.max() <= 1.5 * m and a.min() >= m / 1.5)
    R[f"{SHORT[s]}_authors_runs_mm"] = ", ".join(f"{1e3 * v:.0f}" for v in a)
    R[f"{SHORT[s]}_authors_median_mm"] = f"{1e3 * m:.0f}"
    R[f"{SHORT[s]}_paper_mm"] = f"{1e3 * PAPER[s]:.0f}"
R.check("A1 answerability (authors' runs)", all(a1), "max/min of the authors' 5 runs within 1.5x their median: "
        + ", ".join(f"{s[:5]} {ok}" for s, ok in zip(PAPER, a1)))


def read_dpvo(d):
    """traj.txt written by run_dpvo.py: t x y z qx qy qz qw (camera in DPVO's world)."""
    a = np.loadtxt(d / "traj.txt", ndmin=2)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, 3] = a[:, 1:4]
    T[:, :3, :3] = [quat_to_R(q) for q in a[:, [7, 4, 5, 6]]]
    return a[:, 0], T


def runs_of(seq):
    out = []
    for d in sorted((RUNS / seq).glob("run_*")):
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {"exit": None}
        out.append((d, meta))
    return out


f1_bad, f1_n = [], 0
gt1_worst, gt1_missing = 0.0, 0
pgt1_dt, pgt1_body, pgt1_cam, pe1_worst = 0, 0.0, 0.0, 0.0
e1_worst, e1_pairs_ok = 0.0, True
scores = {}
from evo.core import sync
from evo.core.trajectory import PoseTrajectory3D
import evo.main_ape as main_ape
from evo.core.metrics import PoseRelation

for s in EUROC:
    t_gt, T_gt, raw = datasets.euroc_groundtruth(s)
    # GT1: the authors' file against EuRoC's
    a = np.loadtxt(DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt")
    ns = raw[:, 0].astype(np.int64)
    k = np.clip(np.searchsorted(ns, a[:, 0].astype(np.int64)), 0, len(ns) - 1)
    hit = ns[k] == a[:, 0].astype(np.int64)
    gt1_missing += int((~hit).sum())
    gt1_worst = max(gt1_worst, float(np.abs(a[hit, 1:8] - raw[k[hit], 1:8]).max()))
    # P-GT1 (post hoc, ledger entry 5): stamps nearest within 1000 ns (a third of the file's are 256 ns, one float64 step,
    # off EuRoC's in the file's own text; gt1_stamp_cause.py), its positions
    # against EuRoC's ground truth moved to cam0, T_WB T_BC
    ns_txt = np.array([int(l.split()[0].split(".")[0]) for l in (DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt")
                       .read_text().splitlines() if l and not l.startswith("#")])
    kk = np.clip(np.searchsorted(ns, ns_txt), 1, len(ns) - 1)
    kk = np.where(np.abs(ns[kk - 1] - ns_txt) < np.abs(ns[kk] - ns_txt), kk - 1, kk)
    T_BC0 = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    pgt1_dt = max(pgt1_dt, int(np.abs(ns[kk] - ns_txt).max()))
    pgt1_body = max(pgt1_body, float(np.abs(a[:, 1:4] - T_gt[kk, :3, 3]).max()))
    pgt1_cam = max(pgt1_cam, float(np.abs(a[:, 1:4] - (T_gt[kk] @ T_BC0)[:, :3, 3]).max()))
    stamps = np.loadtxt(RUNS / s / "stamps.txt") if (RUNS / s / "stamps.txt").exists() else None
    T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    T_gt_cam = T_gt @ T_BC
    sc = []
    for d, meta in runs_of(s):
        f1_n += 1
        ok = meta.get("exit") == 0 and (d / "traj.txt").exists()
        if ok:
            t, T = read_dpvo(d)
            ok = len(t) == len(stamps) and np.isfinite(T).all() and np.allclose(t, stamps, atol=1e-6)
        if not ok:
            f1_bad.append(f"{s}/{d.name}")
            continue
        r_b = repro.score(t_gt, T_gt, t, T, mode="sim3", max_dt=0.01)
        r_c = repro.score(t_gt, T_gt_cam, t, T, mode="sim3", max_dt=0.01)
        # E1: evo on the authors' ground-truth file, as evaluate_euroc.py does (stamps in s here)
        ref = PoseTrajectory3D(positions_xyz=a[:, 1:4], orientations_quat_wxyz=a[:, 4:8], timestamps=a[:, 0] * 1e-9)
        est = PoseTrajectory3D(positions_xyz=T[:, :3, 3], orientations_quat_wxyz=np.loadtxt(d / "traj.txt")[:, [7, 4, 5, 6]],
                               timestamps=t)
        ref_a, est_a = sync.associate_trajectories(ref, est, max_diff=0.01)
        e_evo = main_ape.ape(ref_a, est_a, PoseRelation.translation_part, align=True, correct_scale=True).stats["rmse"]
        e1_worst = max(e1_worst, abs(e_evo - r_b["ate"]))
        pe1_worst = max(pe1_worst, abs(e_evo - r_c["ate"]))
        e1_pairs_ok &= ref_a.num_poses == r_b["pairs"]
        sc.append({"run": d.name, "seed": meta["seed"], "ate": r_b["ate"], "ate_cam": r_c["ate"], "pairs": r_b["pairs"],
                   "scale": r_b["scale"], "fps": meta.get("fps"), "mb": meta.get("peak_gpu_mb"), "t": t, "T": T,
                   "i_gt": r_b["i_gt"], "i_est": r_b["i_est"]})
    scores[s] = sc

R["pgt1_body_mm"], R["pgt1_cam_m"] = f"{1e3 * pgt1_body:.1f}", f"{pgt1_cam:.1e}"
R.check("P-GT1 (post hoc) authors' file is the camera's ground truth", pgt1_dt <= 1000 and pgt1_cam < 1e-6,
        f"stamps within {pgt1_dt} ns; positions against T_WB T_BC {pgt1_cam:.1e} m (against the body {pgt1_body:.3f} m)")
R.check("P-E1 (post hoc) evo against slamfoundry on the camera's ground truth", pe1_worst < 1e-6 and f1_n > 0,
        f"largest ATE difference {pe1_worst:.1e} m")
R.check("GT1 authors' ground truth", gt1_missing == 0 and gt1_worst < 1e-9,
        f"{gt1_missing} rows without a match; largest difference {gt1_worst:.1e}")
R.check("E1 evo against slamfoundry", e1_worst < 1e-6 and e1_pairs_ok and f1_n > 0,
        f"largest ATE difference {e1_worst:.1e} m over {sum(len(v) for v in scores.values())} runs; same pairs {e1_pairs_ok}")


# E1r (registered after the decision of 2026-12-20; docstring): both tools get the same reference arrays
def evo_ate(t_ref, T_ref, t_est, T_est):
    ref_ = PoseTrajectory3D(poses_se3=list(T_ref), timestamps=t_ref)
    est_ = PoseTrajectory3D(poses_se3=list(T_est), timestamps=t_est)
    ra, ea = sync.associate_trajectories(ref_, est_, max_diff=0.01)
    return main_ape.ape(ra, ea, PoseRelation.translation_part, align=True, correct_scale=True).stats["rmse"], ra.num_poses


e1r_diff, e1r_pairs, e1r_n = 0.0, True, {"orb": 0, "dpvo": 0}
for s in EUROC:
    t_gt, T_body, _ = datasets.euroc_groundtruth(s)
    T_cam = T_body @ datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    jobs = [("dpvo", T_cam, x["t"], x["T"]) for x in scores[s]]
    for d in sorted((EXTRA / "orbslam3_runs" / "si" / s).glob("run_*")):
        if (d / "f_traj.txt").exists() and json.loads((d / "meta.json").read_text())["exit"] == 0:
            t, T = repro.read_orbslam3_euroc(d / "f_traj.txt")
            _, first = np.unique(t, return_index=True)
            jobs.append(("orb", T_body, t[first], T[first]))       # ORB-SLAM3 SI writes the IMU body
    for kind, T_ref, t, T in jobs:
        e_evo, n_evo = evo_ate(t_gt, T_ref, t, T)
        r_ = repro.score(t_gt, T_ref, t, T, mode="sim3", max_dt=0.01)
        e1r_diff = max(e1r_diff, abs(e_evo - r_["ate"]))
        e1r_pairs &= n_evo == r_["pairs"]
        e1r_n[kind] += 1
# known-fail control: evo on the camera reference, slamfoundry on the body reference, DPVO V2_01 run_00
t_gt, T_body, _ = datasets.euroc_groundtruth(EUROC[0])
x0 = scores[EUROC[0]][0]
e1r_ctl = abs(evo_ate(t_gt, T_body @ datasets._yaml_T(datasets.euroc_dir(EUROC[0]) / "cam0" / "sensor.yaml"), x0["t"], x0["T"])[0]
              - repro.score(t_gt, T_body, x0["t"], x0["T"], mode="sim3", max_dt=0.01)["ate"])
R["e1r_diff"], R["e1r_ctl_mm"] = f"{e1r_diff:.0e}", f"{1e3 * e1r_ctl:.0f}"
R["e1r_n_orb"], R["e1r_n_dpvo"] = e1r_n["orb"], e1r_n["dpvo"]
R.check("E1r (registered after the decision of 2026-12-20) evo against slamfoundry on the same reference",
        e1r_diff < 1e-6 and e1r_pairs and e1r_n["orb"] > 0 and e1r_ctl > 1e-6,
        f"largest ATE difference {e1r_diff:.1e} m over {e1r_n['orb']} ORB-SLAM3 SI runs (held out, body) and "
        f"{e1r_n['dpvo']} DPVO runs (camera); same pairs {e1r_pairs}; known-fail control (mixed references) {e1r_ctl:.1e} m")

# floor: a perfect camera trajectory scored against the body ground truth (the lever arm), Sim(3)
for s in EUROC:
    t_gt, T_gt, _ = datasets.euroc_groundtruth(s)
    T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    A, _ = ev.align(T_gt, T_gt @ T_BC, "sim3")
    R[f"{SHORT[s]}_lever_floor_mm"] = f"{1e3 * ev.ate(T_gt, A)[1]:.1f}"
    R["lever_arm_mm"] = f"{1e3 * np.linalg.norm(T_BC[:3, 3]):.1f}"

# R: reproduction verdicts
for s in EUROC:
    main = [x for x in scores[s] if int(x["run"][4:]) < NRUNS[s]]
    same = [x for x in scores[s] if x["seed"] == 0]
    v = repro.verdict(PAPER[s], [x["ate"] for x in main]) if main else None
    key = SHORT[s]
    if v:
        mm = [1e3 * x["ate"] for x in main]
        R[f"{key}_n"] = len(main)
        R[f"{key}_runs_mm"] = ", ".join(f"{m:.0f}" for m in mm)
        R[f"{key}_median_mm"] = f"{np.median(mm):.1f}"
        R[f"{key}_min_mm"], R[f"{key}_max_mm"] = f"{min(mm):.0f}", f"{max(mm):.0f}"
        R[f"{key}_ratio"] = f"{np.median(mm) / (1e3 * PAPER[s]):.2f}"
        srt = np.sort(mm)
        R[f"{key}_ci_lo_mm"], R[f"{key}_ci_hi_mm"] = (f"{srt[1]:.0f}", f"{srt[-2]:.0f}") if len(srt) >= 4 else ("", "")
        R[f"{key}_cam_median_mm"] = f"{1e3 * np.median([x['ate_cam'] for x in main]):.1f}"
        R[f"{key}_fps"] = f"{np.median([x['fps'] for x in main]):.0f}"
        R[f"{key}_gpu_mb"] = f"{np.median([x['mb'] for x in main]):.0f}"
        R[f"{key}_scale_med"] = f"{np.median([x['scale'] for x in main]):.2f}"
        R[f"{key}_verdict"] = "reproduced" if v["reproduced"] else "not reproduced"
        R[f"{key}_inside"], R[f"{key}_close"] = ("yes" if v["inside"] else "no"), ("yes" if v["close"] else "no")
        if len(same) > 1:
            R[f"{key}_same_seed_mm"] = ", ".join(f"{1e3 * x['ate']:.1f}" for x in same)
            P0 = same[0]["T"][:, :3, 3]
            R[f"{key}_same_seed_maxdiff_mm"] = f"{1e3 * max(np.abs(x['T'][:, :3, 3] - P0).max() for x in same[1:]):.1f}"
    vc = repro.verdict(PAPER[s], [x["ate_cam"] for x in main]) if main else None
    if vc:
        mc = [1e3 * x["ate_cam"] for x in main]
        R[f"{key}_c_runs_mm"] = ", ".join(f"{m:.0f}" for m in mc)
        R[f"{key}_c_median_mm"] = f"{np.median(mc):.1f}"
        R[f"{key}_c_min_mm"], R[f"{key}_c_max_mm"] = f"{min(mc):.0f}", f"{max(mc):.0f}"
        R[f"{key}_c_ratio"] = f"{np.median(mc) / (1e3 * PAPER[s]):.2f}"
        R[f"{key}_c_verdict"] = "reproduced" if vc["reproduced"] else "not reproduced"
        R[f"{key}_body_minus_cam_mm"] = f"{np.median(np.array([1e3 * x['ate'] for x in main]) - np.array(mc)):.1f}"
    R.check(f"P-R-{s[:5]} (post hoc) against Table 2, camera ground truth", bool(vc and vc["reproduced"]),
            f"ours median {vc['median']:.3f}, range {vc['min']:.3f} to {vc['max']:.3f}" if vc else "no runs")
    R.check(f"R-{s[:5]} against DPVO Table 2", bool(v and v["reproduced"]),
            f"paper {PAPER[s]:.3f} m; ours median {v['median']:.3f}, range {v['min']:.3f} to {v['max']:.3f}" if v else "no runs")
    if s in ("V2_01_easy", "V2_02_medium"):                    # docstring: rescored runs, not held out
        R.check(f"R-{s[:5]}r (registered after the decision of 2026-12-20) against DPVO Table 2, camera ground "
                "truth", bool(vc and vc["reproduced"]),
                f"paper {PAPER[s]:.3f} m; ours median {vc['median']:.3f}, range {vc['min']:.3f} to {vc['max']:.3f}, "
                f"{len(main)} runs" if vc else "no runs")

# ---- KITTI 00 ----
k_runs, k1r_runs = [], []
t_k = datasets.kitti_times("00")
T_k = datasets.kitti_poses("00")
for kseq, kl in (("kitti_00", k_runs), ("kitti_00_k1r", k1r_runs)):
    for d, meta in runs_of(kseq):
        f1_n += 1
        stamps = np.loadtxt(RUNS / kseq / "stamps.txt")
        ok = meta.get("exit") == 0 and (d / "traj.txt").exists()
        if ok:
            t, T = read_dpvo(d)
            ok = len(t) == len(stamps) and np.isfinite(T).all() and np.allclose(t, stamps, atol=1e-6)
        if not ok:
            f1_bad.append(f"{kseq}/{d.name}")
            continue
        kl.append({"run": d.name, "seed": meta["seed"], "t": t, "T": T, "fps": meta.get("fps")})
R.check("F1 run accounting", f1_n > 0 and not f1_bad, f"{f1_n - len(f1_bad)} of {f1_n} runs complete; bad: {f1_bad}")


def kitti_eval(t, T):
    """Sim(3) ATE (m), segment errors (% and deg/100 m) and the scale of each 200 m stretch relative to the whole."""
    i, j = ev.associate(t_k, t, 0.01)
    G, E = T_k[i], T[j]
    A, (c, _, _) = ev.align(G, E, "sim3")
    ate = ev.ate(G, A)[1]
    terr, rerr = ev.kitti_score(G, A)
    dist = ev.path_length(G)
    scales = []
    for a0 in np.arange(0, dist[-1] - 200, 100):
        sel = (dist >= a0) & (dist < a0 + 200)
        if sel.sum() > 10:
            scales.append(ev.umeyama(E[sel, :3, 3], G[sel, :3, 3])[0] / c)
    return {"ate": ate, "terr": 100 * terr, "rerr": np.degrees(rerr) * 100, "scales": np.array(scales), "A": A, "G": G}


k_scores = [dict(r, **kitti_eval(r["t"], r["T"])) for r in k_runs]
if k_scores and not SMOKE:
    ates = [x["ate"] for x in k_scores]
    v = repro.verdict(KITTI_PAPER, ates)
    km = int(np.argsort(ates)[len(ates) // 2])
    R["k_runs_m"] = ", ".join(f"{a:.1f}" for a in ates)
    R["k_median_m"], R["k_ratio"] = f"{np.median(ates):.1f}", f"{np.median(ates) / KITTI_PAPER:.2f}"
    R["k_terr_pct"] = f"{np.median([x['terr'] for x in k_scores]):.1f}"
    R["k_rerr_deg"] = f"{np.median([x['rerr'] for x in k_scores]):.2f}"
    R["k_scale_range"] = f"{k_scores[km]['scales'].min():.2f} to {k_scores[km]['scales'].max():.2f}"
    R["k_fps"] = f"{np.median([x['fps'] for x in k_scores]):.0f}"
    R.check("K1 KITTI 00 against DPV-SLAM Table 2", v["reproduced"],
            f"paper {KITTI_PAPER} m; ours median {v['median']:.1f}, range {v['min']:.1f} to {v['max']:.1f}")
    # ORB-SLAM3 monocular, chapter 10's runs, same scorer
    orb = []
    for d in sorted((EXTRA / "orbslam3_runs" / "ch10" / "kitti_mono").glob("run_*")):
        if json.loads((d / "meta.json").read_text())["exit"] != 0:
            continue
        t, T = repro.read_orbslam3_euroc(d / "f_traj.txt")
        _, first = np.unique(t, return_index=True)
        orb.append(kitti_eval(t[first], T[first]))
    om = int(np.argsort([o["ate"] for o in orb])[len(orb) // 2])
    R["k_orb_ate_m"] = f"{np.median([o['ate'] for o in orb]):.1f}"
    R["k_orb_terr_pct"] = f"{np.median([o['terr'] for o in orb]):.1f}"
    R["k_orb_rerr_deg"] = f"{np.median([o['rerr'] for o in orb]):.2f}"
    R["k_orb_scale_range"] = f"{orb[om]['scales'].min():.2f} to {orb[om]['scales'].max():.2f}"
    R["k_orb_n"] = len(orb)
    ratio = np.median([x["rerr"] for x in k_scores]) / np.median([o["rerr"] for o in orb])
    R["k_rerr_ratio"] = f"{ratio:.2f}"
    R.check("K2 KITTI rotation drift within 2x monocular ORB-SLAM3", 0.5 <= ratio <= 2.0,
            f"DPVO {R.values['k_rerr_deg']} deg/100 m, ORB-SLAM3 mono {R.values['k_orb_rerr_deg']}; ratio {ratio:.2f}")
    # figure: top view
    f, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    G = k_scores[km]["G"]
    ax[0].plot(G[:, 0, 3], G[:, 2, 3], color=REF, lw=1.2, label="ground truth")
    ax[0].plot(G[-1, 0, 3], G[-1, 2, 3], "*", color=REF, ms=11, zorder=5, label="end of the drive")
    ax[0].plot(k_scores[km]["A"][:, 0, 3], k_scores[km]["A"][:, 2, 3], color=C[0], label="DPVO, median run")
    ax[0].plot(orb[om]["A"][:, 0, 3], orb[om]["A"][:, 2, 3], "--", color=C[1], label="ORB-SLAM3 mono, median run")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x (m)"); ax[0].set_ylabel("z (m)")
    for x, c in ((k_scores[km], C[0]), (orb[om], C[1])):
        for p, m in ((x["A"][0], "o"), (x["A"][-1], "*")):      # where each estimate begins and ends
            ax[0].plot(p[0, 3], p[2, 3], m, color=c, ms=11 if m == "*" else 7, zorder=6)
    ax[1].plot(np.arange(len(k_scores[km]["scales"])) * 100, k_scores[km]["scales"], color=C[0])
    ax[1].plot(np.arange(len(orb[om]["scales"])) * 100, orb[om]["scales"], "--", color=C[1])
    ax[1].axhline(1, color="#888888", lw=0.8)
    ax[1].set_xlabel("start of 200 m stretch (m along the path)"); ax[1].set_ylabel("scale / whole-run scale")
    ax[1].set_yscale("log"); ax[1].set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"]); ax[1].minorticks_off()
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8)
    f.tight_layout(rect=(0, 0.07, 1, 1))
    R.fig(f, "kitti-failure")
elif k_scores:
    R["smoke_k_median_m"] = f"{np.median([x['ate'] for x in k_scores]):.2f}"


def k1r_rule(paper, ates):
    """K1r (docstring): paper inside the 99 % prediction interval of one new run, and median within 1.5 times."""
    from scipy import stats
    a = np.asarray(ates, float)
    n = len(a)
    half = stats.t.ppf(0.995, n - 1) * a.std(ddof=1) * np.sqrt(1 + 1 / n)
    return {"inside": bool(abs(paper - a.mean()) <= half), "close": bool(paper / 1.5 <= np.median(a) <= 1.5 * paper),
            "mean": a.mean(), "half": half, "median": float(np.median(a))}


# K1r (registered after the decision of 2026-12-20): 10 new runs, seeds 10 to 19
k1r_ates = [kitti_eval(r["t"], r["T"])["ate"] for r in k1r_runs]
k1r_seeds = sorted(r["seed"] for r in k1r_runs)
if len(k1r_ates) >= 2:
    ctl_pass = k1r_rule(float(np.median(k1r_ates)), k1r_ates)
    ctl_fail = k1r_rule(1.05 * KITTI_PAPER, k1r_ates)
    controls_ok = ctl_pass["inside"] and ctl_pass["close"] and not ctl_fail["inside"]
    v1 = k1r_rule(KITTI_PAPER, k1r_ates)
    R["k1r_runs_m"] = ", ".join(f"{a:.1f}" for a in k1r_ates)
    R["k1r_mean_m"], R["k1r_half_m"], R["k1r_median_m"] = f"{v1['mean']:.1f}", f"{v1['half']:.1f}", f"{v1['median']:.1f}"
    R["k1r_sd_m"] = f"{np.std(k1r_ates, ddof=1):.2f}"
    R["k1r_n"] = len(k1r_ates)
    ok_k1r = controls_ok and k1r_seeds == list(range(10, 20)) and (SMOKE or (v1["inside"] and v1["close"]))
    R.check("K1r (registered after the decision of 2026-12-20) KITTI 00, 10 new seeds, prediction interval"
            + (" (smoke: controls only)" if SMOKE else ""), ok_k1r,
            f"seeds {k1r_seeds}; ours {R.values['k1r_runs_m']} m; mean {v1['mean']:.2f} +- {v1['half']:.2f} (99 % "
            f"prediction, one run); paper {KITTI_PAPER} inside {v1['inside']}, median within 1.5x {v1['close']}; "
            f"controls: own median inside {ctl_pass['inside']}, 1.05 x paper outside {not ctl_fail['inside']}")
else:
    R.check("K1r (registered after the decision of 2026-12-20) KITTI 00, 10 new seeds, prediction interval", False,
            f"{len(k1r_ates)} runs")

# ---- figures and OJS data for EuRoC ----
orb_si = {}
for s in EUROC:
    runs = []
    for d in sorted((EXTRA / "orbslam3_runs" / "si" / s).glob("run_*")):
        if (d / "f_traj.txt").exists() and json.loads((d / "meta.json").read_text())["exit"] == 0:
            t, T = repro.read_orbslam3_euroc(d / "f_traj.txt")
            _, first = np.unique(t, return_index=True)
            runs.append((t[first], T[first]))
    orb_si[s] = runs

traj_data = {"seqs": []}
for s in EUROC:
    if not scores[s]:
        continue
    t_gt, T_body, _ = datasets.euroc_groundtruth(s)
    T_gt = T_body @ datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")   # the authors' reference
    entry = {"seq": s, "paper": PAPER[s], "authors": authors[s], "runs": [], "gt": []}
    step = 5
    gi = np.arange(0, len(t_gt), 40)
    entry["gt"] = np.round(T_gt[gi, :2, 3], 3).tolist()
    for x in scores[s]:
        A, _ = ev.align(T_gt[x["i_gt"]], x["T"][x["i_est"]], "sim3")
        entry["runs"].append({"name": f"DPVO {x['run'].replace('run_', 'run ')} (seed {x['seed']})", "ate": round(x["ate_cam"], 4),
                              "xy": np.round(A[::step, :2, 3], 3).tolist()})
    if orb_si[s]:
        o = []
        for t, T in orb_si[s]:
            r = repro.score(t_gt, T_body, t, T, mode="sim3", max_dt=0.01)   # ORB-SLAM3 SI writes the IMU body
            A, _ = ev.align(T_body[r["i_gt"]], T[r["i_est"]], "sim3")
            o.append((r["ate"], A))
        o.sort(key=lambda p: p[0])
        ate_o, A_o = o[len(o) // 2]
        entry["orb"] = {"name": "ORB-SLAM3 stereo-inertial, middle run", "ate": round(ate_o, 4),
                        "xy": np.round(A_o[::step, :2, 3], 3).tolist()}
        R[f"{SHORT[s]}_orb_sim3_mm"] = f"{1e3 * np.median([p[0] for p in o]):.1f}"   # chapter 35 medians, same statistic
    traj_data["seqs"].append(entry)
R.data("dpvo-trajectories", traj_data)

f, ax = plt.subplots(figsize=(7.5, 3.4))
for n, s in enumerate(EUROC):
    if not scores[s]:
        continue
    main = [1e3 * x["ate_cam"] for x in scores[s] if int(x["run"][4:]) < NRUNS[s]]
    side = 0.22 * np.linspace(-0.5, 0.5, len(main))                   # sorted and spread sideways, so no dot hides another
    ax.plot(n - 0.16 + side, np.sort(main), "o", color=C[0], ms=5, label="ours, one run each" if n == 0 else None)
    ax.plot(n + 0.16 + 0.22 * np.linspace(-0.5, 0.5, 5), 1e3 * np.sort(authors[s]), "s", mfc="none", color=C[1], ms=5,
            label="authors' logged runs" if n == 0 else None)
    ax.plot([n - 0.3, n + 0.3], [1e3 * PAPER[s]] * 2, "--", color=REF, lw=1, label="Table 2 (median of 5)" if n == 0 else None)
ax.set_xticks(range(len(EUROC))); ax.set_xticklabels([s[:5] for s in EUROC])
ax.set_yscale("log"); ax.set_yticks([30, 50, 100, 200, 500], ["30", "50", "100", "200", "500"]); ax.minorticks_off(); ax.set_ylim(30, 800)
ax.set_ylabel("ATE after Sim(3) (mm)"); ax.legend(fontsize=8, loc="upper left")
R.fig(f, "dpvo-runs")

if scores[EUROC[0]]:
    s = EUROC[0]
    t_gt, T_gt, _ = datasets.euroc_groundtruth(s)
    T_gt = T_gt @ datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    main = sorted([x for x in scores[s] if int(x["run"][4:]) < NRUNS[s]], key=lambda x: x["ate_cam"])
    med = main[len(main) // 2]
    A, _ = ev.align(T_gt[med["i_gt"]], med["T"][med["i_est"]], "sim3")
    f, ax = plt.subplots(figsize=(5, 4))
    ax.plot(T_gt[:, 0, 3], T_gt[:, 1, 3], color=REF, lw=1, label="ground truth (camera)")
    ax.plot(A[:, 0, 3], A[:, 1, 3], color=C[0], lw=1.2, label=f"DPVO, median run ({1e3 * med['ate_cam']:.0f} mm)")
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.legend(fontsize=8)
    R.fig(f, "dpvo-v201")

# ---- R-MH_01, R-MH_03: held-out flights (registered 2026-12-21; docstring) ----
MH_PAPER = {"MH_01_easy": 0.087, "MH_03_medium": 0.158}          # DPVO Table 2, pdf p. 7, median of 5
MH_SEEDS = [90] if SMOKE else list(range(20, 40))


def mh_rule(paper, ates):
    """Paper's median of 5 inside the 0.5-99.5 % quantiles of medians of 5 resampled from our runs; median within 1.5x."""
    a = np.asarray(ates, float)
    med5 = np.median(np.random.default_rng(0).choice(a, (200000, 5), replace=True), axis=1)
    lo, hi = np.quantile(med5, [0.005, 0.995])
    return {"inside": bool(lo <= paper <= hi), "close": bool(paper / 1.5 <= np.median(a) <= 1.5 * paper),
            "lo": lo, "hi": hi, "median": float(np.median(a))}


for s, paper in MH_PAPER.items():
    key = "mh" + s[3:5]
    t_gt, T_body, raw = datasets.euroc_groundtruth(s)
    T_BC = datasets._yaml_T(datasets.euroc_dir(s) / "cam0" / "sensor.yaml")
    T_cam = T_body @ T_BC
    # independent known answer: the authors' own file for this flight (positions, nearest stamp)
    au = np.loadtxt(DPVO / "datasets" / "euroc_groundtruth" / f"{s}.txt")
    ns = raw[:, 0].astype(np.int64)
    kk = np.clip(np.searchsorted(ns, au[:, 0].astype(np.int64)), 1, len(ns) - 1)
    kk = np.where(np.abs(ns[kk - 1] - au[:, 0]) < np.abs(ns[kk] - au[:, 0]), kk - 1, kk)
    R[f"{key}_vs_authors_m"] = f"{np.abs(au[:, 1:4] - T_cam[kk, :3, 3]).max():.1e}"
    R[f"{key}_lever_mm"] = f"{1e3 * np.linalg.norm(T_BC[:3, 3]):.1f}"
    ates, bad, meta_l = [], [], []
    stamps = np.loadtxt(RUNS / s / "stamps.txt") if (RUNS / s / "stamps.txt").exists() else None
    for d, meta in runs_of(s):
        ok = meta.get("exit") == 0 and (d / "traj.txt").exists()
        if ok:
            t, T = read_dpvo(d)
            ok = len(t) == len(stamps) and np.isfinite(T).all() and np.allclose(t, stamps, atol=1e-6)
        if not ok:
            bad.append(d.name)
            continue
        ates.append(repro.score(t_gt, T_cam, t, T, mode="sim3", max_dt=0.01)["ate"])
        meta_l.append(meta)
    seeds = sorted(m["seed"] for m in meta_l)
    R[f"{key}_n"], R[f"{key}_seeds"] = len(ates), f"{seeds[0]} to {seeds[-1]}" if seeds else ""
    R[f"{key}_runs_mm"] = ", ".join(f"{1e3 * a:.0f}" for a in ates)
    R[f"{key}_paper_mm"] = f"{1e3 * paper:.0f}"
    R[f"{key}_authors_runs_mm"] = ", ".join(f"{1e3 * v:.0f}" for v in authors_mh[s]) if (authors_mh := {
        ln.split(" ", 1)[0]: [float(v) for v in ln.split(" ", 1)[1].strip("[] ").split(",")]
        for ln in (DPVO / "logs" / "euroc.txt").read_text().splitlines() if ln.startswith("MH_0") and "[" in ln}) else ""
    if meta_l:
        R[f"{key}_fps"] = f"{np.median([m['fps'] for m in meta_l]):.1f}"
        R[f"{key}_gpu_before"] = meta_l[0]["gpu_before"]
    if SMOKE:
        auth_med = float(np.median(authors_mh[s]))
        ok = (not bad and len(ates) == 1 and float(R.values[f"{key}_vs_authors_m"]) < 1e-6 and abs(float(R.values[f"{key}_lever_mm"]) - 68.9) < 0.05
              and auth_med / 2 <= ates[0] <= 2 * auth_med)
        R.check(f"R-{s[:5]} smoke (one run, whole flight)", ok,
                f"exit/rows ok {not bad}; camera reference vs authors' file {R.values[f'{key}_vs_authors_m']} m; |T_BC| "
                f"{R.values[f'{key}_lever_mm']} mm; ATE {1e3 * ates[0]:.0f} mm against the authors' logged median "
                f"{1e3 * auth_med:.0f} mm (factor 2)" if ates else f"no runs; bad {bad}")
        continue
    if len(ates) < 2:
        R.check(f"R-{s[:5]} (registered 2026-12-21, held out) against DPVO Table 2, camera ground truth", False,
                f"{len(ates)} runs; bad {bad}")
        continue
    v = mh_rule(paper, ates)
    c_pass, c_fail = mh_rule(v["median"], ates), mh_rule(1.5 * paper, ates)
    controls_ok = c_pass["inside"] and c_pass["close"] and not c_fail["inside"]
    ch35 = repro.verdict(paper, ates)
    R[f"{key}_median_mm"], R[f"{key}_lo_mm"], R[f"{key}_hi_mm"] = (f"{1e3 * v['median']:.1f}", f"{1e3 * v['lo']:.0f}",
                                                                   f"{1e3 * v['hi']:.0f}")
    R[f"{key}_min_mm"], R[f"{key}_max_mm"] = f"{1e3 * min(ates):.0f}", f"{1e3 * max(ates):.0f}"
    R[f"{key}_sd_mm"] = f"{1e3 * np.std(ates, ddof=1):.1f}"
    R[f"{key}_ratio"] = f"{v['median'] / paper:.2f}"
    R[f"{key}_ch35"] = "reproduced" if ch35["reproduced"] else "not reproduced"
    R[f"{key}_ctl_fail_inside"] = "yes" if c_fail["inside"] else "no"
    ok = controls_ok and seeds == MH_SEEDS and not bad and v["inside"] and v["close"]
    R[f"{key}_verdict"] = "pass" if ok else "FAIL"
    R.check(f"R-{s[:5]} (registered 2026-12-21, held out) against DPVO Table 2, camera ground truth", ok,
            f"seeds {R.values[f'{key}_seeds']}, {len(ates)} runs, bad {bad}; ours median {1e3 * v['median']:.1f} mm, medians of 5 "
            f"99 % {1e3 * v['lo']:.0f} to {1e3 * v['hi']:.0f} mm; paper {1e3 * paper:.0f} mm inside {v['inside']}, "
            f"within 1.5x {v['close']}; controls: own median inside {c_pass['inside']}, 1.5 x paper outside "
            f"{not c_fail['inside']}; chapter 35's range rule (reported only): {R.values[f'{key}_ch35']}")

for c in R.checks:                                              # outcomes for the checks table of the text
    tag = c["name"].split()[0]
    if not tag.startswith(("R-", "P-R-")):
        R["chk_" + tag.lower().replace("-", "_")] = "pass" if c["pass"] else "FAIL"
R["load_start"] = ", ".join(f"{x:.1f}" for x in LOAD0)
R["load_end"] = ", ".join(f"{x:.1f}" for x in os.getloadavg())
R["dpvo_n"] = len(list(RUNS.glob("*/run_*/meta.json")))
R["dpvo_min"] = f"{sum(json.loads(p.read_text()).get('wall_s', 0) for p in RUNS.glob('*/run_*/meta.json')) / 60:.0f}"
R["run_min"] = f"{(time.time() - T0) / 60:.1f}"
R.write()
