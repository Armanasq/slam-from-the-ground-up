"""Does a torch (CUDA) backend for slamkit.core.lie's batched operations pay at the batch sizes slamkit uses?

    python tools/lie_gpu.py            # equality check, then timings; prints a table and one JSON line

What is measured. The pose-graph hot path of slamkit.graph (log_se3, jr_inv_se3, Ad_se3, per edge) and exp_so3 /
log_so3 (calib, spline, vio, imu), written in torch float64 with the same formulas as slamkit.core.lie, against the
NumPy functions on the same inputs:
- equality: max relative difference per output, against NumPy (the reference). Pass: <= 1e-14, i.e. rounding
  (CUDA's sin/cos/atan2 and the order of the 3x3 products differ from NumPy's by a few ulp, not by method);
- time, best of 7 after warm-up, at n = 16 .. 10^6, two ways: NumPy arrays in and out (what the slamkit API takes:
  host-to-device and back included) and tensors already on the GPU (the bound if a whole solver lived there).
Batch sizes slamkit actually uses (grep of the callers, 2026-12-21): pose graphs 1.5k-6.3k edges (intel 2512,
sphere2500 4949, manhattan 5453, parking-garage 6275), so one call per iteration with n = edges; vio._imu_jac 48 per
factor; calib's gyro products and logs 10^3-10^4; the ch22 spline fit 4k-11k samples x 12 perturbations per iteration.
Kill rule (owner, 2026-12-21): keep a GPU backend only where it is >= 3x faster at those sizes.

The torch functions live here, not in slamkit, unless that rule is met (see the printed verdict)."""
import json, sys, time, pathlib
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from slamkit.core import lie as L          # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TAYLOR = {k: torch.tensor(v, dtype=torch.float64) for k, v in {
    "A": [1, -1 / 6, 1 / 120, -1 / 5040, 1 / 362880], "B": [1 / 2, -1 / 24, 1 / 720, -1 / 40320, 1 / 3628800],
    "C": [1 / 6, -1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800],
    "D": [-1 / 24, 1 / 720, -1 / 40320, 1 / 3628800, -1 / 479001600],
    "E": [-1 / 120, 1 / 5040, -1 / 362880, 1 / 39916800, -1 / 6227020800],
    "F": [1 / 12, 1 / 720, 1 / 30240, 1 / 1209600, 1 / 47900160]}.items()}
CLOSED = {"A": lambda t: torch.sin(t) / t, "B": lambda t: (1 - torch.cos(t)) / t**2,
          "C": lambda t: (t - torch.sin(t)) / t**3, "D": lambda t: (1 - t**2 / 2 - torch.cos(t)) / t**4,
          "E": lambda t: (t - torch.sin(t) - t**3 / 6) / t**5, "F": lambda t: 1 / t**2 - 1 / (2 * t * torch.tan(t / 2))}


def coef(k, th):
    """core.lie._coef in torch: closed form at |th| >= SERIES_BELOW, Taylor series (Horner, as polyval) below."""
    big = th.abs() >= L.SERIES_BELOW
    x, c = th * th, TAYLOR[k].to(th.device)
    series = torch.zeros_like(th) + c[-1]
    for a in reversed(c[:-1]):
        series = series * x + a
    return torch.where(big, CLOSED[k](torch.where(big, th, torch.ones_like(th))), series)


def hat(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([torch.stack([z, -w[..., 2], w[..., 1]], -1), torch.stack([w[..., 2], z, -w[..., 0]], -1),
                        torch.stack([-w[..., 1], w[..., 0], z], -1)], -2)


def exp_so3(w):
    K, th = hat(w), w.norm(dim=-1)[..., None, None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + coef("A", th) * K + coef("B", th) * K @ K


def log_so3(R):
    w = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2
    c = (R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    th = torch.atan2(w.norm(dim=-1), c)
    near = w / coef("A", th)[..., None]
    B = (R + R.transpose(-1, -2)) / 2 - c[..., None, None] * torch.eye(3, dtype=R.dtype, device=R.device)
    i = B.diagonal(dim1=-2, dim2=-1).argmax(-1)
    row = torch.gather(B, -2, i[..., None, None].expand(*i.shape, 1, 3))[..., 0, :]
    bii = torch.gather(B.diagonal(dim1=-2, dim2=-1), -1, i[..., None])[..., 0]
    a = row / torch.sqrt((bii * (1 - c)).clamp_min(1e-300))[..., None]
    a = torch.where(((a * w).sum(-1) >= 0)[..., None], a, -a)
    return torch.where((c < 0)[..., None], th[..., None] * a, near)


def jl_inv_so3(w):
    K, th = hat(w), w.norm(dim=-1)[..., None, None]
    return torch.eye(3, dtype=w.dtype, device=w.device) - 0.5 * K + coef("F", th) * K @ K


def q_se3(rho, th_v):
    P, W = hat(rho), hat(th_v)
    th = th_v.norm(dim=-1)[..., None, None]
    WP, PW = W @ P, P @ W
    WPW = WP @ W
    C, D, E = coef("C", th), coef("D", th), coef("E", th)
    return 0.5 * P + C * (WP + PW + WPW) - D * (W @ WP + PW @ W - 3 * WPW) - 0.5 * (D - 3 * E) * (WPW @ W + W @ WPW)


def log_se3(T):
    w = log_so3(T[..., :3, :3])
    return torch.cat([(jl_inv_so3(w) @ T[..., :3, 3, None])[..., 0], w], -1)


def jr_inv_se3(xi):
    xi = -xi
    Ji = jl_inv_so3(xi[..., 3:])
    out = torch.zeros(xi.shape[:-1] + (6, 6), dtype=xi.dtype, device=xi.device)
    out[..., :3, :3] = Ji
    out[..., 3:, 3:] = Ji
    out[..., :3, 3:] = -Ji @ q_se3(xi[..., :3], xi[..., 3:]) @ Ji
    return out


def Ad_se3(T):
    R = T[..., :3, :3]
    out = torch.zeros(T.shape[:-2] + (6, 6), dtype=T.dtype, device=T.device)
    out[..., :3, :3] = R
    out[..., 3:, 3:] = R
    out[..., :3, 3:] = hat(T[..., :3, 3]) @ R
    return out


def graph_step(T):
    """One pose-graph linearisation's Lie work per edge: r = Log(E), Jr^-1(r), Ad(E^-1)-like adjoint."""
    r = log_se3(T)
    return r, jr_inv_se3(r), Ad_se3(T)


def graph_step_np(T):
    r = L.log_se3(T)
    return r, L.jr_inv_se3(r), L.Ad_se3(T)


OPS = {"exp_so3": (L.exp_so3, exp_so3, "w"), "log_so3": (L.log_so3, log_so3, "R"),
       "graph_step": (graph_step_np, graph_step, "T")}


def inputs(n, seed=0):
    rng = np.random.default_rng(seed)
    ax = rng.normal(size=(n, 3))
    th = np.exp(rng.uniform(np.log(1e-9), np.log(np.pi - 1e-6), n))
    w = ax / np.linalg.norm(ax, axis=1, keepdims=True) * th[:, None]
    T = L.exp_se3(np.c_[rng.normal(0, 2, (n, 3)), w])
    return {"w": w, "R": T[:, :3, :3].copy(), "T": T}


def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def best(f, reps=7):
    f()
    _sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        f()
        _sync()
        ts.append(time.perf_counter() - t)
    return min(ts)


def _as_tuple(x):
    return x if isinstance(x, tuple) else (x,)


def equality():
    worst = {}
    for name, (fn, ft, arg) in OPS.items():
        x = inputs(20000, 5)[arg]
        a = _as_tuple(fn(x))
        b = _as_tuple(ft(torch.from_numpy(x).to(DEV)))
        worst[name] = max(float(np.abs(u - v.cpu().numpy()).max() / np.abs(u).max()) for u, v in zip(a, b))
    return worst


if __name__ == "__main__":
    worst = equality()
    print("equality with NumPy (max |diff| / max |value|):", {k: f"{v:.1e}" for k, v in worst.items()})
    assert all(v <= 1e-14 for v in worst.values()), "torch and NumPy differ by more than rounding: stop"
    sizes = [16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576]
    rows = []
    for name, (fn, ft, arg) in OPS.items():
        for n in sizes:
            x = inputs(n)[arg]
            xt = torch.from_numpy(x).to(DEV)
            t_np = best(lambda: fn(x))
            t_host = best(lambda: [y.cpu().numpy() for y in _as_tuple(ft(torch.from_numpy(x).to(DEV)))])
            t_dev = best(lambda: ft(xt))
            rows.append((name, n, t_np, t_host, t_dev))
            print(f"{name:10s} n={n:8d}  numpy {t_np * 1e3:9.3f} ms  torch(host in/out) {t_host * 1e3:8.3f} ms "
                  f"x{t_np / t_host:6.1f}  torch(on device) {t_dev * 1e3:8.3f} ms x{t_np / t_dev:6.1f}")
    real = {"exp_so3": (1024, 16384), "log_so3": (1024, 16384), "graph_step": (1024, 8192)}
    verdict = {}
    for name in OPS:
        lo, hi = real[name]
        sp = [t_np / t_host for nm, n, t_np, t_host, _ in rows if nm == name and lo <= n <= hi]
        cross = next((n for nm, n, t_np, t_host, _ in rows if nm == name and t_np / t_host >= 3), None)
        verdict[name] = {"speedup_at_real_sizes": [round(s, 2) for s in sp], "keep": min(sp) >= 3,
                         "first_n_with_3x_host": cross}
    print("verdict:", verdict)
    print(json.dumps({"device": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu", "equality": worst,
                      "rows": rows, "verdict": verdict}))
