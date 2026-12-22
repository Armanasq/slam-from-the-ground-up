"""The exam's graders (chapter 36).

Each grader takes a reader's answer, computes its own reference from public data where it can (the EuRoC ground
truth, GTSAM's optimum of a pose graph) and from the answer key where the answer must stay secret (task 1's time base
and scale, task 4's fault labels), and returns rows (quantity, yours, reference, tolerance, ok). Tolerances come from
chapters/36-exam/tolerances.json, written before any attempt. The key lives outside the repository; the repository
holds only a salted SHA-256 of each task's part of it, and `open_key` refuses a key that does not match.

    rows = grade_task2(read_poses("task2_poses.txt"), read_edges(g2o), *task2_reference(read_edges(g2o)), tol["task2"])
    print(table(rows)); passed = all(r["ok"] for r in rows)
"""
import hashlib
import json

import numpy as np

from . import repro
from .pose import R_to_quat, quat_to_R


# ---------------------------------------------------------------- the key

def digest(part, salt):
    """Salted SHA-256 of one task's part of the key, over its canonical JSON (sorted keys, no spaces)."""
    s = json.dumps(part, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((salt + s).encode()).hexdigest()


def open_key(path, committed):
    """The answer key at `path`, after checking each task's part against the committed digests."""
    with open(path) as f:
        key = json.load(f)
    for task, h in committed.items():
        if digest(key[task], key["salt"]) != h:
            raise ValueError(f"{path}: the {task} part does not match the digest committed in the repository")
    return key


# ---------------------------------------------------------------- files

def read_tum(path):
    """TUM trajectory 't x y z qx qy qz qw' (quaternion scalar last) to t (n,) and T (n, 4, 4)."""
    d = np.loadtxt(path, ndmin=2)
    if d.shape[1] != 8:
        raise ValueError(f"{path}: {d.shape[1]} columns, a TUM line has 8")
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, 3] = d[:, 1:4]
    T[:, :3, :3] = [quat_to_R([q[3], q[0], q[1], q[2]]) for q in d[:, 4:8]]
    if np.any(np.diff(d[:, 0]) <= 0):
        raise ValueError(f"{path}: timestamps must increase")
    return d[:, 0], T


def write_tum(path, t, T):
    with open(path, "w") as f:
        for tt, X in zip(t, T):
            q = R_to_quat(X[:3, :3])
            f.write(f"{tt:.9f} {X[0, 3]:.6f} {X[1, 3]:.6f} {X[2, 3]:.6f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f} {q[0]:.9f}\n")


RUN_KEYS = ("t", "R", "p", "v", "bg", "ba", "n_tracks", "n_stereo", "new_frac", "res_px", "res_in", "res_out",
            "out_frac", "rot_a", "rot_B", "imu_chi2", "w_cam", "ms")


def save_run(path, o):
    """A faults.run output as task 4 hands it out: the logged outputs only. No configuration, no ground truth, and
    the loop factors without the flag that marks an injected one."""
    L = o["loops"]
    np.savez_compressed(path, **{k: np.asarray(o[k]) for k in RUN_KEYS},
                        loop_i=np.array([l["i"] for l in L], int), loop_j=np.array([l["j"] for l in L], int),
                        loop_chi2=np.array([l["chi2"] for l in L], float), loop_dof=np.array([l["dof"] for l in L], int))


def load_run(path):
    """A task 4 run as the dict slamkit.faults.signature reads."""
    z = np.load(path)
    o = {k: z[k] for k in RUN_KEYS}
    o["loops"] = [{"i": int(i), "j": int(j), "chi2": float(c), "dof": int(d)}
                  for i, j, c, d in zip(z["loop_i"], z["loop_j"], z["loop_chi2"], z["loop_dof"])]
    return o


def row(name, yours, ref, tol, ok):
    return {"name": name, "yours": yours, "reference": ref, "tolerance": tol, "ok": bool(ok)}


def table(rows):
    lines = [f"{'quantity':<30}{'yours':>16}{'reference':>16}  {'tolerance':<22}ok"]
    fmt = lambda v: f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v)
    for r in rows:
        lines.append(f"{r['name']:<30}{fmt(r['yours']):>16}{fmt(r['reference']):>16}  {r['tolerance']:<22}"
                     f"{'yes' if r['ok'] else 'NO'}")
    return "\n".join(lines)


# ---------------------------------------------------------------- task 1: two time bases, two scales

def task1_reference(t_est, T_est, t_gt, T_gt, epoch, max_dt=0.01):
    """The estimate on the ground truth's clock (t + epoch), Sim(3)-aligned: scale c (metres per estimate unit),
    ATE RMSE (m) and the number of pairs. slamkit.repro.score, the course's scorer."""
    s = repro.score(t_gt, T_gt, t_est + epoch, T_est, "sim3", max_dt)
    c = s["scale"]
    return {"scale": float(c), "ate_m": float(s["ate"]), "pairs": int(s["pairs"])}


def distance_flown(t, t_gt, T_gt):
    """Ground-truth path length (m) from the first ground-truth sample to time(s) t on the ground truth's clock: the
    length of the polyline through the ground-truth positions (200 Hz), linearly interpolated in time between samples,
    held at the ends outside them. Task 1 scores the hidden time by it: a scale change shows only in proportion to
    the distance flown after it."""
    p = T_gt[:, :3, 3]
    return np.interp(t, t_gt, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])


KINDS = ("none", "scale change", "position jump", "time offset change", "heading drift", "missing segment")


def grade_task1(ans, key, t_est, T_est, t_gt, T_gt, tol):
    """ans: the reader's task1.json; key: the key's task1 part; tol: tolerances.json's task1 part. The hidden defect
    is one of KINDS; its time and size are graded only when the kind is right. The time's error is the ground-truth
    distance flown between it and the key's (distance_flown, on the key's epoch), against tol['hidden_time_m']."""
    ref = task1_reference(t_est, T_est, t_gt, T_gt, key["epoch_s"])
    flown = lambda t: float(distance_flown(t + key["epoch_s"], t_gt, T_gt))
    rel = lambda a, b: abs(a / b - 1)
    kind_ok = ans.get("hidden_kind") == key["hidden_kind"]
    return [row("epoch_s", ans["epoch_s"], key["epoch_s"], f"+-{tol['epoch_s']} s",
                abs(ans["epoch_s"] - key["epoch_s"]) <= tol["epoch_s"]),
            row("scale", ans["scale"], ref["scale"], f"+-{tol['scale_rel']:.2%}", rel(ans["scale"], ref["scale"]) <= tol["scale_rel"]),
            row("ate_m", ans["ate_m"], ref["ate_m"], f"+-{tol['ate_rel']:.0%}", rel(ans["ate_m"], ref["ate_m"]) <= tol["ate_rel"]),
            row("hidden_kind", ans.get("hidden_kind"), key["hidden_kind"], "same kind", kind_ok),
            row("hidden_time_s", ans.get("hidden_time_s"), key["hidden_time_s"], f"+-{tol['hidden_time_m']} m flown",
                kind_ok and abs(flown(ans["hidden_time_s"]) - flown(key["hidden_time_s"])) <= tol["hidden_time_m"] + 1e-9),
            row("hidden_size", ans.get("hidden_size"), key["hidden_size"], f"+-{tol['hidden_size_rel']:.0%}",
                kind_ok and rel(ans["hidden_size"], key["hidden_size"]) <= tol["hidden_size_rel"])]


# ---------------------------------------------------------------- task 2: a pose graph to the specification

def read_edges(path):
    """EDGE_SE2 lines of a g2o file: i, j (m,), z (m, 3) as (x, y, theta), information (m, 3, 3)."""
    I, J, Z, W = [], [], [], []
    with open(path) as f:
        lines = f.readlines()
    for line in lines:
        w = line.split()
        if w and w[0] == "EDGE_SE2":
            v = np.array(w[3:], float)
            A = np.zeros((3, 3))
            A[np.triu_indices(3)] = v[3:9]
            I.append(int(w[1])); J.append(int(w[2])); Z.append(v[:3]); W.append(A + np.triu(A, 1).T)
    return {"i": np.array(I), "j": np.array(J), "z": np.array(Z), "info": np.array(W)}


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def spec_residual(x, e):
    """The specification's residual of every edge, e_ij = (dx, dy, wrap(dtheta)) of Z_ij^-1 X_i^-1 X_j, where X is a
    pose (x, y, theta). It is the error g2o's EDGE_SE2 and GTSAM's BetweenFactorPose2 compute."""
    xi, xj, z = x[e["i"]], x[e["j"]], e["z"]
    c, s = np.cos(xi[:, 2]), np.sin(xi[:, 2])
    dx, dy = xj[:, 0] - xi[:, 0], xj[:, 1] - xi[:, 1]
    lx, ly = c * dx + s * dy - z[:, 0], -s * dx + c * dy - z[:, 1]
    cz, sz = np.cos(z[:, 2]), np.sin(z[:, 2])
    return np.stack([cz * lx + sz * ly, -sz * lx + cz * ly, wrap(xj[:, 2] - xi[:, 2] - z[:, 2])], 1)


def spec_cost(x, e):
    """F(X) = sum e^T Omega e over all edges."""
    r = spec_residual(x, e)
    return float(np.einsum("ma,mab,mb->", r, e["info"], r))


def odometry_start(e, n):
    """The specification's start: pose 0 at the origin, each next pose the previous composed with edge (k, k+1)."""
    step = {i: z for i, j, z in zip(e["i"], e["j"], e["z"]) if j == i + 1}
    x = np.zeros((n, 3))
    for k in range(n - 1):
        c, s = np.cos(x[k, 2]), np.sin(x[k, 2])
        dz = step[k]
        x[k + 1] = [x[k, 0] + c * dz[0] - s * dz[1], x[k, 1] + s * dz[0] + c * dz[1], wrap(x[k, 2] + dz[2])]
    return x


def spec_jacobian(x, e):
    """Jacobian of the whitened residual L e (L^T L = information) with respect to the poses 1..n-1 (pose 0 held),
    poses perturbed additively in (x, y, theta). Sparse, (3m, 3(n-1))."""
    m, n = len(e["i"]), len(x)
    L = np.linalg.cholesky(e["info"]).transpose(0, 2, 1)
    xi, xj, z = x[e["i"]], x[e["j"]], e["z"]
    c, s, cz, sz = np.cos(xi[:, 2]), np.sin(xi[:, 2]), np.cos(z[:, 2]), np.sin(z[:, 2])
    RzT = np.stack([np.stack([cz, sz], -1), np.stack([-sz, cz], -1)], -2)
    RiT = np.stack([np.stack([c, s], -1), np.stack([-s, c], -1)], -2)
    dRiT = np.stack([np.stack([-s, c], -1), np.stack([-c, -s], -1)], -2)
    Ji, Jj = np.zeros((m, 3, 3)), np.zeros((m, 3, 3))
    Ji[:, :2, :2], Jj[:, :2, :2] = -(RzT @ RiT), RzT @ RiT
    Ji[:, :2, 2] = np.einsum("mab,mbc,mc->ma", RzT, dRiT, xj[:, :2] - xi[:, :2])
    Ji[:, 2, 2], Jj[:, 2, 2] = -1.0, 1.0
    rows, cols, vals = [], [], []
    a, b = np.repeat(np.arange(3), 3), np.tile(np.arange(3), 3)
    for K, idx in ((L @ Ji, e["i"]), (L @ Jj, e["j"])):
        keep = idx > 0
        rows.append((3 * np.nonzero(keep)[0][:, None] + a).ravel())
        cols.append((3 * (idx[keep, None] - 1) + b).ravel())
        vals.append(K[keep].reshape(-1))
    from scipy.sparse import csr_matrix
    return csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * m, 3 * (n - 1)))


def task2_reference(e, max_iter=500):
    """The minimum of the specification's cost from the specification's start: GTSAM 4's Levenberg-Marquardt first
    (pose 0 held by a 1e-6 prior), then Gauss-Newton with the exact Jacobian (spec_jacobian) until no step exceeds
    1e-12. GTSAM alone stops short: its BetweenFactorPose2 leaves the Jacobian of its local coordinates out (the
    chapter 13 finding for Pose3), so its fixed point is not the minimum of F. Returns x* (n, 3), F(x*) and GTSAM's
    own answer, which validate.py uses as a known wrong answer."""
    import gtsam
    from scipy.sparse.linalg import spsolve
    n = int(max(e["i"].max(), e["j"].max())) + 1
    x0 = odometry_start(e, n)
    g, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for i, j, z, W in zip(e["i"], e["j"], e["z"], e["info"]):
        g.add(gtsam.BetweenFactorPose2(int(i), int(j), gtsam.Pose2(*z), gtsam.noiseModel.Gaussian.Information(W)))
    g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(*x0[0]), gtsam.noiseModel.Diagonal.Sigmas(np.full(3, 1e-6))))
    for k in range(n):
        v.insert(k, gtsam.Pose2(*x0[k]))
    p = gtsam.LevenbergMarquardtParams()
    p.setRelativeErrorTol(1e-12); p.setAbsoluteErrorTol(1e-12); p.setMaxIterations(max_iter)
    r = gtsam.LevenbergMarquardtOptimizer(g, v, p).optimize()
    xg = np.array([[r.atPose2(k).x(), r.atPose2(k).y(), r.atPose2(k).theta()] for k in range(n)])
    xg = gauge_align(xg, x0)
    L = np.linalg.cholesky(e["info"]).transpose(0, 2, 1)
    x = xg.copy()
    for _ in range(50):
        J = spec_jacobian(x, e)
        rr = np.einsum("mab,mb->ma", L, spec_residual(x, e)).ravel()
        dx = spsolve((J.T @ J).tocsc(), -(J.T @ rr))
        x[1:] += dx.reshape(-1, 3)
        x[:, 2] = wrap(x[:, 2])
        if np.abs(dx).max() < 1e-12:
            break
    return x, spec_cost(x, e), xg


def gauge_align(x, x_ref):
    """x moved rigidly so that its pose 0 equals x_ref's (the specification holds pose 0; this forgives a reader who
    held another pose or none)."""
    d = wrap(x_ref[0, 2] - x[0, 2])
    c, s = np.cos(d), np.sin(d)
    p = (x[:, :2] - x[0, :2]) @ np.array([[c, s], [-s, c]]) + x_ref[0, :2]
    return np.column_stack([p, wrap(x[:, 2] + d)])


def grade_task2(x, e, x_ref, F_ref, tol):
    if x.shape != x_ref.shape:
        return [row("poses", x.shape, x_ref.shape, "same shape", False)]
    xa = gauge_align(x, x_ref)
    F = spec_cost(xa, e)
    dp = float(np.abs(xa[:, :2] - x_ref[:, :2]).max())
    dth = float(np.abs(wrap(xa[:, 2] - x_ref[:, 2])).max())
    return [row("cost F", F, F_ref, f"+-{tol['cost_rel']:g} relative", abs(F / F_ref - 1) <= tol["cost_rel"]),
            row("max position diff (m)", dp, 0.0, f"<= {tol['pos_m']:g} m", dp <= tol["pos_m"]),
            row("max heading diff (rad)", dth, 0.0, f"<= {tol['theta_rad']:g} rad", dth <= tol["theta_rad"])]


# ---------------------------------------------------------------- task 3: an unfamiliar sequence

def grade_task3(t, T, mode, t_gt, T_gt, tol):
    """ATE RMSE of the reader's trajectory against the ground truth, paired within 10 ms and aligned in SE(3) (Sim(3)
    for a monocular visual-only answer), and the share of the flight it covers."""
    if mode not in ("se3", "sim3"):
        raise ValueError(f"mode {mode!r}: se3, or sim3 for monocular visual-only odometry")
    s = repro.score(t_gt, T_gt, t, T, mode, 0.01)
    span = (t[s["i_est"]].max() - t[s["i_est"]].min()) / (tol["flight_end_s"] - tol["flight_start_s"])
    return [row("ATE RMSE (m)", float(s["ate"]), tol["bound_m"], f"<= {tol['bound_m']:.3f} m", s["ate"] <= tol["bound_m"]),
            row("flight covered", float(span), tol["min_cover"], f">= {tol['min_cover']:.0%}", span >= tol["min_cover"])]


# ---------------------------------------------------------------- task 4: three faults

def grade_task4(ans, labels, tol):
    rows = [row(run, ans.get(run, ""), lab, "same label", ans.get(run, "") == lab) for run, lab in sorted(labels.items())]
    n = sum(r["ok"] for r in rows)
    return rows + [row("runs named correctly", n, tol["need"], f">= {tol['need']} of {len(labels)}", n >= tol["need"])]


def passed(rows, task):
    """Task 4 passes on its count row; every other task needs every row."""
    return rows[-1]["ok"] if task == 4 else all(r["ok"] for r in rows)
