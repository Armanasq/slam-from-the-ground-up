"""How much damping can a loop correction start with? KITTI 00 from its start to the first return (3.6 km, every third frame a keyframe), with
simulated odometry errors: a constant yaw bias that opens the gap, plus noise. The one loop edge is exact. The same graph is solved from two starting dampings,
opt.solve's 1e-3 and system.pose_graph's 1e-12, each with 20 iterations. Usage: python chapters/16-keyframe-slam/loop_damping.py

Predictions, written before the run: the softest direction of this graph has a stiffness below 1e-8 of the diagonal, so from 1e-3, falling at most
threefold per step, more than 10 of the 20 iterations pass before it can move; from 1e-12 the solve converges in under 10 iterations.
Known answer: GTSAM on the same graph and start, within 1 cm of the solve from 1e-12."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import gtsam
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
from _common import C, REF, diagnostic, plt
from slamfoundry import datasets, lie, opt, system
from slamfoundry.graph import PoseGraph
from slamfoundry.pose import inv_T

BIAS = (0.002, 0.004, 0.01)                              # yaw error per keyframe, deg
OLD, NEW = 1e-3, 1e-12


def first_lap():
    P = datasets.kitti_poses("00")
    for i in range(0, 1500, 3):
        back = np.flatnonzero(np.linalg.norm(P[i + 300:, :3, 3] - P[i, :3, 3], axis=1) < 4)
        if len(back):
            return P[i:i + 301 + back[0]:3]


def drifted(T, bias, seed):
    rng, D = np.random.default_rng(seed), [T[0]]
    for a, b in zip(T[:-1], T[1:]):
        e = np.r_[rng.normal(0, 0.01, 3), rng.normal(0, np.radians(0.01), 3) + [0, np.radians(bias), 0]]
        D.append(D[-1] @ inv_T(a) @ b @ lie.SE3.exp(e))
    return np.array(D)


def graph_of(T, D):
    """Edges to the next three keyframes, the exact loop edge, and the start: the last six keyframes already moved."""
    n = len(T)
    edges = [(i, i + k, inv_T(D[i]) @ D[i + k]) for k in (1, 2, 3) for i in range(n - k)] + [(0, n - 1, inv_T(T[0]) @ T[-1])]
    X0 = D.copy()
    X0[-6:] = D[0] @ inv_T(T[0]) @ T[-1] @ inv_T(D[-1]) @ D[-6:]
    return PoseGraph(lie.SE3, n, [(i, j, Z, np.eye(6)) for i, j, Z in edges], fixed=[0]), X0


def gtsam_solution(g, X0):
    f, v = gtsam.NonlinearFactorGraph(), gtsam.Values()
    for i, j, Z, _ in g.factors:
        f.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(Z), gtsam.noiseModel.Unit.Create(6)))
    f.add(gtsam.NonlinearEqualityPose3(0, gtsam.Pose3(X0[0])))
    for i, T in enumerate(X0):
        v.insert(i, gtsam.Pose3(T))
    p = gtsam.LevenbergMarquardtParams()
    p.setMaxIterations(500)
    p.setRelativeErrorTol(1e-14)
    p.setAbsoluteErrorTol(1e-14)                         # the default, 1e-5, is half the cost of these graphs: it stops 14 cm away
    r = gtsam.LevenbergMarquardtOptimizer(f, v, p).optimize()
    return np.array([r.atPose3(i).matrix() for i in range(len(X0))])


if __name__ == "__main__":
    T = first_lap()
    n, path = len(T), np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum()
    rms = lambda X: np.sqrt(((X - T)[:, :3, 3] ** 2).sum(1).mean())
    v = dict(ld_kf=n, ld_path_km=f"{path / 1000:.1f}")
    keep = {}
    for bias in BIAS:
        rows = []
        for seed in range(3):
            D = drifted(T, bias, seed)
            g, X0 = graph_of(T, D)
            (Xo, ho), (Xn, hn) = (opt.solve(g, X0, max_iter=20, tau=t) for t in (OLD, NEW))
            _, full = opt.solve(g, X0, max_iter=1000, tau=OLD)
            off = np.linalg.norm((Xn - gtsam_solution(g, X0))[:, :3, 3], axis=1).max()
            rows.append((np.linalg.norm(D[-1][:3, 3] - T[-1][:3, 3]), rms(D), rms(Xo), rms(Xn), len(hn["cost"]) - 1, len(full["cost"]) - 1, off))
            print(f"bias {bias} seed {seed}: gap {rows[-1][0]:.1f} m, RMS before {rows[-1][1]:.2f}, from 1e-3 {rows[-1][2]:.2f} ({ho['converged']}), "
                  f"from 1e-12 {rows[-1][3]:.2f} ({hn['converged']}, {rows[-1][4]} its); 1e-3 needs {rows[-1][5]}; to GTSAM {off:.1e} m", flush=True)
            assert hn["converged"] and off < 0.01
            keep[bias] = D, Xo, Xn
        r, k = np.array(rows), str(bias).replace(".", "p")
        v |= {f"ld_{k}_gap": f"{np.median(r[:, 0]):.0f}", f"ld_{k}_gap_pct": f"{100 * np.median(r[:, 0]) / path:.1f}", f"ld_{k}_before": f"{np.median(r[:, 1]):.1f}",
              f"ld_{k}_old": f"{np.median(r[:, 2]):.1f}", f"ld_{k}_new": f"{np.median(r[:, 3]):.1f}", f"ld_{k}_its": int(r[:, 4].max()), f"ld_{k}_old_its": f"{r[:, 5].min():.0f} to {r[:, 5].max():.0f}"}
    H = opt.hessian(g, Xn)
    s = sp.diags(1 / np.sqrt(H.diagonal()))
    soft = eigsh((s @ H @ s).tocsc(), k=1, sigma=0, which="LM")[0][0]          # the smallest eigenvalue of H in units of its diagonal
    v |= dict(ld_soft=f"{soft:.0e}".replace("e-0", "e-"), ld_wait=f"{np.log(OLD / soft) / np.log(3):.0f}")
    print(v)
    f, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True, layout="constrained")
    for a, b in zip(ax, BIAS[1:]):
        for X, col, lab, lw in ((T, REF, "true path", 3), (keep[b][0], C[2], "before the loop closes", 1.2), (keep[b][1], C[1], "20 iterations from $10^{-3}$", 1.2), (keep[b][2], C[0], "20 iterations from $10^{-12}$", 1.2)):
            a.plot(X[:, 0, 3], X[:, 2, 3], color=col, lw=lw, label=lab)
        a.set(title=f"gap of {np.linalg.norm(keep[b][0][-1][:3, 3] - T[-1][:3, 3]):.0f} m", xlabel="x (m)", aspect="equal")
    ax[0].set_ylabel("z (m)")
    ax[0].legend(fontsize=8)
    f.savefig(HERE / "figures" / "loop-damping.png")
    diagnostic(__file__, v)
