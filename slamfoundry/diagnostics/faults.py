"""Fault injection and signature reports (chapter 34).

One system, chapter 20's stereo-inertial sliding window on EuRoC, run on a segment of keyframes with one fault
injected into its inputs. A run returns the outputs a deployed system would log (keyframe states, per-keyframe
residuals, the IMU factor's chi^2, track counts, keyframe spacing, processing time, the loop factors of a pose-graph
stage) and, kept apart, its error against ground truth. `signature` reduces those outputs to a few numbers without
ground truth; `diagnose` names the fault from them with fixed thresholds.

    cfg = segment("V2_01_easy", k0=100, n=300)
    out = run(inject(cfg, "time_offset", 0.010, seed=3))
    sig = signature(out); label = diagnose(sig, thresholds)

Chapter 36 reuses this module for its task 4.
"""
import hashlib
import os
import pickle
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2 as _chi2

from ..core import lie_single as lie
from ..io import datasets
from ..optim import graph, opt
from ..frontend import vo
from ..estimation import calib, vio
from ..evaluation import repro
from ..core.pose import inv_T

FAULTS = ["clean", "time_offset", "intrinsics", "bias_step", "dynamic", "texture", "dropped", "false_loop"]
SIG_EU = [0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3      # chapter 20's first-keyframe prior
SIG_LOOP = np.r_[np.full(3, 0.01), np.full(3, 0.02)]                       # loop measurement: rad, m (1 sigma)
NEW_ID = 10_000_000                                                         # ids of tracks a fault restarts


def _cache():
    d = Path(os.environ["SLAM_EXTRA"]) / "ch34_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- inputs

def frontend(seq):
    """Chapter 20's front end on a whole EuRoC sequence (vio.klt_tracks on rectified stereo), cached on disk.
    Returns tracks [(t, ids, z)], K, b, T_BC (rectified left camera in the body)."""
    f = _cache() / f"frontend_{seq}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    import cv2
    from ..frontend import features as ft
    maps, K, b, T_BC = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)

    def frames():
        for t, p in zip(t_c, files):
            yield (t, cv2.remap(cv2.imread(str(p), 0), *maps[0], cv2.INTER_LINEAR),
                   cv2.remap(cv2.imread(str(p).replace("cam0", "cam1"), 0), *maps[1], cv2.INTER_LINEAR))
    _, L0, R0 = next(frames())
    fe = {"tracks": vio.klt_tracks(frames(), vo.stereo_row_offset(L0, R0)), "K": K, "b": b, "T_BC": T_BC}
    f.write_bytes(pickle.dumps(fe))
    return fe


def segment(seq, k0=0, n=None):
    """A clean run configuration: keyframes k0 .. k0+n of seq (n None: to the end)."""
    return {"seq": seq, "k0": int(k0), "n": n, "fault": "clean", "mag": 0.0, "seed": 0}


def inject(run_config, fault, magnitude, seed=0):
    """The run configuration with one fault. Magnitudes: time_offset s; intrinsics a relative focal-length error
    (seed even) or a k1 error (seed odd); bias_step m/s^2 on the accelerometer; dynamic the number of object points;
    texture the fraction of the image width left; dropped the gap in s; false_loop the loop's translation error in
    m. The seed places the fault in the segment (onset, axis, object, loop pair)."""
    if fault not in FAULTS:
        raise ValueError(fault)
    return {**run_config, "fault": fault, "mag": float(magnitude), "seed": int(seed)}


def _onset(cfg, n):
    """Keyframe index (within the segment) where a local fault starts: after the 2 s initialisation, before the
    last 8 s."""
    rng = np.random.default_rng(1000 + cfg["seed"])
    return int(rng.integers(40, max(41, n - 80)))


def _gt_at(gt, t):
    tg, Tg = gt
    return Tg[np.clip(np.searchsorted(tg, t), 0, len(tg) - 1)]


def apply(cfg, fe, imu, gt):
    """The inputs of one run with its fault applied: tracks, imu, the K the estimator uses, and a description of
    the fault in keyframe indices (for figures; the signature never reads it)."""
    k0 = cfg["k0"]
    tr = fe["tracks"][k0:] if cfg["n"] is None else fe["tracks"][k0:k0 + cfg["n"]]
    tr = [(t, ids.copy(), z.copy()) for t, ids, z in tr]
    K, b, T_BC = fe["K"].copy(), fe["b"], fe["T_BC"]
    t_imu, gyro, acc = imu
    f, m, rng = cfg["fault"], cfg["mag"], np.random.default_rng(cfg["seed"])
    n = len(tr)
    kon = _onset(cfg, n)
    info = {"k_on": None, "k_off": None}
    if f == "time_offset":
        tr = calib.shift_tracks(tr, m)                         # image taken at IMU time t is stamped t - m
    elif f == "intrinsics":
        if cfg["seed"] % 2 == 0:
            K[0, 0] *= 1 + m; K[1, 1] *= 1 + m                 # the estimator's focal length is off by m
            info["variant"] = "focal"
        else:                                                  # the undistortion's k1 is off by m: points move radially
            info["variant"] = "k1"
            fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
            for _, _, z in tr:
                yn = (z[:, 1] - cy) / fx
                for c in (0, 2):
                    xn = (z[:, c] - cx) / fx
                    z[:, c] = cx + (z[:, c] - cx) * (1 + m * (xn**2 + yn**2))
                xn = (z[:, 0] - cx) / fx
                z[:, 1] = cy + (z[:, 1] - cy) * (1 + m * (xn**2 + yn**2))
    elif f == "bias_step":
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        acc = acc.copy()
        acc[t_imu >= tr[kon][0]] += m * ax
        info.update(k_on=kon, axis=ax.tolist())
    elif f == "dynamic":                                       # a rigid box of m points crossing the view for 3 s
        koff = min(n, kon + 30)
        Tc = _gt_at(gt, tr[kon][0]) @ T_BC
        c0 = Tc[:3, :3] @ np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.3, 0.3), rng.uniform(2.0, 3.0)]) + Tc[:3, 3]
        vel = Tc[:3, :3] @ np.array([rng.choice([-1, 1]) * 0.5, 0.0, 0.0])
        P = rng.uniform(-0.4, 0.4, (int(m), 3))
        fx, cx, cy = K[0, 0], K[0, 2], K[1, 2]
        for k in range(kon, koff):
            t, ids, z = tr[k]
            Tk = _gt_at(gt, t) @ T_BC
            Xc = (c0 + vel * (t - tr[kon][0]) + P - Tk[:3, 3]) @ Tk[:3, :3]
            u = fx * Xc[:, 0] / Xc[:, 2] + cx
            v = fx * Xc[:, 1] / Xc[:, 2] + cy
            ok = (Xc[:, 2] > 0.3) & (u > 0) & (u < 752) & (v > 0) & (v < 480)
            zo = np.stack([u, v, u - fx * b / Xc[:, 2]], 1)[ok]
            tr[k] = (t, np.r_[ids, NEW_ID + np.flatnonzero(ok)], np.vstack([z, zo]))
        info.update(k_on=kon, k_off=koff)
    elif f == "texture":                                       # only a strip m * width wide keeps its texture, 3 s
        koff = min(n, kon + 30)
        for k in range(kon, n):
            t, ids, z = tr[k]
            if k < koff:
                keep = z[:, 0] < m * 752
                tr[k] = (t, ids[keep], z[keep])
            else:                                              # tracks lost in the strip come back as new tracks
                lost = ~np.isin(ids, tr[koff - 1][1])
                tr[k] = (t, np.where(lost, ids + NEW_ID, ids), z)
        info.update(k_on=kon, k_off=koff)
    elif f == "dropped":                                       # the camera stream stops for m seconds
        t_on = tr[kon][0]
        keep = [k for k in range(n) if not (t_on < tr[k][0] < t_on + m)]
        tr = [tr[k] if tr[k][0] <= t_on else (tr[k][0], tr[k][1] + 2 * NEW_ID, tr[k][2]) for k in keep]
        info.update(k_on=kon)
    return tr, (t_imu, gyro, acc), K, info


# ---------------------------------------------------------------- the estimator, instrumented

class LoggedWindow(vio.Window):
    """vio.Window that records, for each keyframe as it leaves the window, the residuals of its observations at
    the final estimate, and the processing time of every add()."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log, self.ms = {}, []

    def add(self, t, ids, z, pim=None, x_guess=None):
        t0 = time.perf_counter()
        super().add(t, ids, z, pim, x_guess)
        self.ms.append(1e3 * (time.perf_counter() - t0))

    def _record(self, i):
        keys, z = self.obs[i]
        x = self.X[i]
        m = np.array([kk in self.L for kk in keys], bool)
        rec = {"n_obs": int(m.sum()), "res_px": np.nan, "res_in": np.nan, "res_out": np.nan, "out_frac": np.nan,
               "a": np.zeros(3), "B": np.zeros((3, 3))}
        if m.sum() >= 5:
            zh, Xc, _ = vio.project(self.cam, x.R, x.p, np.array([self.L[kk] for kk in keys[m]]))
            front = Xc[:, 2] > 0.1
            r = (z[m] - zh)[front, :2]                          # observed minus predicted, left image (px)
            e = np.linalg.norm(r, axis=1)
            K = self.cam.K
            xy = (z[m][front, :2] - K[:2, 2]) / K[0, 0]
            rad = np.linalg.norm(z[m][front, :2] - K[:2, 2], axis=1)
            rec.update(res_px=float(np.median(e)), out_frac=float(np.mean(e > 3.0)),
                       res_in=float(np.median(e[rad < 150])) if (rad < 150).sum() >= 3 else np.nan,
                       res_out=float(np.median(e[rad > 250])) if (rad > 250).sum() >= 3 else np.nan)
            ok = e < 10.0                                     # eq-atlas-rotflow: flow of a small camera rotation
            xs, ys = xy[ok, 0], xy[ok, 1]
            J = K[0, 0] * np.stack([np.stack([xs * ys, -(1 + xs**2), ys], 1),
                                    np.stack([1 + ys**2, -xs * ys, -xs], 1)], 1)       # (m, 2, 3)
            rec["a"] = np.einsum("mij,mi->j", J, r[ok])
            rec["B"] = np.einsum("mij,mik->jk", J, J)
        self.log[round(self.t[i], 6)] = rec

    def marginalize(self):
        self._record(0)
        if self.pims[1] is not None:                           # the IMU factor 0 -> 1 at the joint estimate
            r, _ = self._imu_terms(0)
            self.log[round(self.t[0], 6)]["imu_chi2_next"] = float(r[:9] @ r[:9])
        super().marginalize()

    def flush(self):
        for i in range(len(self.X)):
            self._record(i)
        return super().flush()


def run_window_logged(frames, cam, x0, imu, prior_sig, noise=vio.Noise(), n_win=10):
    """vio.run_window with LoggedWindow; the same steps in the same order."""
    w = LoggedWindow(cam, noise, n_win, True)
    for n_, (t, ids, z) in enumerate(frames):
        pim = None
        if n_:
            xb = w.X[-1]
            pim = vio.imu_between(*imu, frames[n_ - 1][0], t, xb.bg, xb.ba, noise)
        w.add(t, ids, z, pim, x0 if n_ == 0 else None)
        if n_ == 0:
            w.set_prior(prior_sig)
    out = w.flush()
    return np.array([o[0] for o in out]), [o[1] for o in out], w


# ---------------------------------------------------------------- loop stage

def loop_stage(t, Tw, gt, cfg, sig_odo, gap_s=5.0, radius=0.5, max_loops=6):
    """Pose graph over the keyframes: odometry factors from consecutive estimated poses (sigma sig_odo: rad, m),
    loop factors where the ground-truth positions come within `radius` m more than gap_s apart (measured from ground
    truth with SIG_LOOP noise: a place recognition that is right), plus one false loop if the fault says so.
    Returns the loop factors with, for each:
      chi2       e^T (S_odo + S_loop)^-1 e of the disagreement e = Log(Z^-1 T_i^-1 T_j) between loop and odometry
                 before the solve, S_odo the odometry's covariance propagated from i to j (lie.propagate_cov): chi^2
                 with 6 dof when both noises are the stated ones # eq-atlas-loopgate
      chi2_post  the loop factor's own residual after the solve, whitened by S_loop alone; never above chi2 for a
                 single loop, and not chi^2 with 6 dof. It was the gate until 2026-12-22 (chapter 34, ledger)
      cost       the solved graph's sum of squares; for a single loop, chi2 to first order"""
    rng = np.random.default_rng(2000 + cfg["seed"])
    Tg = np.array([_gt_at(gt, tt) for tt in t])
    n = len(t)
    cand = [(i, j) for i in range(0, n, 5) for j in range(i, n, 5)
            if t[j] - t[i] > gap_s and np.linalg.norm(Tg[i, :3, 3] - Tg[j, :3, 3]) < radius]
    loops = []
    for i, j in [cand[k] for k in rng.permutation(len(cand))]:
        if all(abs(i - a) > 20 or abs(j - b_) > 20 for a, b_, _, _ in loops) and len(loops) < max_loops:
            Z = inv_T(Tg[i]) @ Tg[j] @ lie.SE3.exp(rng.normal(0, 1, 6) * SIG_LOOP[[3, 4, 5, 0, 1, 2]])
            loops.append((i, j, Z, False))
    if cfg["fault"] == "false_loop":
        i = int(rng.integers(0, n // 3)); j = int(rng.integers(i + 50, n)) if n > i + 50 else n - 1
        d = rng.normal(size=3); d *= cfg["mag"] / np.linalg.norm(d)
        E = np.eye(4); E[:3, 3] = d
        loops.append((i, j, inv_T(Tg[i]) @ Tg[j] @ E, True))
    # lie.SE3 tangent order is (rho, phi): translation first
    L_odo = np.diag(1 / np.r_[np.full(3, sig_odo[1]), np.full(3, sig_odo[0])])
    L_loop = np.diag(1 / SIG_LOOP[[3, 4, 5, 0, 1, 2]])
    fac = [(k, k + 1, inv_T(Tw[k]) @ Tw[k + 1], L_odo) for k in range(n - 1)]
    fac += [(i, j, Z, L_loop) for i, j, Z, _ in loops]
    if not loops:
        return []
    Q, S_loop = (np.linalg.inv(L.T @ L) for L in (L_odo, L_loop))
    dT = [Z for _, _, Z, _ in fac[:n - 1]]
    chi2 = []
    for i, j, Z, _ in loops:                                   # i < j; e and both covariances live at pose j
        e = lie.SE3.log(inv_T(Z) @ inv_T(Tw[i]) @ Tw[j])
        chi2.append(float(e @ np.linalg.solve(lie.propagate_cov(dT[i:j], Q) + S_loop, e)))
    pg = graph.PoseGraph(lie.SE3, n, fac, fixed=[0])
    X, _ = opt.solve(pg, Tw.copy(), max_iter=30)
    r = pg.residual(X)
    return [{"i": i, "j": j, "chi2": c, "chi2_post": float(rr @ rr), "cost": float(np.sum(r**2)), "dof": 6, "false": fl}
            for (i, j, _, fl), c, rr in zip(loops, chi2, r[n - 1:])]


# ---------------------------------------------------------------- one run

def _key(cfg, extra):
    if cfg["fault"] == "false_loop":                          # the estimator's inputs are clean; only the loops differ
        cfg = {**cfg, "fault": "clean", "mag": 0.0, "seed": 0}
    # the source of this module and of the estimator modules it calls: a change to any of them must miss the cache
    # (before 2026-12-20 only this module counted, and runs cached before the IMU hold fix were reused)
    mods = [Path(__file__)] + [Path(__file__).parents[1] / (m + ".py") for m in
                               ("estimation/vio", "estimation/_vio_sim", "estimation/_vio_start", "estimation/_vio_imu",
                                "estimation/_vio_window", "estimation/_vio_filter", "estimation/_vio_tracker", "estimation/_vio_live",
                                "sensors/preint", "sensors/imu", "estimation/calib", "core/lie_single", "io/datasets",
                                "optim/graph", "optim/opt", "evaluation/repro", "frontend/vo", "core/pose")]
    src = b"".join(m.read_bytes() for m in mods) + repr(sorted(cfg.items())).encode() + repr(extra).encode()
    return hashlib.sha1(src).hexdigest()[:16]


def run(cfg, sig_odo=(2e-3, 5e-3), cache=True):
    """Run one configuration. Returns a dict of standard outputs (per keyframe: t, R, p, v, bg, ba, n_tracks,
    n_stereo, new_frac, res_px, res_in, res_out, out_frac, rot_a, rot_B, imu_chi2, w_cam (gyro rate in the camera
    frame minus the estimated bias), ms; and loops) and, under 'truth', what needs ground truth (ate_m, err_m, info).
    The estimator's part is cached under $SLAM_EXTRA/ch34_cache by configuration and the source of this module; the
    loop stage runs every time, with sig_odo (rad, m per keyframe) as its odometry noise."""
    f = _cache() / f"run_{_key(cfg, None)}.pkl"
    if cache and f.exists():
        o = pickle.loads(f.read_bytes())
    else:
        o = _run_vio(cfg)
        o["cfg"] = cfg
        if cache:
            f.write_bytes(pickle.dumps(o))
    tg, Tg, _ = datasets.euroc_groundtruth(cfg["seq"])
    Tw = np.tile(np.eye(4), (len(o["t"]), 1, 1)); Tw[:, :3, :3] = o["R"]; Tw[:, :3, 3] = o["p"]
    return {**o, "cfg": cfg, "loops": loop_stage(o["t"], Tw, (tg, Tg), cfg, sig_odo)}


def gyro_at(t_imu, gyro, t, half=0.0051):
    """Mean gyro sample within `half` s of t; the nearest sample if there is none (an image stamped outside the log)."""
    d = np.abs(t_imu - t)
    return gyro[d <= half].mean(0) if d.min() <= half else gyro[d.argmin()]


def _run_vio(cfg):
    fe = frontend(cfg["seq"])
    imu0 = datasets.euroc_imu(cfg["seq"])
    tg, Tg, _ = datasets.euroc_groundtruth(cfg["seq"])
    tr, imu, K, info = apply(cfg, fe, imu0, (tg, Tg))
    x0 = calib.init_from_vision(tr, K, fe["b"], fe["T_BC"], imu)
    cam = vio.Cam(K, fe["b"], fe["T_BC"], 1.0)
    t, xs, w = run_window_logged(tr, cam, x0, imu, SIG_EU)
    o = {"cfg": cfg, "t": t, "R": np.array([x.R for x in xs]), "p": np.array([x.p for x in xs]),
         "v": np.array([x.v for x in xs]), "bg": np.array([x.bg for x in xs]), "ba": np.array([x.ba for x in xs]),
         "ms": np.array(w.ms)}
    by_t = {round(tt, 6): (ids, z) for tt, ids, z in tr}
    seen, nt, ns, nf = set(), [], [], []
    for tt in t:
        ids, z = by_t[round(tt, 6)]
        nt.append(len(ids)); ns.append(int(np.isfinite(z[:, 2]).sum()))
        nf.append(float(np.mean([i not in seen for i in ids])) if len(ids) else 1.0)
        seen.update(ids.tolist())
    o.update(n_tracks=np.array(nt), n_stereo=np.array(ns), new_frac=np.array(nf))
    for k in ("res_px", "res_in", "res_out", "out_frac"):
        o[k] = np.array([w.log[round(tt, 6)][k] for tt in t])
    o["rot_a"] = np.array([w.log[round(tt, 6)]["a"] for tt in t])
    o["rot_B"] = np.array([w.log[round(tt, 6)]["B"] for tt in t])
    chi = [np.nan] + [w.log[round(tt, 6)].get("imu_chi2_next", np.nan) for tt in t[:-1]]
    wc = []
    R_CB = fe["T_BC"][:3, :3].T
    t_imu, gyro, _ = imu
    for k, tt in enumerate(t):
        wc.append(R_CB @ (gyro_at(t_imu, gyro, tt) - o["bg"][k]))
    o["imu_chi2"], o["w_cam"] = np.array(chi), np.array(wc)
    Tw = np.tile(np.eye(4), (len(t), 1, 1)); Tw[:, :3, :3] = o["R"]; Tw[:, :3, 3] = o["p"]
    sc = repro.score(tg, Tg, t, Tw, "se3", 0.01)
    err = np.full(len(t), np.nan); err[sc["i_est"]] = sc["errors"]
    o["truth"] = {"ate_m": float(sc["ate"]), "pairs": int(sc["pairs"]), "err_m": err, "info": info}
    return o


def odo_sigma(runs):
    """Per-keyframe odometry noise (rad, m) for the loop stage: the RMS over clean runs of the relative-pose error
    between consecutive keyframes against ground truth, per axis."""
    er, et = [], []
    for o in runs:
        tg, Tg, _ = datasets.euroc_groundtruth(o["cfg"]["seq"])
        G = np.array([_gt_at((tg, Tg), tt) for tt in o["t"]])
        for k in range(len(G) - 1):
            Zg = inv_T(G[k]) @ G[k + 1]
            Ze = np.eye(4); Ze[:3, :3] = o["R"][k].T @ o["R"][k + 1]; Ze[:3, 3] = o["R"][k].T @ (o["p"][k + 1] - o["p"][k])
            e = lie.SE3.log(inv_T(Zg) @ Ze)
            et.append(e[:3]); er.append(e[3:])
    return float(np.sqrt(np.mean(np.square(er)))), float(np.sqrt(np.mean(np.square(et))))


# ---------------------------------------------------------------- signatures

def hp(x, half=4):
    """x minus its centred moving average over 2 half + 1 samples (edges: the available samples)."""
    c = np.cumsum(np.vstack([np.zeros((1,) + x.shape[1:]), x]), 0)
    n = len(x)
    lo, hi = np.clip(np.arange(n) - half, 0, n), np.clip(np.arange(n) + half + 1, 0, n)
    return x - (c[hi] - c[lo]) / (hi - lo).reshape((-1,) + (1,) * (x.ndim - 1))


def offset_estimate(rot_a, rot_B, w_cam, skip=20):
    """eq-atlas-offset: the time offset that best explains the per-keyframe rotational residual by the high-passed
    camera rate, d = sum w^T a / sum w^T B w (s). a = sum J^T r, B = sum J^T J over a keyframe's observations, with J
    the flow of a small camera rotation (eq-atlas-rotflow)."""
    w = hp(np.asarray(w_cam))[skip:]
    a, B = np.asarray(rot_a)[skip:], np.asarray(rot_B)[skip:]
    return float(np.einsum("kj,kj->", w, a) / np.einsum("kj,kjl,kl->", w, B, w))


def loop_test(chi2_values, dof=6, p=0.99):
    """True for each loop factor whose chi^2 (loop_stage's innovation test) exceeds the chi^2 bound (dof, p)."""
    return np.asarray(chi2_values, float) > _chi2.ppf(p, dof)


def _roll(x, n=5):
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    return np.convolve(x, np.ones(n) / n, mode="valid")


def signature(o, skip=20):
    """Numbers from a run's outputs alone (no ground truth, no knowledge of the fault). skip: keyframes of the
    initialisation left out."""
    dt = np.diff(o["t"])
    nt = o["n_tracks"][skip:]
    ba = o["ba"][skip:]
    lag = 30
    dba = np.linalg.norm(ba[lag:] - ba[:-lag], axis=1).max() if len(ba) > lag else 0.0
    loops = [l["chi2"] / _chi2.ppf(0.99, l["dof"]) for l in o["loops"]]
    ratio = np.nanmedian(o["res_out"][skip:]) / np.nanmedian(o["res_in"][skip:])
    return {
        "gap": float(dt.max() / np.median(dt)),                          # keyframe spacing, in nominal intervals
        "tracks_min": float(_roll(nt.astype(float)).min() / np.median(nt)),   # lowest 5-keyframe track count
        "loop_max": float(max(loops)) if loops else 0.0,                 # worst loop chi^2 over its 99 % bound
        "outlier_max": float(_roll(o["out_frac"][skip:]).max()),         # worst 5-keyframe share of |r| > 3 px
        "ba_step": float(dba),                                           # largest b_a change over 3 s (m/s^2)
        "offset_ms": 1e3 * offset_estimate(o["rot_a"], o["rot_B"], o["w_cam"], skip),
        "radial": float(ratio),                                          # residual outer / inner image
        "imu_chi2": float(np.nanmedian(o["imu_chi2"][skip:])),           # median IMU factor chi^2 (9 dof)
        "res_px": float(np.nanmedian(o["res_px"][skip:])),
        "ms_p95": float(np.percentile(o["ms"], 95)),
    }


ORDER = [("dropped", "gap", 1), ("texture", "tracks_min", -1), ("false_loop", "loop_max", 1),
         ("dynamic", "outlier_max", 1), ("bias_step", "ba_step", 1), ("time_offset", "offset_dev", 1),
         ("intrinsics", "radial_dev", 1), ("intrinsics", "imu_chi2", 1)]


def features(sig, ref):
    """Signature plus the two features measured against a clean reference: |offset - ref| and |radial - ref|."""
    return {**sig, "offset_dev": abs(sig["offset_ms"] - ref["offset_ms"]), "radial_dev": abs(sig["radial"] - ref["radial"])}


def fit_thresholds(clean_sigs, margin=1.25):
    """Thresholds from clean runs only: for a feature that grows with its fault, margin times the largest clean
    value; for track counts, the smallest clean value over the margin. The false-loop feature keeps its chi^2 bound
    (1.0). Also returns the clean reference for offset and radial."""
    ref = {k: float(np.median([s[k] for s in clean_sigs])) for k in ("offset_ms", "radial")}
    F = [features(s, ref) for s in clean_sigs]
    th = {}
    for _, k, sgn in ORDER:
        v = np.array([f[k] for f in F])
        th[k] = float(v.max() * margin) if sgn > 0 else float(v.min() / margin)
    th["loop_max"] = 1.0
    return {"th": th, "ref": ref}


def diagnose(sig, model):
    """The first rule in ORDER whose feature crosses its threshold names the fault; none: clean."""
    f = features(sig, model["ref"])
    for label, k, sgn in ORDER:
        if (f[k] - model["th"][k]) * sgn > 0:
            return label
    return "clean"
