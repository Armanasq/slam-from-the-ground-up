"""MSCKF diagnosis harness: chapter 20's front end, start and filter, with one change at a time.

FilterX is slamfoundry.vio.Filter with 11 optional calibration states between the IMU state and the clones:
  a (3) R_BC <- R_BC Exp(a), b (3) t_BC + b, c (3) right-camera rotation X_R = Exp(c) X_L - (base, 0, 0), db baseline, td (s)
Their Jacobians are central differences of the projection. With a zero prior it must reproduce vio.Filter (smoke.py).
"""
import os, json, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2
from scipy.stats import chi2
from slamfoundry import vio, vo, datasets, repro, consistency as cs, features as ft, eval as ev
from slamfoundry.lie import exp_so3, log_so3, hat
from slamfoundry.pose import inv_T
cv2.setNumThreads(1)
CACHE = Path(os.environ["SLAM_EXTRA"]) / "msckf_diag"; CACHE.mkdir(exist_ok=True)
SIG_EU = np.array([0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [0.05] * 3)      # chapter 20
# prior sigmas of the calibration states, fixed before the first run: 5 mrad, 15 mm, 5 mrad, 1 mm, 5 ms
CAL_SD = np.r_[np.full(3, 5e-3), np.full(3, 0.015), np.full(3, 5e-3), 1e-3, 5e-3]
GROUPS = {"a": [0, 1, 2], "b": [3, 4, 5], "c": [6, 7, 8], "d": [9], "t": [10]}
NC = len(CAL_SD)
ppf = lru_cache(None)(lambda p, k: float(chi2.ppf(p, k)))


def frontend(seq, every=2):
    f = CACHE / f"fe_{seq}_{every}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    assert "V1_02" not in seq
    maps, K, b, T = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)

    def frames():
        for t, p in zip(t_c, files):
            q = str(p).replace("cam0", "cam1")
            if not os.path.exists(q):
                continue
            yield (t, cv2.remap(cv2.imread(str(p), 0), *maps[0], cv2.INTER_LINEAR),
                   cv2.remap(cv2.imread(q, 0), *maps[1], cv2.INTER_LINEAR))
    _, L, R = next(frames())
    ro = vo.stereo_row_offset(L, R)
    out = {"tracks": vio.klt_tracks(frames(), ro, every=every), "K": K, "b": b, "T_BC": T, "ro": ro}
    f.write_bytes(pickle.dumps(out))
    return out


def init(fe, imu, n=21):
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    TCB, N = inv_T(fe["T_BC"]), vio.Noise()
    tv, xv = vio.run_window(fe["tracks"][:n], cam, vio.State(TCB[:3, :3], TCB[:3, 3], *np.zeros((3, 3))), imu=None)
    R_B = np.array([x.R for x in xv]); pc = np.array([x.R @ fe["T_BC"][:3, 3] + x.p for x in xv])

    def pims(bg):
        return [vio.imu_between(*imu, tv[i], tv[i + 1], bg, np.zeros(3), N) for i in range(len(tv) - 1)]
    bg = np.zeros(3)
    for _ in range(2):
        bg = vio.gyro_bias(R_B, pims(bg))
    al = vio.align(R_B, pc, pims(bg), fe["T_BC"][:3, 3], s=1.0)
    Rw = vio.gravity_rotation(al["g"])
    return vio.State(Rw @ xv[0].R, Rw @ xv[0].p, Rw @ al["v"][0], bg, np.zeros(3))


class FilterX(vio.Filter):
    def __init__(self, x0, P0, noise, cam, n_clones=10, fej=True, chi2_p=0.95, cal_sd=None, cal0=None):
        super().__init__(x0, np.zeros((15 + NC, 15 + NC)), noise, cam, n_clones, fej, chi2_p=chi2_p)
        self.P[:15, :15] = P0
        sd = np.zeros(NC) if cal_sd is None else np.asarray(cal_sd, float)
        self.P[15:, 15:] = np.diag(sd ** 2)
        self.free = np.nonzero(sd)[0]
        self.cal = np.zeros(NC) if cal0 is None else np.array(cal0, float)
        self.w = np.zeros(3); self.nis = []; self.oc = 15 + NC

    def _correct(self, dx):
        super()._correct(np.r_[dx[:15], dx[self.oc:]])
        self.cal = self.cal + dx[15:self.oc]

    def proj(self, R, p, X, cal, W, V):
        """Stereo projections (n, 3) of one point from n poses, and dz/dX (n, 3, 3)."""
        cam = self.cam
        if cal[10]:
            R, p = R @ exp_so3(W * cal[10]), p + V * cal[10]
        RBC = cam.T_BC[:3, :3] @ exp_so3(cal[:3]); tBC = cam.T_BC[:3, 3] + cal[3:6]
        Xc = (np.einsum("nji,nj->ni", R, X - p) - tBC) @ RBC
        Rr = exp_so3(cal[6:9]); Xr = Xc @ Rr.T - [cam.b + cal[9], 0, 0]
        fx, fy, cx, cy = cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]
        z = np.stack([fx * Xc[:, 0] / Xc[:, 2] + cx, fy * Xc[:, 1] / Xc[:, 2] + cy, fx * Xr[:, 0] / Xr[:, 2] + cx], -1)
        J = np.zeros((len(z), 3, 3))
        J[:, 0, 0], J[:, 0, 2] = fx / Xc[:, 2], -fx * Xc[:, 0] / Xc[:, 2] ** 2
        J[:, 1, 1], J[:, 1, 2] = fy / Xc[:, 2], -fy * Xc[:, 1] / Xc[:, 2] ** 2
        J[:, 2, :] = (fx / Xr[:, 2])[:, None] * Rr[0] - (fx * Xr[:, 0] / Xr[:, 2] ** 2)[:, None] * Rr[2]
        return z, np.einsum("nij,nkj->nik", J @ RBC.T, R)

    def _feature_rows(self, obs, keep_meas=False):
        idx = {cl[4]: c for c, cl in enumerate(self.clones)}
        obs = [(f, z) for f, z in obs if f in idx]
        if len(obs) < 2:
            return None
        cs_ = np.array([idx[f] for f, _ in obs]); Z = np.array([z for _, z in obs])
        st = np.nonzero(np.isfinite(Z[:, 2]) & (Z[:, 0] - Z[:, 2] > 0.3))[0]
        if not len(st):
            return None
        cl = [self.clones[c] for c in cs_]
        R, p, Rf, pf, W, V = (np.array([c[i] for c in cl]) for i in (0, 1, 2, 3, 6, 7))
        cam, K = self.cam, self.cam.K
        s = st[0]; Zd = K[0, 0] * cam.b / (Z[s, 0] - Z[s, 2])
        Xc = np.array([(Z[s, 0] - K[0, 2]) / K[0, 0] * Zd, (Z[s, 1] - K[1, 2]) / K[1, 1] * Zd, Zd])
        X = R[s] @ (cam.T_BC[:3, :3] @ Xc + cam.T_BC[:3, 3]) + p[s]
        ok = np.isfinite(Z).ravel(); Z0 = np.where(np.isfinite(Z), Z, 0)
        for _ in range(8):
            zh, J = self.proj(R, p, X, self.cal, W, V)
            J = J.reshape(-1, 3)[ok]
            dX = -np.linalg.solve(J.T @ J + 1e-9 * np.eye(3), J.T @ (zh - Z0).ravel()[ok])
            X = X + dX
            if np.linalg.norm(dX) < 1e-8:
                break
        r = (Z0 - self.proj(R, p, X, self.cal, W, V)[0]).ravel()[ok]
        Rl, pl = (Rf, pf) if self.fej else (R, p)
        _, Hf = self.proj(Rl, pl, X, self.cal, W, V)
        m = len(Z); H = np.zeros((m, 3, len(self.P)))
        for i, c in enumerate(cs_):
            o = self.oc + 6 * c
            H[i, :, o:o + 3], H[i, :, o + 3:o + 6] = Hf[i] @ hat(X - pl[i]), -Hf[i]
        for j in self.free:
            h = np.zeros(NC); h[j] = 1e-6
            H[:, :, 15 + j] = (self.proj(Rl, pl, X, self.cal + h, W, V)[0] -
                               self.proj(Rl, pl, X, self.cal - h, W, V)[0]) / 2e-6
        H, Hf = H.reshape(3 * m, -1)[ok], Hf.reshape(-1, 3)[ok]
        Ho, ro = vio.nullspace_project(H / cam.sigma, Hf / cam.sigma, r / cam.sigma)
        return Ho, ro

    def camera(self, frame, ids, z):
        self.clone(frame); self.clones[-1] += [self.w.copy(), self.v.copy()]
        seen = set(int(i) for i in ids)
        for i, zz in zip(ids, z):
            self.tracks.setdefault(int(i), []).append((frame, zz))
        old = self.clones[0][4] if len(self.clones) > self.n_clones else None
        done = [t for t, ob in self.tracks.items() if t not in seen or (old is not None and ob[0][0] == old)]
        Hs, rs = [], []
        for tr in done:
            out = self._feature_rows(self.tracks.pop(tr))
            if out is None:
                continue
            Ho, ro = out
            g = ro @ np.linalg.solve(Ho @ self.P @ Ho.T + np.eye(len(ro)), ro)
            self.nis.append((frame, g, len(ro)))
            if self.chi2_p < 1 and g > ppf(self.chi2_p, len(ro)):
                continue
            Hs.append(Ho); rs.append(ro)
        if Hs:
            H, r = np.concatenate(Hs), np.concatenate(rs)
            self._update(H, r, np.eye(len(r)))
        if len(self.clones) > self.n_clones:
            o = self.oc
            keep = np.r_[np.arange(o), np.arange(o + 6, len(self.P))]
            self.P = self.P[np.ix_(keep, keep)]
            f0 = self.clones.pop(0)[4]
            for tr in self.tracks:
                self.tracks[tr] = [q for q in self.tracks[tr] if q[0] != f0]


def run(tracks, cam, x0, P0, imu, noise=vio.Noise(), **kw):
    t_imu, gyro, acc = imu
    f = FilterX(x0, P0, noise, cam, **kw)
    k = np.searchsorted(t_imu, tracks[0][0] - 1e-6)
    ts, xs, Ps, cals = [], [], [], []
    for n_, (t, ids, z) in enumerate(tracks):
        while k < len(t_imu) - 1 and t_imu[k + 1] <= t + 1e-6:
            f.propagate_interval(gyro[k], acc[k], gyro[k + 1], acc[k + 1], t_imu[k + 1] - t_imu[k]); k += 1
        f.w = gyro[k] - f.bg
        f.camera(n_, ids, z)
        ts.append(t); xs.append(f.state()); Ps.append(f.P[:15 + NC, :15 + NC].copy()); cals.append(f.cal.copy())
    return np.array(ts), xs, np.array(Ps), np.array(cals), np.array(f.nis)


def euroc(seq, tag="base", every=2, sigma=1.0, noise=None, cal="", ba_gt=False, ba_sd=None, cal0=None, skip=0, **kw):
    fe = frontend(seq, every); fe = {**fe, "tracks": fe["tracks"][skip:]}; imu = datasets.euroc_imu(seq)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], sigma)
    x0 = init({**fe, "tracks": fe["tracks"][::2 // every]}, imu)
    if ba_gt:
        tg, _, raw = datasets.euroc_groundtruth(seq)
        x0 = x0._replace(ba=raw[np.argmin(np.abs(tg - fe["tracks"][0][0])), 14:17])
    sd = np.zeros(NC)
    for c in cal:
        sd[GROUPS[c]] = CAL_SD[GROUPS[c]]
    s0 = SIG_EU.copy()
    if ba_sd:
        s0[12:] = ba_sd
    t0 = time.time()
    ts, xs, Ps, cals, nis = run(fe["tracks"], cam, x0, np.diag(s0 ** 2), imu, noise or vio.Noise(), cal_sd=sd, cal0=cal0, **kw)
    out = {"seq": seq, "tag": tag, "sec": round(time.time() - t0), **score(seq, ts, xs, Ps, nis)}
    out["cal_1e3"] = np.round(cals[-1] * 1e3, 2).tolist()
    out["cal_sd_1e3"] = np.round(1e3 * np.sqrt(np.diag(Ps[-1])[15:]), 2).tolist()
    (CACHE / f"run_{seq}_{tag}.pkl").write_bytes(pickle.dumps((ts, xs, Ps, cals, nis)))
    with open(CACHE / "results.jsonl", "a") as fh:
        fh.write(json.dumps(out) + "\n")
    return out


def score(seq, ts, xs, Ps, nis=None):
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    Te = np.tile(np.eye(4), (len(xs), 1, 1)); Te[:, :3, :3] = [x.R for x in xs]; Te[:, :3, 3] = [x.p for x in xs]
    i, j = ev.associate(tg, ts, 0.01)
    o = {"n": len(i)}
    for m in ("se3", "yaw"):
        o["ate_" + m] = round(1e3 * repro.score(tg, Tg, ts, Te, m, 0.01)["ate"], 1)
    o["scale"] = round(float(repro.score(tg, Tg, ts, Te, "se3", 0.01)["scale"]), 4)
    v, vg = np.array([x.v for x in xs]), raw[:, 8:11]
    # chapter 32's own statistic, reproduced exactly: nearest ground-truth sample, start alignment, 5 s samples
    ig = np.clip(np.searchsorted(tg, ts), 1, len(tg) - 1)
    ig = np.where(np.abs(tg[ig - 1] - ts) < np.abs(tg[ig] - ts), ig - 1, ig)
    M = sum(Tg[a, :3, :3] @ x.R.T for a, x, k in zip(ig, xs, ts < ts[0] + 2) if k)
    U, _, Vt = np.linalg.svd(M); R0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    q = np.array([int(np.argmin(np.abs(ts - s))) for s in np.arange(ts[0] + 2, ts[-1] + 1e-9, 5.0)])
    o["nees_ch32"] = round(float(cs.nees(vg[ig[q]] @ R0 - v[q], Ps[q][:, 6:9, 6:9]).mean()), 2)
    use = ts[j] >= ts[0] + 2; i, j = i[use], j[use]
    samp = np.unique([np.argmin(np.abs(ts[j] - s)) for s in np.arange(ts[j][0], ts[j][-1], 5.0)])

    def al(mode):                                                 # rotation, estimate's world to ground truth's
        A, B = Te[j, :3, 3], Tg[i, :3, 3]; C = (B - B.mean(0)).T @ (A - A.mean(0))
        if mode == "yaw":
            return exp_so3(np.array([0, 0, np.arctan2(C[1, 0] - C[0, 1], C[0, 0] + C[1, 1])]))
        U, _, Vt = np.linalg.svd(C); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    for nm in ("se3", "yaw"):
        e = vg[i] @ al(nm) - v[j]
        o["nees_" + nm] = round(float(cs.nees(e, Ps[j][:, 6:9, 6:9])[samp].mean()), 2)
        o["ev_mms_" + nm] = np.round(1e3 * np.sqrt((e ** 2).mean(0)), 1).tolist()
    sp, sg = np.linalg.norm(v[j], axis=1), np.linalg.norm(vg[i], axis=1); mk = sg > 0.1
    u = v[j] / np.maximum(sp, 1e-9)[:, None]; var = np.einsum("ni,nij,nj->n", u, Ps[j][:, 6:9, 6:9], u)
    o["nees_speed"] = round(float(((sp - sg)[mk] ** 2 / var[mk]).mean()), 2)
    o["speed_scale"] = round(float((sp[mk] @ sg[mk]) / (sg[mk] @ sg[mk])), 4)
    o["sig_v_mms"] = round(1e3 * float(np.median(np.sqrt(np.trace(Ps[j][:, 6:9, 6:9], axis1=1, axis2=2) / 3))), 2)
    o["n_samp"] = len(samp)
    o["ba_err_end"] = np.round(xs[-1].ba - raw[np.argmin(np.abs(tg - ts[-1])), 14:17], 3).tolist()
    if nis is not None and len(nis):
        o["nis_dof"] = round(float(nis[:, 1].sum() / nis[:, 2].sum()), 3)
        o["nis_med"] = round(float(np.median(nis[:, 1] / chi2.ppf(0.5, nis[:, 2]))), 3)
        o["gated"] = round(float(np.mean(nis[:, 1] > chi2.ppf(0.95, nis[:, 2]))), 3)
    return o
