# Run: set -a; source .env.local; set +a; python chapters/18-imu/b1_premise.py [--smoke]   (--smoke: V1_01 only)
"""Premise check for a B1 replacement (owner's direction 2026-12-21, AUTHORING rule 5): do V1_01_easy and
V1_03_difficult hold genuinely still windows, long enough for B1's bias bound to see the gyro bias?
Written before the first run (2026-12-21). The gyroscope mean minus the ground-truth bias is NOT computed here (it
is what a replacement would test); only the Vicon poses, the gyro scatter, the accelerometer norm and the
ground-truth bias norm are read.

Candidate segments: as B1, from the start of both the raw Vicon and the ground-truth estimate to 0.5 s before the
ground-truth speed first exceeds 0.1 m/s, and from 0.5 s after it last exceeds 0.1 m/s to the end of both.
Vicon floor (rule 2, measured before relying on it): raw vicon0 (100 Hz, marker frame) on those segments; white
noise per axis from second differences, sigma = 1.4826 MAD(d2) / sqrt(6), position (m) and rotation
(Log(R_k^T R_k+1), rad). Second differences do not see a slow drift, so the floor is measured even if the segment moves.
Still window: the segments tiled into 1 s blocks; consecutive blocks merged while the merged window passes; a
window passes if, per axis, the change between its first and last 0.1 s means (10 samples each) is within
3 sigma sqrt(2 / 10) in position and in rotation (the Vicon floor).
Bound a replacement would use (B1's, with the owner's 2026-12-20 additions): per axis 3 u (1 + 3 e) + 3 s_th / T +
Omega_earth, u = AD(T/9) / 3 from the window's own gyro Allan deviation, e = 1 / sqrt(2 (9 - 1)) = 0.25 its relative
error, s_th = sigma_rot sqrt(2/10) the rotation the Vicon cannot rule out over the window.
Required length: for white gyro noise of per-sample std s, u = s sqrt(dt / T), so T_req solves
5.25 s sqrt(dt / T) + 3 s_th / T + Omega_earth = |b_g| / 3 (reported per window).

Pass criteria:
  K1 (known answer, Vicon spec / Burri et al. 2016: sub-millimetre Vicon) floor sigma_pos in [1e-5, 1e-3] m every axis
  K2 (known answer, gravity) on every still window |mean(a)| within 2 % of 9.81 m/s^2
  K3 (known answer, imu0/sensor.yaml) per-sample gyro std on every still window >= N_g / sqrt(dt) = 2.40e-3 rad/s
     (below it the yaml white noise would be wrong, or the data is not raw)
  S  suitable: every sequence has at least one still window of T >= 1 s whose bound is <= |b_g| / 3 on every axis
     (|b_g| the ground-truth gyro-bias norm over the window), so that an uncorrected gyro (error |b_g|) fails by 3x.
If S fails, the data cannot answer B1 and no replacement is written.
"""
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamkit import datasets, imu, pose

SEQS = ["V1_01_easy"] if "--smoke" in sys.argv else ["V1_01_easy", "V1_03_difficult"]
DT, FS, NG = 0.005, 200.0, 1.6968e-4
mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)


def still_windows(seq, ok=None, out=print):
    """Still windows of seq by the rule above, each a dict; ok collects K1-K3 and S."""
    ok = ok if ok is not None else {"K1": True, "K2": True, "K3": True, "S": True}
    found = []
    ti, gyro, acc = datasets.euroc_imu(seq)
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    tv, Tv, _ = datasets.euroc_vicon(seq)
    mv = np.nonzero(np.linalg.norm(raw[:, 8:11], axis=1) > 0.1)[0]
    t_lo, t_hi = max(tg[0], tv[0], ti[0]), min(tg[-1], tv[-1], ti[-1])
    segs = [(t_lo, tg[mv[0]] - 0.5), (tg[mv[-1]] + 0.5, t_hi)]
    # Vicon floor from second differences, on the segments only (contiguous runs)
    d2p, d2r = [], []
    for a, b in segs:
        k = np.nonzero((tv >= a) & (tv <= b))[0]
        if len(k) < 4:
            continue
        p = Tv[k, :3, 3]
        r = np.array([pose.R_to_rotvec(Tv[i, :3, :3].T @ Tv[i + 1, :3, :3]) for i in k[:-1]])
        d2p.append(np.diff(p, 2, 0)); d2r.append(np.diff(r, 1, 0))   # r is already a first difference
    sp, sr = mad(np.concatenate(d2p)) / np.sqrt(6), mad(np.concatenate(d2r)) / np.sqrt(6)
    ok["K1"] &= bool(np.all((sp >= 1e-5) & (sp <= 1e-3)))
    out(f"{seq}: segments {[(round(a - t_lo, 1), round(b - t_lo, 1)) for a, b in segs]} s; Vicon floor pos "
          f"{np.round(sp * 1e3, 3)} mm, rot {np.round(sr * 1e3, 3)} mrad")

    def still(a, b):
        k0 = np.nonzero(tv >= a)[0][:10]; k1 = np.nonzero(tv <= b)[0][-10:]
        dp = Tv[k1, :3, 3].mean(0) - Tv[k0, :3, 3].mean(0)
        Rm = lambda kk: pose.rotvec_to_R(np.mean([pose.R_to_rotvec(Tv[kk[0], :3, :3].T @ Tv[i, :3, :3]) for i in kk], 0))
        dth = pose.R_to_rotvec((Tv[k0[0], :3, :3] @ Rm(k0)).T @ Tv[k1[0], :3, :3] @ Rm(k1))
        lim = 3 * np.sqrt(2 / 10)
        return bool(np.all(np.abs(dp) <= lim * sp) and np.all(np.abs(dth) <= lim * sr)), dp, dth

    best = None
    for a, b in segs:
        edges = np.arange(a, b - 1.0 + 1e-9, 1.0)
        i = 0
        while i < len(edges):
            if not still(edges[i], edges[i] + 1.0)[0]:
                i += 1; continue
            j = i + 1
            while j < len(edges) and still(edges[i], edges[j] + 1.0)[0]:
                j += 1
            w0, w1 = edges[i], edges[j - 1] + 1.0
            k = (ti >= w0) & (ti <= w1)
            w, ac = gyro[k], acc[k]
            T = ti[k][-1] - ti[k][0]
            s = w.std(0)
            _, adu, _ = imu.allan_deviation(w, FS, m=[max(int(len(w) / 9), 1)])
            u = adu[0] / 3
            sth = sr * np.sqrt(2 / 10)
            bound = 3 * u * 1.75 + 3 * sth / T + imu.OMEGA_EARTH
            jg = (tg >= w0) & (tg <= w1)
            bnorm = np.linalg.norm(raw[jg, 11:14].mean(0))
            # T_req: solve 5.25 s sqrt(dt/T) + 3 s_th / T + Omega = |b_g| / 3 on a grid
            Tgrid = np.logspace(-3, 3, 4000)
            need = 5.25 * s.max() * np.sqrt(DT / Tgrid) + 3 * sth.max() / Tgrid + imu.OMEGA_EARTH <= bnorm / 3
            treq = Tgrid[need][0] if need.any() else np.inf
            gnorm = np.linalg.norm(ac.mean(0))
            k2, k3 = abs(gnorm / 9.81 - 1) <= 0.02, bool(np.all(s >= NG / np.sqrt(DT)))
            ok["K2"] &= k2; ok["K3"] &= k3
            suit = T >= 1.0 and bool(np.all(bound <= bnorm / 3))
            out(f"  still window {w0 - t_lo:6.1f}-{w1 - t_lo:6.1f} s (T {T:.2f} s): |a| {gnorm:.3f} ({'ok' if k2 else 'FAIL'}), "
                  f"gyro std {np.round(s * 1e3, 2)} mrad/s ({'ok' if k3 else 'FAIL'}), bound {np.round(bound * 1e3, 3)} mrad/s, "
                  f"|b_g|/3 {bnorm / 3 * 1e3:.2f} mrad/s, T_req {treq:.3f} s -> {'suitable' if suit else 'not suitable'}")
            found.append(dict(seq=seq, w0=w0, w1=w1, T=T, t_rel=(w0 - t_lo, w1 - t_lo), bound=bound, bnorm=bnorm, suitable=suit, sth=sth))
            if suit and (best is None or T > best):
                best = T
            i = j
    out(f"  {seq}: longest suitable still window {best} s")
    ok["S"] &= best is not None
    return found


if __name__ == "__main__":
    print("loadavg", os.getloadavg())
    ok = {"K1": True, "K2": True, "K3": True, "S": True}
    for seq in SEQS:
        still_windows(seq, ok)
    print(" ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in ok.items()))
