"""Does EuRoC's published stereo calibration fit the V2 recordings, and does a rotation measured from matches repair it?
Usage: python tools/stereo_calib_check.py [--smoke]     needs SLAM_EUROC; writes tools/stereo_calib_check.json

Written before the first run (2026-12-22). A review found rows about 1.7 px apart after rectification on V2 and
none on MH_01 and V1. Hypotheses for a row error dv in the rectified pair, focal length f, normalised (x, y):
  shift     the right principal point moved: dv = c, and disparity is untouched
  rotation  the cameras turned relative to each other by w: dv/f = -(1 + y^2) wx + x y wy + x wz to first order, and
            disparity is wrong by about f x y wx, which a row shift cannot repair
Data: SIFT matches (ratio 0.7, mutual, |dv| < 6 px) of rectified pairs. No ground truth is read. Fit frames are 150, 250, ... and test
frames 200, 300, ... of each sequence, disjoint. V1_02_medium (exam) is not opened.

Checks
  K1  known answer: rows generated from a planted rotation (0.20, 0.05, -0.03 deg) with 0.33 px noise return it within
      0.01 deg in x, 0.03 deg in y and z. (Its second half, rows equal to 1e-6 px once euroc_rectify is given the
      rotation, needs the library change and is a test of that change; it is not run here)
  C1  controls V1_01 and MH_01: fitted |wx| < 0.05 deg. If it fails, the method or the rig model is wrong, not V2
  H1  V2_01, test frames: |median dv| <= 0.2 px after the fitted rotation
  H2  the rotation beats the shift on V2_01's test frames: mean over frames of (median |dv| shift - median |dv|
      rotation) is above 0, 95 % bootstrap interval over frames. If not, the two cannot be told apart from rows
  H3  one rig for all of V2: V2_01's rotation gives |median dv| <= 0.3 px on the test frames of V2_02 and V2_03
  H2r registered 2026-12-22 after H2 failed (gain 0.016 px, interval -0.004 to 0.035) and its cause was tested
      (stereo_calib_h2_cause.py: H2 expects only 0.021 px under a rotation). Fit rotation and shift together,
      dv = rotation(w) + c, on frames never used: 175, 275, ... of V2_01, V2_02 and V2_03, 95 % intervals from
      200 bootstrap draws of whole frames. The rotation is the cause if in every sequence the interval of wx excludes 0
      and |wx| > 0.1 deg, and |c| < 0.5 px (a shift alone needs c = -1.8 px and wx = 0). Expected from the simulation:
      wx -0.20 +- 0.007 deg, c -0.1 +- 0.06 px on V2_01; wider on V2_03, which has a quarter of the matches
Answerability: 20 frames of about 400 matches at 0.33 px give wx to about 0.33 / 458 / sqrt(8000) rad = 0.0005 deg if
matches were independent. The rotation's y^2 term is 1.7 px x 0.3 at the image edge, about 0.4 px, above the noise.
Smoke: 4 fit and 4 test frames per sequence, K1 and C1 must pass; the rest is printed."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from slamfoundry import lie, vo
from slamfoundry.datasets import euroc_dir

SMOKE = "--smoke" in sys.argv
N = 4 if SMOKE else 20
DEG = np.pi / 180
OUT = {}
FAILS = []


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    OUT.setdefault("checks", []).append({"name": name, "pass": bool(ok), "detail": detail})
    if not ok:
        FAILS.append(name.split()[0])


def matches(seq, first):
    """List over frames of (pL, pR) in rectified pixels, published calibration; and K."""
    maps, K, _, _ = vo.euroc_rectify(seq)
    d = euroc_dir(seq)
    names = sorted(p.name for p in (d / "cam0/data").glob("*.png"))
    right = {p.name for p in (d / "cam1/data").glob("*.png")}
    sift, out = cv2.SIFT_create(2000), []
    for k in range(first, len(names), 100):
        if len(out) == N or names[k] not in right:
            continue
        L, R = (cv2.remap(cv2.imread(str(d / c / "data" / names[k]), 0), *m, cv2.INTER_LINEAR)
                for c, m in (("cam0", maps[0]), ("cam1", maps[1])))
        kL, dL = sift.detectAndCompute(L, None)
        kR, dR = sift.detectAndCompute(R, None)
        if dL is None or dR is None or len(kL) < 50 or len(kR) < 50:
            continue
        ab, ba = (cv2.BFMatcher().knnMatch(a, b, k=2) for a, b in ((dL, dR), (dR, dL)))
        back = {m.queryIdx: m.trainIdx for m, n in ba if m.distance < 0.7 * n.distance}
        g = [(m.queryIdx, m.trainIdx) for m, n in ab if m.distance < 0.7 * n.distance and back.get(m.trainIdx) == m.queryIdx]
        pL, pR = np.array([kL[a].pt for a, _ in g]), np.array([kR[b].pt for _, b in g])
        ok = (np.abs(pR[:, 1] - pL[:, 1]) < 6) & (pL[:, 0] > pR[:, 0] - 1)
        out.append((pL[ok], pR[ok]))
    return out, K


def rows(w, pL, pR, K):
    """v_R - v_L after the right rays are turned by Exp(w)."""
    r = np.c_[(pR - K[:2, 2]) / np.diag(K)[:2], np.ones(len(pR))] @ lie.SO3.exp(w).T
    return K[1, 1] * r[:, 1] / r[:, 2] + K[1, 2] - pL[:, 1]


def fit(fr, K):
    pL, pR = (np.concatenate(z) for z in zip(*fr))
    return least_squares(lambda w: rows(w, pL, pR, K), np.zeros(3), loss="soft_l1", f_scale=0.5, x_scale=1e-3).x


def med(fr, K, w=np.zeros(3), c=0.0):
    return float(np.median(np.concatenate([rows(w, a, b, K) for a, b in fr]) - c))


def main():
    # K1
    rng = np.random.default_rng(0)
    _, K, _, _ = vo.euroc_rectify("V2_01_easy")
    w0 = np.array([0.20, 0.05, -0.03]) * DEG
    X = np.c_[rng.uniform(-2, 2, 8000), rng.uniform(-1.2, 1.2, 8000), rng.uniform(2, 6, 8000)]
    px = lambda Y: Y[:, :2] / Y[:, 2:] * np.diag(K)[:2] + K[:2, 2]
    b = 0.11
    Xr = (X - [b, 0, 0]) @ lie.SO3.exp(w0)                    # the rig's right camera is turned: Exp(w0) brings its rays back
    w1 = fit([(px(X), px(Xr) + rng.normal(0, 0.33, (8000, 2)))], K)
    e = np.abs(w1 - w0) / DEG
    check("K1 a planted rotation is returned", e[0] < 0.01 and max(e[1:]) < 0.03, f"error {e.round(4).tolist()} deg")

    F, T, W = {}, {}, {}
    for s in ("V1_01_easy", "MH_01_easy", "V2_01_easy", "V2_02_medium", "V2_03_difficult"):
        F[s], K = matches(s, 150)
        T[s], _ = matches(s, 200)
        W[s] = fit(F[s], K)
        OUT[s] = {"w_deg": (W[s] / DEG).round(4).tolist(), "n_fit": sum(len(a) for a, _ in F[s]), "frames": [len(F[s]), len(T[s])],
                  "dv_before": med(T[s], K), "dv_after_own": med(T[s], K, W[s]), "K": K.tolist()}
        print(s, OUT[s]["w_deg"], "deg;", OUT[s]["n_fit"], "matches; test median dv", f"{OUT[s]['dv_before']:+.3f} ->",
              f"{OUT[s]['dv_after_own']:+.3f} px", flush=True)

    c = [abs(W[s][0]) / DEG for s in ("V1_01_easy", "MH_01_easy")]
    check("C1 controls need no rotation", max(c) < 0.05, f"|wx| {c[0]:.4f} (V1_01), {c[1]:.4f} deg (MH_01)")
    s, K = "V2_01_easy", np.array(OUT["V2_01_easy"]["K"])
    check("H1 V2_01 rows agree on test frames", abs(OUT[s]["dv_after_own"]) <= 0.2, f"median dv {OUT[s]['dv_after_own']:+.3f} px")
    shift = med(F[s], K)
    d = np.array([np.median(np.abs(rows(np.zeros(3), a, q, K) - shift)) - np.median(np.abs(rows(W[s], a, q, K))) for a, q in T[s]])
    bs = np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5])
    OUT["h2"] = {"shift_px": shift, "gain_px": d.mean(), "ci": bs.tolist()}
    check("H2 rotation beats a row shift", bs[0] > 0, f"gain {d.mean():.3f} px, 95 % interval {bs[0]:.3f} to {bs[1]:.3f}")
    m = {t: med(T[t], np.array(OUT[t]["K"]), W[s]) for t in ("V2_02_medium", "V2_03_difficult")}
    check("H3 one rotation serves all of V2", max(map(abs, m.values())) <= 0.3, ", ".join(f"{k} {v:+.3f} px" for k, v in m.items()))


    def joint(fr, K):
        pL, pR = (np.concatenate(z) for z in zip(*fr))
        return least_squares(lambda p: rows(p[:3], pL, pR, K) - p[3], np.zeros(4), loss="soft_l1", f_scale=0.5,
                             x_scale=[1e-3] * 3 + [1]).x


    ok, txt = True, []
    for t in ("V2_01_easy", "V2_02_medium", "V2_03_difficult"):
        fr, Kt = matches(t, 175)
        p = joint(fr, Kt)
        B = np.array([joint([fr[i] for i in rng.integers(0, len(fr), len(fr))], Kt) for _ in range(20 if SMOKE else 200)])
        lo, hi = np.percentile(B[:, 0], [2.5, 97.5]) / DEG
        OUT[t]["joint"] = {"wx_deg": p[0] / DEG, "wx_ci": [lo, hi], "c_px": p[3], "c_ci": np.percentile(B[:, 3], [2.5, 97.5]).tolist()}
        ok &= hi * lo > 0 and abs(p[0]) / DEG > 0.1 and abs(p[3]) < 0.5
        txt.append(f"{t[:5]} wx {p[0] / DEG:+.3f} ({lo:+.3f} to {hi:+.3f}) deg, c {p[3]:+.2f} px")
    check("H2r rotation, not shift, on unused frames", ok, "; ".join(txt))
    print("open:", FAILS or "none")
    if not SMOKE:
        Path(__file__).with_suffix(".json").write_text(json.dumps(OUT, indent=1, default=float) + "\n")
    sys.exit(bool({"K1", "C1"} & set(FAILS)) if SMOKE else bool(FAILS))


if __name__ == "__main__":
    main()
