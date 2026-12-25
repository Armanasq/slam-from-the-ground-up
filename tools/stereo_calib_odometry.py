"""Does the measured rotation between EuRoC's cameras improve stereo odometry on V2? The question that decides whether
slamfoundry needs the correction, since rows alone left the cause open (stereo_calib_check.py: H2 and H2r fail).
Usage: python tools/stereo_calib_odometry.py [--smoke]

Written before the first run (2026-12-22). One arm uses the published calibration and the constant row shift slamfoundry
measures on the first pair (today's behaviour). The other rectifies with the rotation w fitted on V2_01's fit frames
from image rows alone, the same w for every V2 sequence. chapter 10's stereo_vo, n = 1200, otherwise unchanged.
Metric: translation error of the camera's motion over 2 s, against ground truth, at every frame where both ends are
inside the ground truth and tracked in both arms. It does not depend on what happens after a loss, as ATE does.
Interval: median of the paired difference (rotation - published), 95 %, 2000 bootstrap draws of 10 s blocks.
  K1b  known answer: a synthetic rig turned by w has equal rows, and depth right to 1e-6, once rectified with w;
       and w = 0 is today's rectification. (The first smoke failed on that last part: it asked for bit equality of K, which
       differs by 7e-12 px while the maps are bit-identical. It asks for 1e-9 px since)
  K2   the published arm on V2_01 gives chapter 10's ATE, 0.118 m (full run only)
  P4   positive control: V1_01, whose calibration fits, gets worse with V2's w (interval above 0)
  H4   V2_02 and V2_03, which no earlier test scored, both get better (interval below 0). V2_01 is reported and does not
       count: the exploratory run that raised the question used it
The interval's width is the detectable effect and is printed. Smoke: 400 frames, K1b must pass."""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from slamfoundry import eval as ev, features as ft, lie, vo
from slamfoundry.camera import euroc_camera
from slamfoundry.datasets import euroc_dir, yaml_T
from slamfoundry.pose import inv_T, make_T

SMOKE = "--smoke" in sys.argv
W = np.array(json.loads((Path(__file__).parent / "stereo_calib_check.json").read_text())["V2_01_easy"]["w_deg"]) * np.pi / 180


def rectify(seq, w):
    """vo.euroc_rectify with the right camera turned so that its published rectified rays need Exp(w)."""
    K0, d0, size, _ = euroc_camera(seq, "cam0")
    K1, d1, _, _ = euroc_camera(seq, "cam1")
    T0, T1 = (yaml_T(euroc_dir(seq) / c / "sensor.yaml") for c in ("cam0", "cam1"))
    T10 = inv_T(T1) @ T0
    R1, R2 = cv2.stereoRectify(K0, d0, K1, d1, size, T10[:3, :3], T10[:3, 3], alpha=0)[:2]
    Rn = R2.T @ lie.SO3.exp(w).T @ R1                     # X_cam1 = Rn X_cam0 + tn; the centre of cam1 stays where it was
    tn = Rn @ T10[:3, :3].T @ T10[:3, 3]
    R1, R2, P1, P2 = cv2.stereoRectify(K0, d0, K1, d1, size, Rn, tn, alpha=0)[:4]
    maps = [cv2.initUndistortRectifyMap(K, d, R, P[:3, :3], size, cv2.CV_32FC1) for K, d, R, P in ((K0, d0, R1, P1), (K1, d1, R2, P2))]
    return dict(maps=maps, K=P1[:3, :3], b=-P2[0, 3] / P2[0, 0], T_BC=T0 @ make_T(R1.T, np.zeros(3)), R1=R1, R2=R2, T10=make_T(Rn, tn))


def run(job):
    seq, arm = job
    g = rectify(seq, W if arm == "rotation" else np.zeros(3))
    t, files, T_RC0, ok = ft.euroc_camera_poses(seq)
    n = 400 if SMOKE else len(files)
    pairs = [(f, Path(str(f).replace("cam0", "cam1"))) for f in files[:n]]
    keep = [i for i, (a, b) in enumerate(pairs) if a.exists() and b.exists()]

    def frames():
        for i in keep:
            yield tuple(cv2.remap(cv2.imread(str(p), 0), *m, cv2.INTER_LINEAR) for p, m in zip(pairs[i], g["maps"]))
    T, st = vo.stereo_vo(frames(), g["K"], g["b"], n=1200)
    T_C0r = inv_T(yaml_T(euroc_dir(seq) / "cam0/sensor.yaml")) @ g["T_BC"]
    return job, dict(T=T, G=T_RC0[keep] @ T_C0r, t=t[keep], ok=ok[keep], lost=np.array(st["lost"], bool), row=st["row_offset"])


def err2s(r):
    """Translation error (m) of the motion over 2 s from each frame, NaN where an end is missing or a frame is lost."""
    t, j = r["t"], np.searchsorted(r["t"], r["t"] + 2.0)
    out = np.full(len(t), np.nan)
    for i in np.flatnonzero(j < len(t)):
        k = j[i]
        if r["ok"][i] and r["ok"][k] and t[k] - t[i] < 2.1 and not r["lost"][i:k + 1].any():
            E = inv_T(inv_T(r["G"][i]) @ r["G"][k]) @ inv_T(r["T"][i]) @ r["T"][k]
            out[i] = np.linalg.norm(E[:3, 3])
    return out


if __name__ == "__main__":
    out, fails = {"w_deg": (W * 180 / np.pi).tolist(), "smoke": SMOKE}, []

    def check(name, ok, detail):
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
        out.setdefault("checks", []).append({"name": name, "pass": bool(ok), "detail": detail})
        if not ok:
            fails.append(name.split()[0])

    g = rectify("V2_01_easy", W)
    p0 = rectify("V2_01_easy", np.zeros(3))
    m, K, b, _ = vo.euroc_rectify("V2_01_easy")
    same = np.allclose(p0["K"], K, rtol=0, atol=1e-9) and all(np.allclose(x, y, atol=1e-3) for a, c in zip(p0["maps"], m) for x, y in zip(a, c))
    X = np.random.default_rng(0).uniform([-2, -1, 2], [2, 1, 6], (1000, 3))
    l, r = X @ g["R1"].T, (X @ g["T10"][:3, :3].T + g["T10"][:3, 3]) @ g["R2"].T
    dy = np.abs(l[:, 1] / l[:, 2] - r[:, 1] / r[:, 2]).max() * g["K"][0, 0]
    dz = np.abs(g["b"] / (l[:, 0] / l[:, 2] - r[:, 0] / r[:, 2]) / l[:, 2] - 1).max()
    turn = np.abs(lie.SO3.log(p0["R2"] @ g["T10"][:3, :3] @ p0["R1"].T) + W).max()       # Exp(w)^T, in the old rectified frame
    check("K1b rectification with w", same and dy < 1e-6 and dz < 1e-6 and turn < 1e-9,
          f"w = 0 is euroc_rectify: {same}; rows {dy:.1e} px, relative depth {dz:.1e}, planted turn off by {turn:.1e} rad")
    if fails:
        sys.exit(1)
    seqs = ["V2_01_easy", "V2_02_medium", "V2_03_difficult", "V1_01_easy"]
    jobs = [(s, a) for s in seqs for a in ("published", "rotation")]
    with mp.get_context("fork").Pool(int(os.environ.get("SLAM_PROCS", 8))) as pool:
        RES = dict(pool.map(run, jobs, chunksize=1))
    rng = np.random.default_rng(0)
    for s in seqs:
        A, B = RES[s, "published"], RES[s, "rotation"]
        ea, eb = err2s(A), err2s(B)
        d = eb - ea
        blk = ((A["t"] - A["t"][0]) // 10).astype(int)
        good = [d[(blk == q) & np.isfinite(d)] for q in np.unique(blk)]
        good = [q for q in good if len(q)]
        bs = np.percentile([np.median(np.concatenate([good[i] for i in rng.integers(0, len(good), len(good))])) for _ in range(2000)], [2.5, 97.5]) if good else [np.nan] * 2
        ate = [ev.ate(x["G"][x["ok"]], ev.align(x["G"][x["ok"]], x["T"][x["ok"]], "se3")[0])[1] for x in (A, B)]
        f = np.isfinite(d)
        out[s] = dict(n=int(f.sum()), blocks=len(good), med_published_mm=1e3 * np.median(ea[f]), med_rotation_mm=1e3 * np.median(eb[f]),
                      diff_mm=1e3 * np.median(d[f]), ci_mm=[1e3 * x for x in bs], ate_m=ate, lost=[int(A["lost"].sum()), int(B["lost"].sum())],
                      row_offset=[A["row"], B["row"]])
        o = out[s]
        print(f"{s}: 2 s error {o['med_published_mm']:.1f} -> {o['med_rotation_mm']:.1f} mm, paired {o['diff_mm']:+.2f} ({o['ci_mm'][0]:+.2f} to "
              f"{o['ci_mm'][1]:+.2f}) mm, {o['n']} pairs in {o['blocks']} blocks; ATE {ate[0]:.3f} -> {ate[1]:.3f} m; lost {o['lost']}; row {A['row']:+.2f} -> {B['row']:+.2f} px", flush=True)
    if not SMOKE:
        check("K2 chapter 10's number", abs(out["V2_01_easy"]["ate_m"][0] - 0.118) < 6e-4, f"{out['V2_01_easy']['ate_m'][0]:.4f} m")
        check("P4 the wrong rotation hurts V1_01", out["V1_01_easy"]["ci_mm"][0] > 0, f"{out['V1_01_easy']['ci_mm']}")
        check("H4 V2_02 and V2_03 improve", all(out[s]["ci_mm"][1] < 0 for s in seqs[1:3]), f"{[out[s]['ci_mm'] for s in seqs[1:3]]}")
        Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print("open:", fails or "none")
    sys.exit(bool(fails))
