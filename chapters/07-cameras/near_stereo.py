"""Why a quarter of the stereo depths below 5 m are gross errors on KITTI 00 (chapter 7). Values and figures/near-stereo.png.

Known first: the search limit and occlusion are not the cause (ledger.md, 2026-12-22). One change at a time, on the lab's 51 frames.
Written before running. "Rate": share of valid points with a disparity error above 3 px at 3 to 5 m.
  S  smoke: the lab's own settings give the published rate, 25.5 %, and 6.4 % at 5 to 7.5 m
  N1 slant: the road's disparity falls by about b/h = 0.33 px a row, which a block matcher and a smoothness term take for noise. If that is the cause, (a) shifting every row and column of the right
     image by the road's own disparity, so that the road becomes flat, at least halves the rate; (b) a made pair, the right image rendered from the left one with the road's exact disparity and noise of 2 grey levels,
     has at least half the rate of the real one
  N2 smoothness: P1 and P2 divided by 8 at least halve the rate
  N3 block: blocks of 9 or 15 instead of 5 at least halve it (too little texture in 25 pixels)
  N4 sensor: at the gross errors, patches (slanted like the road, 15 x 15) correlate better at the matcher's disparity than at the Velodyne's (best within 1.5 px) in more than half the cases. Then the
     reference is wrong there, not the matcher
  Outcome: S PASS. N1, N2, N3 refuted (33.8, 26.5, 26.1 and 26.7 %; the made pair has no gross error). Only 102 of the 31891 points at 3 to 5 m lie on the road: they are what stands beside it.
  N4 holds (75 %): the images side with the matcher.
Second round, written after that and before running:
  N5 misplaced, not mismatched: for more than half of the gross errors the matcher has the Velodyne's disparity, within 1 px, at some pixel at most 10 px away; and for less than half as many when
     each point is given the disparity of another gross error of its frame (what chance does)
  N6 a small shift of the whole scan along the driving direction does it: the shift of each frame is found on one half of its points (by azimuth, every other degree) between -0.4 and 0.4 m, and scored on
     the other half. The rate at least halves
  N7 if the shift comes from the car's motion during the scan, it grows with the speed: correlation of at least 0.5 between the shift and the metres driven a frame
  Outcome: all three refuted. N5 44 % (chance 28 %), N6 25.5 to 25.9 %, N7 r = 0.05; any common shift makes it worse, so the calibration is good to about 2 cm along the axis.
Third round, after looking at the images (the points are hedges and parked cars beside the road), written before running:
  N8 3 px is 0.12 m at 4 m and 1.1 m at 12 m. If the two sensors differ by some decimetres on such things at any range, the depth errors in metres of the points off the road at 5 to 7.5 m, judged by the
     3 px limit of the points at 3 to 5 m, predict the rate there within a factor 4/3 (19 to 34 %)
  N9 it is the surface: points whose laser neighbours (at least 8 within 0.3 m) lie on a plane to 1 cm have at most a third of the rate of those that scatter by more than 5 cm
  Outcome: N8 holds (31.3 % predicted, 25.6 % measured). N9 refuted: 67 % on the flattest patches (343 points), 21 % from 1 to 5 cm, 33 % above. So the rise below 5 m comes from two things, the road is
  missing from that bin and 3 px is a stricter limit in metres; why the two sensors differ by decimetres on what stands beside the road is not shown.
Usage: python chapters/07-cameras/near_stereo.py [frames, default 51]"""
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, diagnostic, plt
from slamfoundry import camera as cam
from slamfoundry import datasets, pose

CAL = datasets.kitti_calib("00")
F, B = cam.stereo_from_P(CAL["P0"], CAL["P1"])
K = CAL["P0"][:, :3]
BINS = ((3, 5), (5, 7.5), (7.5, 10))


def sgbm(L, R, lo=0, n=128, block=5, soft=1.0):
    m = cv2.StereoSGBM_create(minDisparity=lo, numDisparities=n, blockSize=block, P1=int(8 * block**2 * soft), P2=int(32 * block**2 * soft), disp12MaxDiff=1,
                              uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = m.compute(L, R).astype(np.float32) / 16
    d[d < lo + 1e-6 if lo == 0 else d < lo] = np.nan
    return d


def road(X):
    """Plane n.X = 1 of the road in camera coordinates from the points 1.2 to 2.1 m below the camera, 3 to 15 m ahead: RANSAC, then least squares."""
    q = X[(X[:, 1] > 1.2) & (X[:, 1] < 2.1) & (X[:, 2] > 3) & (X[:, 2] < 15) & (np.abs(X[:, 0]) < 5)]
    rng, best = np.random.default_rng(0), None
    for _ in range(200):
        s = q[rng.choice(len(q), 3, replace=False)]
        if abs(np.linalg.det(s)) < 1e-6:
            continue
        n = np.linalg.solve(s, np.ones(3))
        ok = np.abs(q @ n - 1) / np.linalg.norm(n) < 0.03
        best = ok if best is None or ok.sum() > best.sum() else best
    return np.linalg.lstsq(q[best], np.ones(best.sum()), rcond=None)[0]


def ncc(L, R, u, v, d, g, r=7):
    """Correlation of a patch of L at (u, v) with R at disparity d, which changes by g = (per column, per row) inside the patch."""
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    a = cv2.remap(L, x + np.float32(u), y + np.float32(v), cv2.INTER_LINEAR)
    b = cv2.remap(R, x + np.float32(u - d) - np.float32(g[0]) * x - np.float32(g[1]) * y, y + np.float32(v), cv2.INTER_LINEAR)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def frame(i):
    cv2.setNumThreads(1)
    L, R = ((datasets.kitti_image(i, c) * 255).round().astype(np.uint8) for c in (0, 1))
    X = pose.transform(CAL["T_cam0_velo"], datasets.kitti_velodyne(i)[:, :3])
    X = X[X[:, 2] > 1.0]
    p = cam.project(X, K)
    ui, vi = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
    m = (ui >= 0) & (ui < L.shape[1]) & (vi >= 0) & (vi < L.shape[0]) & (X[:, 2] >= 3) & (X[:, 2] < 20)
    ui, vi, z = ui[m], vi[m], X[m, 2]
    dv, n = F * B / z, road(X)
    on = np.abs(X[m] @ n - 1) / np.linalg.norm(n) < 0.05
    h, w = L.shape
    vv, uu = np.mgrid[:h, :w].astype(np.float32)
    # on the road z = 1 / (n . K^-1 (u, v, 1)), so its disparity f b / z is linear in the pixel
    c = F * B * (np.linalg.inv(K).T @ n)
    dp = np.maximum(c[0] * uu + c[1] * vv + c[2], 0).astype(np.float32)
    flat = cv2.remap(R, uu - dp, vv, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)
    x = uu.copy()
    for _ in range(20):                                           # right pixel (x_r, v) shows left pixel x with x - dp(x, v) = x_r
        x = uu + np.maximum(c[0] * x + c[1] * vv + c[2], 0)
    noise = lambda I, s: np.clip(np.round(I + np.random.default_rng(s).normal(0, 2, I.shape)), 0, 255).astype(np.uint8)
    made = noise(cv2.remap(L, x.astype(np.float32), vv, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT).astype(float), i)
    D = {"lab": cam.sgbm_disparity(L, R), "own": sgbm(L, R), "road made flat": sgbm(L, flat, -32, 160) + dp, "P1, P2 / 8": sgbm(L, R, soft=1 / 8), "block 9": sgbm(L, R, block=9), "block 15": sgbm(L, R, block=15)}
    out = {k: d[vi, ui] - dv for k, d in D.items()}
    out["made pair"] = np.where(on, sgbm(L, made)[vi, ui] - dp[vi, ui], np.nan)
    gross = np.flatnonzero((z < 5) & (np.abs(out["lab"]) > 3))
    fine = np.flatnonzero((z < 5) & (np.abs(out["lab"]) < 1))
    rng, cc = np.random.default_rng(i), {}
    for name, idx in (("gross", gross), ("fine", fine)):
        idx = rng.permutation(idx)[:60]
        best = lambda d, j: max(ncc(L, R, ui[j], vi[j], d + e, c[:2]) for e in np.arange(-1.5, 1.51, 0.5))
        cc[name] = np.array([(best(dv[j], j), best(dv[j] + out["lab"][j], j)) for j in idx]).reshape(-1, 2)
    sd = cv2.blur(L.astype(np.float32) ** 2, (5, 5)) - cv2.blur(L.astype(np.float32), (5, 5)) ** 2
    q = X[m]
    tree, rough = cKDTree(X), np.full(len(q), np.nan)             # scatter of the laser points around their local plane
    for j, nb in enumerate(tree.query_ball_point(q, 0.3)):
        if len(nb) >= 8:
            y = X[nb] - X[nb].mean(0)
            rough[j] = np.sqrt(max(np.linalg.eigvalsh(y.T @ y / len(nb))[0], 0))
    lab, near = D["lab"], (X[:, 2] > 2) & (X[:, 2] < 8)
    e, g = out["lab"], gross
    span = lambda j, t: np.nanmin(np.abs(np.nan_to_num(lab[max(vi[j] - 10, 0):vi[j] + 11, max(ui[j] - 10, 0):ui[j] + 11], nan=1e6) - t))
    other = rng.permutation(g)
    hit = np.array([(span(j, dv[j]) < 1, span(j, dv[o]) < 1) for j, o in zip(g, other)]).reshape(-1, 2)
    half = (np.degrees(np.arctan2(X[near, 0], X[near, 2])).astype(int) % 2) == 0
    T = np.array([[score_shift(X[near][half == a], s, lab, w, h) for s in SHIFT] for a in (True, False)])      # (gross, valid) for either half
    return dict(i=i, rough=rough, hit=hit, T=T, z=z, on=on, u=ui, v=vi, err=out, cc=cc, sd=np.sqrt(np.maximum(sd[vi, ui], 0)), slope=c)


SHIFT = np.round(np.arange(-0.4, 0.401, 0.02), 2)


def score_shift(X, s, disp, w, h):
    """Gross errors and valid points at 3 to 5 m with the scan moved by s metres along the optical axis."""
    q = X + [0, 0, s]
    p = np.round(cam.project(q, K)).astype(int)
    m = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h) & (q[:, 2] >= 3) & (q[:, 2] < 5)
    e = disp[p[m, 1], p[m, 0]] - F * B / q[m, 2]
    return np.sum(np.abs(e) > 3), np.isfinite(e).sum()


def rate(P, k, lo, hi, on=None):
    e = np.concatenate([q["err"][k][(q["z"] >= lo) & (q["z"] < hi) & (True if on is None else q["on"] == on)] for q in P])
    v = np.isfinite(e)
    return np.mean(np.abs(e[v]) > 3), v.mean(), np.median(e[v]), len(e)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 51
    with get_context("fork").Pool(10) as pool:
        P = pool.map(frame, list(range(0, 4541, 90))[:n], chunksize=1)
    print(f"road: disparity falls by {np.median([q['slope'][1] for q in P]):.3f} px a row, {np.median([q['slope'][0] for q in P]):+.4f} a column")
    a, c = rate(P, "lab", 3, 5)[0], rate(P, "lab", 5, 7.5)[0]
    print(f"S {'PASS' if n == 51 and abs(100 * a - 25.5) < 0.06 and abs(100 * c - 6.4) < 0.06 else 'FAIL'} lab {100 * a:.1f} %, {100 * c:.1f} %")
    for k in P[0]["err"]:
        print(f"{k:16s}" + "".join(f"  {lo}-{hi} m: gross {100 * r[0]:5.1f} % valid {100 * r[1]:3.0f} % median {r[2]:+.2f} px" for lo, hi in BINS for r in [rate(P, k, lo, hi)]))
    for on in (True, False):
        r = rate(P, "lab", 3, 5, on); print(f"lab, 3-5 m, {'on the road ' if on else 'off the road'}: gross {100 * r[0]:.1f} % of {r[3]}")
    for name in ("gross", "fine"):
        cc = np.concatenate([q["cc"][name] for q in P])
        print(f"N4 {name}: n {len(cc)}, correlation at the Velodyne's disparity {np.median(cc[:, 0]):.2f}, at the matcher's {np.median(cc[:, 1]):.2f}; matcher's better in {100 * np.mean(cc[:, 1] > cc[:, 0]):.0f} %")
    hit = np.concatenate([q["hit"] for q in P]).mean(0)
    print(f"N5 the Velodyne's disparity within 10 px: {100 * hit[0]:.0f} % of the gross errors, by chance {100 * hit[1]:.0f} %")
    T = np.array([q["T"] for q in P], float)                       # frame, half, shift, (gross, valid)
    r = T[..., 0] / np.maximum(T[..., 1], 1)
    use = T[:, :, SHIFT == 0, 1].min((1, 2)) >= 30
    best = np.array([[SHIFT[np.argmin(r[f, a])] for a in (0, 1)] for f in range(len(P))])
    z0 = int(np.flatnonzero(SHIFT == 0)[0])
    held = np.array([T[f, 1 - a, np.argmin(r[f, a])] for f in np.flatnonzero(use) for a in (0, 1)]).sum(0)
    base = T[use][:, :, z0].sum((0, 1))
    g = datasets.kitti_poses("00")
    drive = np.array([np.linalg.norm(g[min(q["i"] + 1, len(g) - 1)][:3, 3] - g[max(q["i"] - 1, 0)][:3, 3]) / 2 for q in P])
    print(f"N6 {use.sum()} frames with enough points: {100 * base[0] / base[1]:.1f} % as is, {100 * held[0] / held[1]:.1f} % with the shift of the other half; one shift for all: "
          + ", ".join(f"{SHIFT[k]:+.2f} m {100 * T[use][:, :, k, 0].sum() / T[use][:, :, k, 1].sum():.1f}" for k in range(0, len(SHIFT), 4)))
    m = best[use].mean(1)
    print(f"N7 shift: median {np.median(m):+.2f} m, quartiles {np.quantile(m, .25):+.2f} {np.quantile(m, .75):+.2f}; halves agree with r {np.corrcoef(best[use].T)[0, 1]:.2f}; "
          f"with the metres a frame r {np.corrcoef(m, drive[use])[0, 1]:.2f} ({drive[use].min():.2f} to {drive[use].max():.2f} m)")
    z, e, on, rough = (np.concatenate([q[k] if k != "err" else q["err"]["lab"] for q in P]) for k in ("z", "err", "on", "rough"))
    ok = np.isfinite(e)
    dz = np.abs(F * B / np.maximum(e + F * B / z, 1e-3) - z)       # the depth error in metres
    a, b_ = ok & ~on & (z >= 5) & (z < 7.5), ok & ~on & (z < 5)
    lim = 3 * z[b_] ** 2 / (F * B)
    pred = np.mean([np.mean(dz[a] > t) for t in np.quantile(lim, np.linspace(0.005, 0.995, 100))])
    print(f"N8 rate off the road at 3 to 5 m: {100 * np.mean(np.abs(e[b_]) > 3):.1f} %, predicted from the errors in metres at 5 to 7.5 m {100 * pred:.1f} %; limit there {np.median(lim):.2f} m")
    for lo, hi in BINS:
        for name, sel in (("off the road", ~on), ("on the road ", on)):
            k = ok & sel & (z >= lo) & (z < hi)
            print(f"   {lo}-{hi} m {name}: n {k.sum():6d}, |depth error| median {np.median(dz[k]):.3f} m, above 0.12 m {100 * np.mean(dz[k] > 0.12):4.1f} %, above 3 px {100 * np.mean(np.abs(e[k]) > 3):4.1f} %")
    for lo, hi in ((0, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 1)):
        k = ok & (z < 5) & (rough >= lo) & (rough < hi)
        print(f"N9 scatter {100 * lo:.0f} to {100 * hi:.0f} cm: n {k.sum()}, rate {100 * np.mean(np.abs(e[k]) > 3):.1f} %")
    if n < 51:
        sys.exit()
    share = lambda k, t: f"{100 * np.mean(dz[k] > t):.0f}"
    near_, next_ = ok & (z < 5), ok & (z >= 5) & (z < 7.5)
    v = {"ns_made": f"{rate(P, 'made pair', 5, 7.5)[2]:+.2f}", "ns_real": f"{rate(P, 'lab', 5, 7.5, True)[2]:+.2f}", "ns_flat": f"{100 * rate(P, 'road made flat', 3, 5)[0]:.0f}", "ns_soft": f"{100 * rate(P, 'P1, P2 / 8', 3, 5)[0]:.0f}", "ns_block15": f"{100 * rate(P, 'block 15', 3, 5)[0]:.0f}",
         "ns_road_near": f"{100 * np.mean(on[near_]):.1f}", "ns_road_next": f"{100 * np.mean(on[next_]):.0f}", "ns_off_near": f"{100 * np.mean(np.abs(e[near_ & ~on]) > 3):.0f}",
         "ns_off_next": f"{100 * np.mean(np.abs(e[next_ & ~on]) > 3):.0f}", "ns_on_next": f"{100 * np.mean(np.abs(e[next_ & on]) > 3):.1f}", "ns_pred": f"{100 * pred:.0f}",
         "ns_m_near": share(near_ & ~on, 0.12), "ns_m_next": share(next_ & ~on, 0.12), "ns_med_near": f"{100 * np.median(dz[near_ & ~on]):.0f}", "ns_med_next": f"{100 * np.median(dz[next_ & ~on]):.0f}",
         "ns_ncc": f"{100 * np.mean([c[1] > c[0] for q in P for c in q['cc']['gross']]):.0f}", "ns_ncc_n": sum(len(q["cc"]["gross"]) for q in P)}
    diagnostic(__file__, v); print(v)
    fig = plt.figure(figsize=(11, 6.2))
    for k, i in enumerate((4050, 990)):
        q = next(q for q in P if q["i"] == i)
        a, x = fig.add_subplot(2, 2, 2 * k + 1), q["err"]["lab"]
        a.imshow(datasets.kitti_image(i, 0), cmap="gray", vmin=0, vmax=1); a.set_axis_off()
        for sel, c, l in ((np.abs(x) <= 3, C[2], "within 3 px"), (np.abs(x) > 3, C[1], "gross error")):
            sel = sel & (q["z"] < 5)
            a.scatter(q["u"][sel], q["v"][sel], s=2.5, color=c, label=l, lw=0)
        a.set_xlim(620, 1241); a.set_title(f"frame {i}: Velodyne points at 3 to 5 m", loc="left", fontsize=9)
        if k == 0:
            a.legend(loc="lower left", fontsize=8, markerscale=3, frameon=True, facecolor="white", framealpha=1)
    a, edge = fig.add_subplot(1, 2, 2), np.array([3, 4, 5, 6, 7, 8, 10, 12, 14, 17, 20])
    mid = np.sqrt(edge[1:] * edge[:-1])
    for sel, c, l in ((~on, C[1], "beside the road"), (on, C[0], "road")):
        g = [ok & sel & (z >= lo) & (z < hi) for lo, hi in zip(edge[:-1], edge[1:])]
        y = np.array([np.quantile(dz[k], (0.5, 0.75)) if k.sum() >= 200 else (np.nan, np.nan) for k in g])
        a.plot(mid, y[:, 0], "o-", color=c, ms=4, lw=1.8, label=f"{l}, median"); a.plot(mid, y[:, 1], "s--", color=c, ms=3.5, lw=1.2, label=f"{l}, upper quartile")
    x = np.linspace(3, 20, 100)
    a.plot(x, 3 * x**2 / (F * B), color=REF, lw=1.4, ls=":", label="3 px")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xticks([3, 5, 10, 20], ["3", "5", "10", "20"]); a.set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"]); a.minorticks_off()
    a.set_xlabel("Velodyne depth (m)"); a.set_ylabel("|stereo depth - Velodyne depth| (m)"); a.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(Path(__file__).resolve().parent / "figures" / "near-stereo.png")
