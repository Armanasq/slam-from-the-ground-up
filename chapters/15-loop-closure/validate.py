"""Chapter 15 lab: place recognition on KITTI 00 with images and with the Velodyne, a false loop and what the back end
does with it, relocalisation after an induced tracking loss, and two sessions merged through shared places.

Label rule, fixed before any detector ran (2026-12-18): query frame i searches frames j <= i - 100 (10 s); the pair is
a true revisit when the ground-truth positions are within 4.0 m (Kim and Kim 2018, pdf p. 5). A retrieval is correct
when the returned frame is within 4.0 m. The ground truth is up to 1 to 2 m inconsistent at revisits (chapters 25 and
28), so retrievals landing between 2 and 6 m are counted as label-fragile and reported; frames 346 to 360 are
interpolated in the ground truth, and the pairs touching them are counted.

Checks, written before the first run (2026-12-18):
  L1 Kim and Kim's own rule (4 m, the 50 previous frames excluded) gives a count of KITTI 00 queries with a revisit
     within 10 % of their Table I count, 790 (pdf p. 5). Always on the full ground truth, also in the smoke run
  H1 the tf-idf example of the text: place.bow and place.l1_score reproduce the hand values (s = 0.39233,
     vA, vB to 5e-5), and Gao's eq. 10.9 form equals 4 s
  H2 the 3 x 4 Scan Context example: place.sc_distance gives d = 0.5560, 0.0732, 0.7327, 0.6302 for shifts 0 to 3
     (hand values, 5e-5) and n* = 1. Fix, 2026-12-20 (ledger.md): the shift-3 value is computed from its exact form,
     1 - (5 / sqrt(28) + 2 / sqrt(14)) / 4 = 0.63014; 0.6302 had been rounded twice. Tolerance unchanged
  B1 the inverted-index score (sum of minima) equals DBoW2's 1 - |a - b|_1 / 2 on 200 random KITTI pairs, to 1e-6
  S1 the FFT Scan Context distance equals the paper's sums shift by shift (eqs. 5 and 6, written as loops) on 100
     random KITTI pairs to 1e-9 with the same shift, and a real scan rotated by +36 deg is recovered as
     place.shift_to_yaw = +36 deg to 1e-9
  V1 geometric verification (chapter 09's RANSAC on E, 1 px, accept with >= 12 inliers as DBoW2 does, pdf p. 3)
     and cv2.findEssentialMat (RANSAC, 1 px) on the same matches give the same accept/reject decision on >= 95 % of
     the verified candidates
  P1 DBoW2's default working point (alpha = 0.3, k = 3, then geometric verification; pdf pp. 5 and 7) accepts no false
     loop on KITTI 00 at 2 Hz (their evaluation sets: 100 % precision, pdf p. 7)
  P2 its recall at that point is between 0.25 and 0.45 (Campos et al. 2021, pdf p. 9: "100 % precision and 30-40 %
     recall"; widened by about one binomial standard error of the 2 Hz query count)
  F1 (the failure shown) the false retrieval with the highest image score, more than 30 m from its query, exists
  BE1 chapter 14's GNC-TLS and PCM both reject that false loop, measured by ICP on the Velodyne scans, when it is added
     to the KITTI 00 pose graph of chapter 14
  R1 relocalisation after an induced loss of 30 frames from frame 1000: of the lost frames within 10 m of the last
     map keyframe, >= 90 % are relocalised (>= 30 PnP inliers) within 0.5 m and 1 deg of ground truth
  R2 slamkit's Gauss-Newton PnP and cv2.solvePnP (iterative) on the same inliers agree to 1 cm and 0.01 deg
  M1 two sessions (KITTI 00 split in half by frame), anchored and merged through Scan Context loops measured by ICP
     and solved with GNC-TLS: the merged keyframe trajectory is within 3.0 m RMS of ground truth, no alignment
  M2 every inter-session loop accepted at the threshold tuned on session A alone is a true revisit (4 m)
The smoke run uses frames 0 to 1699 (one revisit, 1562 to 1640) and the same code; in the smoke run session A has no
revisit, so the merge threshold is tuned on the whole smoke stretch (declared deviation, smoke only).
Run: python chapters/15-loop-closure/validate.py [--smoke]
"""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamkit import datasets, features, graph, lie, opt, place, robust, twoview
from slamkit import registration as rg
from slamkit.pose import inv_T, make_T, rotation_angle

t_start = time.time()
WARN = []
warnings.simplefilter("always")
warnings.showwarning = lambda m, c, f, l, file=None, line=None: (WARN.append(f"{Path(f).name}:{l}: {c.__name__}: {m}"),
                                                                 print(f"WARNING {Path(f).name}:{l}: {c.__name__}: {m}"))
R = Results(__file__)
HERE = Path(__file__).resolve().parent
log = lambda s: print(f"[{time.time() - t_start:5.0f} s] {s}", flush=True)

T_ALL = datasets.kitti_poses("00")
N = 1700 if SMOKE else len(T_ALL)
T = T_ALL[:N]
p = T[:, :3, 3]
GAP, RAD, NORB, Z_LIDAR = 100, 4.0, 1000, 1.73        # 1.73 m: height of KITTI's Velodyne above the road
cal = datasets.kitti_calib("00")
K = cal["P0"][:, :3]
BASE = -cal["P1"][0, 3] / cal["P1"][0, 0]
TR = cal["T_cam0_velo"]
R["n_frames"] = N


def gt_dist(i, j):
    return float(np.linalg.norm(p[i] - p[j]))


# ================= labels and answerability =================
has, dmin = place.revisit_labels(p, RAD, GAP)
n_pos = int(has.sum())
idx = np.flatnonzero(has)
segs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if n_pos else []
has_kim, _ = place.revisit_labels(T_ALL[:, :3, 3], RAD, 50)
R.check("L1 revisit count against Kim and Kim", abs(has_kim.sum() - 790) <= 79,
        f"{has_kim.sum()} queries with a revisit (4 m, 50 frames excluded) against 790 published")
R["kim_count"] = int(has_kim.sum())
R["n_pos"], R["n_seg"] = n_pos, len(segs)
R["n_neg"] = int(N - GAP - n_pos)
R["segments"] = ", ".join(f"{s[0]} to {s[-1]}" for s in segs)
R["pos_pct"] = f"{100 * n_pos / (N - GAP):.0f}"
R["pos_path_m"] = f"{sum(np.linalg.norm(p[s[1:]] - p[s[:-1]], axis=1).sum() for s in segs):.0f}"
R["fragile_q"] = int(np.sum((dmin > 2) & (dmin <= 6)))
touch = sum(int(np.any((np.linalg.norm(p[:i - GAP + 1] - p[i], axis=1) <= RAD)[346:361])) for i in idx)
R["touch_346"] = touch
mde = lambda n, pr=0.5: 2.8 * np.sqrt(2 * pr * (1 - pr) / n)
R["mde_q"] = f"{mde(max(n_pos, 1)):.2f}"
R["mde_q2hz"] = f"{mde(max(n_pos // 5, 1)):.2f}"
R["mde_seg20"] = f"{mde(max(n_pos // 20, 1)):.2f}"
log(f"labels: {n_pos} queries with a revisit in {len(segs)} runs ({R.values['segments']}); Kim rule {has_kim.sum()}; "
    f"MDE query-level {R.values['mde_q']}, 20-frame blocks {R.values['mde_seg20']}")

# ================= hand examples =================
n_i = np.array([40, 20, 20, 10, 10])
idf = np.log(n_i.sum() / n_i)
vA, vB = place.bow(np.array([0, 0, 1, 3]), idf), place.bow(np.array([0, 1, 2, 4]), idf)
s_hand = place.l1_score(vA, vB)
gao = 2 * np.sum(np.abs(vA) + np.abs(vB) - np.abs(vA - vB))
R.check("H1 tf-idf example by hand",
        abs(s_hand - 0.39233) < 5e-5 and np.allclose(vA, [0.31901, 0.28017, 0, 0.40083, 0], atol=5e-5)
        and np.allclose(vB, [0.14233, 0.25, 0.25, 0, 0.35767], atol=5e-5) and abs(gao - 4 * s_hand) < 1e-12,
        f"s = {s_hand:.5f}, Gao's eq. 10.9 form {gao:.5f}")
Qh = np.array([[2, 0, 1, 0], [1, 1, 0, 0], [3, 0, 0, 2]], float)
Ch = np.array([[0, 2, 0, 1], [0, 1, 1, 0], [2, 3, 0, 1]], float)
d_all = [1 - np.mean([0 if not (np.any(Qh[:, j]) and np.any(Ch[:, (j + n) % 4])) else
                      Qh[:, j] @ Ch[:, (j + n) % 4] / np.linalg.norm(Qh[:, j]) / np.linalg.norm(Ch[:, (j + n) % 4])
                      for j in range(4)]) for n in range(4)]
dh, nh = place.sc_distance(Qh, Ch)
d3_hand = 1 - (5 / np.sqrt(28) + 2 / np.sqrt(14)) / 4         # shift 3 from its exact form (was retyped as 0.6302)
R.check("H2 Scan Context example by hand", np.allclose(d_all, [0.5560, 0.0732, 0.7327, d3_hand], atol=5e-5)
        and abs(dh - 0.0732) < 5e-5 and nh == 1, f"d = {np.round(d_all, 4).tolist()}, best {float(dh):.4f} at n = {nh}")
# H2b (post hoc): the smoke run failed H2 at shift 3 (0.6301 against 0.6302). Recomputed without intermediate rounding,
# 1 - (5 / sqrt(28) + 2 / sqrt(14)) / 4 = 0.63014: the hand value had been rounded twice. H2 now uses that form (fixed 2026-12-20).
r14, r2_ = np.sqrt(14), np.sqrt(2)
d_exact = [1 - (6 / (2 * r14) + 1 / r14 + 0 + 2 / (2 * r2_)) / 4, 1 - (3 + 1 / r2_) / 4,
           1 - (1 / r14 + 6 / (2 * r14)) / 4, 1 - (5 / (r14 * r2_) + 2 / r14) / 4]
R.check("H2b (post hoc) Scan Context example, exact", np.allclose(d_all, d_exact, atol=1e-12)
        and abs(float(dh) - d_exact[1]) < 1e-12, f"exact {np.round(d_exact, 5).tolist()}")


# ================= image features =================
def orb_frames(frames):
    cv2.setNumThreads(1)
    o = cv2.ORB_create(NORB)
    out = []
    for i in frames:
        k, d = o.detectAndCompute(cv2.imread(str(datasets.kitti_dir() / "image_0" / f"{i:06d}.png"), 0), None)
        out.append((np.array([q.pt for q in k], np.float32), d))
    return out


def orb_files(files):
    cv2.setNumThreads(1)
    o = cv2.ORB_create(NORB)
    return [o.detectAndCompute(cv2.imread(f, 0), None)[1] for f in files]


def chunks(a, m):
    return [a[k::m] for k in range(m)]


def pmap(fn, items, m=24):
    parts = chunks(list(items), m)
    with ProcessPoolExecutor(m) as ex:
        res = list(ex.map(fn, parts))
    out = [None] * len(items)
    for k, r in enumerate(res):
        out[k::m] = r
    return out


feat = pmap(orb_frames, list(range(N)))
KP = [f[0] for f in feat]
DS = [f[1] for f in feat]
log(f"ORB on {N} KITTI frames, median {int(np.median([len(d) for d in DS]))} per image")

euroc = []
for seq in ("V2_01_easy", "V2_02_medium", "V2_03_difficult"):
    fs = sorted(str(f) for f in (datasets.euroc_dir(seq) / "cam0" / "data").glob("*.png"))
    euroc += fs[:: 30 if SMOKE else 10]
D_eu = np.vstack(pmap(orb_files, euroc))
D_ki = np.vstack(DS[::10])
voc = {"euroc": place.Vocabulary(D_eu, 10, 4, np.random.default_rng(0)),
       "kitti": place.Vocabulary(D_ki, 10, 4, np.random.default_rng(0))}
R["voc_eu_imgs"], R["voc_eu_desc"], R["voc_eu_W"] = len(euroc), len(D_eu), voc["euroc"].W
R["voc_ki_desc"], R["voc_ki_W"] = len(D_ki), voc["kitti"].W
log(f"vocabularies: EuRoC {len(euroc)} images, {len(D_eu)} descriptors, {voc['euroc'].W} words; "
    f"KITTI 00 every 10th frame, {len(D_ki)} descriptors, {voc['kitti'].W} words")


def transform_all(v):
    return np.array([place.bow(v.transform(d), v.idf) for d in DS], np.float32)


V = {k: transform_all(v) for k, v in voc.items()}
S = {k: place.similarity_matrix(v) for k, v in V.items()}
log("bag-of-words vectors and similarity matrices")
rng = np.random.default_rng(15)
pairs = rng.integers(0, N, (200, 2))
b1 = max(abs(float(S["euroc"][a, b]) - place.l1_score(V["euroc"][a].astype(float), V["euroc"][b].astype(float)))
         for a, b in pairs)
R.check("B1 inverted index equals the L1 score", b1 < 1e-6, f"largest difference {b1:.1e} on 200 pairs")


def evaluate(j, s, higher=True):
    ok = j >= 0
    correct = np.zeros(N, bool)
    correct[ok] = np.linalg.norm(p[j[ok]] - p[np.flatnonzero(ok)], axis=1) <= RAD
    th, pr, rc = place.pr_curve(np.where(ok, s, np.nan), correct, n_pos, higher)
    return dict(j=j, s=s, correct=correct, th=th, pr=pr, rc=rc, r100=place.recall_at_full_precision(pr, rc))


ev = {}
for k in S:
    ev[k] = evaluate(*place.best_match(S[k], GAP))
    R[f"r100_img_{k}"] = f"{ev[k]['r100']:.2f}"
    log(f"image ({k} vocabulary): recall at 100 % precision {ev[k]['r100']:.3f}")

# ================= Scan Context =================


def sc_frames(frames):
    return [place.scan_context(datasets.kitti_velodyne(i)[:, :3], z_offset=Z_LIDAR) for i in frames]


SC = np.array(pmap(sc_frames, list(range(N))))
KEYS = np.array([place.ring_key(s) for s in SC])
scq = [place.sc_query(SC, KEYS, i, GAP, 50) for i in range(N)]
j_sc = np.array([q[0] for q in scq])
d_sc = np.array([q[1] for q in scq])
n_sc = np.array([q[2] for q in scq])
ev["sc"] = evaluate(j_sc, d_sc, higher=False)
R["r100_sc"] = f"{ev['sc']['r100']:.2f}"
for k_ in ("euroc", "kitti", "sc"):          # the strictest false acceptance: how far from the query it lies
    q_ = np.flatnonzero((ev[k_]["j"] >= 0) & ~ev[k_]["correct"])
    w_ = q_[np.argmax(ev[k_]["s"][q_])] if k_ != "sc" else q_[np.argmin(ev[k_]["s"][q_])]
    R[f"first_fp_{k_}"] = f"{gt_dist(w_, ev[k_]['j'][w_]):.1f}"
    R[f"first_fp_{k_}_q"] = int(w_)
log(f"Scan Context: recall at 100 % precision {ev['sc']['r100']:.3f}")
# exhaustive Scan Context on the queries with a revisit: how often the ring-key shortlist drops the right frame
miss = 0
for i in idx:
    d_all_i, _ = place.sc_distance(SC[i], SC[: i - GAP + 1])
    miss += int(np.argmin(d_all_i) != j_sc[i] and np.min(d_all_i) < d_sc[i] - 1e-12)
R["sc_shortlist_miss"] = miss

pairs = rng.integers(GAP, N, (100, 2))
s1 = 0.0
same = True
for a, b in pairs:
    d1, n1 = place.sc_distance(SC[a], SC[b])
    d2, n2 = place.sc_distance_loop(SC[a], SC[b])
    s1 = max(s1, abs(float(d1) - d2))
    same &= int(n1) == n2 or abs(float(d1) - d2) < 1e-12
P0 = datasets.kitti_velodyne(0)[:, :3]
a36 = np.radians(36)
Rz = np.array([[np.cos(a36), -np.sin(a36), 0], [np.sin(a36), np.cos(a36), 0], [0, 0, 1]])
_, n36 = place.sc_distance(place.scan_context(P0 @ Rz.T, z_offset=Z_LIDAR), place.scan_context(P0, z_offset=Z_LIDAR))
yaw36 = place.shift_to_yaw(n36)
R.check("S1 Scan Context distance and shift", s1 < 1e-9 and same and abs(yaw36 - a36) < 1e-9,
        f"largest difference {s1:.1e}, same shifts {same}; +36 deg recovered as {np.degrees(yaw36):.6f} deg")

# ================= the 2 Hz detector with temporal consistency and geometric verification =================
F5 = np.arange(0, N, 5)
S5 = S["euroc"][np.ix_(F5, F5)]
has5 = has[F5]
n_pos5 = int(has5.sum())
R["n_pos5"] = n_pos5
GAP5 = GAP // 5
GV = {}
o_cv = 0


def verify(i, j):
    """Chapter 09's verification: ratio-test matches, RANSAC on E (1 px), accepted with >= 12 inliers. Returns the
    slamkit inlier count and cv2.findEssentialMat's on the same matches."""
    if (i, j) in GV:
        return GV[(i, j)]
    Hd = features.hamming(DS[i], DS[j])
    nn, dist = features.knn(Hd, 2)
    ok = features.ratio_test(dist, 0.8)
    u1, u2 = KP[i][ok].astype(float), KP[j][nn[ok, 0]].astype(float)
    n_s = n_c = 0
    if len(u1) >= 8:
        Ki = np.linalg.inv(K)
        x1 = u1 @ Ki[:2, :2].T + Ki[:2, 2]
        x2 = u2 @ Ki[:2, :2].T + Ki[:2, 2]
        try:
            _, inl, _ = twoview.ransac_essential(x1, x2, K, thr=1.0, max_iter=2000, rng=np.random.default_rng(i))
            n_s = int(inl.sum())
        except ValueError:
            n_s = 0
        _, m = cv2.findEssentialMat(u1, u2, K, cv2.RANSAC, 0.999, 1.0)
        n_c = int(m.sum()) if m is not None else 0
    GV[(i, j)] = (n_s, n_c, int(ok.sum()))
    return GV[(i, j)]


ALPHAS = np.round(np.r_[np.arange(0.05, 0.5, 0.05), np.arange(0.5, 1.01, 0.1)], 2)
rows2 = []
ACC = {a: place.temporal_detector(S5, GAP5, a, k=3)[0] for a in ALPHAS}
todo = sorted({(int(F5[t]), int(F5[acc[t]])) for acc in ACC.values() for t in np.flatnonzero(acc >= 0)})


def _verify_many(prs):
    return [verify(i, j) for i, j in prs]


# runtime only: the candidates of every alpha are verified once, in parallel (an RANSAC that finds no consensus runs
# its 2000 samples, about a second per false candidate)
GV.update(zip(todo, pmap(_verify_many, todo)))
log(f"verified {len(todo)} candidates")
for a in ALPHAS:
    acc = ACC[a]
    for name, sel in (("temporal", acc), ("temporal_gv", acc)):
        q = np.flatnonzero(sel >= 0)
        if name == "temporal_gv":
            q = np.array([t for t in q if verify(F5[t], F5[sel[t]])[0] >= 12], int)
        tp = int(sum(gt_dist(F5[t], F5[sel[t]]) <= RAD for t in q))
        rows2.append(dict(alpha=float(a), kind=name, acc=len(q), tp=tp,
                          prec=tp / len(q) if len(q) else 1.0, rec=tp / max(n_pos5, 1)))
j5, s5 = place.best_match(S5, GAP5)
eta5 = np.full(len(F5), np.nan)
ok5 = j5 >= 0
eta5[ok5] = s5[ok5] / np.maximum(S5[np.flatnonzero(ok5), np.flatnonzero(ok5) - 1], 1e-12)
c5 = np.zeros(len(F5), bool)
c5[ok5] = np.linalg.norm(p[F5[j5[ok5]]] - p[F5[ok5]], axis=1) <= RAD
th5, pr5, rc5 = place.pr_curve(eta5, c5, n_pos5)
R["r100_eta5"] = f"{place.recall_at_full_precision(pr5, rc5):.2f}"
eta_true = eta5[c5]
R["eta_true_med"] = f"{np.median(eta_true):.2f}" if len(eta_true) else "n/a"
R["eta_true_gt3"] = int(np.sum(eta_true > 3))
R["eta_true_n"] = len(eta_true)
dp = [r for r in rows2 if r["alpha"] == 0.3]
for r in dp:
    R[f"dp_{r['kind']}_acc"], R[f"dp_{r['kind']}_tp"] = r["acc"], r["tp"]
    R[f"dp_{r['kind']}_prec"], R[f"dp_{r['kind']}_rec"] = f"{r['prec']:.2f}", f"{r['rec']:.2f}"
gv_dp = dp[1]
R.check("P1 DBoW2's working point accepts no false loop", gv_dp["acc"] == gv_dp["tp"],
        f"alpha 0.3, k 3, verified: {gv_dp['tp']} of {gv_dp['acc']} accepted loops are true")
R.check("P2 recall at DBoW2's working point", 0.25 <= gv_dp["rec"] <= 0.45,
        f"recall {gv_dp['rec']:.3f} of {n_pos5} queries with a revisit at 2 Hz")
log(f"2 Hz detector: alpha 0.3 temporal {dp[0]['tp']}/{dp[0]['acc']}, verified {gv_dp['tp']}/{gv_dp['acc']}, "
    f"recall {gv_dp['rec']:.3f}")

# ================= the failure: a false loop in a repeated street =================
e = ev["euroc"]
far = np.array([j >= 0 and gt_dist(i, j) > 30 for i, j in enumerate(e["j"])])
cand_f = np.flatnonzero(far)
F1 = len(cand_f) > 0
R.check("F1 a confident false retrieval exists", F1, f"{len(cand_f)} queries return a frame more than 30 m away")
fi = int(cand_f[np.argmax(e["s"][cand_f])])
fj = int(e["j"][fi])
rank_f = int(np.sum(e["s"][np.isfinite(e["s"])] > e["s"][fi]))
tp_above = int(np.sum(e["correct"] & (e["s"] > e["s"][fi])))
R["fail_i"], R["fail_j"], R["fail_d"] = fi, fj, f"{gt_dist(fi, fj):.0f}"
R["fail_s"] = f"{e['s'][fi]:.3f}"
R["fail_rank"], R["fail_tp_above"] = rank_f + 1, tp_above
R["fail_eta"] = f"{e['s'][fi] / S['euroc'][fi, fi - 1]:.2f}"
gvf = verify(fi, fj)
R["fail_gv_inl"], R["fail_gv_cv"], R["fail_gv_m"] = gvf
dsf, _ = place.sc_distance(SC[fi], SC[fj])
R["fail_sc_d"] = f"{float(dsf):.3f}"
R["fail_sc_true_d"] = f"{d_sc[fi]:.3f}" if np.isfinite(d_sc[fi]) else "n/a"
R["fail_sc_true_m"] = f"{gt_dist(fi, j_sc[fi]):.1f}" if j_sc[fi] >= 0 else "n/a"
log(f"failure: query {fi} -> {fj}, {gt_dist(fi, fj):.0f} m apart, s {e['s'][fi]:.3f}, rank {rank_f + 1}, "
    f"GV inliers {gvf[0]} (cv2 {gvf[1]}) of {gvf[2]} matches; SC distance {float(dsf):.3f}")
# GV decisions against OpenCV on every verified candidate
dec = np.array([(v[0] >= 12) == (v[1] >= 12) for v in GV.values()])
R["v1_n"], R["v1_agree"] = len(dec), f"{100 * dec.mean():.1f}"
R.check("V1 verification decisions against OpenCV", dec.mean() >= 0.95,
        f"{dec.sum()} of {len(dec)} candidates decided alike")


def raw(i):
    X = datasets.kitti_velodyne(i)[:, :3].astype(float)
    return X[np.linalg.norm(X, axis=1) > 2.5]


def icp_loop(a, b, yaw0=0.0):
    """T_{C_a C_b} from 3D point-to-plane ICP (chapter 24): target scan a, source scan b, started at the yaw from
    Scan Context, first with 4 m and then with 1 m correspondence distance. Returns the camera-frame relative pose and
    the share of source points with a partner within 1 m."""
    tgt = rg.Cloud(rg.voxel_downsample(raw(a), 0.5))
    src = rg.Cloud(rg.voxel_downsample(raw(b), 1.0))
    T0 = make_T(np.array([[np.cos(yaw0), -np.sin(yaw0), 0], [np.sin(yaw0), np.cos(yaw0), 0], [0, 0, 1]]), np.zeros(3))
    Tv, _ = rg.register(src, tgt, T0, "point_to_plane", max_dist=4.0, max_iter=30)
    Tv, info = rg.register(src, tgt, Tv, "point_to_plane", max_dist=1.0, max_iter=60)
    return TR @ Tv @ inv_T(TR), info["inliers"] / len(src.P)


# chapter 14's KITTI 00 graph with the false loop added
GK = opt.kitti_pose_graph(T, stride=10, spacing=1, seed=0)
nk = len(GK["X"])
odo = [f for f in GK["factors"] if f[1] == f[0] + 1]
loops14 = [f for f in GK["factors"] if f[1] != f[0] + 1]
Codo = np.array([np.linalg.inv(f[3].T @ f[3]) for f in odo])
Ll = loops14[0][3]
c2 = chi2.ppf(0.99, 6)
a_k, b_k = sorted((fj // 10, fi // 10))
yawf = place.shift_to_yaw(int(place.sc_distance(SC[10 * a_k], SC[10 * b_k])[1]))
Zf, fit_f = icp_loop(10 * a_k, 10 * b_k, yawf)
R["fail_icp_fit"] = f"{100 * fit_f:.0f}"
R["fail_ka"], R["fail_kb"] = a_k, b_k
allf = odo + loops14 + [(a_k, b_k, Zf, Ll)]
loopmask = np.r_[np.zeros(len(odo), bool), np.ones(len(loops14) + 1, bool)]
pg0 = graph.PoseGraph(lie.SE3, nk, odo + loops14, fixed=[0])
Xs = opt.solve(pg0, GK["X0"], max_iter=300)[0]
pg = graph.PoseGraph(lie.SE3, nk, allf, fixed=[0])
dev = lambda X: float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - Xs[:, :3, 3]) ** 2, 1))))
ate = lambda X, Xr: float(np.sqrt(np.mean(np.sum((X[:, :3, 3] - Xr[:, :3, 3]) ** 2, 1))))
X_l2 = opt.solve(pg, GK["X0"], max_iter=300)[0]
X_gnc, w_gnc, _ = robust.gnc(pg, GK["X0"], loopmask, c2, "tls")
acc_pcm, _ = robust.pcm(lie.SE3, GK["X0"], Codo, allf[len(odo):])
X_pcm = opt.solve(graph.PoseGraph(lie.SE3, nk, odo + [q for q, a in zip(allf[len(odo):], acc_pcm) if a], fixed=[0]),
                  GK["X0"], max_iter=300)[0]
R["be_xs_ate"] = f"{ate(Xs, GK['X']):.2f}"
R["be_dev_l2"], R["be_dev_gnc"], R["be_dev_pcm"] = (f"{dev(X):.2g}" for X in (X_l2, X_gnc, X_pcm))
R["be_ate_l2"] = f"{ate(X_l2, GK['X']):.1f}"
R["be_w_gnc"] = f"{w_gnc[-1]:.2f}"
R["be_pcm_acc"] = "accepted" if acc_pcm[-1] else "rejected"
R["be_gnc_trej"] = int(np.sum(w_gnc[len(odo):-1] < 0.5))
R["be_pcm_trej"] = int(np.sum(~acc_pcm[:-1]))
R["be_nloops"] = len(loops14)
R["be_chi2_l2"] = f"{robust.chi2(pg, X_l2)[-1]:.3g}"
R.check("BE1 GNC-TLS and PCM reject the false loop", w_gnc[-1] < 0.5 and not acc_pcm[-1],
        f"GNC-TLS weight {w_gnc[-1]:.2f}, PCM {R.values['be_pcm_acc']}; least squares {dev(X_l2):.2f} m from X*, "
        f"GNC {dev(X_gnc):.2f} m, PCM {dev(X_pcm):.2f} m")
log(f"back end: L2 {dev(X_l2):.2f} m from X*, GNC {dev(X_gnc):.2f}, PCM {dev(X_pcm):.2f}; ICP fit {fit_f:.2f}")

# ================= relocalisation after an induced tracking loss =================
K0, LOST = 1000, 30
MAP = np.arange(0, K0, 5)
right = {}


def stereo_points(m):
    """Map points of keyframe m: ORB matched left to right along the rectified row (1 px), depth f b / disparity."""
    if m not in right:
        o = cv2.ORB_create(NORB)
        k, d = o.detectAndCompute(cv2.imread(str(datasets.kitti_dir() / "image_1" / f"{m:06d}.png"), 0), None)
        ur = np.array([q.pt for q in k])
        Hd = features.hamming(DS[m], d)
        nn, dist = features.knn(Hd, 2)
        ul = KP[m].astype(float)
        disp = ul[:, 0] - ur[nn[:, 0], 0]
        ok = features.ratio_test(dist, 0.8) & (np.abs(ul[:, 1] - ur[nn[:, 0], 1]) <= 1.0) & (disp > 1.0)
        z = K[0, 0] * BASE / disp[ok]
        X = np.c_[(ul[ok, 0] - K[0, 2]) * z / K[0, 0], (ul[ok, 1] - K[1, 2]) * z / K[1, 1], z]
        right[m] = (X, DS[m][ok])
    return right[m]


reloc = []
r2 = []
for q in range(K0, min(K0 + LOST, N)):
    sims = S["euroc"][q, MAP]
    best = None
    for m in MAP[np.argsort(-sims)[:3]]:
        X, dm = stereo_points(m)
        Hd = features.hamming(DS[q], dm)
        nn, dist = features.knn(Hd, 2)
        ok = features.ratio_test(dist, 0.8)
        if ok.sum() < 6:
            continue
        u = KP[q][ok].astype(float)
        Xm = X[nn[ok, 0]]
        good, rv, tv, inl = cv2.solvePnPRansac(Xm, u, K, None, iterationsCount=1000, reprojectionError=2.0,
                                               confidence=0.999)
        if not good or inl is None or len(inl) < 30:
            continue
        inl = inl[:, 0]
        T0 = make_T(cv2.Rodrigues(rv)[0], tv[:, 0])
        Tq, _ = twoview.pnp_gauss_newton(T0, Xm[inl], u[inl], K)
        _, rv2, tv2 = cv2.solvePnP(Xm[inl], u[inl], K, None, rv.copy(), tv.copy(), True, cv2.SOLVEPNP_ITERATIVE)
        Tc = make_T(cv2.Rodrigues(rv2)[0], tv2[:, 0])
        r2.append((float(np.linalg.norm(Tq[:3, 3] - Tc[:3, 3])), float(np.degrees(rotation_angle(Tq[:3, :3] @ Tc[:3, :3].T)))))
        if best is None or len(inl) > best[1]:
            best = (m, len(inl), T_ALL[m] @ inv_T(Tq))
    d_last = gt_dist(q, MAP[-1])
    if best is None:
        reloc.append(dict(q=q, d=d_last, ok=False, et=np.nan, er=np.nan, inl=0, m=-1))
    else:
        E = inv_T(T_ALL[q]) @ best[2]
        reloc.append(dict(q=q, d=d_last, ok=True, et=float(np.linalg.norm(E[:3, 3])),
                          er=float(np.degrees(rotation_angle(E[:3, :3]))), inl=best[1], m=int(best[0])))
near = [r for r in reloc if r["d"] <= 10]
good_near = [r for r in near if r["ok"] and r["et"] <= 0.5 and r["er"] <= 1.0]
R["rl_n"], R["rl_near"], R["rl_good_near"] = len(reloc), len(near), len(good_near)
R["rl_ok_all"] = sum(r["ok"] for r in reloc)
R["rl_dmax_ok"] = f"{max([r['d'] for r in reloc if r['ok'] and r['et'] <= 0.5] or [0]):.0f}"
R["rl_dmax"] = f"{max(r['d'] for r in reloc):.0f}"
ets = [r["et"] for r in reloc if r["ok"]]
R["rl_et_med"] = f"{np.median(ets):.2f}" if ets else "n/a"
R.check("R1 relocalisation within 10 m of the last keyframe", len(near) > 0 and len(good_near) >= 0.9 * len(near),
        f"{len(good_near)} of {len(near)} lost frames within 0.5 m and 1 deg; {R.values['rl_ok_all']} of {len(reloc)} "
        f"relocalised at all")
r2a = np.array(r2) if r2 else np.zeros((1, 2)) + np.inf
R["r2_dt_mm"], R["r2_dr_mdeg"] = f"{1000 * r2a[:, 0].max():.2g}", f"{1000 * r2a[:, 1].max():.2g}"
R.check("R2 PnP refinement against OpenCV", r2a[:, 0].max() <= 0.01 and r2a[:, 1].max() <= 0.01,
        f"largest difference {r2a[:, 0].max():.1e} m, {r2a[:, 1].max():.1e} deg over {len(r2)} solves")
log(f"relocalisation: {len(good_near)}/{len(near)} near, {R.values['rl_ok_all']}/{len(reloc)} at all")

# ================= two sessions merged =================
SPLIT = N // 2
STRIDE = 10
KF = np.arange(0, N, STRIDE)
nA = int(np.sum(KF < SPLIT))
nB = len(KF) - nA
Xgt = T[KF]
# threshold tuned on session A alone (the strictest-wrong rule): the loosest SC distance with precision 1 on A's queries
selA = np.arange(GAP, SPLIT) if not SMOKE else np.arange(GAP, N)
okA = np.isfinite(d_sc[selA])
thA, prA, rcA = place.pr_curve(d_sc[selA][okA], ev["sc"]["correct"][selA][okA], max(int(has[selA].sum()), 1), higher=False)
bad = np.flatnonzero(prA < 1)
TAU = float(thA[bad[0] - 1]) if len(bad) and bad[0] > 0 else (float(thA[-1]) if not len(bad) else np.nan)
R["tau_merge"] = f"{TAU:.3f}"
R["tau_recall_A"] = f"{rcA[bad[0] - 1] if len(bad) and bad[0] > 0 else rcA[-1]:.2f}"
# odometry: chapter 14's noise model, one chain per session, no link between the sessions
rngo = np.random.default_rng(0)
sig = np.r_[[0.05] * 3, [0.002] * 3]
Lo = opt.PoseGraph.whitener(np.diag(sig ** 2))
Zodo = [inv_T(Xgt[k]) @ Xgt[k + 1] @ lie.exp_se3(rngo.standard_normal(6) * sig) for k in range(len(KF) - 1)]
fac_odo = [(k, k + 1, Zodo[k], Lo) for k in range(len(KF) - 1) if k != nA - 1]
DR = np.empty_like(Xgt)
DR[0] = Xgt[0]
DR[nA] = np.eye(4)                                     # session B in its own frame
for k in range(len(KF) - 1):
    if k != nA - 1:
        DR[k + 1] = DR[k] @ Zodo[k]
# loops between keyframes: Scan Context with the session-A threshold, ICP for the relative pose
loops_m = []
for b in range(len(KF)):
    i = KF[b]
    db = np.flatnonzero((KF <= i - GAP))
    if len(db) == 0:
        continue
    d_b, n_b = place.sc_distance(SC[i], SC[KF[db]])
    k = int(np.argmin(d_b))
    if d_b[k] <= TAU:
        a = int(db[k])
        Z, fit = icp_loop(KF[a], i, -place.shift_to_yaw(int(n_b[k])))     # the shift maps a into b; ICP wants b into a
        loops_m.append(dict(a=a, b=b, Z=Z, fit=fit, inter=(a < nA) != (b < nA), true=gt_dist(KF[a], i) <= RAD,
                            d=gt_dist(KF[a], i)))
inter = [l for l in loops_m if l["inter"]]
R["m_loops"], R["m_inter"] = len(loops_m), len(inter)
R["m_inter_true"] = sum(l["true"] for l in inter)
R["m_intra_true"] = sum(l["true"] for l in loops_m if not l["inter"])
R.check("M2 inter-session loops are true revisits", len(inter) > 0 and all(l["true"] for l in inter),
        f"{R.values['m_inter_true']} of {len(inter)} inter-session loops within 4 m (threshold {TAU:.3f} from session A)")
merged_ok = len(inter) > 0
if merged_ok:
    first = min(inter, key=lambda l: max(l["a"], l["b"]))
    ia, ib = (first["a"], first["b"]) if first["a"] < nA else (first["b"], first["a"])
    Zab = first["Z"] if first["a"] < nA else inv_T(first["Z"])
    T_AB = place.anchor_from_loop(DR[ia], Zab, DR[ib])
    X_init = DR.copy()
    X_init[nA:] = T_AB @ DR[nA:]
    e_anchor = inv_T(Xgt[nA]) @ X_init[nA]
    R["anchor_et"], R["anchor_er"] = f"{np.linalg.norm(e_anchor[:3, 3]):.1f}", f"{np.degrees(rotation_angle(e_anchor[:3, :3])):.1f}"
    fac_loop = [(l["a"], l["b"], l["Z"], Ll) for l in loops_m]
    pgm = graph.PoseGraph(lie.SE3, len(KF), fac_odo + fac_loop, fixed=[0])
    lm = np.r_[np.zeros(len(fac_odo), bool), np.ones(len(fac_loop), bool)]
    X_m, w_m, _ = robust.gnc(pgm, X_init, lm, c2, "tls")
    ate_m = ate(X_m, Xgt)
    # the same graph with every detected loop replaced by the ground-truth relative pose (the oracle measurement)
    fac_or = [(l["a"], l["b"], inv_T(Xgt[l["a"]]) @ Xgt[l["b"]], Ll) for l in loops_m]
    X_or = opt.solve(graph.PoseGraph(lie.SE3, len(KF), fac_odo + fac_or, fixed=[0]), X_init, max_iter=300)[0]
    R["m_ate"], R["m_ate_init"], R["m_ate_oracle"] = f"{ate_m:.2f}", f"{ate(X_init, Xgt):.1f}", f"{ate(X_or, Xgt):.2f}"
    R["m_ate_A_dr"] = f"{ate(DR[:nA], Xgt[:nA]):.1f}"
    R["m_rej"] = int(np.sum(w_m[len(fac_odo):] < 0.5))
    R["m_rej_true"] = int(sum(w < 0.5 and l["true"] for w, l in zip(w_m[len(fac_odo):], loops_m)))
    fl = [(l, w) for l, w in zip(loops_m, w_m[len(fac_odo):]) if not l["true"]]
    R["m_false"] = ", ".join(f"{KF[l['a']]} and {KF[l['b']]} ({l['d']:.1f} m, {'rejected' if w < 0.5 else 'kept'})"
                             for l, w in fl)
    R["m_false_n"] = len(fl)
    R["m_false_kept"] = int(sum(w >= 0.5 for _, w in fl))
    far_ = [l for l, _ in fl if l["d"] > 30]
    if far_:
        la = far_[0]
        fig, ax = plt.subplots(2, 2, figsize=(11, 4.2))
        for c_, fr in enumerate((KF[la["a"]], KF[la["b"]])):
            ax[0, c_].imshow(cv2.imread(str(datasets.kitti_dir() / "image_0" / f"{fr:06d}.png"), 0), cmap="gray")
            ax[0, c_].set_title(f"frame {fr}"); ax[0, c_].axis("off")
            ax[1, c_].imshow(SC[fr], cmap="Greys", aspect="auto", origin="lower")
            ax[1, c_].set(xlabel="sector", ylabel="ring")
        R.fig(fig, "lidar-alias")
        R["alias_a"], R["alias_b"], R["alias_d"] = int(KF[la["a"]]), int(KF[la["b"]]), f"{la['d']:.0f}"
        R["alias_sc"] = f"{float(place.sc_distance(SC[KF[la['b']]], SC[KF[la['a']]])[0]):.3f}"
        R["alias_fit"] = f"{100 * la['fit']:.0f}"
    gtl = [rg.pose_error(l["Z"], inv_T(Xgt[l["a"]]) @ Xgt[l["b"]]) for l in loops_m]
    R["m_icp_vs_gt_max"] = f"{max(g[0] for g in gtl):.2f}"
    R["m_icp_vs_gt_med"] = f"{np.median([g[0] for g in gtl]):.2f}"
else:
    ate_m = np.inf
R.check("M1 merged map against ground truth", ate_m <= 3.0, f"ATE {ate_m:.2f} m over {len(KF)} keyframes")
R["n_kf"], R["n_kf_A"], R["n_kf_B"] = len(KF), nA, nB
log(f"merge: {len(loops_m)} loops ({len(inter)} inter), ATE {ate_m:.2f} m")

# ================= figures and interactive data =================
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for (k, lab, ls) in (("euroc", "images, EuRoC vocabulary", "-"), ("kitti", "images, KITTI 00 vocabulary", "--"),
                     ("sc", "Scan Context-50", ":")):
    ax[0].plot(ev[k]["rc"], ev[k]["pr"], ls, label=lab, color=C[["euroc", "kitti", "sc"].index(k)])
ax[0].set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02), title="best match per query, 10 Hz")
ax[0].legend(loc="lower left")
ax[1].plot(rc5, pr5, "-", color=C[0], label="normalised score, no temporal test")
for kind, ls, col, mk in (("temporal", "--", C[1], "o"), ("temporal_gv", ":", REF, "s")):
    rr = [r for r in rows2 if r["kind"] == kind and r["acc"] > 0]
    ax[1].plot([r["rec"] for r in rr], [r["prec"] for r in rr], ls, marker=mk, ms=3, color=col,
               label={"temporal": "islands, k = 3", "temporal_gv": "islands, k = 3, verified"}[kind])
for r in dp:
    ax[1].annotate("α = 0.3", (r["rec"], r["prec"]), textcoords="offset points", xytext=(4, -10), fontsize=8)
ax[1].set(xlabel="recall", xlim=(0, 1), ylim=(0, 1.02), title="DBoW2's detector, 2 Hz")
ax[1].legend(loc="lower left")
R.fig(fig, "pr")

fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
for a_, fr, t in ((ax[0], fi, "query"), (ax[1], fj, "retrieved")):
    a_.imshow(cv2.imread(str(datasets.kitti_dir() / "image_0" / f"{fr:06d}.png"), 0), cmap="gray")
    a_.set_title(f"{t}: frame {fr}"); a_.axis("off")
ax[2].plot(T_ALL[:, 0, 3], T_ALL[:, 2, 3], color="#aaaaaa", lw=1)
ax[2].plot(*p[fi, [0, 2]], "o", color=C[1]); ax[2].annotate(f"{fi}", p[fi, [0, 2]], xytext=(4, 4), textcoords="offset points")
ax[2].plot(*p[fj, [0, 2]], "s", color=C[0]); ax[2].annotate(f"{fj}", p[fj, [0, 2]], xytext=(4, -10), textcoords="offset points")
ax[2].set(aspect="equal", xlabel="x (m)", ylabel="z (m)", title=f"{gt_dist(fi, fj):.0f} m apart")
R.fig(fig, "failure")

if merged_ok:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(DR[:nA, 0, 3], DR[:nA, 2, 3], "-", color=C[0], label="session A, dead reckoning")
    ax[0].plot(DR[nA:, 0, 3], DR[nA:, 2, 3], "--", color=C[1], label="session B, its own frame")
    ax[0].set(aspect="equal", xlabel="x (m)", ylabel="z (m)", title="before")
    ax[0].legend(loc="best")
    ax[1].plot(Xgt[:, 0, 3], Xgt[:, 2, 3], color=REF, lw=2.5, alpha=0.3, label="ground truth")
    ax[1].plot(X_m[:nA, 0, 3], X_m[:nA, 2, 3], "-", color=C[0], label="A merged")
    ax[1].plot(X_m[nA:, 0, 3], X_m[nA:, 2, 3], "--", color=C[1], label="B merged")
    for l in inter:
        ax[1].plot(X_m[[l["a"], l["b"]], 0, 3], X_m[[l["a"], l["b"]], 2, 3], "-", color=C[2], lw=1)
    ax[1].set(aspect="equal", xlabel="x (m)", title=f"merged, ATE {ate_m:.2f} m")
    ax[1].legend(loc="best")
    R.fig(fig, "merge")

fig, ax = plt.subplots(figsize=(6, 3.2))
dd = np.array([r["d"] for r in reloc]); et = np.array([r["et"] for r in reloc])
ax.semilogy(dd[np.isfinite(et)], np.maximum(et[np.isfinite(et)], 1e-3), "o", color=C[0], label="relocalised")
ax.plot(dd[~np.isfinite(et)], np.full((~np.isfinite(et)).sum(), 1e-3), "x", color=C[1], label="not relocalised")
ax.axhline(0.5, color=REF, ls=":", lw=1); ax.axvline(10, color=REF, ls=":", lw=1)
ax.set(xlabel="distance from the last map keyframe (m)", ylabel="position error (m)")
ax.legend(loc="upper left")
R.fig(fig, "reloc")

SUB = 15
Fs = np.arange(0, N, SUB)
simg = S["euroc"][np.ix_(Fs, Fs)]
slid = np.array([1 - place.sc_distance(SC[i], SC[Fs])[0] for i in Fs])
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for a_, M, t in ((ax[0], simg, "images: L1 score"), (ax[1], slid, "Scan Context: 1 - distance")):
    m = np.tril(np.ones_like(M, bool), -GAP // SUB)
    im = a_.imshow(np.where(m, M, np.nan), cmap="Greys", origin="lower", extent=(0, N, 0, N))
    a_.set(title=t, xlabel="database frame", ylabel="query frame")
    plt.colorbar(im, ax=a_, shrink=0.8)
R.fig(fig, "simmat")


def per_query(k):
    q = np.flatnonzero(ev[k]["j"] >= 0)
    sc = ev[k]["s"][q] if k != "sc" else 1 - ev[k]["s"][q]
    return dict(score=np.round(sc, 4).tolist(), correct=ev[k]["correct"][q].astype(int).tolist())


R.data("simmat", dict(n=N, sub=SUB, gap=GAP, n_pos=n_pos,
                      image=dict(m=np.round(simg, 3).tolist(), **per_query("euroc")),
                      lidar=dict(m=np.round(slid, 3).tolist(), **per_query("sc"))))
R.data("pr", dict(rows2=rows2))
R.data("ex_words", dict(words_i=voc["euroc"].transform(DS[fi]).tolist(), words_j=voc["euroc"].transform(DS[fj]).tolist(),
                        idf=voc["euroc"].idf.tolist()))
R["ex_s_hand"] = f"{s_hand:.5f}"
qx = np.arange(GAP, min(N, 1700))
_, prx, rcx = place.pr_curve(ev["sc"]["s"][qx], ev["sc"]["correct"][qx], int(has[:1700].sum()), higher=False)
R["ex_sc_r100"] = f"{place.recall_at_full_precision(prx, rcx):.3f}"
R.data("gv", [[int(i), int(j), round(gt_dist(i, j), 1), *map(int, v)] for (i, j), v in GV.items()])
R["warnings"] = len(WARN)
R["run_min"] = f"{(time.time() - t_start) / 60:.1f}"
if WARN:
    print("warnings:", *WARN, sep="\n  ")
R.write()
