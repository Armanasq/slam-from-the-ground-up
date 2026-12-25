"""Chapter 30 lab: a semantic voxel map of KITTI 00, frames 600 to 1599, scored against SemanticKITTI.

Pipeline: camera-2 images labelled by torchvision's DeepLabV3-ResNet101 (COCO_WITH_VOC_LABELS_V1: COCO images,
20 Pascal VOC classes plus background), Velodyne points projected into them with P2 T_cam0_velo (chapter 01),
points placed in a 0.2 m voxel map with the ground-truth poses, labels fused per voxel by counts and by summed
log-probabilities, every point scored before and after fusion against SemanticKITTI (Behley et al. 2019), whose
labels for sequence 00 are fetched by slamfoundry.semantic.fetch_semantickitti into $SLAM_EXTRA.

Stretch, chosen on the SemanticKITTI labels alone before the network was run (2026-12-17): of the 1000-frame
windows starting at multiples of 200, frames 600-1599 hold the most two-wheeler instances. Instances with at least
20 points in the camera-2 field of view in some frame: car 181, other-vehicle 3, two-wheeler 28, person 5.

Answerability, worked out before the checks below (2026-12-17). The effect asked about is the change in per-point
accuracy from one view to fused views; SemanticFusion reports +4.7 and +2.3 points on two indoor sets
(McCormac et al. 2017, pdf pp. 4-5). Points are not independent: one object contributes thousands, so the sample
size is the number of instances. With a paired per-instance standard deviation of the change assumed at 0.2, the
minimum detectable effect (two-sided 5 %, 80 % power, 2.8 sigma / sqrt(n)) is 0.042 for car (n = 181), 0.11 for
two-wheeler (28), 0.25 for person (5) and 0.32 for other-vehicle (3). Only car can resolve an effect the size the
literature reports; the other three classes are reported, not tested. Background is tested with frame blocks.

Criteria, written before the first run (2026-12-17):
  D1 every scan in the stretch has a label file of exactly 4 bytes per Velodyne point (byte accounting, an answer
     from the file sizes alone), and every semantic id is one of the 34 in semantic-kitti.yaml
  D2 the network weights on disk are the ones torchvision documents: the sha256 of the checkpoint starts with the
     8 hex digits in its published file name (586e9e4e)
  D3 the projection puts SemanticKITTI's labels where the network sees them: single-view car accuracy >= 0.5, and
     at most 5 % of SemanticKITTI background points get a non-background label
  F1 the count fusion is the Bayesian posterior under a symmetric confusion model: for every voxel, the argmax of
     slamfoundry.semantic.symmetric_posterior (a = the measured single-view overall accuracy) equals the majority label
  F2 no per-voxel labelling beats the voxel oracle (each voxel takes the majority of its true labels): overall
     accuracy after count and after log-probability fusion (all views) <= the oracle's
  F3 fusion helps overall: log-probability fusion over all views raises overall per-point accuracy over the single
     view; the 2.5th percentile of the change over 1000 bootstrap resamples of 50-frame blocks is above 0
  F4 the car result is answerable as planned: the 95 % bootstrap interval (1000 resamples of car instances) of the
     change in car accuracy, single view to log-probability fusion, has a half-width <= 0.042
  F5 errors are correlated across views: the overall gain of count fusion (all views minus single view) is smaller
     than the gain of the same fusion applied to labels drawn independently from the measured single-view
     confusion matrix, conditioned on each point's true class
  G1 slamfoundry.semantic.components on the fused car voxels gives the same partition as scipy.ndimage.label with full
     26-connectivity on a dense grid of the same voxels
Smoke run (frames 600-639): the same code and checks, except that F3, F4 and F5 are statements about the full
stretch's sample, so in the smoke they only have to produce finite numbers (their values are printed).
Diagnostic, not a check, written before the first run: the share of each confusion that falls on LiDAR points
hidden from camera 2 (a point of the same frame in the same 3 x 3 pixel cell is nearer by more than 1 m).
Run: python chapters/30-semantic-maps/validate.py [--smoke]     (--smoke: frames 600-639)
"""
import hashlib
import os
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, SMOKE, Results, plt
from slamfoundry import datasets, maps, pose
from slamfoundry import semantic as se

R = Results(__file__)
FIRST, N = 600, (40 if SMOKE else 1000)
FRAMES = np.arange(FIRST, FIRST + N)
V = 0.2                       # voxel size (m)
KMAX = 30                     # views shown in the interactive figure
BLOCK = 5 if SMOKE else 50    # frames per bootstrap block
NBOOT = 1000
rng = np.random.default_rng(30)
EXTRA = Path(os.environ["SLAM_EXTRA"])
LAB = EXTRA / "semantickitti" / "sequences" / "00" / "labels"
CACHE = EXTRA / "ch30" / "probs"
CACHE.mkdir(parents=True, exist_ok=True)
if not LAB.exists():
    se.fetch_semantickitti("00", EXTRA / "semantickitti")

# ---- D2: model identity ----
import torch  # noqa: E402
ckpt = Path(torch.hub.get_dir()) / "checkpoints" / "deeplabv3_resnet101_coco-586e9e4e.pth"
seg = None
if not ckpt.exists():
    seg = se.Segmenter()
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
R.check("D2 network weights are torchvision's", sha.startswith("586e9e4e"), f"sha256 {sha[:16]}...")

# ---- per frame: points, labels, network probabilities ----
cal = datasets.kitti_calib("00")
P2, Tcv = cal["P2"], cal["T_cam0_velo"]
T_cam = datasets.kitti_poses("00")[FRAMES]
T_MV = maps.sensor_poses(T_cam, Tcv)            # Velodyne poses in the map frame (z up), frame 600 = origin
W, H = 1241, 376
obs = {k: [] for k in ("frame", "key", "prob", "true", "inst", "depth", "u", "v", "sk")}
bad_size, bad_id, n_pts = 0, set(), 0
t0 = time.time()
for f in FRAMES:
    X = datasets.kitti_velodyne(f)[:, :3]
    try:
        sem, inst = se.read_labels(LAB / f"{f:06d}.label", len(X))
    except ValueError:
        bad_size += 1
        continue
    bad_id |= set(np.unique(sem)) - set(se.SK_IDS)
    uv, idx = se.project(P2, Tcv, X, W, H)
    cf = CACHE / f"{f:06d}.npz"
    if cf.exists():
        z = np.load(cf)
        assert (z["idx"] == idx).all(), f"{cf}: cached points differ"
        p = z["prob"].astype(np.float32)
    else:
        seg = seg or se.Segmenter()
        img = np.round(datasets.kitti_image(f, cam=2) * 255).astype(np.uint8)
        p = seg(img)[:, uv[:, 1], uv[:, 0]].T                      # (M, K) at the projected pixels
        np.savez(cf, idx=idx, prob=p.astype(np.float16))
        p = p.astype(np.float16).astype(np.float32)                 # the same precision as a cached run
    Xm = pose.transform(T_MV[f - FIRST], X[idx])
    obs["frame"].append(np.full(len(idx), f - FIRST))
    obs["key"].append(maps.voxel_keys(Xm, V))
    obs["prob"].append(p)
    obs["true"].append(se.SK_TO_COURSE[sem[idx]])
    obs["inst"].append(inst[idx])
    obs["sk"].append(sem[idx])
    obs["depth"].append((X[idx] @ Tcv[:3, :3].T + Tcv[:3, 3])[:, 2])
    obs["u"].append(uv[:, 0]); obs["v"].append(uv[:, 1])
    n_pts += len(X)
print(f"read {N} frames in {time.time() - t0:.0f} s")
O = {k: np.concatenate(v) for k, v in obs.items()}
R.check("D1 label files", bad_size == 0 and not bad_id,
        f"{N - bad_size} of {N} scans with 4 bytes per point ({n_pts} points), unknown ids: {sorted(bad_id) or 'none'}")
R["frames"], R["first"], R["last"] = N, FIRST, FIRST + N - 1
R["plan_counts"] = "181 cars, 28 two-wheelers, 5 people and 3 other vehicles"   # the planning count in the docstring
R["obs"] = f"{len(O['true']) / 1e6:.1f}"
R["obs_per_frame"] = f"{len(O['true']) / N:.0f}"
R["scan_points"] = f"{n_pts / N:.0f}"

true, frame = O["true"], O["frame"]
scored = true >= 0
R["unscored_pct"] = f"{100 * (~scored).mean():.1f}"
prob = np.clip(O["prob"], 1e-6, None)
prob /= prob.sum(1, keepdims=True)
logp = np.log(prob)
single = prob.argmax(1)
C1 = se.confusion(true, single)
acc1 = se.class_accuracy(C1)
overall1 = np.trace(C1) / C1.sum()

# ---- D3: projection and labels agree ----
bg_wrong = 1 - acc1[0]
R.check("D3 labels land where the network sees them", acc1[1] >= 0.5 and bg_wrong <= 0.05,
        f"single-view car accuracy {acc1[1]:.3f}, background given another label {100 * bg_wrong:.2f} %")

# ---- voxels and fusion ----
ukeys, vox = np.unique(O["key"], return_inverse=True)
nv = len(ukeys)
counts = se.fuse_counts(vox, single, nv)
lab_count = counts.argmax(1)
L = se.fuse_logprob(vox, logp, nv)
lab_logp = L.argmax(1)
oracle = se.voxel_oracle(vox, true, nv)
Cc, Cl, Co = se.confusion(true, lab_count[vox]), se.confusion(true, lab_logp[vox]), se.confusion(true, oracle[vox])
acc_c, acc_l, acc_o = se.class_accuracy(Cc), se.class_accuracy(Cl), se.class_accuracy(Co)
ov = {n: np.trace(M) / M.sum() for n, M in [("single", C1), ("count", Cc), ("logp", Cl), ("oracle", Co)]}
R["voxels"] = nv
views_per_voxel = np.bincount(vox[np.unique(vox * N + frame, return_index=True)[1]], minlength=nv)
R["views_median"], R["views_p90"] = int(np.median(views_per_voxel)), int(np.percentile(views_per_voxel, 90))

# F1: counting is Bayes under a symmetric confusion model
post = se.symmetric_posterior(counts, overall1)
same = (post.argmax(1) == lab_count).all()
R.check("F1 counts equal the symmetric-confusion posterior", same,
        f"{(post.argmax(1) == lab_count).sum()} of {nv} voxels agree, a = {overall1:.4f}")

# F2: the voxel oracle bounds every per-voxel labelling
R.check("F2 fused accuracy <= voxel oracle", ov["count"] <= ov["oracle"] and ov["logp"] <= ov["oracle"],
        f"single {ov['single']:.4f}, count {ov['count']:.4f}, log-prob {ov['logp']:.4f}, oracle {ov['oracle']:.4f}")

# F3: block bootstrap of the overall change
blk = frame // BLOCK
nb = blk.max() + 1
ok1 = (single == true) & scored
okl = (lab_logp[vox] == true) & scored
n_b = np.bincount(blk, weights=scored, minlength=nb)
c1_b = np.bincount(blk, weights=ok1, minlength=nb)
cl_b = np.bincount(blk, weights=okl, minlength=nb)
boot = []
for _ in range(NBOOT):
    s = rng.integers(0, nb, nb)
    boot.append(cl_b[s].sum() / n_b[s].sum() - c1_b[s].sum() / n_b[s].sum())
lo3, hi3 = np.percentile(boot, [2.5, 97.5])
d3 = ov["logp"] - ov["single"]
R.check("F3 fusion raises overall accuracy", np.isfinite(lo3) if SMOKE else lo3 > 0,
        f"change {100 * d3:+.2f} points, 95 % block bootstrap [{100 * lo3:+.2f}, {100 * hi3:+.2f}], {nb} blocks")

# F4: car, instance bootstrap
car = true == 1
ci, cinv = np.unique(O["inst"][car], return_inverse=True)
n_i = np.bincount(cinv)
c1_i = np.bincount(cinv, weights=ok1[car])
cl_i = np.bincount(cinv, weights=okl[car])
boot4 = []
for _ in range(NBOOT):
    s = rng.integers(0, len(ci), len(ci))
    boot4.append(cl_i[s].sum() / n_i[s].sum() - c1_i[s].sum() / n_i[s].sum())
lo4, hi4 = np.percentile(boot4, [2.5, 97.5])
R.check("F4 car change resolved to the planned MDE", np.isfinite(hi4 - lo4) if SMOKE else (hi4 - lo4) / 2 <= 0.042,
        f"car {acc1[1]:.3f} -> {acc_l[1]:.3f}, change 95 % [{lo4:+.3f}, {hi4:+.3f}] over {len(ci)} instances")
R["car_instances"] = len(ci)
R["car_ci"] = f"{100 * lo4:+.1f} to {100 * hi4:+.1f}"
R["all_ci"] = f"{100 * lo3:+.2f} to {100 * hi3:+.2f}"

# ---- the map itself, voxel by voxel (post hoc, 2026-12-22; values, not checks) ----
# Everything above scores point observations, so a voxel seen by 200 points counts 200 times. A planner reads voxels: here
# each voxel counts once, and its true label is the majority of its scored points' labels (the voxel oracle).
nobs = np.bincount(vox, minlength=nv)
has = np.bincount(vox[scored], minlength=nv) > 0
R["vx_scored"] = int(has.sum())
R["vx_acc_count"], R["vx_acc_logp"] = (f"{100 * (x == oracle)[has].mean():.1f}" for x in (lab_count, lab_logp))
R["vx_acc_allbg"] = f"{100 * (oracle[has] == 0).mean():.1f}"          # the constant map: every voxel background
for name, given, tr in [("pt_single", single[scored], true[scored]), ("pt_logp", lab_logp[vox][scored], true[scored]),
                        ("vx_count", lab_count[has], oracle[has]), ("vx_logp", lab_logp[has], oracle[has]),
                        ("vx5_logp", lab_logp[has & (nobs >= 5)], oracle[has & (nobs >= 5)])]:
    R[f"{name}_car_prec"] = f"{100 * (tr[given == 1] == 1).mean():.1f}"
    R[f"{name}_car_rec"] = f"{100 * (given[tr == 1] == 1).mean():.1f}"
R["vx_car_n"], R["vx_car_true_n"] = int((lab_logp[has] == 1).sum()), int((oracle[has] == 1).sum())


def confidence(beta):
    """Largest class probability per voxel when the summed log-probabilities are multiplied by beta (n_vox,)."""
    q = L * np.broadcast_to(beta, nv)[:, None]
    q = np.exp(q - q.max(1, keepdims=True))
    return q.max(1) / q.sum(1)


EDGES = np.array([0, 0.5, 0.7, 0.9, 0.99, 0.999, 1.0 + 1e-9])


def calibration(conf, ok):
    """Per bin of EDGES: count, mean confidence, share right; and the count-weighted mean |confidence - share right|."""
    b = np.digitize(conf, EDGES) - 1
    n = np.bincount(b, minlength=len(EDGES) - 1)
    c, a = (np.bincount(b, weights=x, minlength=len(n)) / np.maximum(n, 1) for x in (conf, ok.astype(float)))
    return n, c, a, float((n * np.abs(c - a)).sum() / n.sum())


# the same confidences, scored once per point and once per voxel; 1/n: the geometric mean of the views' probabilities
right = lab_logp == oracle
once, mean_ = confidence(1.0), confidence(1.0 / np.maximum(nobs, 1))
CAL = {"pt_single": calibration(prob.max(1)[scored], (single == true)[scored]),
       "pt_sum": calibration(once[vox][scored], (lab_logp[vox] == true)[scored]),
       "vx_sum": calibration(once[has], right[has]), "vx_mean": calibration(mean_[has], right[has]),
       "vx5_sum": calibration(once[has & (nobs >= 5)], right[has & (nobs >= 5)]),
       "vx5_mean": calibration(mean_[has & (nobs >= 5)], right[has & (nobs >= 5)])}
for name, (n, c, a_, ece) in CAL.items():
    R[f"cal_{name}_ece"] = f"{100 * ece:.1f}"
    for b in (3, 4, 5):                                                  # 0.9 to 0.99, 0.99 to 0.999, above 0.999
        R[f"cal_{name}_b{b}_n"], R[f"cal_{name}_b{b}_conf"] = int(n[b]), f"{100 * c[b]:.2f}"
        R[f"cal_{name}_b{b}_acc"] = f"{100 * a_[b]:.1f}" if n[b] else "n/a"
    print(f"calibration {name:<10} ECE {100 * ece:.1f} %", [(int(x), round(y, 4), round(z, 4)) for x, y, z in zip(n, c, a_)])
print({k: v for k, v in R.values.items() if k.startswith(("vx", "pt_")) and "ece" not in k})

# ---- views: the first k views of every voxel ----
rank = se.view_rank(vox, frame)
C1n = C1 / np.maximum(C1.sum(1, keepdims=True), 1)     # a class absent from the frames has an all-zero row
cum = np.cumsum(C1n, 1)
u = rng.random(len(true))
sim = single.copy()
sim[scored] = (u[scored, None] > cum[true[scored]]).sum(1)      # labels with independent errors, same confusion
sim = np.minimum(sim, se.K - 1)
# post hoc (2026-12-17, after the first full run): the draws above are independent per point, so points of one voxel
# seen in the same frame disagree more than real pixels of one image can. This second simulation draws one random
# number per voxel and frame, shared by its points: errors independent across views only.
_, vf = np.unique(np.asarray(vox, np.int64) * N + frame, return_inverse=True)
uv_ = rng.random(vf.max() + 1)[vf]
simv = single.copy()
simv[scored] = np.minimum((uv_[scored, None] > cum[true[scored]]).sum(1), se.K - 1)
curves = {"count": [], "logp": [], "indep": [], "indepv": []}
ks = list(range(1, KMAX + 1))
for k in ks + [10 ** 6]:
    m = rank < k
    for name, lab in [("count", se.fuse_counts(vox[m], single[m], nv).argmax(1)),
                      ("logp", se.fuse_logprob(vox[m], logp[m], nv).argmax(1)),
                      ("indep", se.fuse_counts(vox[m], sim[m], nv).argmax(1)),
                      ("indepv", se.fuse_counts(vox[m], simv[m], nv).argmax(1))]:
        M = se.confusion(true, lab[vox])
        curves[name].append(np.r_[se.class_accuracy(M), np.trace(M) / M.sum()])
cur = {k: np.array(v) for k, v in curves.items()}            # (KMAX + 1, K + 1): classes then overall
Cs = se.confusion(true, sim)
acc_s = np.trace(Cs) / Cs.sum()
gain_meas = cur["count"][-1, -1] - ov["single"]
gain_ind = cur["indep"][-1, -1] - acc_s
R.check("F5 errors are correlated across views", np.isfinite(gain_meas - gain_ind) if SMOKE else gain_meas < gain_ind,
        f"count-fusion gain {100 * gain_meas:+.2f} points measured, {100 * gain_ind:+.2f} with independent errors")

# ---- numbers for the text ----
for i, c in enumerate(se.CLASSES):
    key = c.replace("-", "_")
    n_c = C1[i].sum()
    R[f"n_{key}"] = int(n_c)
    R[f"pts_{key}_pct"] = f"{100 * n_c / C1.sum():.2f}"
    for name, a in [("single", acc1), ("count", acc_c), ("logp", acc_l), ("oracle", acc_o)]:
        R[f"acc_{name}_{key}"] = f"{100 * a[i]:.1f}" if n_c else "n/a"
    R[f"iou_single_{key}"] = f"{100 * se.class_iou(C1)[i]:.1f}"
    R[f"iou_logp_{key}"] = f"{100 * se.class_iou(Cl)[i]:.1f}"
    R[f"acc_indep_{key}"] = f"{100 * cur['indep'][-1, i]:.1f}"
    R[f"acc_indepv_{key}"] = f"{100 * cur['indepv'][-1, i]:.1f}"
for name in ov:
    R[f"overall_{name}"] = f"{100 * ov[name]:.2f}"
R["overall_indep"] = f"{100 * cur['indep'][-1, -1]:.2f}"
R["overall_indepv"] = f"{100 * cur['indepv'][-1, -1]:.2f}"
Csv = se.confusion(true, simv)
R["gain_indepv"] = f"{100 * (cur['indepv'][-1, -1] - np.trace(Csv) / Csv.sum()):+.2f}"
R["overall_indep_single"] = f"{100 * acc_s:.2f}"
R["gain_meas"], R["gain_indep"] = f"{100 * gain_meas:+.2f}", f"{100 * gain_ind:+.2f}"
R["gain_logp"] = f"{100 * d3:+.2f}"
R["a_single"] = f"{overall1:.4f}"
for i in range(se.K):
    for j in range(se.K):
        R[f"conf1_{i}{j}"] = f"{100 * C1[i, j] / max(C1[i].sum(), 1):.1f}"
        R[f"confl_{i}{j}"] = f"{100 * Cl[i, j] / max(Cl[i].sum(), 1):.1f}"

# ---- interactive figure data ----
def pct(a):
    """Percent, rounded, with NaN (a class absent from the frames) as null so the browser can parse the JSON."""
    a = np.round(100 * np.asarray(a, float), 2)
    return np.where(np.isnan(a), None, a).tolist()


R.data("views", {"classes": se.CLASSES + ["all points"], "k": ks,
                 "count": pct(cur["count"][:-1]), "logp": pct(cur["logp"][:-1]), "indep": pct(cur["indep"][:-1]), "indepv": pct(cur["indepv"][:-1]),
                 "single": pct(np.r_[acc1, ov["single"]]), "oracle": pct(np.r_[acc_o, ov["oracle"]]),
                 "n": [int(C1[i].sum()) for i in range(se.K)] + [int(C1.sum())]})

# ---- G1 and the scene graph ----
car_keys = ukeys[lab_logp == 1]
lab_mine = se.components(car_keys)
from scipy import ndimage  # noqa: E402
ijk = maps.unpack(car_keys)
ijk0 = ijk - ijk.min(0)
grid = np.zeros(ijk0.max(0) + 1, bool)
grid[tuple(ijk0.T)] = True
lab_nd, n_nd = ndimage.label(grid, structure=np.ones((3, 3, 3)))
a = lab_nd[tuple(ijk0.T)]
pairs = np.unique(np.stack([lab_mine, a], 1), axis=0)
R.check("G1 components equal scipy.ndimage.label", len(pairs) == n_nd == len(np.unique(lab_mine)),
        f"{len(np.unique(lab_mine))} components, ndimage {n_nd}, distinct pairs {len(pairs)}")

traj = T_MV[:, :3, 3]
G = se.scene_graph(car_keys, V, traj)
n_obj = len(G["objects"])
# ground truth objects: SemanticKITTI car instances, each voxel given the majority instance of its car points
gt_car = (true == 1)
gk, ginv = np.unique(np.stack([vox[gt_car], O["inst"][gt_car]], 1), axis=0, return_inverse=True)
gcount = np.bincount(ginv)
order = np.lexsort((-gcount, gk[:, 0]))
first_of_vox = order[np.r_[True, gk[order][1:, 0] != gk[order][:-1, 0]]]
vox_inst = dict(zip(gk[first_of_vox, 0], gk[first_of_vox, 1]))
inst_of_key = np.array([vox_inst.get(v_, -1) for v_ in np.searchsorted(ukeys, car_keys)])
cl = G["voxel_label"]
kept = np.isin(cl, G["object_label"])
gt_ids, gt_size = np.unique([vox_inst[v_] for v_ in vox_inst], return_counts=True)
gt_ids = gt_ids[gt_size >= 10]
matched = merged = split = 0
best_of = {}
for g in gt_ids:
    in_g = inst_of_key == g
    tot_g = sum(1 for v_ in vox_inst if vox_inst[v_] == g)
    cs, nc = np.unique(cl[in_g & kept], return_counts=True)
    if len(cs) == 0:
        continue
    b = cs[nc.argmax()]
    best_of[g] = b
    iou = nc.max() / (tot_g + (cl == b).sum() - nc.max())
    matched += iou >= 0.5
    split += (nc >= 0.2 * tot_g).sum() >= 2
bs, bn = np.unique(list(best_of.values()), return_counts=True)
merged = int((bn >= 2).sum())
R["sg_objects"], R["sg_places"] = n_obj, len(G["places"])
R["sg_obj_place_edges"] = len(G["object_place_edges"])
R["sg_gt_cars"], R["sg_matched"] = len(gt_ids), int(matched)
R["sg_merged_clusters"], R["sg_split"] = merged, int(split)
R["sg_merged_instances"] = int(bn[bn >= 2].sum())
R["sg_missed"] = int(len(gt_ids) - len(best_of))
on_gt = np.array([(inst_of_key[cl == i] >= 0).mean() for i in G["object_label"]])
R["sg_correct"] = int((on_gt >= 0.5).sum())            # object nodes whose voxels are mostly SemanticKITTI car
R["sg_car_voxels"] = len(car_keys)
R["path_m"] = f"{np.linalg.norm(np.diff(traj, axis=0), axis=1).sum():.0f}"

# ---- the failure: where single-view labels go wrong ----
# Diagnostic (see the docstring): a LiDAR point hidden from camera 2 behind a nearer object takes that object's label.
order = np.lexsort((O["depth"], O["u"] // 3, O["v"] // 3, frame))
cell = (frame * 1000 + O["v"] // 3) * 1000 + O["u"] // 3
cs_ = cell[order]
start = np.r_[True, cs_[1:] != cs_[:-1]]
mind = np.maximum.accumulate(np.where(start, np.arange(len(cs_)), 0))
hidden = np.zeros(len(true), bool)
hidden[order] = O["depth"][order] > O["depth"][order][mind] + 1.0
for name, m in [("bg_as_car", (true == 0) & (single == 1)), ("bg_ok", (true == 0) & (single == 0)),
                ("car_as_bg", (true == 1) & (single == 0)), ("car_ok", (true == 1) & (single == 1))]:
    R[f"hidden_{name}_pct"] = f"{100 * hidden[m].mean():.1f}" if m.any() else "n/a"
R["hidden_all_pct"] = f"{100 * hidden[scored].mean():.1f}"
# how much of the single-view background-as-car error is on hidden points, and what fusion leaves of it
m_bc = (true == 0) & (single == 1)
R["bg_as_car_n"] = int(m_bc.sum())
R["bg_as_car_fixed_pct"] = f"{100 * (lab_logp[vox][m_bc] == 0).mean():.1f}" if m_bc.any() else "n/a"
tw = true == 3
R["tw_as_person_pct"] = f"{100 * ((single == 4) & tw).sum() / max(tw.sum(), 1):.1f}"
R["tw_as_bg_pct"] = f"{100 * ((single == 0) & tw).sum() / max(tw.sum(), 1):.1f}"
rider = np.isin(O["sk"], [31, 32, 253, 255])
R["tw_rider_pts"] = int(rider.sum())
R["tw_parked_pts"] = int((np.isin(O["sk"], [11, 15]) & tw).sum())
R["tw_parked_ok_single"] = f"{100 * ((single == 3) & np.isin(O['sk'], [11, 15])).sum() / max((np.isin(O['sk'], [11, 15])).sum(), 1):.1f}"
R["tw_parked_ok_logp"] = f"{100 * ((lab_logp[vox] == 3) & np.isin(O['sk'], [11, 15])).sum() / max((np.isin(O['sk'], [11, 15])).sum(), 1):.1f}"

# ---- post hoc diagnostics, written on 2026-12-17 after the first full run (values, not checks) ----
# The views curves start below the single-view line, the car->background error barely moves with fusion, and fusion
# lowers two-wheeler and person accuracy. These record the tests run to find out why.
depth = O["depth"]
bins = [0, 10, 20, 30, 50, 1e9]
db = np.digitize(depth, bins) - 1
for b in range(len(bins) - 1):
    mc = car & (db == b)
    mb = (true == 0) & (db == b)
    R[f"rng{b}_car_pct_pts"] = f"{100 * mc.sum() / car.sum():.1f}"
    R[f"rng{b}_car_acc_single"] = f"{100 * (single[mc] == 1).mean():.1f}" if mc.any() else "n/a"
    R[f"rng{b}_car_acc_logp"] = f"{100 * (lab_logp[vox][mc] == 1).mean():.1f}" if mc.any() else "n/a"
    R[f"rng{b}_bg_as_car"] = f"{100 * (single[mb] == 1).mean():.1f}" if mb.any() else "n/a"
r0 = rank == 0
first_depth = np.bincount(vox[r0], weights=depth[r0], minlength=nv) / np.maximum(np.bincount(vox[r0], minlength=nv), 1)
R["depth_first_view_median"] = f"{np.median(first_depth[vox[scored]]):.1f}"
R["depth_all_median"] = f"{np.median(depth[scored]):.1f}"
m2 = rank < 2
c2 = se.fuse_counts(vox[m2], single[m2], nv)
R["ties_k2_pct"] = f"{100 * ((c2.max(1)[vox] * 2 == c2.sum(1)[vox]) & (c2.sum(1)[vox] > 0) & (c2.max(1)[vox] < c2.sum(1)[vox]))[scored].mean():.1f}"
tw_person = (single == 4) & tw
R["tw_person_on_rider_pct"] = f"{100 * (tw_person & rider).sum() / max(tw_person.sum(), 1):.1f}"
R["rider_as_person_pct"] = f"{100 * ((single == 4) & rider).sum() / max(rider.sum(), 1):.1f}"
R["rider_as_tw_pct"] = f"{100 * ((single == 3) & rider).sum() / max(rider.sum(), 1):.1f}"
R["rider_as_person_logp_pct"] = f"{100 * ((lab_logp[vox] == 4) & rider).sum() / max(rider.sum(), 1):.1f}"
ov_ids, ov_n = np.unique(O["sk"][true == 2], return_counts=True)
R["ov_ids"] = ", ".join(f"{i} ({n})" for i, n in zip(ov_ids, ov_n))
R["ov_instances"] = len(np.unique(O["inst"][true == 2]))
R["person_instances"] = len(np.unique(O["inst"][true == 4]))
R["tw_instances"] = len(np.unique(np.stack([O["sk"][tw], O["inst"][tw]], 1), axis=0))
size_obj = np.array([(cl == i).sum() for i in G["object_label"]])
good = on_gt >= 0.5
R["sg_spurious"] = int((~good).sum())
R["sg_size_good_med"], R["sg_size_bad_med"] = int(np.median(size_obj[good])), int(np.median(size_obj[~good]))
vfirst = first_depth[np.searchsorted(ukeys, car_keys)]
fd_obj = np.array([np.median(vfirst[cl == i]) for i in G["object_label"]])
R["sg_firstdepth_good_med"] = f"{np.median(fd_obj[good]):.0f}"
R["sg_firstdepth_bad_med"] = f"{np.median(fd_obj[~good]):.0f}"
nviews_vox = views_per_voxel[np.searchsorted(ukeys, car_keys)]
nv_obj = np.array([np.median(nviews_vox[cl == i]) for i in G["object_label"]])
R["sg_views_good_med"], R["sg_views_bad_med"] = f"{np.median(nv_obj[good]):.0f}", f"{np.median(nv_obj[~good]):.0f}"
# Added after the second full run: the range table had no scored point beyond 50 m, and more object nodes lie on cars
# than there are car instances of 10 or more voxels.
far = depth > 50
R["far_pts_pct"] = f"{100 * far.mean():.1f}"
R["far_scored_pct"] = f"{100 * scored[far].mean():.2f}"
dom = np.array([np.bincount(inst_of_key[cl == i][inst_of_key[cl == i] >= 0]).argmax() for i in G["object_label"][good]])
R["sg_good_instances"] = len(np.unique(dom))
R["sg_good_on_small"] = int((~np.isin(dom, gt_ids)).sum())     # good nodes whose main instance has < 10 voxels

# ---- exercise data: the first 200 frames of the stretch ----
ex = frame < 200
ek, evox = np.unique(O["key"][ex], return_inverse=True)
if not SMOKE:
    np.savez_compressed(EXTRA / "ch30" / "exercise.npz", vox=evox.astype(np.int32), frame=frame[ex].astype(np.int16),
                        prob=O["prob"][ex].astype(np.float16), true=true[ex].astype(np.int8))
    pe = np.clip(O["prob"][ex], 1e-6, None)
    pe /= pe.sum(1, keepdims=True)
    se1 = pe.argmax(1)
    Le = se.fuse_logprob(evox, np.log(pe), len(ek)).argmax(1)[evox]
    Ce = se.fuse_counts(evox, se1, len(ek)).argmax(1)[evox]
    for name, lab in [("single", se1), ("count", Ce), ("logp", Le)]:
        M = se.confusion(true[ex], lab)
        R[f"ex_{name}_all"] = f"{100 * np.trace(M) / M.sum():.3f}"
        R[f"ex_{name}_car"] = f"{100 * se.class_accuracy(M)[1]:.3f}"

# ---- figures ----
names = ["background", "car", "other\nvehicle", "two-\nwheeler", "person"]

# 1. one frame: network labels and SemanticKITTI labels on the projected points
fs = 0 if SMOKE else 400
img = datasets.kitti_image(FIRST + fs, cam=2)
m = frame == fs
cols = np.array(["#bbbbbb", C[0], C[3], C[1], C[2]])
f, ax = plt.subplots(2, 1, figsize=(10, 6.4))
for a, lab, title in [(ax[0], single[m], "network label at each projected point (one view)"),
                      (ax[1], np.where(true[m] < 0, 0, true[m]), "SemanticKITTI label of the same points")]:
    a.imshow(img)
    a.scatter(O["u"][m], O["v"][m], c=cols[lab], s=1.2, lw=0)
    a.set_title(title)
    a.set_axis_off()
for i, n in enumerate(se.CLASSES):
    ax[1].scatter([], [], c=cols[i], s=20, label=n)
ax[1].legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.18))
R.fig(f, "frame-labels")
R["fig_frame"] = FIRST + fs

# 2. accuracy against the number of fused views (static version of the interactive figure)
# as errors on one logarithmic axis, so that the three classes can be compared
f, axs = plt.subplots(1, 3, figsize=(9.5, 4.0), sharey=True, layout="constrained")
for a, i in zip(axs, [0, 1, 3]):
    a.axhline(100 * (1 - acc1[i]), color="#888888", lw=1.4, label="single view, no fusion")
    a.semilogy(ks, 100 * (1 - cur["count"][:-1, i]), color=C[1], ls="--", label="count fusion")
    a.semilogy(ks, 100 * (1 - cur["logp"][:-1, i]), color=C[0], label="log-probability fusion")
    a.semilogy(ks, 100 * (1 - cur["indepv"][:-1, i]), color=C[2], ls="-.", label="counts, errors independent per view (simulated)")
    a.semilogy(ks, 100 * (1 - cur["indep"][:-1, i]), color=REF, ls=":", label="counts, errors independent per point (simulated)")
    a.set_title(se.CLASSES[i])
    a.set_xlabel("views fused per voxel")
axs[0].set_ylabel("points with a wrong label (%)")
axs[0].set_ylim(0.1, 100); axs[0].set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
f.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
R.fig(f, "views")

# 3. confusion matrices, single view and fused
f, axs = plt.subplots(1, 2, figsize=(9.5, 3.9))
for a, M, title in [(axs[0], C1, "single view"), (axs[1], Cl, "log-probability fusion, all views")]:
    Mn = 100 * M / np.maximum(M.sum(1, keepdims=True), 1)
    a.imshow(Mn, cmap="Blues", vmin=0, vmax=100)
    for i in range(se.K):
        for j in range(se.K):
            a.text(j, i, f"{Mn[i, j]:.1f}", ha="center", va="center", fontsize=8,
                   color="white" if Mn[i, j] > 60 else REF)
    a.set_xticks(range(se.K), names, fontsize=8)
    a.set_yticks(range(se.K), names, fontsize=8)
    a.set_xlabel("label given")
    a.set_title(title)
    a.grid(False)
axs[0].set_ylabel("SemanticKITTI label")
R.fig(f, "confusion")

# 4. scene graph, top view of one street
f, axs = plt.subplots(2, 1, figsize=(9, 8.4), layout="constrained")
cen = (maps.unpack(car_keys) + 0.5) * V
gtv = inst_of_key >= 0
pl, ob = G["places"], G["objects"]
for ax, box in zip(axs, ((-150, -95, -8, 19), (-95, -40, -8, 19))):       # one street, cut in two
    inb = (cen[:, 0] > box[0]) & (cen[:, 0] < box[1]) & (cen[:, 1] > box[2]) & (cen[:, 1] < box[3])
    ax.scatter(cen[inb & gtv, 0], cen[inb & gtv, 1], s=4, c="#9ecae9", lw=0, label="car voxel on a SemanticKITTI car")
    ax.scatter(cen[inb & ~gtv, 0], cen[inb & ~gtv, 1], s=4, c="#bbbbbb", lw=0, label="car voxel elsewhere")
    ax.plot(traj[:, 0], traj[:, 1], color=REF, lw=1)
    for i, j in G["object_place_edges"]:
        ax.plot([ob[i, 0], pl[j, 0]], [ob[i, 1], pl[j, 1]], color="#777777", lw=0.7)
    ax.plot(pl[:, 0], pl[:, 1], "s", ms=8, color=REF, label="place, every 10 m of path")
    ax.plot(ob[good, 0], ob[good, 1], "o", ms=7, color=C[0], label="object, mostly on a real car")
    ax.plot(ob[~good, 0], ob[~good, 1], "o", ms=7, mfc="white", mec=C[1], mew=1.8, label="object, mostly not")
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3])
    ax.set_aspect("equal"); ax.set_ylabel("y (m)")
ax.set_xlabel("x (m)")
leg = f.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3)
for h in leg.legend_handles[:2]:                              # the two voxel colours, large enough to tell apart
    h.set_sizes([40])
R.fig(f, "scene-graph")
# 5. reliability of the fused confidence, one voxel one vote
f, a = plt.subplots(figsize=(5.6, 4))
lg = lambda x: -np.log10(np.maximum(1 - np.asarray(x), 1e-5))           # 0.9 -> 1, 0.99 -> 2, 0.999 -> 3
a.plot([0, 4], [0, 4], color=REF, lw=1, label="calibrated")
for name, col, ls, mk, lab in (("vx_sum", C[1], "-", "o", "summed log-probabilities, per voxel"),
                               ("vx5_sum", C[3], ":", "v", "the same, 5 or more observations"),
                               ("vx_mean", C[0], "--", "s", "mean log-probability, per voxel"),
                               ("pt_sum", C[2], "-.", "^", "summed, weighted by points")):
    n, c, a_, _ = CAL[name]
    k_ = n >= 100
    a.plot(np.minimum(lg(c[k_]), 4), np.minimum(lg(a_[k_]), 4), color=col, ls=ls, marker=mk, label=lab)
tk = [0, 1, 2, 3, 4]
a.set_xticks(tk, ["0", "0.9", "0.99", "0.999", "0.9999"]); a.set_yticks(tk, ["0", "0.9", "0.99", "0.999", "0.9999"])
a.set_xlabel("confidence the map states"); a.set_ylabel("share of labels that are right")
a.legend(fontsize=8, loc="upper left")
R.fig(f, "reliability")
R.write()
