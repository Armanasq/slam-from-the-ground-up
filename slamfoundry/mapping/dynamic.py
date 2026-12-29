"""Dynamic scenes (chapter 29): a reader for the TUM RGB-D benchmark, RGB-D odometry built from chapter 10's tracker,
rejection of moving points by motion consistency or by person masks, and two-session change detection on occupancy maps.

Conventions are chapter 10's (slamfoundry.vo): poses are stored as T_WC, PnP works on T_CW, camera x right, y down, z
forward, pixels (u, v) = (column, row). Depth images are in metres after dividing by DEPTH_SCALE. The TUM ground truth
is the pose of the RGB optical frame in the motion-capture frame (Sturm et al. 2012, pdf p. 6), so it is T_WC as read.
Nothing here reads ground truth except the reader itself.

ponytail: the TUM reader belongs in slamfoundry.datasets; it lives here because chapters may not edit existing modules.
"""
import os
from pathlib import Path
import numpy as np
from ..core._lazy import module as _lazy_module
cv2 = _lazy_module("cv2")             # optional dependency: imported at first use
from scipy.stats import chi2 as _chi2
from ..frontend import vo
from . import maps
from ..core.pose import inv_T, quat_to_R
from ..core.types import one_of

# TUM file formats page, "Intrinsic Camera Calibration of the Kinect": Freiburg 3 RGB, images already undistorted
K_FR3 = np.array([[535.4, 0.0, 320.1], [0.0, 539.2, 247.6], [0.0, 0.0, 1.0]])
DEPTH_SCALE = 5000.0             # Sturm et al. 2012, pdf p. 4: depth PNGs hold metres times 5000; 0 is no data
DEPTH_C = 0.0028                 # sigma_z = DEPTH_C z^2: Sturm et al. pdf p. 5 give about 1 cm at 2 m and 5 cm at 4 m,
                                 # c = 0.0025 and 0.0031; 0.0028 is their geometric mean


# ---------------------------------------------------------------- reading the TUM RGB-D benchmark

def tum_dir(seq):
    """$SLAM_EXTRA/tum/rgbd_dataset_freiburg3_<seq>/rgbd_dataset_freiburg3_<seq>, as the .tgz extracts."""
    root = os.environ.get("SLAM_EXTRA")
    if not root:
        raise RuntimeError("set SLAM_EXTRA to the folder of the extra datasets")
    name = f"rgbd_dataset_freiburg3_{seq}"
    return Path(root) / "tum" / name / name


def tum_list(path):
    """A TUM text file: '#' lines are comments, the first column a time in seconds. Returns times (N,) and the other
    columns as a list of string lists."""
    rows = [l.replace(",", " ").split() for l in Path(path).read_text().splitlines() if l.strip() and l[0] != "#"]
    return np.array([float(r[0]) for r in rows]), [r[1:] for r in rows]


def tum_associate(t1, t2, max_dt=0.02, offset=0.0):
    """associate.py's rule from the TUM benchmark tools: every pair with |t1 - (t2 + offset)| < max_dt is a candidate;
    candidates are taken greedily from the smallest difference, each time used once. Returns index arrays (i1, i2)
    sorted by t1. Differs from slamfoundry.eval.associate, which pairs each estimate with its nearest reference."""
    t1, t2 = np.asarray(t1), np.asarray(t2) + offset
    j = np.searchsorted(t2, t1)
    cand = []
    for k in range(-3, 4):                       # at 30 Hz and max_dt 0.02 s only neighbours can pair
        jj = np.clip(j + k, 0, len(t2) - 1)
        d = np.abs(t1 - t2[jj])
        ok = d < max_dt
        cand.append(np.c_[d[ok], np.flatnonzero(ok), jj[ok]])
    cand = np.unique(np.concatenate(cand), axis=0)            # sorted by difference, duplicates removed
    used1, used2, out = set(), set(), []
    for d, a, b in cand:
        if a not in used1 and b not in used2:
            used1.add(a); used2.add(b); out.append((int(a), int(b)))
    out = np.array(sorted(out), int).reshape(-1, 2)
    return out[:, 0], out[:, 1]


def tum_poses(rows):
    """Rows 'tx ty tz qx qy qz qw' (TUM order, scalar last) to T_WC (N, 4, 4)."""
    a = np.array(rows, float)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, 3] = a[:, :3]
    T[:, :3, :3] = [quat_to_R(q[[3, 0, 1, 2]]) for q in a[:, 3:7]]
    return T


def tum_sequence(seq, max_dt=0.02):
    """The frames of a fr3 sequence: colour images paired with depth images by tum_associate, and the ground truth.
    Returns a dict with t (colour times), rgb and depth (file paths), t_gt and T_gt (T_WC of the colour camera's
    optical centre in the motion-capture frame, from groundtruth.txt). Checks that every listed file exists."""
    d = tum_dir(seq)
    tr, fr = tum_list(d / "rgb.txt")
    td, fd = tum_list(d / "depth.txt")
    tg, g = tum_list(d / "groundtruth.txt")
    i, j = tum_associate(tr, td, max_dt)
    rgb, dep = [d / fr[k][0] for k in i], [d / fd[k][0] for k in j]
    missing = [p for p in rgb + dep if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed files missing, first {missing[0]}")
    return {"t": tr[i], "t_depth": td[j], "rgb": rgb, "depth": dep, "t_gt": tg, "T_gt": tum_poses(g),
            "n_rgb": len(tr), "n_depth": len(td), "dir": d, "seq": seq}


def tum_frame(S, k):
    """Frame k of tum_sequence S: grey image (uint8), colour image (H, W, 3 uint8, RGB) and depth in metres (0 = none)."""
    bgr = cv2.imread(str(S["rgb"][k]), cv2.IMREAD_COLOR)
    dep = cv2.imread(str(S["depth"][k]), cv2.IMREAD_UNCHANGED)
    if dep.dtype != np.uint16:
        raise ValueError(f"{S['depth'][k]}: depth is stored as uint16, not {dep.dtype}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), bgr[:, :, ::-1], dep.astype(np.float32) / DEPTH_SCALE


def depth_at(depth, pts, z_min=0.1, z_max=4.0):
    """Depth (m) at keypoints (N, 2), nearest pixel; NaN where there is no reading or it lies outside [z_min, z_max].
    Sturm et al. give the depth noise as about 1 cm at 2 m and 5 cm at 4 m (pdf p. 5), hence the 4 m cap."""
    u = np.clip(np.rint(pts[:, 0]).astype(int), 0, depth.shape[1] - 1)
    v = np.clip(np.rint(pts[:, 1]).astype(int), 0, depth.shape[0] - 1)
    z = depth[v, u].astype(float)
    z[(z < z_min) | (z > z_max)] = np.nan
    return z


def at(mask, pts):
    """Value of a boolean image at keypoints (N, 2), nearest pixel."""
    u = np.clip(np.rint(pts[:, 0]).astype(int), 0, mask.shape[1] - 1)
    v = np.clip(np.rint(pts[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[v, u]


# ---------------------------------------------------------------- the motion-consistency test

def chi2_threshold(alpha, dof=2):
    """The value a chi-square variable with dof degrees of freedom exceeds with probability alpha. For dof = 2 the
    tail is exp(-x/2), so the threshold is -2 ln(alpha): 5.99 at 0.05, 9.21 at 0.01. # eq-dyn-chi2"""
    return float(_chi2.isf(alpha, dof))


def mc_residual(u0, z0, u1, T10, K):
    """eq-dyn-pred: pixel u0 (N, 2) of frame 0 at depth z0 (N,) moved by the ego-motion T10 (frame 0 into frame 1,
    X1 = R X0 + t) and projected into frame 1. Returns the residual u1 - u_pred (N, 2) and d u_pred / d z0 (N, 2),
    the direction a depth error moves the prediction."""
    x0 = np.c_[(u0 - K[:2, 2]) / np.diag(K)[:2], np.ones(len(u0))]           # normalised rays, z = 1
    R, t = T10[:3, :3], T10[:3, 3]
    Rx = x0 @ R.T
    X1 = z0[:, None] * Rx + t
    f = np.diag(K)[:2]
    pred = X1[:, :2] / X1[:, 2:] * f + K[:2, 2]
    # d pred / d z0 = d pi / d X1 . R x0, with d pi / d X1 = f / z (1, 0, -x/z; 0, 1, -y/z)
    dz = f * (Rx[:, :2] - X1[:, :2] / X1[:, 2:] * Rx[:, 2:]) / X1[:, 2:]
    return u1 - pred, dz


def mc_test(u0, z0, s0, u1, s1, T10, K, alpha=0.01):
    """eq-dyn-d2: the squared Mahalanobis norm of the motion-consistency residual under the static hypothesis,
    Sigma = (s0^2 + s1^2) I + sigma_z^2 j j^T with s the keypoint's pixel sigma (1.2^level for ORB), sigma_z =
    DEPTH_C z0^2 and j = d u_pred / d z0. Returns d2 (N,) and the mask of points consistent with the ego-motion
    (d2 <= chi2_threshold(alpha, 2))."""
    r, j = mc_residual(u0, z0, u1, T10, K)
    a = s0 ** 2 + s1 ** 2
    sz2 = (DEPTH_C * z0 ** 2) ** 2
    S = a[:, None, None] * np.eye(2) + sz2[:, None, None] * j[:, :, None] * j[:, None, :]
    d2 = np.einsum("ni,nij,nj->n", r, np.linalg.inv(S), r)
    return d2, d2 <= chi2_threshold(alpha, 2)


def epipolar_test(u0, s0, u1, s1, T10, K, alpha=0.01):
    """The monocular alternative (DS-SLAM's check, Yu et al. 2018, eq. 3): distance of u1 from the epipolar line of
    u0 under T10, squared and divided by s0^2 + s1^2, against chi2 with one degree of freedom. Blind to motion
    along the line. Returns d2 and the consistent mask."""
    R, t = T10[:3, :3], T10[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Ki = np.linalg.inv(K)
    F = Ki.T @ tx @ R @ Ki                                                  # u1^T F u0 = 0
    l = np.c_[u0, np.ones(len(u0))] @ F.T
    d = (np.c_[u1, np.ones(len(u1))] * l).sum(1) / np.hypot(l[:, 0], l[:, 1])
    d2 = d ** 2 / (s0 ** 2 + s1 ** 2)
    return d2, d2 <= chi2_threshold(alpha, 1)


def match_frames(p0, d0, p1, d1, radius=60.0):
    """Frame-to-frame matches for the test: each keypoint of frame 1 against the frame-0 keypoints within radius
    pixels of its own position (vo.match, Hamming <= 64, ratio 0.9). The gate is on raw image motion, not on the
    ego-motion, so a moving point is not dropped before it is tested. Returns index arrays (i0, i1)."""
    if len(p0) == 0 or len(p1) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    i, j = vo._window(p1, p0, -radius, radius, radius)
    near = np.linalg.norm(p1[i] - p0[j], axis=1) < radius
    i1, i0 = vo._match_pairs(d1, d0, i[near], j[near], 64, 0.9)
    return i0, i1


# ---------------------------------------------------------------- RGB-D odometry with and without rejection

def rgbd_vo(frames, K, n=1000, n_local=30, rule=("ratio", 0.7), reject=None, alpha=0.01, n_flags=2, seed=0,
            log=None):
    """RGB-D odometry over an iterable of (grey uint8, depth in m, person mask (bool image) or None): chapter 10's
    stereo_vo with the depth image in place of stereo matching. The first frame is the origin and starts the map; every
    later frame is tracked against the local map (vo.track: PnP in RANSAC, then Gauss-Newton with a Huber kernel); a
    keyframe adds the keypoints no map point claimed that have a depth reading. A frame that cannot be tracked takes
    the constant-velocity prediction and is counted as lost. seed sets OpenCV's RANSAC generator.

    reject: None trusts every point (the static-scene method).
      'mask'  keypoints inside the mask are dropped before tracking and never mapped
      'mc'    motion consistency: the frame is tracked, its keypoints matched to the previous frame's are tested
              against that ego-motion (mc_test at alpha); flagged keypoints are left out of a second tracking pass and
              never mapped, and a map point matched by a flagged keypoint in n_flags frames leaves the map
    Returns T_WC (N, 4, 4) and statistics: per-frame inlier counts, keyframe and lost flags, the pixels of each frame's
    tracking inliers ('inl_px'), the tested pairs of each frame ('tests': u0, z0, s0, u1, s1, d2, ok; 'mc' only), the
    number of map points removed, and every map point with the frame and pixel that created it."""
    one_of("reject", reject, (None, "mask", "mc"))
    cv2.setRNGSeed(int(seed))
    M = vo.LocalMap(n_local)
    alive, nflag = np.zeros(0, bool), np.zeros(0, int)
    st = {k: [] for k in ("inliers", "matches", "keyframe", "lost", "inl_px", "tests", "n_feat")}
    born_frame, born_px = [], []
    T_cw, v, n_kf, n_ref, since, poses, prev, removed = np.eye(4), np.eye(4), 0, None, 0, [], None, 0
    for i, (img, depth, mask) in enumerate(frames):
        pts, desc, oc = vo.orb_features(img, n)
        if reject == "mask" and mask is not None:
            keep = ~at(mask, pts)
            pts, desc, oc = pts[keep], desc[keep], oc[keep]
        z = depth_at(depth, pts)
        flag = np.zeros(len(pts), bool)
        lost, used, n_inl, n_m, inl, test = False, np.zeros(len(pts), bool), 0, 0, np.zeros((0, 2), np.float32), None
        if i > 0:
            loc = M.local(n_kf)
            loc = loc[alive[loc]]
            T_pred = v @ T_cw
            T, im, ik, n_m = vo.track(M.X[loc], M.D[loc], pts, desc, oc, K, img.shape, T_pred)
            if reject == "mc" and T is not None and prev is not None:
                a, b = match_frames(prev[0], prev[1], pts, desc)
                a, b = a[np.isfinite(prev[2][a])], b[np.isfinite(prev[2][a])]
                s0, s1 = 1.2 ** prev[3][a], 1.2 ** oc[b]
                d2, ok = mc_test(prev[0][a], prev[2][a], s0, pts[b], s1, T @ inv_T(T_cw), K, alpha)
                flag[b[~ok]] = True
                test = (prev[0][a], prev[2][a], s0, pts[b], s1, d2, ok)
                bad = flag[ik]
                if bad.any():                                          # evidence against the map points they matched
                    hit = loc[im[bad]]
                    nflag[hit] += 1
                    gone = hit[(nflag[hit] >= n_flags) & alive[hit]]
                    alive[gone], removed = False, removed + len(gone)
                    sel = np.flatnonzero(~flag)                          # second pass without the flagged keypoints
                    T, im, ik2, n_m = vo.track(M.X[loc], M.D[loc], pts[sel], desc[sel], oc[sel], K, img.shape, T_pred)
                    ik = sel[ik2]
            if T is None or len(im) < 30:
                T, lost = T_pred, True
            else:
                used[ik], n_inl, inl = True, len(im), pts[ik].astype(np.float32)
                M.D[loc[im]] = desc[ik]
            v, T_cw = (np.eye(4) if lost else T @ inv_T(T_cw)), T
            since += 1
            if n_ref is None:
                n_ref = n_inl
        kf = i == 0 or lost or vo.need_keyframe(rule, n_inl, n_ref, since)
        if kf:
            new = ~used & np.isfinite(z) & ~flag
            Xw = (inv_T(T_cw) @ np.c_[vo.backproject(pts[new], z[new], K), np.ones(new.sum())].T).T[:, :3]
            n_kf += 1
            M.add(Xw, desc[new], n_kf)
            alive, nflag = np.r_[alive, np.ones(new.sum(), bool)], np.r_[nflag, np.zeros(new.sum(), int)]
            born_frame += [i] * int(new.sum())
            born_px.append(pts[new])
            n_ref, since = None, 0
        poses.append(inv_T(T_cw))
        prev = (pts, desc, z, oc)
        for k, x in zip(st, (n_inl, n_m, kf, lost, inl, test, len(pts))):
            st[k].append(x)
        if log and i % 300 == 0:
            log(f"frame {i}: {n_inl} inliers, {n_kf} keyframes, {sum(st['lost'])} lost")
    out = {k: np.array(x) for k, x in st.items() if k not in ("inl_px", "tests")}
    out["inl_px"], out["tests"], out["removed"] = st["inl_px"], st["tests"], removed
    out["map_X"], out["map_frame"], out["map_px"] = M.X, np.array(born_frame), np.concatenate(born_px)
    out["map_alive"] = alive
    return np.array(poses), out


# ---------------------------------------------------------------- person masks (the label, and the mask method)

def person_masks(S, cache=None, device=None):
    """Person masks (N, 480, 640) bool for every frame of tum_sequence S, from torchvision's DeepLabV3-ResNet101
    trained on the COCO subset with the 20 Pascal VOC classes (class 15 is person), run at the image's own size.
    Cached as packed bits in cache (a .npz path) because the network is the slow part. The weights must already be
    in torch's cache; nothing is downloaded."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return np.unpackbits(z["bits"], axis=-1)[..., :640].astype(bool).reshape(-1, 480, 640)
    import torch
    from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights
    w = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    ck = Path(torch.hub.get_dir()) / "checkpoints" / Path(w.url).name
    if not ck.exists():
        raise FileNotFoundError(f"{ck} not cached; the course does not download network weights")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = deeplabv3_resnet101(weights=w).eval().to(device)
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    out = []
    with torch.no_grad():
        for k in range(len(S["rgb"])):
            rgb = cv2.imread(str(S["rgb"][k]), cv2.IMREAD_COLOR)[:, :, ::-1].copy()
            x = ((torch.from_numpy(rgb).permute(2, 0, 1).float() / 255 - mean) / std).unsqueeze(0).to(device)
            out.append((net(x)["out"][0].argmax(0) == 15).cpu().numpy())
    m = np.array(out)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, bits=np.packbits(m, axis=-1))
    return m


def grow(mask, px):
    """A boolean image dilated (px > 0) or eroded (px < 0) by |px| pixels with a square element."""
    k = np.ones((2 * abs(px) + 1, 2 * abs(px) + 1), np.uint8)
    f = cv2.dilate if px > 0 else cv2.erode
    return f(mask.astype(np.uint8), k).astype(bool)


# ---------------------------------------------------------------- two sessions: occupancy differencing

def depth_cloud(depth, K, step=6, z_max=4.0, keep=None):
    """Points (N, 3) in the camera frame from every step-th pixel with a valid depth, optionally only where keep."""
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u]
    ok = (z > 0.1) & (z < z_max)
    if keep is not None:
        ok &= keep[v, u]
    return vo.backproject(np.c_[u[ok], v[ok]].astype(float), z[ok].astype(float), K)


def session_map(clouds, poses, v):
    """slamfoundry.maps occupancy map of one session from camera-frame clouds and T_WC poses."""
    return maps.build(poses, clouds, v)


def _logodds(m, keys):
    """Log-odds of map m at keys, NaN where the voxel was never observed."""
    i = np.clip(np.searchsorted(m.keys, keys), 0, max(len(m.keys) - 1, 0))
    found = (len(m.keys) > 0) & (m.keys[i] == keys)
    return np.where(found, m.l[i] if len(m.keys) else 0.0, np.nan)


def difference(A, B, l_free=0.0):
    """Volumetric differencing of two sessions' occupancy maps (Handbook pdf pp. 453-454): for every voxel occupied in
    either, its state in the other. Returns keys of: 'persistent' occupied in both, 'appeared' occupied in B and
    seen free in A, 'disappeared' occupied in A and seen free in B, 'unconfirmed_A' and 'unconfirmed_B' occupied in
    one and not seen free in the other: never observed (absence of evidence, not evidence of absence), or free by
    less than l_free. l_free = 0 takes one crossing beam as evidence of absence; -1.2 asks for three (3 x L_FREE)."""
    oa, ob = A.occupied(), B.occupied()
    la, lb = _logodds(B, oa), _logodds(A, ob)
    gone, new = la <= min(l_free, -1e-6), lb <= min(l_free, -1e-6)
    return {"persistent": oa[la > 0], "disappeared": oa[gone], "unconfirmed_A": oa[~(la > 0) & ~gone],
            "appeared": ob[new], "unconfirmed_B": ob[~(lb > 0) & ~new]}
