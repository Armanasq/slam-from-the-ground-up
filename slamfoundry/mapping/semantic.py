"""Semantic voxel maps (chapter 30): a camera network's labels carried onto LiDAR points, fused per voxel across
frames, scored against SemanticKITTI point labels, and clustered into a small scene graph.

The course scores five classes that both label sets can express (see CLASSES). The network is torchvision's
DeepLabV3-ResNet101 with the COCO_WITH_VOC_LABELS_V1 weights: trained on a subset of COCO restricted to the 20
Pascal VOC categories plus background. It has no road, building or vegetation class, so everything that is not a
VOC object is "background" to it, and to this chapter.
"""
import io
import zipfile
import urllib.request
from pathlib import Path
import numpy as np
from .maps import pack, unpack

CLASSES = ["background", "car", "other-vehicle", "two-wheeler", "person"]
K = len(CLASSES)

# torchvision's category list for the VOC-label weights, in output-channel order
VOC = ["__background__", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
       "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"]
_VOC_MAP = {"car": 1, "bus": 2, "train": 2, "bicycle": 3, "motorbike": 3, "person": 4}
VOC_TO_COURSE = np.array([_VOC_MAP.get(c, 0) for c in VOC])

# SemanticKITTI ids (semantic-kitti.yaml of the semantic-kitti-api) to course classes; -1 = not scored.
# A rider and the bicycle are one "bicyclist" in SemanticKITTI (Behley et al. 2019, pdf p. 3), so riders go with
# two-wheeler; vans with a continuous body are "car" there (pdf p. 13).
_SK = {0: -1, 1: -1, 10: 1, 252: 1, 13: 2, 16: 2, 18: 2, 20: 2, 256: 2, 257: 2, 258: 2, 259: 2,
       11: 3, 15: 3, 31: 3, 32: 3, 253: 3, 255: 3, 30: 4, 254: 4}
SK_IDS = [0, 1, 10, 11, 13, 15, 16, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 52, 60, 70, 71, 72, 80, 81, 99,
          252, 253, 254, 255, 256, 257, 258, 259]
SK_TO_COURSE = np.zeros(260, int)
for _k, _v in _SK.items():
    SK_TO_COURSE[_k] = _v

LABELS_URL = "http://www.semantic-kitti.org/assets/data_odometry_labels.zip"


# ---------- data ----------

class _HTTPFile(io.RawIOBase):
    """A read-only, seekable view of a remote file through HTTP range requests, so zipfile can pull single members."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])
        self.block = (0, b"")

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def prefetch(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(req) as r:
            self.block = (start, r.read())
        if len(self.block[1]) != end - start:
            raise OSError(f"{self.url}: {len(self.block[1])} bytes instead of {end - start}")

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        s, data = self.block
        if not (s <= self.pos and self.pos + n <= s + len(data)):
            self.prefetch(self.pos, min(self.size, self.pos + max(n, 1 << 16)))
            s, data = self.block
        b[:n] = data[self.pos - s: self.pos - s + n]
        self.pos += n
        return n


def fetch_semantickitti(seq, dest, url=LABELS_URL):
    """Download only sequence `seq`'s label files from the SemanticKITTI archive (CC BY-NC-SA, no registration)
    into dest/sequences/<seq>/labels/. The archive's members for one sequence are contiguous, so one range request
    covers them. Returns the number of files written."""
    f = _HTTPFile(url)
    z = zipfile.ZipFile(io.BufferedReader(f, 1 << 20))
    want = [i for i in z.infolist() if f"sequences/{seq}/labels/" in i.filename and i.filename.endswith(".label")]
    start = min(i.header_offset for i in want)
    end = max(i.header_offset + 30 + len(i.filename) + len(i.extra) + i.compress_size + 64 for i in want)
    f.prefetch(start, min(end, f.size))
    out = Path(dest) / "sequences" / seq / "labels"
    out.mkdir(parents=True, exist_ok=True)
    for i in want:
        (out / Path(i.filename).name).write_bytes(z.read(i))
    return len(want)


def read_labels(path, n_points):
    """A SemanticKITTI .label file: one uint32 per Velodyne point, semantic id in the lower 16 bits, instance id
    (consistent over the sequence) in the upper 16. The size must be exactly 4 bytes per point of the scan."""
    size = Path(path).stat().st_size
    if size != 4 * n_points:
        raise ValueError(f"{path}: {size} bytes for {n_points} points, expected {4 * n_points}")
    lab = np.fromfile(path, dtype=np.uint32)
    return (lab & 0xFFFF).astype(np.int64), (lab >> 16).astype(np.int64)


# ---------- camera labels onto points ----------

def project(P, T_cam_velo, X, w, h, z_min=1.0):
    """Velodyne points X (N, 3) into the rectified image whose 3x4 projection matrix is P: x = P T_cam0_velo X, the
    chapter-01 calibration (P2 for the left colour camera). Returns integer pixels (M, 2) and the indices of the M
    points that are in front of the camera by z_min and inside the image."""
    Xc = X @ T_cam_velo[:3, :3].T + T_cam_velo[:3, 3]
    uvw = Xc @ P[:, :3].T + P[:, 3]
    front = uvw[:, 2] > z_min
    uv = np.full((len(X), 2), -1)
    uv[front] = np.floor(uvw[front, :2] / uvw[front, 2:]).astype(int)
    ok = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return uv[ok], np.nonzero(ok)[0]


class Segmenter:
    """DeepLabV3-ResNet101, COCO_WITH_VOC_LABELS_V1, with the preprocessing its weights document (resize to 520 px,
    ImageNet normalisation). Returns class probabilities per pixel at the image's own size, summed into the course's
    classes: (K, H, W) float32."""

    def __init__(self, device=None):
        import torch
        from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights
        self.torch = torch
        self.weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
        assert self.weights.meta["categories"] == VOC
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = deeplabv3_resnet101(weights=self.weights).eval().to(self.device)
        self.pre = self.weights.transforms()
        M = torch.zeros(K, len(VOC))
        M[VOC_TO_COURSE, torch.arange(len(VOC))] = 1.0
        self.M = M.to(self.device)

    def __call__(self, img):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)       # uint8 (3, H, W)
        with torch.no_grad():
            logits = self.net(self.pre(x).unsqueeze(0).to(self.device))["out"]
            logits = torch.nn.functional.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
            p = torch.softmax(logits[0], 0)                                       # (21, H, W)
            return torch.einsum("kc,chw->khw", self.M, p).cpu().numpy()


# ---------- fusion ----------

def fuse_logprob(vox, logp, n_vox):
    """Per-voxel sum of log-probabilities (eq-fuse-logprob): (n_vox, K).
    Argmax: the label if views are independent, softmax = likelihood.
    They are not independent: for a confidence, divide each row by its
    number of views before the softmax (sec-semantic-calibration)."""
    L = np.zeros((n_vox, logp.shape[1]))
    for k in range(logp.shape[1]):
        L[:, k] = np.bincount(vox, weights=logp[:, k], minlength=n_vox)
    return L


def fuse_counts(vox, labels, n_vox, k=K):
    """Label counts per voxel (eq-fuse-count): (n_vox, k). Argmax: the
    posterior mode under symmetric confusion (ties: lower index)."""
    c = np.bincount(vox * k + labels, minlength=n_vox * k)
    return c.reshape(n_vox, k)


def symmetric_posterior(counts, a):
    """Posterior over the voxel's class with a flat prior when each observation is right with probability a and
    otherwise uniformly one of the other K - 1 classes (eq-symmetric). Returns (n_vox, K) probabilities."""
    n = counts.sum(1, keepdims=True)
    logp = counts * np.log(a) + (n - counts) * np.log((1 - a) / (counts.shape[1] - 1))
    logp -= logp.max(1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(1, keepdims=True)


def view_rank(vox, frame):
    """For each observation, the rank of its frame among the distinct frames that observed its voxel (0 = first).
    Keeping rank < k fuses each voxel's first k views."""
    nf = int(frame.max()) + 1
    code = np.asarray(vox, np.int64) * nf + frame
    pair = np.unique(code)                                       # sorted by voxel, then frame
    pv = pair // nf
    rank = np.arange(len(pair)) - np.searchsorted(pv, pv, side="left")
    return rank[np.searchsorted(pair, code)]


# ---------- scoring ----------

def confusion(true, pred, k=K):
    """Rows: true class, columns: predicted class. Observations with true < 0 are not scored."""
    ok = true >= 0
    return np.bincount(true[ok] * k + pred[ok], minlength=k * k).reshape(k, k)


def class_accuracy(C):
    """Per-class accuracy (recall): the fraction of a class's points given that class. NaN for an absent class."""
    with np.errstate(invalid="ignore"):
        return np.diag(C) / C.sum(1)


def class_iou(C):
    with np.errstate(invalid="ignore"):
        return np.diag(C) / (C.sum(0) + C.sum(1) - np.diag(C))


def voxel_oracle(vox, true, n_vox, k=K):
    """The best any per-voxel label can do: each voxel takes the majority of its points' true labels. Returns that
    label per voxel; points with true < 0 do not vote."""
    ok = true >= 0
    return fuse_counts(vox[ok], true[ok], n_vox, k).argmax(1)


# ---------- objects and a scene graph ----------

_NB = np.array([(i, j, l) for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1) if (i, j, l) != (0, 0, 0)])


def components(keys):
    """Connected components of a set of voxels (packed keys) under 26-connectivity. Returns a label per key."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    keys = np.asarray(keys)
    order = np.argsort(keys)
    sk, ijk = keys[order], unpack(keys[order])
    rows, cols = [], []
    for d in _NB:
        nb = pack(ijk + d)
        j = np.clip(np.searchsorted(sk, nb), 0, len(sk) - 1)
        hit = sk[j] == nb
        rows.append(np.nonzero(hit)[0]); cols.append(j[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(sk),) * 2), directed=False)
    out = np.empty(len(keys), int)
    out[order] = lab
    return out


def scene_graph(obj_keys, v, traj, place_spacing=10.0, link_radius=15.0, min_voxels=10):
    """A two-layer graph: object nodes from connected clusters of voxels of one class (clusters smaller than
    min_voxels dropped), place nodes sampled every place_spacing metres along the trajectory (traj: (N, 3) positions
    in the map frame), place-place edges between consecutive places, and an object-place edge from each object to
    its nearest place when that is within link_radius. Returns a dict of arrays."""
    lab = components(obj_keys)
    ids, size = np.unique(lab, return_counts=True)
    ids = ids[size >= min_voxels]
    centres = (unpack(obj_keys) + 0.5) * v
    obj = np.array([centres[lab == i].mean(0) for i in ids]).reshape(-1, 3)
    ext = np.array([np.ptp(centres[lab == i], 0) + v for i in ids]).reshape(-1, 3)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(traj, axis=0), axis=1))])
    places = traj[np.searchsorted(s, np.arange(0, s[-1] + 1e-9, place_spacing))]
    d = np.linalg.norm(obj[:, None, :] - places[None, :, :], axis=2) if len(obj) else np.zeros((0, len(places)))
    near = d.argmin(1) if len(obj) else np.zeros(0, int)
    linked = d[np.arange(len(obj)), near] <= link_radius if len(obj) else np.zeros(0, bool)
    return {"objects": obj, "extent": ext, "object_label": ids, "voxel_label": lab, "places": places,
            "place_edges": np.stack([np.arange(len(places) - 1), np.arange(1, len(places))], 1),
            "object_place_edges": np.stack([np.nonzero(linked)[0], near[linked]], 1)}
