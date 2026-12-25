"""Chapter 30, the reader's lab. Fill in the two fusion updates, then run:

    python chapters/30-semantic-maps/exercise.py              # your functions
    python chapters/30-semantic-maps/exercise.py --reference  # slamfoundry's, to check the harness (must print "all agree")

It reads the network's class probabilities for every LiDAR point seen by camera 2 in KITTI 00 frames 600-799, the
voxel each point fell into and its SemanticKITTI class, all written by validate.py to $SLAM_EXTRA/ch30/exercise.npz
(run validate.py once first). It fuses the labels per voxel with your functions and prints your per-point
accuracies beside the book's (results.json).
"""
import os
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import semantic as se


def fuse_logprob(vox, logp, n_vox):
    """@eq-fuse-logprob. vox (N,) voxel index of each observation, logp (N, K) log class probabilities.
    Return (n_vox, K): the sum of the log-probabilities of each voxel's observations."""
    raise NotImplementedError("eq-fuse-logprob: a weighted np.bincount sums one column per voxel")


def fuse_counts(vox, labels, n_vox, k):
    """@eq-fuse-count. labels (N,) integer class of each observation. Return (n_vox, k) label counts per voxel."""
    raise NotImplementedError("eq-fuse-count: give each (voxel, label) pair its own integer and count those")


if "--reference" in sys.argv:
    fuse_logprob, fuse_counts = se.fuse_logprob, se.fuse_counts       # noqa: F811

f = Path(os.environ["SLAM_EXTRA"]) / "ch30" / "exercise.npz"
if not f.exists():
    sys.exit(f"{f} not found: run python chapters/30-semantic-maps/validate.py first")
z = np.load(f)
vox, true = z["vox"].astype(np.int64), z["true"].astype(np.int64)
p = np.clip(z["prob"].astype(np.float32), 1e-6, None)
p /= p.sum(1, keepdims=True)
n_vox = int(vox.max()) + 1
single = p.argmax(1)
labels = {"single": single,
          "count": fuse_counts(vox, single, n_vox, se.K).argmax(1)[vox],
          "logp": fuse_logprob(vox, np.log(p), n_vox).argmax(1)[vox]}
rows = []
for name, lab in labels.items():
    M = se.confusion(true, lab)
    rows.append((f"ex_{name}_all", f"{100 * np.trace(M) / M.sum():.3f}", 0.0, 0.002))
    rows.append((f"ex_{name}_car", f"{100 * se.class_accuracy(M)[1]:.3f}", 0.0, 0.002))
sys.exit(0 if compare(rows, __file__) else 1)
