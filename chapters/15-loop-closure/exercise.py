"""Chapter 15, the reader's lab. Fill in bow, l1_score and sc_distance below, then run

    set -a; source .env.local; set +a
    python chapters/15-loop-closure/exercise.py               # your functions
    python chapters/15-loop-closure/exercise.py --reference   # the book's; must print "all agree"

Three measurements are compared with the book's: the tf-idf example worked by hand in the text, the score of the false
loop of the failure section (from the word ids validate.py saved in data/ex_words.json), and Scan Context's recall at
100 % precision on KITTI 00 frames 0 to 1699 with your distance inside the two-phase search.
"""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, place

REF_RUN = "--reference" in sys.argv
HERE = Path(__file__).resolve().parent


def bow(words, idf):
    """tf-idf vector of one image. words: word id of each of its descriptors; idf: (W,) inverse document frequency.
    Returns the (W,) vector of tf * idf, divided by its sum (L1-normalised)."""
    raise NotImplementedError("eq-bow-tfidf: tf_i = (count of word i) / len(words); v = tf * idf; return v / v.sum()")


def l1_score(a, b):
    """DBoW2's similarity of two L1-normalised bag-of-words vectors, in [0, 1]."""
    raise NotImplementedError("eq-bow-l1: 1 - 0.5 * sum |a - b|, which for these vectors equals sum min(a, b)")


def sc_distance(q, c):
    """Scan Context distance of query q (nr, ns) to candidates c (m, nr, ns): for every column shift n, the mean over
    columns j of 1 - cos(q_j, c_{j+n}), with cosine 0 when either column is all zero. Returns (m,) distances at the best
    shift and the (m,) best shifts."""
    raise NotImplementedError("eq-sc-dist and eq-sc-shift: loop n over range(ns), np.roll(c, -n, axis=-1) puts c_{j+n} "
                              "in column j; normalise columns, multiply, sum over rings; take the min over n")


if REF_RUN:
    bow, l1_score, sc_distance = place.bow, place.l1_score, place.sc_distance

# 1. the hand example of the text
idf = np.log(100 / np.array([40, 20, 20, 10, 10]))
s_hand = l1_score(bow(np.array([0, 0, 1, 3]), idf), bow(np.array([0, 1, 2, 4]), idf))

# 2. the false loop of the failure section, from the word ids the lab saved
ex = json.loads((HERE / "data" / "ex_words.json").read_text())
s_fail = l1_score(bow(np.array(ex["words_i"]), np.array(ex["idf"])), bow(np.array(ex["words_j"]), np.array(ex["idf"])))

# 3. Scan Context on frames 0 to 1699, the 50 nearest ring keys, then your distance
N, GAP = 1700, 100
p = datasets.kitti_poses("00")[:N, :3, 3]
has, _ = place.revisit_labels(p, 4.0, GAP)
SC = np.array([place.scan_context(datasets.kitti_velodyne(i)[:, :3], z_offset=1.73) for i in range(N)])
keys = np.array([place.ring_key(s) for s in SC])
score, correct = np.full(N, np.nan), np.zeros(N, bool)
for i in range(GAP, N):
    db = np.arange(i - GAP + 1)
    cand = db[np.argsort(np.linalg.norm(keys[db] - keys[i], axis=1), kind="stable")[:50]]
    d, _ = sc_distance(SC[i], SC[cand])
    b = int(np.argmin(d))
    score[i], correct[i] = d[b], np.linalg.norm(p[cand[b]] - p[i]) <= 4.0
_, pr, rc = place.pr_curve(score, correct, int(has.sum()), higher=False)

ok = compare([("ex_s_hand", f"{s_hand:.5f}", 0, 1e-5),
              ("fail_s", f"{s_fail:.3f}", 0, 1e-3),
              ("ex_sc_r100", f"{place.recall_at_full_precision(pr, rc):.3f}", 0, 1e-3)], __file__)
sys.exit(0 if ok else 1)
