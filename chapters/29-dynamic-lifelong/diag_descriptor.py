"""Does chapter 10's rule "a tracked map point takes its newest descriptor" change this chapter's odometry?

dynamic.rgbd_vo as it is ("newest") against the same function with that one line removed ("first": a point keeps the
descriptor of the keyframe that made it), static method, on the four sequences, each started at frame 0, 1 and 2: the chapter's
own measure of run-to-run spread, since RANSAC seeds do not change these runs. Known answer: "newest" from frame 0 gives the
ATE of results.json. Written before the run; no prediction of the sign. The rule is worth changing in this chapter only
if the medians differ by more than the spread, in one direction, on most sequences.
Run: python chapters/29-dynamic-lifelong/diag_descriptor.py [--smoke]     (writes data/diag_descriptor.json)
"""
import inspect
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamfoundry import dynamic as dy, eval as ev

HERE = Path(__file__).resolve().parent
SMOKE = "--smoke" in sys.argv
LINE = "                M.D[loc[im]] = desc[ik]\n"
src = inspect.getsource(dy.rgbd_vo)
assert src.count(LINE) == 1
ns = dict(vars(dy))
exec(src.replace(LINE, ""), ns)
VO = {"newest": dy.rgbd_vo, "first": ns["rgbd_vo"]}
SEQS = ("sitting_static", "walking_static", "walking_xyz", "walking_halfsphere")


def run(job):
    s, policy, n0 = job
    S = dy.tum_sequence(s)
    n1 = 150 if SMOKE else len(S["rgb"])
    fr = ((lambda x: (x[0], x[2], None))(dy.tum_frame(S, k)) for k in range(n0, n1))
    T, st = VO[policy](fr, dy.K_FR3)
    i_ref, i_est = ev.associate(S["t_gt"], S["t"][n0:n1], 0.02)
    G, E = S["T_gt"][i_ref], T[i_est]
    return s, policy, n0, 100 * float(ev.ate(G, ev.align(G, E, "se3")[0])[1]), int(st["keyframe"].sum()), int(st["lost"].sum())


if __name__ == "__main__":
    with mp.get_context("fork").Pool(min(6, len(os.sched_getaffinity(0)))) as p:
        rows = p.map(run, [(s, q, o) for s in SEQS for q in VO for o in range(3)], chunksize=1)
    book = json.loads((HERE / "results.json").read_text())["values"]
    for s in SEQS:
        a = {q: [r[3] for r in rows if r[0] == s and r[1] == q] for q in VO}
        k = {q: [r[4] for r in rows if r[0] == s and r[1] == q] for q in VO}
        print(f"{s}: ATE cm newest {np.round(a['newest'], 1).tolist()}, first {np.round(a['first'], 1).tolist()}; keyframes "
              f"{k['newest']}, {k['first']}; book {book[f'ate_static_{s}_cm']}")
        if not SMOKE:
            assert abs(a["newest"][0] - float(book[f"ate_static_{s}_cm"])) <= 0.05 + 1e-9, "the known answer is not reproduced"
    if not SMOKE:
        (HERE / "data" / "diag_descriptor.json").write_text(json.dumps(
            [dict(zip(("seq", "policy", "start", "ate_cm", "keyframes", "lost"), r)) for r in rows], indent=1))
