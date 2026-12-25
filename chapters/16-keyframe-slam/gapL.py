"""Chapter 16, F1r2's gap length L, measured on held-out KITTI 05 and 06 at places that are not revisits (2026-12-21,
review: the premise must hold by construction). Written before its first run.

F1r2 asks whether relocalisation finds the earlier pass. That is the only way to succeed if, after the gap, (i) the
tracker is lost and (ii) no keyframe made before the gap shares the verification minimum of descriptor matches
(min_inliers = 50, _verify's first test) with the frame after it. Both are measured here, not assumed.
Places: 5 per sequence, evenly spaced over the frames a in [200, n - 100) whose window a - 60 .. a + 90 has no
earlier frame (at least 100 frames back) within 20 m and that lie outside every revisit stretch of revisits.json
widened by 300 frames before and 100 after; at least 150 frames apart. Only these frames' images are read.
Per place: the full system with relocalisation off (as F1r2's noreloc run) on frames a - 60 .. a - 1, given frame
indices (4b2fcb0); then, on copies of it, frame a + L stepped for L in 15, 30, 45, 60, 90 (lost or not), and on the
pre-gap map the largest number of matches any keyframe's _verify neighbourhood (c - 2 .. c + 2) has with frame a + L.
L* = the smallest L at which both hold at all 10 places. None: F1r2 cannot be built this way; stop.
Controls, known answers: L = 0 (frame a itself, no gap) is tracked and has >= 50 matches at every place (positive);
a frame of the other sequence has < 50 matches with every map (negative). No warnings.
Smoke (--smoke): one place per sequence, the same L. Pass: the controls hold, every number finite, no warnings.
Run: OMP_NUM_THREADS=1 python chapters/16-keyframe-slam/gapL.py [--smoke]  Writes data/gapL.json.
--seq00 (F1r3, 2026-12-21, after the descriptor fix of slamfoundry/pipeline/system.py): the same procedure on KITTI 00 alone,
10 places (its revisit stretches from revisits.revisits with revisits.json's d*, yaw* and N), negative control
05 frame 500; writes data/gapL00.json.
"""
import copy
import json
import multiprocessing as mp
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revisits as rv                                           # noqa: E402  (loaders only)
from slamfoundry import system, vo                                  # noqa: E402

LS = [0, 15, 30, 45, 60, 90]
RV = json.loads((rv.HERE / "data" / "revisits.json").read_text())
SEQ00 = "--seq00" in sys.argv


def places(s, k):
    T = rv.poses(s)
    x, n = T[:, :3, 3], len(T)
    bad = np.zeros(n, bool)
    st = [r["stretch"] for r in RV["seq"][s]["revisits"]] if s in RV["seq"] else \
        [(int(x[0]), int(x[-1])) for x in rv.revisits(T, RV["d_star"], RV["a_star"], RV["N"])]
    for a0, a1 in st:
        bad[max(0, a0 - 300):a1 + 100] = True
    near = np.array([i >= 100 and np.linalg.norm(x[:i - 99] - x[i], axis=1).min() <= 20 for i in range(n)])
    ok = [a for a in range(200, n - 100) if not bad[a - 60:a + 91].any() and not near[a - 60:a + 91].any()]
    out = []
    for a in [ok[int(j)] for j in np.linspace(0, len(ok) - 1, 4 * k)]:
        if all(abs(a - b) >= 150 for b in out):
            out.append(a)
    return [out[int(j)] for j in np.linspace(0, len(out) - 1, k)] if len(out) >= k else out


def max_matches(sl, desc):
    n = len(sl.kfT)
    best = 0
    for c in range(n):
        _, _, D = sl._kf_points([j for j in range(max(0, c - 2), min(n, c + 3)) if not sl.culled[j]])
        best = max(best, len(vo.match(D, desc, None, max_dist=50, ratio=0.8)[0]))
    return best


def probe(job):
    s, a, other = job
    K, b = rv.calib(s)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings(reloc=False))
        for i in range(a - 60, a):
            sl.step(*rv.image(s, i), k=i)
        rows = []
        for L in LS:
            im = rv.image(s, a + L)
            m = max_matches(sl, vo.orb_features(im[0], sl.cfg.n)[1])
            c = copy.deepcopy(sl)
            c.step(*im, k=a + L)
            rows.append(dict(L=L, lost=bool(c.st["lost"][-1]), inl=int(c.st["inliers"][-1]), max_matches=m))
        neg = max_matches(sl, vo.orb_features(rv.image(*other)[0], sl.cfg.n)[1])
    return dict(seq=s, a=a, rows=rows, neg=neg, n_kf=len(sl.kfT), warnings=sorted({str(x.message) for x in w}))


if __name__ == "__main__":
    k = 1 if rv.SMOKE else 5
    P = {"00": places("00", 2 * k)} if SEQ00 else {s: places(s, k) for s in ("05", "06")}
    print("places", P, flush=True)
    jobs = [(s, a, ("06" if s == "05" else "05", 500)) for s in P for a in P[s]]   # 00: other = 05
    with mp.get_context("fork").Pool(len(jobs)) as pool:
        res = pool.map(probe, jobs)
    for r in res:
        print(r["seq"], r["a"], "kf", r["n_kf"], "neg", r["neg"],
              [(x["L"], x["lost"], x["inl"], x["max_matches"]) for x in r["rows"]], flush=True)
    both = {L: [x["lost"] and x["max_matches"] < 50 for r in res for x in r["rows"]
                if x["L"] == L] for L in LS[1:]}
    Lstar = next((L for L in LS[1:] if all(both[L])), None)
    pos = all(not x["lost"] and x["max_matches"] >= 50 for r in res for x in r["rows"] if x["L"] == 0)
    neg = all(r["neg"] < 50 for r in res)
    warn = sorted({w for r in res for w in r["warnings"]})
    fin = all(np.isfinite([x["inl"], x["max_matches"]]).all() for r in res for x in r["rows"])
    checks = dict(positive=pos, negative=neg, finite=fin, no_warnings=not warn)
    for L in LS[1:]:
        print(f"L {L}: lost and < 50 matches at {sum(both[L])} of {len(both[L])}", flush=True)
    print("controls", checks, warn[:3], "L* =", Lstar)
    out = rv.OUT / ("gapL00.json" if SEQ00 else "gapL.json")
    out.write_text(json.dumps(dict(places=P, res=res, L_star=Lstar, checks=checks), indent=1))
    print(("SMOKE " if rv.SMOKE else "") + ("PASS" if all(checks.values()) else "FAIL"))
