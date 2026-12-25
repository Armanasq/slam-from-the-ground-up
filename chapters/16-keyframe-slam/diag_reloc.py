"""Chapter 16, one-factor test of F1r2's two verification failures (2026-12-21, after the full run).
The full run's map points of c* +- 2 matched the frame after the gap with 45 (05, t = 1311) and 20 (06, t = 833)
descriptor matches, under the 50 verification needs, while the raw ORB features of the same image pairs match 272
(05 1311 / 555) and 497 (06 833 / 0). Factor tested: tracking overwrites each map point's descriptor with its latest
observation (slamfoundry/pipeline/system.py, M.D[loc[im]] = desc[ik]). The same map (system, relocalisation off, frame indices,
frames s0..s1) is matched to frame t with the descriptors as they are and as they were when each point was created;
nothing else differs. Controls: two successes (05 1401 / 648, 06 923 / 92). Known answer: at creation the two agree
for the points made at the last frame, which no later frame has observed (a test of the capture). A first version
compared all points the last keyframe observes, which include older tracked points, and so could not hold.
Also counted: raw ORB matches between the images of t and c_frame (same matcher), the image-level control.
Run: OMP_NUM_THREADS=1 python chapters/16-keyframe-slam/diag_reloc.py [name]
Writes data/<name>.json (default diag_reloc), read by validate.py. data/diag_reloc_overwrite.json is this script run
against slamfoundry at 4820856, before the descriptor fix (tracking overwrote descriptors).
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revisits as rv                                           # noqa: E402
from slamfoundry import system, vo                                  # noqa: E402

CASES = [("05", 1311, 555, "fail"), ("06", 833, 0, "fail"), ("05", 1401, 648, "pass"), ("06", 923, 92, "pass")]


def one(case):
    s, t, c_frame, kind = case
    K, b = rv.calib(s)
    sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings(reloc=False))
    s0 = max(0, c_frame - 60)
    D0 = np.zeros((0, 32), np.uint8)
    for i in range(s0, c_frame + 61):
        sl.step(*rv.image(s, i), k=i)
        n0, n = len(D0), len(sl.M.X)
        D0 = np.r_[D0, sl.M.D[n0:n]]                       # descriptors of the points made at this frame
    kf = np.array(sl.kf_frame) + s0
    c = int(np.argmin(np.abs(kf - c_frame)))
    ks = [j for j in range(max(0, c - 2), min(len(kf), c + 3))]
    p, _, D = sl._kf_points(ks)
    q = vo.orb_features(rv.image(s, t)[0], sl.cfg.n)[1]
    now = len(vo.match(D, q, None, max_dist=50, ratio=0.8)[0])
    orig = len(vo.match(D0[p], q, None, max_dist=50, ratio=0.8)[0])
    raw = len(vo.match(vo.orb_features(rv.image(s, c_frame)[0], sl.cfg.n)[1], q, None, max_dist=50, ratio=0.8)[0])
    last = np.arange(n0, n)
    changed = float(np.mean(np.any(sl.M.D[p] != D0[p], axis=1)))
    return dict(seq=s, t=t, c_frame=int(kf[c]), kind=kind, points=len(p), matches_now=now, matches_created=orig, raw=raw,
                share_overwritten=changed, created_last_same=len(last) > 0 and bool((sl.M.D[last] == D0[last]).all()))


if __name__ == "__main__":
    with mp.get_context("fork").Pool(len(CASES)) as pool:
        rows = pool.map(one, CASES)
    for r in rows:
        print(r, flush=True)
    name = sys.argv[1] if len(sys.argv) > 1 else "diag_reloc"
    (Path(__file__).resolve().parent / "data" / f"{name}.json").write_text(json.dumps(rows, indent=1))
