"""Diagnostic for D3: how far does the ATE of one replay at speed 3 depend on which frames happen to be dropped? No check, no threads.
The keep-last queue (depth 1) is run in virtual time: a frame takes its measured processing time times a factor, and the next frame
tracked is the newest that has arrived by then. KITTI 00, frames 0 to 599, speed 3, factors 0.70 to 1.30.
Known answer: factor 0 drops nothing and gives the ATE of the run without drops (r_s3u_ate, every frame tracked).
Expected, written before running: if D3's 8.13 m (2026-12-23) against 0.79 m (2026-12-22) is the pattern of drops and not a changed
program, both sizes appear among the runs, and the large ones have a lost frame that the small ones do not.
Run: python chapters/17-real-time/diag_spread.py [--velocity] [--smoke]; then --values"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import camera as cam, datasets, eval as ev, place, system
HERE, SMOKE = Path(__file__).parent, "--smoke" in sys.argv
FACTORS = [0.0, 1.0] if SMOKE else [0.0] + [round(float(x), 2) for x in np.arange(0.70, 1.31, 0.04)]


def setup():
    cv2.setNumThreads(1)
    KD, CAL, TG = datasets.kitti_dir("00"), datasets.kitti_calib("00"), datasets.kitti_poses("00")
    _, B = cam.stereo_from_P(CAL["P0"], CAL["P1"])
    z = np.load(Path(os.environ["SLAM_EXTRA"]) / "ch16_cache" / "voc_euroc.npz", allow_pickle=True)
    V = place.Vocabulary.__new__(place.Vocabulary)
    V.k, V.L, V.centres, V.word, V.idf = 10, 4, z["centres"], z["word"], z["idf"]
    V.children = [np.array(c[1:], int) for c in z["children"]]; V.W = len(V.idf)
    return KD, TG, CAL["P0"][:, :3], B, V


def result(s, ix, TG):
    T = s.trajectory()
    e = np.linalg.norm(TG[ix][:, :3, 3] - ev.align(TG[ix], T, "se3")[0][:, :3, 3], axis=1)
    lost, rel = (np.flatnonzero(np.asarray(s.st[k], bool)) for k in ("lost", "reloc"))
    return {"ate": float(np.sqrt(np.mean(e**2))), "lost": ix[lost].tolist(), "reloc": ix[rel].tolist()}


def replay(a):
    """One recorded drop pattern again, shifted to the stretch that starts at frame f0, with the velocity kept or reset after a loss."""
    factor, seq, f0, keep = a
    KD, TG, K, B, V = setup()
    s, ix = system.KeyframeSLAM(K, B, V, system.Settings(keep_velocity=keep)), np.array(seq) + f0
    for k, q in zip(ix, seq):
        s.step(*[cv2.imread(str(KD / d / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for d in ("image_0", "image_1")], int(q))
    return {"factor": factor, "f0": f0, "keep": keep, **result(s, ix, TG)}


def run(factor):
    KD, TG, K, B, V = setup()
    tt = np.asarray(datasets.kitti_times("00"))[:600]; arrive = (tt - tt[0]) / 3.0
    s, seq, now, k = system.KeyframeSLAM(K, B, V), [], 0.0, 0
    while k < 600:
        im = [cv2.imread(str(KD / d / f"{k:06d}.png"), cv2.IMREAD_GRAYSCALE) for d in ("image_0", "image_1")]
        t0 = time.perf_counter(); s.step(*im, k); dt = factor * (time.perf_counter() - t0)
        seq.append(k); now = max(now, arrive[k]) + dt
        k = max(k + 1, int(np.searchsorted(arrive, now, "right")) - 1)
    ix = np.array(seq)
    return {"factor": factor, "dropped": 600 - len(ix), "seq": seq, **result(s, ix, TG),
            "maxgap": int(np.diff(ix).max() - 1)}


def values():
    """The numbers the text quotes, from the two raw files."""
    from _common import diagnostic
    a = np.array([o["ate"] for o in json.loads((HERE / "data" / "spread.json").read_text()) if o["factor"] > 0])
    v = {"sp_n": len(a), "sp_min": f"{a.min():.2f}", "sp_max": f"{a.max():.1f}", "sp_med": f"{np.median(a):.1f}", "sp_bad": int((a > 6).sum())}
    o = [x for x in json.loads((HERE / "data" / "velocity.json").read_text()) if x["factor"] > 0]
    for f0 in (0, 600, 1200):
        r, k = (np.array([x["ate"] for x in o if x["f0"] == f0 and x["keep"] == kv]) for kv in (False, True))
        v |= {f"kv_reset_{f0}": f"{np.median(r):.1f}", f"kv_kept_{f0}": f"{np.median(k):.1f}", f"kv_better_{f0}": int((k < r).sum())}
    diagnostic(__file__, v)
    print(v)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
    if "--values" in sys.argv:
        values(); sys.exit()
    if "--velocity" in sys.argv:                                  # ledger 2026-12-23: the paired test of Settings.keep_velocity
        pat = [(o["factor"], o["seq"]) for o in json.loads((HERE / "data" / "spread.json").read_text())]
        pat = pat[:2] if SMOKE else pat
        with Pool(12) as p:
            out = p.map(replay, [(f, q, f0, kv) for f0 in ((0,) if SMOKE else (0, 600, 1200)) for f, q in pat for kv in (False, True)], chunksize=1)
        for r, k in zip(out[::2], out[1::2]):
            print(f"from {r['f0']:4d} factor {r['factor']:.2f}  reset {r['ate']:6.2f} m lost {r['lost']}   kept {k['ate']:6.2f} m lost {k['lost']}")
        if not SMOKE:
            (HERE / "data" / "velocity.json").write_text(json.dumps(out) + "\n")
        sys.exit()
    with Pool(6) as p:
        out = p.map(run, FACTORS, chunksize=1)
    for o in sorted(out, key=lambda o: o["ate"]):
        print(f"factor {o['factor']:.2f}  dropped {o['dropped']:3d}  max gap {o['maxgap']}  ATE {o['ate']:.2f} m  lost at {o['lost']}")
    if not SMOKE:
        (HERE / "data" / "spread.json").write_text(json.dumps(out) + "\n")
