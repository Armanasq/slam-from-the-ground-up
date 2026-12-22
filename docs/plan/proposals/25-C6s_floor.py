"""Noise floor for the proposal 25-C6s, from 300 consecutive steps (frames 3600 to 3899), so that the correlation between
neighbouring steps, which share a scan and an image, is in it. Three sensors: scans (correlative matcher), camera, ground
truth. Prints the matcher's heading variance from the three-cornered hat, its standard error over blocks of 20 steps, and
the ratio to the variance the score surface claims. These 300 steps are used up: the proposed check must not use them.
Run: python docs/plan/proposals/25-C6s_floor.py
"""
import importlib.util
from multiprocessing import Pool
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("c6r_cause", Path(__file__).resolve().parents[3] / "chapters/25-lidar-2d/c6r_cause.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
F = np.arange(3600, 3900)


def one(i):
    x, P, icp, cam = cc.one(int(i))
    return x[2], P[2, 2], icp[2], cam


if __name__ == "__main__":
    with Pool(6) as p:
        c, v, icp, m = np.array(p.map(one, F, chunksize=2)).T
    g = cc.GT[F, 2]
    a, b, d = (cc.MDEG * cc.gd.wrap(x) for x in (c - g, c - m, g - m))
    hat = lambda s: (np.var(a[s]) + np.var(b[s]) - np.var(d[s])) / 2
    claim = lambda s: np.mean(v[s]) * cc.MDEG ** 2
    al = np.arange(len(F))
    print("interpolated runs inside:", [r for r in cc.flat_turns() if r[0] <= F[-1] and r[1] >= F[0]])
    for nm, y in (("csm-gt", a), ("csm-cam", b), ("gt-cam", d)):
        y = y - y.mean()
        print(f"{nm}: sd {y.std():.1f} mdeg, correlation at lag 1, 2, 3, 5: {[round(float((y[k:] * y[:-k]).mean() / y.var()), 2) for k in (1, 2, 3, 5)]}")
    rng = np.random.default_rng(0)
    for L in (1, 20, 50):
        blocks = al.reshape(-1, L)
        s = [np.concatenate(blocks[rng.integers(0, len(blocks), len(blocks))]) for _ in range(2000)]
        r = np.array([hat(x) / claim(x) for x in s])
        print(f"blocks of {L}: matcher variance {hat(al):.0f} mdeg^2 (sd {np.sqrt(max(hat(al), 0)):.1f}), claimed {claim(al):.0f}, "
              f"ratio {hat(al) / claim(al):.2f}, SE {r.std():.2f} on {len(F)} steps")
