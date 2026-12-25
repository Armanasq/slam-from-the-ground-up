"""Why a map gives better planes than the previous scan: where the five nearest neighbours of a registration point lie.

For 14 frames spread over KITTI 00 the chapter's odometry runs for 30 scans, and the 31st scan is registered to the map.
Its registration points then look for their five nearest neighbours in three clouds: the previous scan as measured, the
previous scan thinned to one point per 0.5 m voxel (what the scan-to-scan arm of the lab holds), and the map. Counted
are the points whose five neighbours all lie on one ring, and those that get a usable plane (all five within 1 m, and
eq-planar passes). Known answer first: every scan must split into the 64 rings of the sensor.

Run: python chapters/26-lidar-3d/neighbours.py [--smoke]      (about a minute; KITTI 00 scans needed)
"""
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, SMOKE, Results, diagnostic, plt
from slamfoundry import datasets, grid, lio
from slamfoundry.pose import transform

STARTS = [1000] if SMOKE else [*range(100, 4301, 350), 1000]
CLOUDS = ("raw", "thin", "map")


def one(f0):
    """Per registration point: its range, and per cloud (matched, on one ring, plane passes, normal)."""
    od = lio.Odometry(max_dist=1.0, lmap=lio.LocalMap(0.5, 2))
    for i in range(f0, f0 + 31):
        raw = datasets.kitti_velodyne(i)[:, :3]
        P = lio.kitti_vertical_correction(raw.astype(float))
        if i == f0 + 30:
            world_map = od.lmap.P.copy()
        else:
            prev, prev_raw = P, raw
        od.step(P)
    ring = grid.ring_index(prev_raw)
    assert ring.max() + 1 == 64, f"frame {f0 + 29}: {ring.max() + 1} rings"
    keep = lio.keep_first_per_voxel(prev, 0.5)
    prev = transform(od.poses[-2], prev)
    src = P[lio.keep_first_per_voxel(P, 0.5)]
    src = src[lio.keep_first_per_voxel(src, 1.5)]
    out = {"r": np.linalg.norm(src, axis=1)}
    for name, cloud, rg in (("raw", prev, ring), ("thin", prev[keep], ring[keep]), ("map", world_map, None)):
        d, j = cKDTree(cloud).query(transform(od.poses[-1], src), 5)
        normal, _, planar = lio.plane_fit(cloud[j])
        out[name + "_match"] = d[:, -1] < 1.0
        out[name + "_ring"] = np.zeros(len(src), bool) if rg is None else (rg[j] == rg[j][:, :1]).all(1)
        out[name + "_plane"] = out[name + "_match"] & planar
        out[name + "_n"] = normal
    return out


if __name__ == "__main__":
    with Pool(min(8, len(STARTS))) as pool:
        runs = pool.map(one, STARTS, chunksize=1)
    A = {k: np.concatenate([o[k] for o in runs]) for k in runs[0]}
    pct = lambda x: 100 * float(np.mean(x))
    angle = {}
    for c in ("raw", "thin"):
        both = A["map_plane"] & A[c + "_plane"]
        dot = np.abs(np.einsum("ij,ij->i", A[c + "_n"][both], A["map_n"][both]))
        angle[c] = np.degrees(np.arccos(np.clip(dot, 0, 1)))
    v = {"nb_scans": f"{len(runs)}", "nb_points": f"{len(A['r'])}"}
    for c in CLOUDS:
        v[f"nb_{c}_plane_pct"] = f"{pct(A[c + '_plane']):.0f}"
        if c != "map":
            v[f"nb_{c}_ring_pct"] = f"{pct(A[c + '_ring'][A[c + '_match']]):.0f}"
            v[f"nb_{c}_off30_pct"] = f"{pct(angle[c] > 30):.0f}"
    print(v)

    edges = np.array([4, 8, 12, 18, 26, 36, 50, 75])
    mid = np.sqrt(edges[1:] * edges[:-1])
    bins = [(A["r"] >= a) & (A["r"] < b) for a, b in zip(edges[:-1], edges[1:])]
    style = {"raw": (C[1], "s", "--", "previous scan"), "thin": (C[3], "^", "-.", "previous scan, thinned"), "map": (C[0], "o", "-", "map")}
    f, ax = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for c, (col, m, ls, name) in style.items():
        ax[1].plot(mid, [pct(A[c + "_plane"][b]) for b in bins], color=col, marker=m, ls=ls, ms=4, label=name)
        if c != "map":
            ax[0].plot(mid, [pct(A[c + "_ring"][b & A[c + "_match"]]) for b in bins], color=col, marker=m, ls=ls, ms=4)
            ax[2].plot(np.sort(angle[c]), 100 - 100 * np.arange(len(angle[c])) / len(angle[c]), color=col, ls=ls)
    ax[0].set_title("all five neighbours on one ring"); ax[1].set_title("point gets a usable plane")
    ax[2].set_title("plane turned from the map's by more")
    for a in ax:
        a.set_ylim(0, 100)
    for a in ax[:2]:
        a.set_xscale("log"); a.set_xticks([5, 10, 20, 50], ["5", "10", "20", "50"]); a.minorticks_off(); a.set_xlabel("range (m)")
    ax[0].set_ylabel("share of points (%)"); ax[2].set_xlabel("angle (°)"); ax[2].set_xticks([0, 30, 60, 90])
    f.legend(*ax[1].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    Results(__file__).fig(f, "neighbours")
    if not SMOKE:
        diagnostic(__file__, v)
