"""SLAM with a LiDAR alone: odometry, loop closures between local maps, and a pose graph that drops the wrong ones.

    slam = LidarSLAM()
    for scan in scans:                     # (N, 3) in the sensor's frame, m, de-skewed if the sensor moves fast
        slam.step(scan)
    T = slam.trajectory()                  # (n, 4, 4), one pose per scan, in the frame of the first
    print(slam)                            # loops kept, and why the others were not
    vol = tsdf.build(T, scans, v=0.2, trunc=0.6)       # a map from the corrected poses (mapping.tsdf, or maps.build)

The odometry is lio.Odometry and never hears of a loop, so a wrong one cannot throw it off its track. Every `keyframe` metres a scan is kept.
Its Scan Context (place) proposes earlier keyframes. The scans around both are joined into local maps, as KISS-SLAM does
[@guadagnino2025kissslam], and registered. A loop counts if the two maps cover each other. How well it is known is taken
from the registration's Hessian: between two parallel walls a loop says nothing about the way along them, and says so.
The graph holds the odometry between keyframes and the loops, and is solved when a trajectory is asked for, by graduated
non-convexity (robust.gnc), which drops loops that the others contradict.

Where the odometry is lost (`odometry.lost`), no local map reaches across that step, and the graph holds it so loosely that loops between
before and after put the two parts together. A scan without points makes no keyframe.
A sensor that does not see all round finds a place again when it looks about the same way: Scan Contexts are compared over the sectors that
both have (`Settings.min_sectors`), and seen from the other side such a place has nothing in common with itself.

What it cannot do. A place that looks the same in two parts of a building passes the overlap test, and if no other loop contradicts it, it
stays; a single loop across a lost step has nothing that could contradict it. A wrong pose that the odometry does not report as lost is taken
as a good one. A scan between two keyframes keeps its odometry to the one before it, lost or not."""
from typing import NamedTuple

import numpy as np
from scipy.stats import chi2

from ..core import lie_single as lie
from ..core.pose import inv_T, transform
from ..estimation import lio
from ..frontend import place, registration
from ..optim import graph, opt, robust
from ..optim.factors import Noise


class Settings(NamedTuple):
    """Lengths in metres, for a street. In rooms divide them by about five, and give LidarSLAM an lio.Odometry with finer voxels."""
    keyframe: float = 2.0             # way between two keyframes
    turn: float = 0.35                # or this much rotation, rad
    reach: float = 10.0               # way on both sides of a keyframe whose scans make its local map
    gap: float = 50.0                 # way that has to lie between two visits
    lmax: float = 80.0                # radius of the Scan Context
    candidates: int = 3               # tried per keyframe, the best by Scan Context first
    max_context: float = 0.45         # Scan Context distance above which nothing is tried
    min_sectors: int = 10             # sectors of 6 deg that two Scan Contexts have to share; only those are compared. None: all 60
    voxel: float = 0.5                # of the local maps
    max_dist: tuple = (6.0, 2.0, 1.0) # pairs in the registration, coarse to fine
    min_overlap: float = 0.5          # share of the standing surfaces of each map that the other one has too
    spacing: float = 4.0              # way between two searches
    odo_sigma: tuple = (0.0015, 0.00015) # odometry: m and rad for one metre of way; grows with its square root
    doubt: float = 5.0                # the loops are chosen with odo_sigma times this, see solve()
    loop_sigma: tuple = (0.005, 0.00025) # what a loop is never known better than, m and rad
    surfaces: int = 1000              # a registration of thousands of points knows its pose as well as so many independent ones


class Loop(NamedTuple):
    """Keyframe i seen again from keyframe j: T is T_ij, cov its covariance (translation first, right)."""
    i: int
    j: int
    T: np.ndarray
    cov: np.ndarray
    overlap: float
    context: float


def _cover(src, tgt, T, near):
    """Share of the standing surfaces of each map with a point of the other within `near`, the smaller of the two. The road is
    left out: any road covers any other."""
    P, up = transform(T, src.P), np.abs(src.N @ T[2, :3]) < 0.7
    d, _ = tgt.tree.query(P[up], 1, distance_upper_bound=near)
    e, _ = registration.Tree(P).query(tgt.P[np.abs(tgt.N[:, 2]) < 0.7], 1, distance_upper_bound=near)
    return min(np.isfinite(d).mean(), np.isfinite(e).mean()) if len(d) and len(e) else 0.0


class LidarSLAM:
    def __init__(self, cfg=Settings(), odometry=None):
        self.cfg, self.odometry = cfg, odometry if odometry is not None else lio.Odometry()
        self.way = []                                              # m driven at each scan
        self.key, self.scans, self.contexts, self.ring = [], [], [], []      # keyframes: number of the scan, points, descriptor, ring key
        self.loops, self.refused = [], []                          # Loop; (j, i, reason)
        self.searched = -np.inf                                    # m driven at the last keyframe searched
        self._clouds = {}                                          # the last local maps made into clouds
        self.done = 0                                              # keyframes searched for a loop
        self._ahead = None                                         # what to forget when solve() had to search before the maps were complete
        self.solved = None                                         # (the loops solved with, poses, weights, chi2, dof)

    def step(self, P):
        """One scan. Returns its pose by odometry; the corrected ones come from trajectory()."""
        P = np.asarray(P, float)
        T = self.odometry.step(P)
        poses = self.odometry.poses
        self.way.append(self.way[-1] + np.linalg.norm(T[:3, 3] - poses[-2][:3, 3]) if self.way else 0.0)
        if len(P) and (not self.key or self.way[-1] - self.way[self.key[-1]] >= self.cfg.keyframe or
                       np.linalg.norm(lie.log_so3(poses[self.key[-1]][:3, :3].T @ T[:3, :3])) >= self.cfg.turn):
            Q = P[lio.keep_first_per_voxel(P, self.cfg.voxel)]
            sc = place.scan_context(Q, lmax=self.cfg.lmax, z_offset=-np.quantile(Q[:, 2], 0.01))
            if self._ahead:                                        # asked in mid-drive: search those keyframes again, with whole maps
                self.done, self.searched, loops, refused = self._ahead
                del self.loops[loops:], self.refused[refused:]
                self._ahead = None
            self.key.append(len(poses) - 1)
            self.scans.append(Q)
            self.contexts.append(sc)
            self.ring.append(place.ring_key(sc))
        while self.done < len(self.key) and self.way[-1] - self.way[self.key[self.done]] >= self.cfg.reach:
            self._search(self.done)
            self.done += 1
        return T

    def _breaks(self):
        """For each keyframe the number of lost scans up to it. lost[k] speaks of the step into scan k, so between two keyframes with the
        same number the odometry held all the way."""
        return np.cumsum(self.odometry.lost, dtype=int)[self.key]

    def _near(self, k):
        """The keyframes within `reach` of way of keyframe k, with no lost scan in between."""
        way, breaks = np.array([self.way[i] for i in self.key]), self._breaks()
        return np.flatnonzero((np.abs(way - way[k]) <= self.cfg.reach) & (breaks == breaks[k]))

    def _cloud(self, k, voxel):
        """The local map of keyframe k as a registration.Cloud. The same earlier keyframes are tried again and again, so the last 32
        clouds are kept, about 100 MB. A map changes only while keyframes still come within its reach, and then it is made anew."""
        name = k, voxel, int(self._near(k)[-1])
        cloud = self._clouds.pop(name, None)
        if cloud is None:
            cloud = registration.Cloud(self._local(k, voxel))
        self._clouds[name] = cloud                                 # the newest at the end
        if len(self._clouds) > 32:
            del self._clouds[next(iter(self._clouds))]
        return cloud

    def _local(self, k, voxel):
        """The scans within `reach` of keyframe k, in its frame."""
        near = self._near(k)
        near = near[np.argsort(np.abs(near - k), kind="stable")]                 # k's own points first: they are kept where voxels are shared
        back = inv_T(self.odometry.poses[self.key[k]])
        P = np.concatenate([transform(back @ self.odometry.poses[self.key[n]], self.scans[n]) for n in near])
        return P[lio.keep_first_per_voxel(P, voxel)]

    def _search(self, j):
        cfg, way = self.cfg, np.array([self.way[i] for i in self.key])
        if way[j] - self.searched < cfg.spacing:
            return
        self.searched = way[j]
        old = np.flatnonzero(way < way[j] - cfg.gap)
        if not len(old):
            return
        near = old[np.argsort(np.linalg.norm(np.array(self.ring)[old] - self.ring[j], axis=1), kind="stable")[:50]]
        d, shift = place.sc_distance(self.contexts[j], np.array(self.contexts)[near], cfg.min_sectors)
        src, tried = None, []
        for c in np.argsort(d, kind="stable"):
            i = int(near[c])
            if len(tried) == cfg.candidates or d[c] > cfg.max_context:
                break
            if any(abs(way[i] - way[t]) < cfg.reach for t in tried):             # its neighbour, tried already
                continue
            tried.append(i)
            if src is None:
                src = self._cloud(j, 2 * cfg.voxel)
            found = self._register(i, j, src, int(shift[c]), float(d[c]))
            if isinstance(found, Loop):
                self.loops.append(found)
                return
            self.refused.append((j, i, found))

    def _register(self, i, j, src, shift, context):
        """Loop between keyframes i and j, or the reason why not."""
        cfg = self.cfg
        T = np.eye(4)
        T[:3, :3] = lie.exp_so3([0.0, 0.0, -place.shift_to_yaw(shift)])       # that yaw goes from i to j, T from j to i
        tgt = self._cloud(i, 2 * cfg.voxel)                                   # a coarse map turns most wrong places away
        for d in cfg.max_dist[:-1]:
            T, _ = registration.register(src, tgt, T, max_dist=d, max_iter=30, tol=1e-3)
        if _cover(src, tgt, T, 2 * cfg.voxel) < cfg.min_overlap:
            return "the coarse maps do not cover each other"
        tgt = self._cloud(i, cfg.voxel)
        T, info = registration.register(src, tgt, T, max_dist=cfg.max_dist[-1])
        overlap = _cover(src, tgt, T, cfg.voxel)
        if overlap < cfg.min_overlap:
            return "the maps do not cover each other"
        at = transform(T, src.P)
        a, b = registration.associate(at, tgt.tree, cfg.max_dist[-1])
        r = np.einsum("ni,ni->n", at[a] - tgt.P[b], tgt.N[b])
        left = np.mean(r**2) * len(r) / cfg.surfaces * np.linalg.pinv(info["H"], hermitian=True)       # in the axes of i; an axis nobody holds gets
        w, V = np.linalg.eigh(info["H"])                                                               # a variance of 100 m^2 or rad^2 instead
        left += V[:, w < 1e-9 * w[-1]] @ V[:, w < 1e-9 * w[-1]].T * 100
        A = lie.Ad_se3(inv_T(T))
        return Loop(i, j, T, A @ left @ A.T + np.diag(np.repeat(np.square(cfg.loop_sigma), 3)), float(overlap), context)

    def solve(self):
        """Poses of the keyframes (n, 4, 4) and the weight of each loop, 0 for one that was dropped. Solved anew when the loops have changed;
        keyframes that came without a loop hang on the last solve by their odometry, which is where the solver would put them.
        The newest keyframes are searched with the part of their maps that is there, and searched again when the drive goes on, so
        that asking changes nothing later.

        The loops are chosen with an odometry `doubt` times worse than odo_sigma, and the poses come from odo_sigma itself. An odometry
        that drifts more than it is said to would otherwise outvote right loops, all of them at once."""
        if self.done < len(self.key):                              # the last keyframes have no scans after them
            self._ahead = self.done, self.searched, len(self.loops), len(self.refused)
            while self.done < len(self.key):
                self._search(self.done)
                self.done += 1
        used = tuple((l.i, l.j, l.T.tobytes(), l.cov.tobytes()) for l in self.loops)
        if self.solved is None or self.solved[0] != used:
            X = np.array([self.odometry.poses[k] for k in self.key])
            way = np.array([self.way[k] for k in self.key])
            sigma, breaks = np.repeat(self.cfg.odo_sigma, 3), self._breaks()
            chain = [(k, k + 1, inv_T(X[k]) @ X[k + 1], sigma * np.sqrt(max(way[k + 1] - way[k], 0.1)) if breaks[k + 1] == breaks[k]
                      else np.repeat((max(way[k + 1] - way[k], self.cfg.keyframe), 1.0), 3)) for k in range(len(X) - 1)]   # lost: as long as the way, 1 rad
            loops = [(l.i, l.j, l.T, Noise.cov(l.cov)) for l in self.loops]
            m = len(chain)
            w, cost, dof = np.ones(len(self.loops)), 0.0, 0
            if self.loops:
                edges = [(i, j, T, Noise.sigmas(self.cfg.doubt * s)) for i, j, T, s in chain] + loops
                X, w, _ = robust.gnc(graph.PoseGraph(lie.SE3, len(X), edges, fixed=[0]), X, np.arange(len(edges)) >= m, chi2.ppf(0.99, 6))
                w = (w[m:] > 0.5).astype(float)
                kept = [(i, j, T, Noise.sigmas(s)) for i, j, T, s in chain] + [e for e, keep in zip(loops, w) if keep]
                X, h = opt.solve(graph.PoseGraph(lie.SE3, len(X), kept, fixed=[0]), X)
                cost, dof = 2 * h["cost"][-1], h["dof"]
            self.solved = used, X, w, cost, dof
        X = self.solved[1]
        if len(X) < len(self.key):                                 # no new loop: nothing before them can move
            new, last = self.key[len(X):], self.odometry.poses[self.key[len(X) - 1]]
            X = np.concatenate([X, X[-1] @ inv_T(last) @ np.array([self.odometry.poses[k] for k in new])])
            self.solved = used, X, *self.solved[2:]
        return self.solved[1], self.solved[2]

    def trajectory(self):
        """The corrected pose of every scan (n, 4, 4). A scan between two keyframes keeps its odometry to the one before it."""
        if not self.key:
            return np.zeros((0, 4, 4))
        X, _ = self.solve()
        T = np.array(self.odometry.poses)
        k = np.searchsorted(self.key, np.arange(len(T)), side="right") - 1
        return X[k] @ inv_T(T[np.array(self.key)[k]]) @ T

    def __str__(self):
        _, w = self.solve() if self.key else (None, np.zeros(0))
        lines = [f"{len(self.way)} scans, {self.way[-1] if self.way else 0:.0f} m, {len(self.key)} keyframes, {np.sum(self.odometry.lost):.0f} scans lost",
                 f"{int(w.sum())} loops kept, {int((w == 0).sum())} dropped because the others contradict them"]
        if w.sum():
            cost, dof = self.solved[3:]
            lines.append(f"chi2 {cost:.0f}, expected about {dof}")
            if cost > 5 * dof:
                lines.append(f"the odometry is worse than odo_sigma says, by about {np.sqrt(cost / dof):.0f} times: set it higher")
        for reason in sorted({r for *_, r in self.refused}):
            lines.append(f"{sum(r == reason for *_, r in self.refused)} candidates refused: {reason}")
        return "\n".join(lines)
