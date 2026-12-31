"""SLAM with a LiDAR alone: odometry, loop closures between local maps, and a pose graph that drops the wrong ones.

    slam = LidarSLAM()
    for scan in scans:                     # (N, 3) in the sensor's frame, m, de-skewed if the sensor moves fast
        slam.step(scan)
    T = slam.trajectory()                  # (n, 4, 4), one pose per scan, in the frame of the first
    slam = LidarSLAM(background=True)      # the same result, the loops searched by a thread of their own: step() does not wait for them
    print(slam)                            # loops kept, and why the others were not
    slam.save("drive.npz")                 # LidarSLAM.load("drive.npz") goes on where this one stands
    vol = tsdf.build(T, scans, v=0.2, trunc=0.6)       # a map from the corrected poses (mapping.tsdf, or maps.build)

The odometry is lio.Odometry and never hears of a loop, so a wrong one cannot throw it off its track. Every `keyframe` metres a scan is kept.
Its Scan Context (place) proposes earlier keyframes. The scans around both are joined into local maps, as KISS-SLAM does
[@guadagnino2025kissslam], and registered. A loop counts if the two maps cover each other. How well it is known is taken
from the registration's Hessian: between two parallel walls a loop says nothing about the way along them, and says so (a direction that
lio.weak_directions names counts for nothing in a loop).
The graph holds the odometry between keyframes and the loops, and is solved when a trajectory is asked for, by graduated
non-convexity (robust.gnc), which drops loops that the others contradict.

With `background=True` step() runs the odometry and hands each keyframe whose local map is complete to one thread, which searches them in their order, each
with the keyframes and the lost scans of the step that handed it over: loops, poses and covariances are the same bits as without, whatever the timing.
solve(), trajectory(), save() and str() wait for the searches, as does wait(), after which `loops` and `refused` are complete. At most QUEUE keyframes
wait; step() then waits too, so none is dropped. An error of a search is raised once, by the next call of step(), health(), wait() or one of these, which
then does nothing else; that keyframe is not searched again and the map is left as it was. A process that forks, or ends, first finishes the searches.
It does not make the searches cheaper: where the drive runs faster than they do, step() still waits for them.

Where the odometry has slipped (`odometry.slipped`, or `lost` if it has no such list), no local map reaches across that step, and the graph holds it so
loosely that loops between before and after put the two parts together. Where a scan did not hold a direction of its pose (`odometry.weak`), in a
corridor the way along it, the graph holds the step as loosely along that direction alone, and a loop puts the correction there. Two maps that leave a direction
open make no loop: they fit just as well one door further on. So inside a corridor no place is found again,
and one end wall with less than 4 % of the points does not count (lio.weak_directions). A scan without points makes no keyframe.
A sensor need not see all round. Where some sector of the Scan Context has no point in any keyframe within `reach` of way of a keyframe, its
comparisons take only the sectors that both Scan Contexts have, at least SECTORS of them. This is decided along the drive, so scans may be
cut for a part of it only: where one of two keyframes sees all round and the other does not, the local map of the first is built from the
sectors that the other sees. `Settings(min_sectors=n)` compares that way everywhere, with at least n sectors. A sensor that does not see all
round finds a place again when it is seen about the same way.

What it cannot do. A place that looks the same in two parts of a building passes the overlap test, and if no other loop contradicts it, it
stays; a single loop across a lost step has nothing that could contradict it. A wrong pose that the odometry does not report as lost is taken
as a good one. A scan between two keyframes keeps its odometry to the one before it, lost or not."""
import collections
import json
import os
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from scipy.stats import chi2

from ..core import lie_single as lie
from ..core.pose import hat, inv_T, transform
from ..estimation import lio
from ..frontend import place, registration
from ..optim import graph, robust, solve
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
    min_sectors: int | None = None    # None: as the scans show, see the module. A number: only the sectors of the Scan Contexts that both have, at least so many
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


REFUSE_P = 0.999                  # the chi2 quantile above which solve() does not apply what a graph with loops gave: of right ones, 1 in 1000
FORMAT = 1                        # of the file LidarSLAM.save writes; raise it when its arrays change their meaning
QUEUE = 32                        # keyframes that may wait for a background search, 64 m of way with the Settings of a street
SECTORS = 10                      # of the 60 of a Scan Context, that two views which are not all round must both have (Settings.min_sectors None)

_BACKGROUND = weakref.WeakSet()   # the LidarSLAMs that have a thread of their own


def _before_fork():
    """A child has the memory of the process and none of its threads: the searches are finished and the threads ended first."""
    for slam in list(_BACKGROUND):
        slam._reap(0)
        slam._worker.shutdown()
        slam._worker = None
    _BACKGROUND.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork)


def _pack(name, x, a):
    """One attribute of the odometry for save(): its arrays go into a, what it was is returned. A kind that is not known is an error,
    so that nothing is dropped silently."""
    if x is None or isinstance(x, (bool, int, float, str, np.generic)):
        return "plain", x.item() if isinstance(x, np.generic) else x
    if isinstance(x, np.ndarray) and x.dtype != object:
        a[name] = x
        return "array", None
    if isinstance(x, list) and all(isinstance(v, (bool, int, float, np.generic, np.ndarray)) for v in x):
        if len({np.shape(v) for v in x}) <= 1:
            a[name] = np.array(x)
            return "list", None
        a[name], a[f"{name}_n"] = np.concatenate(x), np.array([len(v) for v in x])          # arrays of several lengths
        return "ragged", None
    raise TypeError(f"LidarSLAM.save cannot store odometry.{name[4:]}, a {type(x).__name__}")


def _cover(src, tgt, T, near, least=0.0):
    """Share of the standing surfaces of each map with a point of the other within `near`, the smaller of the two. The road is
    left out: any road covers any other. Where the share of src is under `least`, that of tgt is not found, since the smaller one is under it
    too, and the share of src is returned."""
    P, up = transform(T, src.P), np.abs(src.N @ T[2, :3]) < 0.7
    d, _ = tgt.tree.query(P[up], 1, distance_upper_bound=near)
    share = np.isfinite(d).mean() if len(d) else 0.0
    if share < least:
        return share
    e, _ = registration.Tree(P).query(tgt.P[np.abs(tgt.N[:, 2]) < 0.7], 1, distance_upper_bound=near)
    return min(share, np.isfinite(e).mean()) if len(e) else 0.0


def _in_frame(weak, at, T):
    """Directions (k, 6) of lio.weak_directions, translation and rotation about the axes of the odometry's frame, the rotation about `at`, as right
    perturbations of the pose T (translation first): what a change of the scan there does to the edge that ends at T, when all from there on moves with it."""
    rho, phi = weak[:, :3], weak[:, 3:]
    return np.c_[(rho + np.cross(phi, T[:3, 3] - at)) @ T[:3, :3], phi @ T[:3, :3]]


class LidarSLAM:
    def __init__(self, cfg=Settings(), odometry=None, background=False):
        self.cfg, self.odometry = cfg, odometry if odometry is not None else lio.Odometry()
        self.background = background                               # search for loops in a thread of its own, see the module
        self._worker, self._queue, self._error = None, collections.deque(), None
        self._seen = None                                          # in a background search: (keyframes, _breaks()) of the step that asked for it
        self.way = []                                              # m driven at each scan
        self.key, self.scans, self.contexts, self.ring = [], [], [], []      # keyframes: number of the scan, points, descriptor, ring key
        self.loops, self.refused = [], []                          # Loop; (j, i, reason)
        self.searched = -np.inf                                    # m driven at the last keyframe searched
        self._clouds = {}                                          # the last local maps made into clouds
        self.done = 0                                              # keyframes searched for a loop
        self._ahead = None                                         # what to forget when solve() had to search before the maps were complete
        self.solved = None                                         # (the loops solved with, poses, weights, chi2, dof)
        self.rejected = []                                         # (j, i, why): loops that solve() did not apply

    def _submit(self, j):
        """Hands keyframe j to the thread that searches, with what a search in this step would see; waits where QUEUE are waiting."""
        if self._worker is None:
            self._worker = ThreadPoolExecutor(1, "LidarSLAM")
            _BACKGROUND.add(self)
        self._reap(QUEUE - 1)
        self._queue.append(self._worker.submit(self._behind, j, (len(self.key), self._breaks()), np.geterr()))

    def _behind(self, j, seen, err):
        """_search(j) in the thread that searches, as the step that asked for it would have run it: the keyframes of then, and its NumPy error state."""
        self._seen = seen
        try:
            with np.errstate(**err):
                self._search(j)
        finally:
            self._seen = None

    def _reap(self, left):
        """Waits until at most `left` searches are queued, and takes in those that are done. The first error is kept for _raise."""
        while self._queue and (len(self._queue) > left or self._queue[0].done()):
            e = self._queue[0].exception()                         # waits; still queued if an interrupt ends the wait
            self._queue.popleft()
            if e is None:
                continue
            if self._error is None:
                self._error = e
            else:
                warnings.warn(f"another background loop search failed: {type(e).__name__}: {e}", RuntimeWarning, stacklevel=2)

    def _raise(self):
        """The error of a background search, once, with its traceback; without waiting."""
        self._reap(len(self._queue))
        if self._error is not None:
            e, self._error = self._error, None
            raise e

    def wait(self):
        """Until no background search is queued: `loops` and `refused` are then those of a LidarSLAM without one. An error of a search is raised here."""
        self._reap(0)
        self._raise()

    def save(self, path):
        """Writes everything that step(), solve() and trajectory() use to one .npz file, numbers only and no pickle, under exactly this
        name; a file already there is replaced only once the new one is complete. Of the odometry it stores the attributes without a
        leading underscore and, of its local map `lmap` and of a map that it has set aside, the points and settings."""
        self.wait()
        if not self.key:
            raise ValueError("there is no keyframe yet: nothing to save")
        loops = self.loops
        a = dict(way=self.way, key=self.key, scan=np.concatenate(self.scans), scan_n=[len(P) for P in self.scans], context=self.contexts,
                 loop_ij=np.array([(l.i, l.j) for l in loops], int).reshape(-1, 2), loop_T=np.array([l.T for l in loops]).reshape(-1, 4, 4),
                 loop_cov=np.array([l.cov for l in loops]).reshape(-1, 6, 6),
                 loop_fit=np.array([(l.overlap, l.context) for l in loops]).reshape(-1, 2),
                 refused_ij=np.array([r[:2] for r in self.refused], int).reshape(-1, 2), refused=np.array([r[2] for r in self.refused], str))
        meta = dict(format=FORMAT, settings=self.cfg._asdict(), searched=self.searched, done=self.done, ahead=self._ahead, odometry={},
                    solved=None, lmap=None, rejected=self.rejected)
        if self.solved is not None:
            used, X, w, cost, dof = self.solved
            a.update(solved_ij=np.array([u[:2] for u in used], int).reshape(-1, 2), solved_X=X, solved_w=w,
                     solved_T=np.frombuffer(b"".join(u[2] for u in used)), solved_cov=np.frombuffer(b"".join(u[3] for u in used)))
            meta["solved"] = float(cost), int(dof)
        for name, x in vars(self.odometry).items():
            if name != "lmap" and not name.startswith("_"):
                meta["odometry"][name] = _pack(f"odo_{name}", x, a)
        settings = lambda m: dict(voxel=m.voxel, per_voxel=m.per_voxel, max_range=m.max_range, newest=m.newest)
        m = getattr(self.odometry, "lmap", None)
        if m is not None:
            a["lmap"], meta["lmap"] = m.P, settings(m)
        if getattr(self.odometry, "_aside", None) is not None:             # (map, piece, good, best) of lio, taken up again if a scan matches it
            m, piece, good, best = self.odometry._aside
            a["aside"], meta["aside"] = m.P, dict(map=settings(m), piece=piece, good=good, best=best)
        part = f"{path}.part"
        with open(part, "wb") as f:
            np.savez_compressed(f, meta=np.array(json.dumps(meta, default=lambda x: x.item())), **a)
        os.replace(part, path)

    @classmethod
    def load(cls, path, odometry=None, background=False):
        """The LidarSLAM that save() wrote; step() goes on as if it had never stopped. odometry: a new one of the class that was
        saved, lio.Odometry() by default; background as in LidarSLAM(). Loading runs no code from the file; one that cannot be read raises ValueError."""
        slam = cls(odometry=odometry, background=background)
        odo = slam.odometry
        with open(path, "rb") as f:
            try:
                z = np.load(f, allow_pickle=False)
                a = {s: z[s] for s in z.files}
                meta = json.loads(str(a["meta"]))
                if meta["format"] != FORMAT:
                    raise ValueError(f"format {meta['format']}, this version reads {FORMAT}")
                slam.cfg = Settings(**{s: tuple(x) if isinstance(x, list) else x for s, x in meta["settings"].items()})
                for name, (kind, x) in meta["odometry"].items():
                    if name not in vars(odo):
                        raise ValueError(f"its odometry had '{name}', which {type(odo).__name__} has not")
                    v = a.get(f"odo_{name}")
                    setattr(odo, name, x if kind == "plain" else v if kind == "array" else
                            (v.tolist() if v.ndim == 1 else list(v)) if kind == "list" else
                            np.split(v, np.cumsum(a[f"odo_{name}_n"])[:-1]))

                def fill(m, settings, P):
                    reach = settings.pop("max_range")
                    for s, x in settings.items():
                        setattr(m, s, x)
                    if len(P):                                     # through add(), which also makes the index; with no range every point stays
                        m.max_range = np.inf
                        m.add(P, np.zeros(3))
                    m.max_range = reach
                    return m

                if meta["lmap"] is not None:
                    fill(odo.lmap, meta["lmap"], a["lmap"])
                if meta.get("aside"):                              # not in files written before it was saved
                    d = meta["aside"]
                    odo._aside = fill(odo._blank(odo.lmap), d["map"], a["aside"]), d["piece"], d["good"], d["best"]
                elif hasattr(odo, "_aside"):
                    odo._aside = None
                slam.way, slam.key, slam.contexts = a["way"].tolist(), a["key"].tolist(), list(a["context"])
                slam.scans = np.split(a["scan"], np.cumsum(a["scan_n"])[:-1])
                slam.ring = [place.ring_key(c) for c in slam.contexts]
                slam.loops = [Loop(int(i), int(j), T, C, float(o), float(c)) for (i, j), T, C, (o, c) in
                              zip(a["loop_ij"], a["loop_T"], a["loop_cov"], a["loop_fit"], strict=True)]
                slam.refused = [(int(j), int(i), str(why)) for (j, i), why in zip(a["refused_ij"], a["refused"], strict=True)]
                slam.searched, slam.done = meta["searched"], meta["done"]
                slam.rejected = [(int(j), int(i), str(why)) for j, i, why in meta.get("rejected", [])]
                slam._ahead = meta["ahead"] and tuple(meta["ahead"])
                if meta["solved"] is not None:
                    used = tuple((int(i), int(j), T.tobytes(), C.tobytes()) for (i, j), T, C in
                                 zip(a["solved_ij"], a["solved_T"].reshape(-1, 4, 4), a["solved_cov"].reshape(-1, 6, 6), strict=True))
                    slam.solved = used, a["solved_X"], a["solved_w"], *meta["solved"]
                if not (len(slam.key) == len(slam.scans) == len(slam.contexts) and sum(a["scan_n"]) == len(a["scan"])
                        and len(slam.way) == len(odo.poses) > max(slam.key)):
                    raise ValueError("its arrays do not fit each other")
            except Exception as e:                                 # zipfile, zlib and NumPy raise a dozen kinds for a damaged file
                raise ValueError(f"{path} is not a saved LidarSLAM, or cannot be read: {e}") from e
        return slam

    def step(self, P, t=None):
        """One scan. Returns its pose by odometry; the corrected ones come from trajectory(). t: when it was taken, passed on to the odometry
        (lio.Odometry.step), which then allows for scans that are missing. None where the odometry has no pose yet (a first scan with too few points):
        that scan is not counted, and trajectory() has no pose for it."""
        self._raise()
        P = np.asarray(P, float)
        T = self.odometry.step(P) if t is None else self.odometry.step(P, t=t)
        if T is None:
            return None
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
            (self._submit if self.background else self._search)(self.done)
            self.done += 1
        return T

    def health(self):
        """types.Health of the last scan, that of the odometry. Its pieces are those of the odometry: trajectory() joins them where a loop reaches across. An odometry
        of your own needs a health() for it. why also says when the last solve did not apply a loop."""
        self._raise()
        h = self.odometry.health()
        if not self.rejected:
            return h
        refused = f"{len(self.rejected)} loops were refused by the last solve, the latest: {self.rejected[-1][2]}"
        return h._replace(why="; ".join(filter(None, [h.why, refused])))

    def _breaks(self):
        """For each keyframe the number of steps up to it that the odometry did not hold: those into a scan that slipped and out of it, because the
        next good scan jumps back to the map. Between two keyframes with the same number it held all the way."""
        bad = np.array(getattr(self.odometry, "slipped", self.odometry.lost), bool)
        bad[1:] |= bad[:-1].copy()
        return np.cumsum(bad)[self.key]

    def _usual_step(self):
        """The median way of a scan that held everything, m: what a step is likely to be where the odometry could not measure it."""
        weak = getattr(self.odometry, "weak", [])
        held = [d for d, w in zip(np.diff(self.way), weak[1:]) if not len(w)]
        return float(np.median(held)) if held else 0.0

    def _loose(self, k, step):
        """The covariance that the edge from keyframe k to k + 1 has on top of odo_sigma, (6, 6) in its axes: along what the scans from the one to the
        other did not hold (`odometry.weak`), as long as the way, and nothing elsewhere. None where they held all, or the odometry has no such list.
        The way is the odometry's own, which is what fails here: one that stands still in a tunnel has none. So it counts as at least `step` for every scan."""
        weak = getattr(self.odometry, "weak", None)
        a, b = self.key[k], self.key[k + 1]
        at = [n for n in range(a, b + 1) if weak is not None and len(weak[n])]
        if not at:
            return None
        T = self.odometry.poses
        D = np.concatenate([_in_frame(weak[n], T[n][:3, 3], T[b]) for n in at])
        return max(self.way[b] - self.way[a], self.cfg.keyframe, (b - a) * step)**2 / len(at) * (D.T @ D)

    def _near(self, k):
        """The keyframes within `reach` of way of keyframe k, with no lost scan in between."""
        nk, breaks = self._seen or (len(self.key), self._breaks())
        way = np.array([self.way[i] for i in self.key[:nk]])
        return np.flatnonzero((np.abs(way - way[k]) <= self.cfg.reach) & (breaks == breaks[k]))

    def _views(self):
        """What the sensor saw around each keyframe, (n, 60) bool: the sectors of the Scan Context with a point in some keyframe within `reach` of
        way. A single scan may lack some (open ground, a wall nearer than the sensor's least range), so one scan does not decide."""
        way = np.array([self.way[i] for i in self.key[:self._seen and self._seen[0]]])
        cs = np.cumsum([np.zeros(60, int)] + [c.any(0) for c in self.contexts[:len(way)]], axis=0)
        return cs[np.searchsorted(way, way + self.cfg.reach, "right")] > cs[np.searchsorted(way, way - self.cfg.reach)]

    def _cloud(self, k, voxel, view=None):
        """The local map of keyframe k as a registration.Cloud. The same earlier keyframes are tried again and again, so the last 32
        clouds are kept, about 100 MB. A map changes only while keyframes still come within its reach, and then it is made anew."""
        name = k, voxel, int(self._near(k)[-1]), None if view is None else view.tobytes()
        cloud = self._clouds.pop(name, None)
        if cloud is None:
            cloud = registration.Cloud(self._local(k, voxel, view))
        self._clouds[name] = cloud                                 # the newest at the end
        if len(self._clouds) > 32:
            del self._clouds[next(iter(self._clouds))]
        return cloud

    def _local(self, k, voxel, view=None):
        """The scans within `reach` of keyframe k, in its frame. view (60,) bool: of each scan only the points in these sectors of its own."""
        near = self._near(k)
        near = near[np.argsort(np.abs(near - k), kind="stable")]                 # k's own points first: they are kept where voxels are shared
        back = inv_T(self.odometry.poses[self.key[k]])
        scans = [self.scans[n] for n in near]
        if view is not None:
            scans = [P[view[(np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi) / (2 * np.pi / 60)).astype(int) % 60]] for P in scans]
        P = np.concatenate([transform(back @ self.odometry.poses[self.key[n]], Q) for n, Q in zip(near, scans)])
        return P[lio.keep_first_per_voxel(P, voxel)]

    def _search(self, j):
        cfg, way = self.cfg, np.array([self.way[i] for i in self.key[:self._seen and self._seen[0]]])
        if way[j] - self.searched < cfg.spacing:
            return
        self.searched = way[j]
        old = np.flatnonzero(way < way[j] - cfg.gap)
        if not len(old):
            return
        near = old[np.argsort(np.linalg.norm(np.array(self.ring[:len(way)])[old] - self.ring[j], axis=1), kind="stable")[:50]]
        if cfg.min_sectors is None:
            views = self._views()
            full = views.all(1)                                      # a ring key counts occupied bins: it does not compare a cut view with a full one
            near = np.r_[near, np.setdiff1d(old[full[old] != full[j]], near)]
        C = np.array([self.contexts[i] for i in near])
        d, shift = place.sc_distance(self.contexts[j], C, cfg.min_sectors)
        if cfg.min_sectors is None:                                  # an empty sector counts as a difference; where the sensor does not see, it is none
            part = ~(full[near] & full[j])
            if part.any():
                d[part], shift[part] = place.sc_distance(self.contexts[j], C[part], SECTORS)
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
            only = {}
            if cfg.min_sectors is None and full[i] != full[j]:       # one sees all round and one does not: compare what both saw
                n = int(shift[c])                                    # sector s of j is sector s + n of i
                only = {"only_i": np.roll(views[j], n)} if full[i] else {"only_j": np.roll(views[i], -n)}
            found = self._register(i, j, src, int(shift[c]), float(d[c]), **only)
            if isinstance(found, Loop):
                self.loops.append(found)
                return
            self.refused.append((j, i, found))

    def _register(self, i, j, src, shift, context, only_i=None, only_j=None):
        """Loop between keyframes i and j, or the reason why not. only_i, only_j: build that local map from these sectors alone, see _local."""
        cfg = self.cfg
        T = np.eye(4)
        T[:3, :3] = lie.exp_so3([0.0, 0.0, -place.shift_to_yaw(shift)])       # that yaw goes from i to j, T from j to i
        if only_j is not None:
            src = self._cloud(j, 2 * cfg.voxel, only_j)
        tgt = self._cloud(i, 2 * cfg.voxel, only_i)                           # a coarse map turns most wrong places away
        for d in cfg.max_dist[:-1]:
            T, _ = registration.register(src, tgt, T, max_dist=d, max_iter=30, tol=1e-3)
        if _cover(src, tgt, T, 2 * cfg.voxel, cfg.min_overlap) < cfg.min_overlap:
            return "the coarse maps do not cover each other"
        tgt = self._cloud(i, cfg.voxel, only_i)
        T, info = registration.register(src, tgt, T, max_dist=cfg.max_dist[-1])
        overlap = _cover(src, tgt, T, cfg.voxel, cfg.min_overlap)
        if overlap < cfg.min_overlap:
            return "the maps do not cover each other"
        at = transform(T, src.P)
        a, b = registration.associate(at, tgt.tree, cfg.max_dist[-1])
        r = np.einsum("ni,ni->n", at[a] - tgt.P[b], tgt.N[b])
        H, B = info["H"], np.eye(6)
        B[:3, 3:] = hat(T[:3, 3])                                  # weak_directions wants H for a step about the sensor, H is about the origin of i
        w = np.linalg.eigvalsh(H)
        if len(lio.weak_directions(B.T @ H @ B, at[a], T[:3, 3], tgt, cfg.max_dist[-1])[0]) or w[0] < 1e-9 * w[-1]:
            return "the maps do not hold every direction, as along a corridor: it may be another place on that way"
        left = np.mean(r**2) * len(r) / cfg.surfaces * np.linalg.pinv(H, rcond=1e-15, hermitian=True)              # in the axes of i
        A = lie.Ad_se3(inv_T(T))
        return Loop(i, j, T, A @ left @ A.T + np.diag(np.repeat(np.square(cfg.loop_sigma), 3)), float(overlap), context)

    def solve(self):
        """Poses of the keyframes (n, 4, 4) and the weight of each loop, 0 for one that was dropped or refused. Solved anew when the loops have
        changed; keyframes that came without a loop hang on the last solve by their odometry, which is where the solver would put them.
        The newest keyframes are searched with the part of their maps that is there, and searched again when the drive goes on, so
        that asking changes nothing later. Background searches are waited for first.

        The loops are chosen with an odometry `doubt` times worse than odo_sigma, and the poses come from odo_sigma itself. An odometry
        that drifts more than it is said to would otherwise outvote right loops, all of them at once.

        A solve is applied only if _corrected lets it (graph.refusal). If not, what was applied before stays, the new loops are tried on top
        of it one at a time, and those that do not pass are dropped with their reason in `rejected`, str() and health()."""
        self.wait()
        if self.done < len(self.key):                              # the last keyframes have no scans after them
            self._ahead = self.done, self.searched, len(self.loops), len(self.refused)
            while self.done < len(self.key):
                self._search(self.done)
                self.done += 1
        used = tuple((l.i, l.j, l.T.tobytes(), l.cov.tobytes()) for l in self.loops)
        if self.solved is None or self.solved[0] != used:
            X0 = np.array([self.odometry.poses[k] for k in self.key])
            way = np.array([self.way[k] for k in self.key])
            sigma, breaks, step = np.repeat(self.cfg.odo_sigma, 3), self._breaks(), self._usual_step()
            chain = [(k, k + 1, inv_T(X0[k]) @ X0[k + 1], sigma * np.sqrt(max(way[k + 1] - way[k], 0.1)), self._loose(k, step)) if breaks[k + 1] == breaks[k]
                     else (k, k + 1, inv_T(X0[k]) @ X0[k + 1], np.repeat((max(way[k + 1] - way[k], self.cfg.keyframe), 1.0), 3), None)  # lost: as long, 1 rad
                     for k in range(len(X0) - 1)]
            X, w, cost, dof, why = self._corrected(X0, chain, self.loops)
            rejected = []
            if why:
                # ponytail: one solve per new loop, on this path only; a search over halves if that ever takes too long
                old, before = (self.solved[0], self.solved[2]) if self.solved else ((), ())
                weight = {u[:2]: v for u, v in zip(old, before)}
                good = [n for n, l in enumerate(self.loops) if weight.get((l.i, l.j), 0) > 0]
                X, cost, dof = (self.solved[1], *self.solved[3:]) if self.solved else (X0, 0.0, 0)
                w = np.zeros(len(self.loops))
                w[good] = 1.0
                judged = {u[:2] for u in old}
                rejected = [r for r in self.rejected if (r[1], r[0]) in judged]
                for n, l in enumerate(self.loops):
                    if (l.i, l.j) in judged:
                        continue
                    Y, v, c, d, why = self._corrected(X0, chain, [self.loops[m] for m in good + [n]])
                    if why:
                        rejected.append((l.j, l.i, why))
                        continue
                    good.append(n)
                    X, cost, dof = Y, c, d
                    w[:] = 0.0
                    w[good] = v
            self.solved, self.rejected = (used, X, w, cost, dof), rejected
        X = self.solved[1]
        if len(X) < len(self.key):                                 # no new loop: nothing before them can move
            new, last = self.key[len(X):], self.odometry.poses[self.key[len(X) - 1]]
            X = np.concatenate([X, X[-1] @ inv_T(last) @ np.array([self.odometry.poses[k] for k in new])])
            self.solved = used, X, *self.solved[2:]
        return self.solved[1], self.solved[2]

    def _corrected(self, X0, chain, loops):
        """The graph of the odometry `chain` and `loops`, solved from X0: (poses, weights of the loops, chi2, dof, why not to apply it).
        Writes nothing. Not applied: what graph.refusal refuses, with these limits, all at the chi2 quantile REFUSE_P. Each kept loop:
        its own covariance. Each odometry step, and the whole graph (the correction: what the loops ask of the odometry, with 6 degrees
        of freedom for each), under the odometry `doubt` times worse than odo_sigma, the noise the loops are chosen with."""
        X, w, cost, dof = X0, np.ones(len(loops)), 0.0, 0

        def noise(s, loose, times=1):                             # of an odometry step; along what was not held no `times`: it is as long as the way
            return Noise.sigmas(times * s) if loose is None else Noise.cov(np.diag((times * s)**2) + loose)

        if not loops:
            return X, w, cost, dof, ""
        try:
            m = len(chain)
            edges = [(i, j, T, noise(s, loose, self.cfg.doubt)) for i, j, T, s, loose in chain] + [(l.i, l.j, l.T, Noise.cov(l.cov)) for l in loops]
            pg = graph.PoseGraph(lie.SE3, len(X0), edges, fixed=[0])
            # tau: the odometry's poses are a graph that was solved before and has grown (solve.solve). g_tol: the second solve weighs
            # the odometry `doubt` times more, so a gradient that is just small enough here would not be small enough there
            Y, w, chosen = robust.gnc(pg, X0, np.arange(len(edges)) >= m, chi2.ppf(0.99, 6), solver=solve.pose_graph, tau=1e-7,
                                      g_tol=1e-10 / self.cfg.doubt)
            w = (w[m:] > 0.5).astype(float)
            used = np.r_[np.ones(m, bool), w > 0]
            total = np.sum(pg.residual(Y)[used] ** 2)
            kept = [(i, j, T, noise(s, loose)) for i, j, T, s, loose in chain] + [e for e, keep in zip(edges[m:], w) if keep]
            last = graph.PoseGraph(lie.SE3, len(X0), kept, fixed=[0])
            X, h = solve.pose_graph(last, Y, tau=1e-7)
            cost, dof = 2 * h["cost"][-1], h["dof"]
            limit = chi2.ppf(REFUSE_P, 6)
            why = f"the choice of the loops failed ({chosen.stop})" if chosen.stop in ("singular", "not finite") else graph.refusal(
                X, h, np.sum(last.residual(X)[m:] ** 2, 1) / limit, np.sum(pg.residual(X)[:m] ** 2, 1) / limit,
                [total / chi2.ppf(REFUSE_P, 6 * w.sum())] if w.any() else [])
        except Exception as e:                                     # nothing has been written
            why = f"{type(e).__name__}: {e}"
            warnings.warn(f"a solve of the pose graph failed and was not applied: {why}", RuntimeWarning, stacklevel=3)
        return X, w, cost, dof, why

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
                 f"{int(w.sum())} loops kept, {int((w == 0).sum()) - len(self.rejected)} dropped because the others contradict them"]
        lines += [f"the loop of keyframes {j} and {i} was refused: {why}" for j, i, why in self.rejected]
        if w.sum():
            cost, dof = self.solved[3:]
            lines.append(f"chi2 {cost:.0f}, expected about {dof}")
            if cost > 5 * dof:
                lines.append(f"the odometry is worse than odo_sigma says, by about {np.sqrt(cost / dof):.0f} times: set it higher")
        for reason in sorted({r for *_, r in self.refused}):
            lines.append(f"{sum(r == reason for *_, r in self.refused)} candidates refused: {reason}")
        return "\n".join(lines)
