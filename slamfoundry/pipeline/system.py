"""A keyframe SLAM system (chapter 16): chapter 12's tracking and local bundle adjustment, chapter 15's place
recognition and relocalisation, and ORB-SLAM's covisibility graph, keyframe and map-point culling, essential graph and
loop correction, run one after the other in a single Python loop.

Conventions (chapters 10, 12, 13): keyframe poses are stored as T_CW (world to camera) in `kfT`, as chapter 12's local
BA wants them; the pose graph works on T_WC (camera in world), residual Log(Z^-1 T_i^-1 T_j) of slamfoundry.graph. Map
point p was created by keyframe M.kf[p] - 1 (chapter 10's LocalMap counts keyframes from 1). Observation rows are
chapter 12's ba._Obs: keyframe, point, (u_L, v, u_R) with u_R NaN for a monocular observation, sigma = 1.2^level.
Nothing here reads ground truth.
"""
import copy
import json
import os
import time
import warnings
from typing import NamedTuple
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from ..core import lie_single as lie
from ..optim import graph, opt
from ..frontend import place, vo
from ..estimation import ba
from ..core.pose import inv_T, rotation_angle
from ..core.types import Health


class Settings(NamedTuple):
    """Every number the system uses, with its source. ORB-SLAM's numbers are cited in the chapter."""
    window: int = 10            # local BA: last keyframes adjusted (chapter 12)
    iters: int = 5              # local BA: LM iterations (chapter 12)
    rule: tuple = ("ratio", 0.7)  # keyframe decision (chapter 10)
    n: int = 2000               # ORB features per image
    n_local: int = 30           # tracking map: points of the last n_local keyframes (chapter 10)
    loops: bool = True          # loop closing on
    cull: bool = True           # keyframe and map-point culling on
    reloc: bool = True          # relocalisation on a tracking loss (chapter 15)
    theta: float = 100          # essential graph: covisibility edges with at least theta shared points; inf = tree only
    theta_conn: int = 15        # covisibility graph edge: at least 15 shared points
    theta_score: int = 30       # loop detection: s_min over keyframes with at least 30 shared points
    n_cand: int = 3             # loop and relocalisation candidates from the bag of words
    min_inliers: int = 50       # PnP inliers to accept a loop or a relocalisation
    n_consistent: int = 3       # keyframes that must verify the same loop
    cooldown: int = 10          # keyframes after a loop closure before the next one may be detected
    eg_iters: int = 20          # LM iterations of the essential-graph optimisation
    th_depth: float = 35.0      # a stereo point is close below th_depth baselines (keyframe culling)
    cull_ratio: float = 0.9     # a keyframe is redundant when this share of its close points is seen elsewhere
    cull_obs: int = 3           # ... by more than cull_obs other keyframes at the same, finer or next coarser level
    found_ratio: float = 0.25   # map point culling: found / visible
    sweep: tuple = ()           # extra theta values solved (not applied) at every loop, for the chapter's figure
    descriptor_policy: str = "representative"  # map-point descriptor: "representative" (ORB-SLAM3, set at keyframes)
    #                               or "newest" (tracking overwrites it; the policy of chapter 12)
    keep_velocity: bool = False # after a loss or a relocalisation, predict on with the last tracked motion instead of standing still
    eg_depth: float | None = None  # metres that weigh one radian there; None: the map's median depth, 1: identity (ORB-SLAM3)
    loop_agree: float = 0.1     # two verifications of one loop agree within this share of the median depth; np.inf: not compared,
    #                             and EuRoC MH_03 from frame 6 closes a wrong loop (chapter 16, loop_units.py)
    grace: int = 5              # frames in a row that neither tracking nor relocalisation could place before a new piece of map may start
    min_seed: int = 100         # ... with a frame that has at least this many stereo points
    drift: tuple = (0.05, 0.05)  # the most the odometry drifts per metre of way, m and deg, when a loop's correction is judged
    #                              (loop_refusal): 7 and 20 times ORB-SLAM2's 0.70 % and 0.0025 deg/m on KITTI 00 (Table I). A larger one
    #                              needs a second loop that agrees (loops_agree): the tracker can slip
    rematch: bool = False       # tracking matches the map again from the pose it found and refines there (vo.track); off: one matching, from
    #                             the prediction. On, the keyframe rule still counts what that one matching found, in n_inl and in n_ref


# ---------------------------------------------------------------- covisibility and the spanning tree

def covisibility(kf, pt, n_kf, n_pts):
    """Covisibility weights: W[a, b] = number of map points observed by both keyframes a and b (a != b), from the
    observation rows (keyframe kf[r] sees point pt[r]). W = A A^T with A the keyframe-by-point incidence matrix."""
    A = sp.csr_matrix((np.ones(len(kf)), (kf, pt)), shape=(n_kf, n_pts))
    A.data[:] = 1.0                                                            # one observation per pair counts once
    W = (A @ A.T).tolil()
    W.setdiag(0)
    return W.tocsr()


def essential_edges(W, parent, active, theta):
    """The essential graph's edges between active keyframes: the spanning tree (keyframe, parent) and every covisibility
    edge of weight >= theta (theta = inf: the tree alone). Loop edges are added by the caller. Returns sorted pairs."""
    E = {(min(i, p), max(i, p)) for i, p in enumerate(parent) if p >= 0 and active[i] and active[p]}
    if np.isfinite(theta):
        C = sp.triu(W, 1).tocoo()
        keep = (C.data >= theta) & active[C.row] & active[C.col]
        E |= set(zip(C.row[keep].tolist(), C.col[keep].tolist()))
    return sorted(E)


def pose_graph(X0, edges, fixed, iters=20, depth=1.0):
    """Pose-graph optimisation of eq-sys-graph on SE(3), from X0, edges (i, j, Z), the poses in `fixed` held. Every edge
    has the same information, and a rotation error of 1 rad costs as much as a translation error of `depth` metres: it
    moves a scene point at that depth by that much. depth=1 is identity information, ORB-SLAM's choice, with which two
    loops that disagree by a metre bend the map. Returns the solved poses (n, 4, 4) and the LM history. The damping starts at
    1e-12 (ORB-SLAM3 sets 1e-16 here, Optimizer.cc line 1514): a long chain bends as a whole with a stiffness far below 1e-3 of the diagonal, opt.solve's usual start, and
    the damping falls only threefold per step, so 20 iterations ended before the far side of a long loop had moved."""
    pg = graph.PoseGraph(lie.SE3, len(X0), [(i, j, Z, np.diag([1.0] * 3 + [depth] * 3)) for i, j, Z in edges], fixed=fixed)
    return opt.solve(pg, X0, max_iter=iters, tau=1e-12)


def correct_loop(Twc, Twc_meas, edges, loops, loop_kf, neighbours, T_k_new, k, iters=20, depth=1.0):
    """Loop correction (eq-sys-propagate, then eq-sys-graph). Twc: keyframe poses before the correction (n, 4, 4).
    edges: (i, j) pairs measured by Twc_meas (the poses before the correction); loops: (i, j, Z) loop edges including
    the new one. The current keyframe k gets its corrected pose T_k_new; each neighbour i of k is moved with it,
    T_i' = T_k_new T_k^-1 T_i, as the start (ORB-SLAM3 LoopClosing::CorrectLoop, src/LoopClosing.cc lines 1008-1009:
    the current keyframe and its covisible keyframes, weight >= 15, src/KeyFrame.cc line 421). A merge, where k's part
    of the graph reaches the loop keyframe only through the new loop edge (a map started after a failed
    relocalisation), moves that whole part with k: the two maps share no other measurement, so this rigid move
    satisfies every edge inside k's part (ORB-SLAM3 LoopClosing::MergeLocal moves the whole current map, lines
    1641-1695, monocular; a 25-keyframe covisibility window for stereo, lines 1217 and 1310-1330). The loop keyframe
    is held, and one keyframe in every part of the graph not connected to it. depth: see pose_graph. Returns the solved
    poses and the LM history."""
    X0 = Twc.copy()
    D = T_k_new @ inv_T(Twc[k])
    n = len(Twc)
    move = set(neighbours) | {k}
    old = np.array([(i, j) for i, j in edges] + [(i, j) for i, j, _ in loops[:-1]]).reshape(-1, 2)
    _, lab0 = connected_components(sp.csr_matrix((np.ones(len(old)), (old[:, 0], old[:, 1])), shape=(n, n)), directed=False)
    if lab0[k] != lab0[loop_kf]:
        move |= set(np.flatnonzero(lab0 == lab0[k]).tolist())
    for i in move:
        X0[i] = D @ Twc[i]
    meas = [(i, j, inv_T(Twc_meas[i]) @ Twc_meas[j]) for i, j in edges]
    pairs = np.array([(i, j) for i, j in edges] + [(i, j) for i, j, _ in loops]).reshape(-1, 2)
    G = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, lab = connected_components(G, directed=False)
    fixed = [loop_kf] + [int(np.flatnonzero(lab == c)[0]) for c in np.unique(lab) if c != lab[loop_kf]]
    return pose_graph(X0, meas + list(loops), fixed, iters, depth)


def _excess(E, t_allowed, r_allowed):
    """A discrepancy E (4x4) over what is allowed: metres of translation, radians of rotation."""
    return max(np.linalg.norm(E[:3, 3]) / t_allowed, rotation_angle(E[:3, :3]) / r_allowed)


def _way(Twc):
    """Metres of way at every keyframe, along the keyframes."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Twc[:, :3, 3], axis=0), axis=1))]


def _allowed(way, depth, loop_agree, drift):
    """The noise model of loop_refusal: what a relative pose may be off by after that way, metres and radians."""
    return loop_agree * depth + drift[0] * way, loop_agree + np.radians(drift[1]) * way


def loop_refusal(Twc, X, report, edges, loops, linked, depth, loop_agree=0.1, drift=(0.05, 0.05), n_new=1):
    """Why the poses X that correct_loop made from Twc may not be applied, "" when they may (graph.refusal). edges: the
    (i, j) pairs that Twc measured; loops: (i, j, Z), the n_new new ones last. linked: the odometry reaches from one end of the new
    loop to the other. depth: median depth of the scene, m.

    The noise model. A relative pose measured once is known to loop_agree of the depth, and to loop_agree rad: two
    verifications of one loop may differ by that much (Settings.loop_agree). A stretch of odometry adds drift[0] m and
    drift[1] deg for every metre of way between its two keyframes, the way being that along the keyframes. So an essential
    edge is allowed both, with its own way. pose_graph gives every edge the same information, a loop like any other, so the
    new loop is allowed what an essential edge of the median way is; an earlier loop that, or what it was off by before this
    solve if that is more. The change of the pose of one end of the new loop against the other, the correction, is allowed
    both with the way round; where nothing links the two ends (two pieces, two maps, frames lost on the way) there is no way
    round and it is not judged. loop_agree = inf: no noise model, only graph.refusal's conditions on the numbers.
    What passes although wrong: an error smaller than the drift of a long way round. What is refused although right: any loop over a
    stretch where the tracker has slipped by more, which it does not notice itself; see loops_agree."""
    s = _way(Twc)
    t0 = loop_agree * depth

    def off(T, a, b, Z, way):
        return _excess(inv_T(Z) @ inv_T(T[a]) @ T[b], *_allowed(way, depth, loop_agree, drift))

    ways = [abs(s[b] - s[a]) for a, b in edges]
    step = float(np.median(ways)) if ways else 0.0
    i, j, _ = loops[-1]
    new = [off(X, a, b, Z, step) for a, b, Z in loops[-n_new:]]
    bent = [off(X, a, b, inv_T(Twc[a]) @ Twc[b], w) for (a, b), w in zip(edges, ways)]
    bent += [off(X, a, b, Z_, step) / max(1.0, off(Twc, a, b, Z_, step)) for a, b, Z_ in loops[:-n_new]]
    change = [off(X, i, j, inv_T(Twc[i]) @ Twc[j], abs(s[j] - s[i]))] if linked and np.isfinite(t0) else []
    return graph.refusal(X, report, new, bent, change)


def loops_agree(Twc, one, two, depth, loop_agree=0.1, drift=(0.05, 0.05)):
    """Do two loops (i, j, Z) that loop_refusal refused for the size of their correction say the same about the odometry? Then it is the
    odometry that has slipped between their ends, and not both loops that are wrong. Twc: the poses before either.
    Round the ring of the two loops, the way from one to the other at both of their ends, the poses have to close within what loop_refusal
    allows for that way, and each correction has to be more than that, or the agreement would say nothing. Two loops that take the
    same two places for one another, which look alike, agree too: the caller has to see that they are of different places."""
    s = _way(Twc)
    (a, b, Z), (i, j, Y) = one, two
    allowed = _allowed(abs(s[i] - s[a]) + abs(s[j] - s[b]), depth, loop_agree, drift)
    if not np.isfinite(allowed[0]):
        return False
    back = [inv_T(Twc[p]) @ Twc[q] for p, q in ((a, i), (j, b))]
    size = [_excess(inv_T(M) @ inv_T(Twc[p]) @ Twc[q], *allowed) for p, q, M in (one, two)]
    return bool(_excess(inv_T(Z) @ back[0] @ Y @ back[1], *allowed) <= 1 < min(size))


# ---------------------------------------------------------------- culling rules

def redundant_keyframe(levels_kf, close, levels_others, cull_ratio=0.9, cull_obs=3):
    """ORB-SLAM3's keyframe culling test (LocalMapping::KeyFrameCulling) for one keyframe. levels_kf (m,): pyramid level
    of each of its map points in it; close (m,): the point has a stereo depth below th_depth baselines there (only
    those count); levels_others: list of m arrays, the levels at which the other keyframes see each point. A point is
    redundant when more than cull_obs others see it at a level <= its own + 1; the keyframe is redundant when more than
    cull_ratio of its close points are."""
    n = int(np.sum(close))
    if n == 0:
        return False
    red = sum(int(np.sum(lo <= l + 1) > cull_obs) for l, c, lo in zip(levels_kf, close, levels_others) if c)
    return red > cull_ratio * n


def cull_points(first_kf, n_kf_now, n_obs, found, visible, found_ratio=0.25):
    """ORB-SLAM3's recent map-point culling (LocalMapping::MapPointCulling) for points created by the last three
    keyframes: bad when found / visible < found_ratio, or when two or more keyframes have passed since creation and
    the point has at most 3 observations, a stereo observation counting 2. Returns a bool mask of points to cull."""
    age = n_kf_now - first_kf
    return (age < 4) & ((found / visible < found_ratio) | ((age >= 2) & (n_obs <= 3)))


# ---------------------------------------------------------------- map-point descriptors

_POP = np.array([bin(i).count("1") for i in range(256)], np.uint8)        # bits set in each byte value


def distinctive(D, grp):
    """A map point's representative descriptor: of the descriptors it was observed with in keyframes, the one with the
    least median Hamming distance to them all (Mur-Artal et al. 2015, sec. III-C, PDF p. 5, "whose hamming distance is
    minimum with respect to all other associated descriptors"; made precise in ORB-SLAM3 v1.0, src/MapPoint.cc lines
    329-403, MapPoint::ComputeDistinctiveDescriptors: the row of distances includes the zero to itself, the median is
    sorted[(N - 1) // 2], and a tie keeps the first). D (m, 32) uint8; grp (m,) the point of each row, sorted.
    Returns the row of each point's representative, in np.unique(grp) order."""
    _, s, n = np.unique(grp, return_index=True, return_counts=True)
    out = s.copy()                       # N <= 2: every median is the zero self-distance, so the first wins the tie
    for N in np.unique(n[n > 2]):
        g = np.flatnonzero(n == N)
        rows = s[g, None] + np.arange(N)                                      # (G, N)
        Dg = D[rows]
        H = _POP[Dg[:, :, None, :] ^ Dg[:, None, :, :]].sum(-1, dtype=np.int32)    # (G, N, N) Hamming distances
        out[g] = rows[np.arange(len(g)), np.argmin(np.sort(H, -1)[..., (N - 1) // 2], 1)]
    return out


# ---------------------------------------------------------------- the file of a map

FORMAT = 1                      # of the file KeyframeSLAM.save writes; raise it when the table below changes its meaning

# Every array of the file: its type, its shape and, for indices, where they point: ("k", 1, 1) are keyframes counted from 1, ("k", -1, 0)
# keyframes from 0 with -1 for none. The letters are sizes, the same everywhere: k keyframes, p points, o observations, f frames,
# c culled keyframes, l loops, m local adjustments, n nodes of the vocabulary's tree, e its edges, w its words. A map without a
# vocabulary has n = e = 0 and w = 1.
_ARRAYS = {
    "K": ("f8", (3, 3)), "baseline": ("f8", ()), "T_cw": ("f8", (4, 4)), "velocity": ("f8", (4, 4)),
    "point_X": ("f8", ("p", 3)), "point_desc": ("u1", ("p", 32)), "point_kf": ("i8", ("p",), ("k", 1, 1)), "point_alive": ("?", ("p",)),
    "point_visible": ("f8", ("p",)), "point_found": ("f8", ("p",)),
    "obs_kf": ("i8", ("o",), ("k", 0, 0)), "obs_point": ("i8", ("o",), ("p", 0, 0)), "obs_pixel": ("f8", ("o", 3)),
    "obs_sigma": ("f8", ("o",)), "obs_good": ("?", ("o",)), "obs_desc": ("u1", ("o", 32)),
    "kf_T_cw": ("f8", ("k", 4, 4)), "kf_frame": ("i8", ("k",)), "kf_parent": ("i8", ("k",), ("k", -1, 0)), "kf_culled": ("?", ("k",)),
    "kf_obs": ("i8", ("k",), ("o", 0, 1)), "kf_bow": ("f4", ("k", "w")),
    "culled": ("i8", ("c", 2), ("k", 0, 0)), "culled_T": ("f8", ("c", 4, 4)),
    "loop": ("i8", ("l", 2), ("k", 0, 0)), "loop_Z": ("f8", ("l", 4, 4)),
    "frame_kf": ("i8", ("f",), ("k", 0, 0)), "frame_T": ("f8", ("f", 4, 4)), "frame_inliers": ("i8", ("f",)),
    "frame_keyframe": ("?", ("f",)), "frame_lost": ("?", ("f",)), "frame_reloc": ("?", ("f",)), "ba_stats": ("f8", ("m", 5)),
    "voc_centre": ("u1", ("n", 32)), "voc_word": ("i8", ("n",), ("w", -1, 0)), "voc_edge": ("i8", ("e", 2), ("n", 0, 0)),
    "voc_idf": ("f8", ("w",))}
_SCALARS = ("max_depth", "row_offset", "shape", "last_loop", "n_ref", "since", "k_last", "v_gap")      # as JSON, with the settings


def _check_map(a):
    """ValueError naming the first array of a map file that contradicts the others: compiled code reads what the indices point to."""
    size = {s: len(a[n]) for s, n in dict(k="kf_T_cw", p="point_X", o="obs_kf", f="frame_kf", c="culled", l="loop", m="ba_stats",
                                          n="voc_centre", e="voc_edge", w="voc_idf").items()}
    for name, (dtype, shape, *to) in _ARRAYS.items():
        x, want = a[name], tuple(size.get(d, d) for d in shape)
        if x.dtype != dtype or x.shape != want:
            raise ValueError(f"{name} is {x.dtype} {x.shape}, not {np.dtype(dtype)} {want}")
        for s, low, off in to:
            if x.size and (x.min() < low or x.max() >= size[s] + off):
                raise ValueError(f"{name} points outside the map")
        if dtype == "f8" and name != "obs_pixel" and not np.isfinite(x).all():             # u_R is NaN without a stereo match
            raise ValueError(f"{name} is not finite")
    kf, parent = a["culled"].T
    for bad, what in ((size["k"] == 0, "it has no keyframe"),
                      (np.any(np.diff(a["kf_obs"]) < 0), "kf_obs is not in order"),
                      (np.any(parent >= kf) or not np.array_equal(np.sort(kf), np.flatnonzero(a["kf_culled"])),
                       "culled does not fit kf_culled")):
        if bad:
            raise ValueError(what)


# ---------------------------------------------------------------- the system

class KeyframeSLAM:
    """The state of the map and the three loops. One call to step() per stereo frame; trajectory() at the end.
    A map can be in several pieces: when tracking is lost and the place is not recognised, a new piece starts, and nothing measures where
    it lies relative to the older ones until a loop joins them. Poses of two pieces are in two different worlds. pieces() says to which
    piece each frame belongs, and a piece is named by its first keyframe, so a map in one piece is piece 0.
    voc: the place recogniser, a place.Vocabulary or any object with W, the length of its vectors, describe(image, desc) -> (W,) and
    scores(v, V) -> (n,), larger for places more alike; image is the left image and desc its ORB descriptors. None: no loops, no
    relocalisation."""

    def __init__(self, K, b, voc, cfg=Settings(), max_depth=None, row_offset=None, log=None):
        self.K, self.b, self.voc, self.cfg, self.log = K, b, voc, cfg, log
        if cfg.descriptor_policy not in ("representative", "newest"):
            raise ValueError(f"descriptor_policy is 'representative' or 'newest', not {cfg.descriptor_policy!r}")
        self.f = K[0, 0]
        self.max_depth = self.f * b if max_depth is None else max_depth
        self.row_offset = row_offset
        # None: row_offset is final. Else what it rests on, as long as that is too little (vo._row_offset_from), and the frame last added to it
        self._rows, self._rows_at = np.zeros(0) if row_offset is None else None, -1
        self.M, self.ob, self.kfT = vo.LocalMap(cfg.n_local), ba._Obs(), []
        self.obD = np.zeros((0, 32), np.uint8)          # descriptor of each observation row of self.ob
        self.alive, self.vis, self.found = np.zeros(0, bool), np.zeros(0), np.zeros(0)
        self.parent, self.culled, self.T_pc, self.kf_frame = [], [], {}, []
        self.bow = np.zeros((0, voc.W if voc is not None else 1), np.float32)
        self.loops, self.events, self.pending = [], [], None
        self.held = []                                  # loops (i, j, Z) refused for the size of their correction only: a second one may bear one out
        self.last_loop, self.ref, self.rel = -10 ** 9, [], []
        self.st = {k: [] for k in ("inliers", "keyframe", "lost", "reloc")}
        self.ba_stats, self.timing = [], {"track": 0.0, "mapping": 0.0, "loop": 0.0}
        self.T_cw, self.v, self.n_kf, self.n_ref, self.since, self.i = np.eye(4), np.eye(4), 0, None, 0, 0
        self.k_last, self.v_gap = -1, 1         # frame index of the last step; frames the velocity self.v spans
        self.snaps, self.snap_every = [], 0
        self.shape = None                       # (rows, columns) of the images, set by the first
        self.image = None                       # the left image at hand, for a place recogniser that looks at it

    # -------------------------------------------- helpers
    def kf_pose_wc(self, k):
        """T_WC of keyframe k; a culled keyframe rides on its parent (eq-sys-cull-pose)."""
        if not self.culled[k]:
            return inv_T(self.kfT[k])
        p, T = self.T_pc[k]
        return self.kf_pose_wc(p) @ T

    def active(self):
        return ~np.array(self.culled, bool)

    def _anchor(self, k):
        while self.culled[k]:
            k = self.T_pc[k][0]
        return k

    def kf_pieces(self):
        """The piece of every keyframe. The links are the spanning tree and the loops: a loop that joined two pieces has moved one into the
        world of the other."""
        n = len(self.kfT)
        if self.parent.count(-1) < 2:
            return np.zeros(n, int)
        e = np.array([(i, p) for i, p in enumerate(self.parent) if p >= 0] + [(i, j) for i, j, _ in self.loops]).reshape(-1, 2)
        lab = connected_components(sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
        return np.unique(lab, return_index=True)[1][lab]

    def pieces(self):
        """The piece of every frame, -1 for a lost frame, whose pose is only a prediction."""
        lost, kf = (np.array(self.st[s], bool) for s in ("lost", "keyframe"))
        return np.where(lost & ~kf, -1, self.kf_pieces()[self.ref])

    def health(self):
        """types.Health of the last frame. A lost frame has the piece in which it was predicted; the first frame of a new piece is "ok", and why says so."""
        if not self.i:
            return Health("lost", 0, "no frame yet")
        inliers, kf, lost, reloc = (s[-1] for s in self.st.values())
        piece = int(self.kf_pieces()[self.ref[-1]])
        if lost and not (kf and self.cfg.reloc):
            return Health("lost", piece, "neither tracked nor recognised, the pose is a prediction")
        why = "a new piece of the map starts here" if lost else f"found again, {inliers} matches" if reloc else ""
        e = self.events[-1] if self.events else {}
        if "why" in e and e["frame"] == self.i - 1:
            why = "; ".join(filter(None, [why, f"the loop to keyframe {e['cand']} was refused: {e['why']}"]))
        return Health("ok", piece, why)

    def _local(self):
        """The map points that the tracker searches: those made by the last n_local keyframes of the piece the camera is in."""
        p = self.kf_pieces()
        if not p.any():
            return self.M.local(self.n_kf)
        near = np.zeros(len(p) + 1, bool)
        near[np.flatnonzero(p == p[-1])[-self.cfg.n_local:] + 1] = True
        return np.flatnonzero(near[self.M.kf])

    def _scene_depth(self):
        """Median depth of the map's points in the keyframes that see them: how far a turn of 1 rad moves the scene."""
        ob = self.ob
        r = np.flatnonzero(ob.good[:ob.n])
        T = np.array(self.kfT)[ob.kf[r]]
        return float(np.median(np.einsum("ni,ni->n", T[:, 2, :3], self.M.X[ob.pt[r]]) + T[:, 2, 3]))

    def _kf_points(self, ks):
        """Alive map points observed (good observations) by keyframes ks: ids, world positions, descriptors."""
        ob = self.ob
        rows = np.flatnonzero(np.isin(ob.kf[:ob.n], ks) & ob.good[:ob.n])
        p = np.unique(ob.pt[rows])
        p = p[self.alive[p]]
        return p, self.M.X[p], self.M.D[p]

    def _bow(self, desc):
        return np.asarray(self.voc.describe(self.image, desc), np.float32)

    def _verify(self, cands, pts, desc, oc):
        """Chapter 15's relocalisation as a verification: match the frame's descriptors to the points of each candidate
        keyframe and its two neighbours on either side in the same piece, PnP in RANSAC and the robust refinement. Returns the best
        (T_CW, number of inliers, candidate, point ids, keypoint ids) or None."""
        best = None
        n, piece = len(self.kfT), self.kf_pieces()
        for c in cands:
            ks = [j for j in range(max(0, c - 2), min(n, c + 3)) if not self.culled[j] and piece[j] == piece[c]]
            p, X, D = self._kf_points(ks)
            a, kk = vo.match(D, desc, None, max_dist=50, ratio=0.8)
            if len(a) < self.cfg.min_inliers:
                continue
            T, inl = vo.pnp_ransac(X[a], pts[kk], self.K)
            if T is None:
                continue
            sig = 1.2 ** oc
            T, _ = vo.refine_pose(T, X[a[inl]], pts[kk[inl]], self.K, sig[kk[inl]])
            _, e = vo.refine_pose(T, X[a], pts[kk], self.K, sig[kk], iters=0)
            good = e < 2.0
            if good.sum() >= self.cfg.min_inliers and (best is None or good.sum() > best[1]):
                best = (T, int(good.sum()), int(c), p[a[good]], kk[good])
        return best

    def _scores(self, v, upto):
        """The place recogniser's score of v against keyframes 0..upto-1."""
        return self.voc.scores(v, self.bow[:upto])

    def _stereo(self, pts, desc, imL, imR):
        """vo.stereo with the rows that the pair disagrees by, if the constructor was not told: measured here on every pair until it rests on
        enough matches (vo._row_offset_from), and fixed from then on. A depth image, which is of floats, in place of the right one: the depth at
        each keypoint, and the disparity it would have."""
        if imR.dtype.kind == "f":
            v, u = np.rint(pts[:, ::-1]).astype(int).T
            z = imR[v.clip(0, imR.shape[0] - 1), u.clip(0, imR.shape[1] - 1)]
            i = np.flatnonzero((z > 0) & (z <= self.max_depth))                       # NaN is neither
            return i, z[i], self.f * self.b / z[i]
        if self._rows is not None and self._rows_at != self.i:                         # once a frame, also when _can_seed asked first
            off, self._rows = vo._row_offset_from(self._rows, imL, imR, self.cfg.n)
            self._rows_at = self.i
            if not np.isnan(off):                                                      # a covered lens says nothing about the rows
                self.row_offset = off
        if self.row_offset is None:
            return np.zeros(0, int), np.zeros(0), np.zeros(0)
        return vo.stereo(pts, desc, imL, imR, self.f, self.b, self.cfg.n, self.max_depth, self.row_offset)

    # -------------------------------------------- tracking
    def _adrift(self, n=1):
        """Were the last n frames all lost, without starting a piece of their own?"""
        return self.i >= n and all(l and not k for l, k in zip(self.st["lost"][self.i - n:], self.st["keyframe"][self.i - n:]))

    def _can_seed(self, pts, desc, imL, imR):
        """May this lost frame start a new piece of map? Not before the tracker had `grace` frames to find the old one again,
        and not with a dark or blurred image, whose map no later frame could be tracked in."""
        cfg = self.cfg
        return self._adrift(cfg.grace) and len(pts) >= cfg.min_seed and len(self._stereo(pts, desc, imL, imR)[0]) >= cfg.min_seed

    def relocalise(self, pts, desc, oc):
        """The place recogniser asked for every active keyframe, the n_cand best verified by _verify."""
        if self.voc is None or len(self.kfT) == 0:
            return None
        return self._find(self._bow(desc), pts, desc, oc)

    def _find(self, v, pts, desc, oc):
        s = np.where(self.active(), self._scores(v, len(self.kfT)), -np.inf)
        return self._verify(np.argsort(-s)[:self.cfg.n_cand], pts, desc, oc)

    def _check_image(self, im, first=False):
        """An image of another size comes from another camera, or was not rectified for this one: K does not hold for it."""
        if first:
            self.shape = im.shape
        elif im.shape != self.shape:
            raise ValueError(f"the image is {im.shape}, the map was made from images of {self.shape} (rows, columns; one channel)")

    def localise(self, im):
        """Where in the map was this image taken? im: one left image (rows, columns) uint8, rectified as the images of the map were: their
        K is used. Returns T_WC, the camera in the map's world, as trajectory() gives it, the number of map points that agree with
        it within 2 px at the finest pyramid level, and the piece of the map in whose world the pose is; (None, 0, None) when the image is
        not found. Relocalisation as step() does it after a loss: the n_cand keyframes with the most similar words, each verified by
        geometry, at least min_inliers points. No motion is assumed, and nothing in the map changes.
        One mistake goes unnoticed: an image of the same size with another K."""
        if self.voc is None or not self.kfT:
            raise ValueError("localise needs a map with at least one keyframe, made with a vocabulary")
        self._check_image(im)
        self.image = im
        r = self.relocalise(*vo.orb_features(im, self.cfg.n))
        return (None, 0, None) if r is None else (inv_T(r[0]), r[1], int(self.kf_pieces()[r[2]]))

    def step(self, imL, imR=None, k=None, depth=None):
        """Track one frame: a stereo pair, or the left image with depth, the distance along the optical axis in metres at every pixel
        of it, from a depth camera or a network; 0 or NaN where there is none. The baseline is then the user's to choose: a depth z
        weighs as a disparity f b / z known to a pixel, and points beyond max_depth (f b by default) are left out.
        k: the frame's index in the camera's sequence (default: the frame after the last one).
        The constant-velocity prediction spans the k - k_last frames elapsed: the last motion, which spanned v_gap
        frames, raised to the power (k - k_last) / v_gap on SE(3). With no frame skipped the power is 1
        and the last motion is used as it is.
        A frame that neither tracking nor relocalisation can place is lost: it keeps the predicted pose and adds nothing to the map,
        and the next frame is searched in the same map. After `grace` lost frames, one with min_seed stereo points starts a new piece
        of map at its predicted pose. Without relocalisation (reloc=False) this is chapter 10's odometry, in which every lost frame
        is a keyframe at the predicted pose."""
        cfg, M, ob, K = self.cfg, self.M, self.ob, self.K
        if (imR is None) == (depth is None):
            raise ValueError("step needs either the right image or a depth image")
        self._check_image(imL, first=self.i == 0)
        if depth is not None:
            imR = np.asarray(depth, float)
            if imR.shape != self.shape:
                raise ValueError(f"the depth image is {imR.shape}, the left image {self.shape}")
        self.image, t0 = imL, time.time()
        k = self.k_last + 1 if k is None else int(k)
        gap, self.k_last = k - self.k_last, k
        pts, desc, oc = vo.orb_features(imL, cfg.n)
        lost, reloc, moved, used, n_inl = False, False, False, np.zeros(len(pts), bool), 0
        one = []                                    # with rematch: the inliers of the one matching from the prediction
        im_g, ik = np.zeros(0, int), np.zeros(0, int)
        if self.i > 0:
            loc = self._local()
            if cfg.cull:
                loc = loc[self.alive[loc]]
            v = self.v if gap == self.v_gap else lie.exp_se3(gap / self.v_gap * lie.log_se3(self.v))
            T_pred = v @ self.T_cw
            T, im, ik, _, *one = vo.track(M.X[loc], M.D[loc], pts, desc, oc, K, imL.shape, T_pred, **({"rematch": True} if cfg.rematch else {}))
            if T is None or len(im) < 30:
                r = self.relocalise(pts, desc, oc) if cfg.reloc else None
                if r is None:
                    T, lost, ik = T_pred, True, np.zeros(0, int)
                else:
                    T, n_inl, c, im_g, ik = r
                    reloc, used[ik] = True, True
                    piece = self.kf_pieces()
                    moved = piece[c] != piece[-1]                      # the camera is in another piece than the last keyframe
            else:
                used[ik], n_inl, im_g = True, len(im), loc[im]     # descriptors change only at keyframes
                if cfg.descriptor_policy == "newest":
                    M.D[loc[im]] = desc[ik]
                if cfg.cull:                                            # found / visible counts (MapPoint::GetFoundRatio)
                    u, z = vo.project_world(M.X[loc], T, K)
                    inside = (z > 0.1) & (u[:, 0] >= 0) & (u[:, 0] < imL.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < imL.shape[0])
                    self.vis[loc[inside]] += 1
                    self.found[loc[im]] += 1
            if not (lost or reloc or self._adrift()):                    # after a lost frame T_cw is a prediction: no motion to measure
                self.v, self.v_gap = T @ inv_T(self.T_cw), gap
            elif not cfg.keep_velocity:
                self.v, self.v_gap = np.eye(4), gap
            self.T_cw = T
            self.since += 1
        n_rule = one[0] if one and not reloc else n_inl                  # what the keyframe rule counts
        if self.i > 0 and self.n_ref is None and not lost:
            self.n_ref = n_rule
        if lost:
            kf = not cfg.reloc or self._can_seed(pts, desc, imL, imR)
        else:
            kf = self.i == 0 or reloc or vo.need_keyframe(cfg.rule, n_rule, self.n_ref, self.since)
        if self.log and lost and kf and cfg.reloc:
            self.log(f"frame {self.i}: lost, a new piece of map starts at keyframe {len(self.kfT)}")
        self.timing["track"] += time.time() - t0
        if kf:
            self._new_keyframe(pts, desc, oc, imL, imR, used, ik, im_g, lost or moved)
        self.ref.append(len(self.kfT) - 1)
        self.rel.append(self.T_cw @ inv_T(self.kfT[-1]))
        for k_, x in zip(self.st, (n_inl, kf, lost, reloc)):
            self.st[k_].append(x)
        if self.snap_every and self.i % self.snap_every == 0:
            self.snaps.append((self.i, np.array([self.kf_pose_wc(j)[:3, 3] for j in range(len(self.kfT))]),
                               self.active().copy(), len(getattr(self, "closures", []))))
        if self.log and self.i % 500 == 0:
            self.log(f"frame {self.i}: {n_inl} inliers, {self.n_kf} keyframes, {sum(self.st['lost'])} lost, "
                     f"{len(self.loops)} loops")
        self.i += 1

    # -------------------------------------------- local mapping
    def _new_keyframe(self, pts, desc, oc, imL, imR, used, ik, im_g, must):
        """Keypoints ik see the map points im_g; the rest get new points where stereo has a depth. must: the run cannot go on
        without this keyframe, because the frame was lost (then im_g is empty) or found in another piece."""
        cfg, M, ob, K = self.cfg, self.M, self.ob, self.K
        t0 = time.time()
        iL, z, d = self._stereo(pts, desc, imL, imR)
        new = ~used[iL]
        Xw = (inv_T(self.T_cw) @ np.c_[vo.backproject(pts[iL[new]], z[new], K), np.ones(new.sum())].T).T[:, :3]
        self.n_kf += 1
        first = len(M.X)
        M.add(Xw, desc[iL[new]], self.n_kf)
        m = new.sum()
        self.alive = np.r_[self.alive, np.ones(m, bool)]
        self.vis, self.found = np.r_[self.vis, np.ones(m)], np.r_[self.found, np.ones(m)]
        uR = np.full(len(pts), np.nan)
        uR[iL] = pts[iL, 0] - d
        kp = np.r_[ik, iL[new]]
        k = len(self.kfT)
        ob.add(k, np.r_[im_g, first + np.arange(m)], np.c_[pts[kp], uR[kp]], 1.2 ** oc[kp])
        if len(self.obD) < ob.n:
            self.obD = np.r_[self.obD, np.zeros((max(ob.n, 2 * len(self.obD)) - len(self.obD), 32), np.uint8)]
        self.obD[ob.n - len(kp):ob.n] = desc[kp]
        if cfg.descriptor_policy == "representative":
            self._update_descriptors(np.unique(im_g))
        self.kfT.append(self.T_cw)
        self.kf_frame.append(self.i)
        self.culled.append(False)
        # covisibility of the new keyframe with the earlier ones, and its parent in the spanning tree
        w = self._weights(k)
        if w.max(initial=0) > 0:
            self.parent.append(int(np.argmax(w)))
        elif must and cfg.reloc and not len(im_g):                  # lost: a new piece
            self.parent.append(-1)
        else:                                   # the prediction links it (chapter 10), or it is found far back in the map, where w does not reach
            p, piece = k - 1, self.kf_pieces()
            if len(im_g) and piece[p] != piece[M.kf[im_g[0]] - 1]:   # in another piece: to the keyframe that made most of its points
                p = self._anchor(int(np.bincount(M.kf[im_g] - 1).argmax()))
            self.parent.append(p)
        if self.voc is not None:
            v = self._bow(desc)
            if len(self.bow) <= k:
                self.bow = np.r_[self.bow, np.zeros((max(256, len(self.bow)), self.bow.shape[1]), np.float32)]
            self.bow[k] = v
        if cfg.cull:
            self._cull_points(k)
        if cfg.window:
            self.ba_stats.append(ba.local_ba(self.kfT, M.X, ob, K, self.b, cfg.window, cfg.iters))
            self.T_cw = self.kfT[-1]
        if cfg.cull:
            self._cull_keyframes(k, w)
        self.n_ref, self.since = None, 0
        self.timing["mapping"] += time.time() - t0
        if cfg.loops and self.voc is not None:
            t1 = time.time()
            self._loop(k, w, pts, desc, oc)
            self.timing["loop"] += time.time() - t1

    def _update_descriptors(self, p):
        """M.D of the points p that the new keyframe observed: distinctive() over the descriptors of their good
        observations. As ORB-SLAM3: recomputed when a keyframe adds an observation (src/LocalMapping.cc line 323,
        ProcessNewKeyFrame; and line 815 after Fuse, which slamfoundry does not have), never by tracking; the observation
        list is not capped; observations of a culled (bad) keyframe are skipped (src/MapPoint.cc line 352). Memory: 32
        bytes per observation row; cost: O(N^2) per point of N observations, at keyframes only."""
        if len(p) == 0:
            return
        ob = self.ob
        rows = np.arange(ob.start[self.M.kf[p].min() - 1], ob.n)    # a point's rows start at the keyframe that made it
        rows = rows[ob.good[rows] & np.isin(ob.pt[rows], p)]
        rows = rows[np.argsort(ob.pt[rows], kind="stable")]
        self.M.D[np.unique(ob.pt[rows])] = self.obD[rows[distinctive(self.obD[rows], ob.pt[rows])]]

    def _weights(self, k):
        """Shared points of keyframe k with every keyframe 0..k-1 (good observations), the new row of W."""
        ob = self.ob
        s, e = ob.start[k], ob.n
        lo = ob.start[max(0, k - 3 * self.cfg.n_local)]
        mine = ob.pt[s:e][ob.good[s:e]]
        rows = np.arange(lo, s)
        rows = rows[ob.good[rows] & np.isin(ob.pt[rows], mine)]
        w = np.bincount(ob.kf[rows], minlength=k).astype(float)
        w[np.array(self.culled[:k], bool)] = 0
        return w

    def _cull_points(self, k):
        """Map-point culling for the points created by the last three keyframes before k."""
        M, ob = self.M, self.ob
        rec = np.flatnonzero((M.kf >= self.n_kf - 3) & (M.kf < self.n_kf) & self.alive)
        if len(rec) == 0:
            return
        lo = ob.start[max(0, k - 4)]
        rows = np.arange(lo, ob.n)
        rows = rows[ob.good[rows]]
        cnt = np.zeros(len(M.X))
        np.add.at(cnt, ob.pt[rows], np.where(np.isnan(ob.z[rows, 2]), 1, 2))
        bad = rec[cull_points(M.kf[rec], self.n_kf, cnt[rec], self.found[rec], self.vis[rec], self.cfg.found_ratio)]
        self.alive[bad] = False
        r_all = np.arange(lo, ob.n)
        ob.good[r_all[np.isin(ob.pt[r_all], bad)]] = False

    def _cull_keyframes(self, k, w):
        """Keyframe culling among the keyframes connected to k (W >= theta_conn), never keyframe 0 or k."""
        ob, cfg = self.ob, self.cfg
        cand = [c for c in np.flatnonzero(w >= cfg.theta_conn) if c > 0 and not self.culled[c] and self.parent[c] >= 0]
        if not cand:
            return
        lo = ob.start[max(0, min(cand) - 2 * cfg.n_local)]
        rows = np.arange(lo, ob.n)
        rows = rows[ob.good[rows]]
        kf_r, pt_r = ob.kf[rows], ob.pt[rows]
        lev_r = np.rint(np.log(ob.s[rows]) / np.log(1.2)).astype(int)
        close_r = ~np.isnan(ob.z[rows, 2]) & (ob.z[rows, 0] - ob.z[rows, 2] >= self.f / cfg.th_depth)
        order = np.argsort(pt_r, kind="stable")
        pt_s = pt_r[order]
        for c in cand:
            mine = np.flatnonzero(kf_r == c)
            if len(mine) == 0:
                continue
            lo_i = np.searchsorted(pt_s, pt_r[mine], "left")
            hi_i = np.searchsorted(pt_s, pt_r[mine], "right")
            others = [lev_r[order[a:b_]][kf_r[order[a:b_]] != c] for a, b_ in zip(lo_i, hi_i)]
            if redundant_keyframe(lev_r[mine], close_r[mine], others, cfg.cull_ratio, cfg.cull_obs):
                self._cull(c)

    def _cull(self, c):
        p = self.parent[c]
        self.T_pc[c] = (p, inv_T(self.kf_pose_wc(p)) @ inv_T(self.kfT[c]))
        self.culled[c] = True
        r = np.arange(self.ob.start[c], self.ob.start[c + 1] if c + 1 < len(self.ob.start) else self.ob.n)
        self.ob.good[r] = False
        for j, q in enumerate(self.parent):                  # children of c are given to c's parent
            if q == c:
                self.parent[j] = p

    # -------------------------------------------- loop closing
    @staticmethod
    def _apart(before, fix, T_wc, depth):
        """How far two corrections of the map, applied to a camera at T_wc, move the scene at that depth apart (m)."""
        d = lie.SE3.log(inv_T(before @ T_wc) @ fix @ T_wc)
        return np.linalg.norm(d[:3]) + depth * np.linalg.norm(d[3:])

    def _agrees(self, before, fix, k):
        """Do two verifications of a loop put keyframe k in the same place? before and fix are their corrections of the map.
        Repeated structure gives enough inliers to a wrong pose, but seldom to the same wrong pose twice. The scene, at its
        median depth, may move by loop_agree of that depth. ORB-SLAM3 also carries the last pose over to the next keyframe
        (LoopClosing::DetectAndReffineSim3FromLastKF)."""
        depth = self._scene_depth()
        return self._apart(before, fix, inv_T(self.kfT[k]), depth) <= self.cfg.loop_agree * depth

    def _loop(self, k, w, pts, desc, oc):
        cfg = self.cfg
        if k - self.last_loop < cfg.cooldown:
            return
        v = self.bow[k]
        conn = np.flatnonzero(w >= cfg.theta_score)
        if len(conn) == 0:
            return
        s = self._scores(v, k)
        s_min = s[conn].min()                                            # ORB-SLAM's adaptive threshold
        ok = (s >= s_min) & (w < cfg.theta_conn) & self.active()[:k]
        piece = self.kf_pieces()
        ok[np.flatnonzero(piece[:k] == piece[k])[-cfg.n_local:]] = False    # the tracker's own keyframes
        cands = np.flatnonzero(ok)
        r = self._verify(cands[np.argsort(-s[cands])[:cfg.n_cand]], pts, desc, oc) if len(cands) else None
        if r is None:                                   # ORB-SLAM3: two keyframes in a row that fail reset the candidate
            if self.pending is not None:
                self.pending = None if self.pending[2] >= 1 else (*self.pending[:2], 1, self.pending[3])
            return
        T_cw_new, n_inl, c, _, _ = r
        fix = inv_T(T_cw_new) @ self.kfT[k]                              # what the loop does to the map's pose of k
        same = self.pending is not None and abs(self.pending[0] - c) <= cfg.cooldown and self._agrees(self.pending[3], fix, k)
        self.pending = (c, self.pending[1] + 1 if same else 1, 0, fix)
        self.events.append(dict(kf=k, frame=self.kf_frame[k], cand=c, inliers=n_inl, count=self.pending[1]))
        if self.pending[1] >= cfg.n_consistent:
            self.close(k, c, T_cw_new, n_inl)
            self.pending, self.last_loop = None, k

    def close(self, k, l, T_cw_new, n_inl):
        """Correct the loop between the current keyframe k and the loop keyframe l, with k's pose T_CW measured against
        l's map. Moves keyframes (essential graph) and map points (with their creating keyframe).
        All or nothing: everything is computed first and applied only if loop_refusal lets it. Returns "" when it did, else
        why not; then the map is as it was, the loop is dropped, and events, log and health() say why. A failure while
        computing is such a refusal too, with a warning.
        A loop refused only because its correction is more than the odometry can have drifted is kept in `held`. When a second one of another
        place is refused for the same and agrees with it (loops_agree), the odometry has slipped, and both are applied."""
        held = None
        try:
            why, new, held = self._correction(k, l, T_cw_new, n_inl)
        except Exception as e:                        # nothing has been written yet, so whatever failed, the map is whole
            why, new = f"{type(e).__name__}: {e}", None
            warnings.warn(f"the correction of a loop failed and the loop was dropped: {why}", RuntimeWarning, stacklevel=2)
        if why:
            self.held += [held] if held else []
            self._refuse(k, l, n_inl, why)
            return why
        kfT, points, loops, ev = new
        self.kfT[:], self.M.X, self.T_cw = kfT, points, kfT[-1]
        self.held = self.held if len(loops) == 1 else []
        self.loops += loops
        self.events.append(dict(kf=k, frame=self.kf_frame[k], cand=l, inliers=n_inl, count=-1))
        self.closures = getattr(self, "closures", []) + [ev]
        if self.log:
            self.log(f"loop closed: keyframe {k} (frame {self.kf_frame[k]}) to {l} (frame {self.kf_frame[l]}), "
                     f"{n_inl} inliers, jump {ev['jump']:.2f} m, {ev['n_edges']} edges, {ev['sec']:.1f} s"
                     + ("" if ev["converged"] else f", NOT CONVERGED after {ev['iters']} iterations"))
        return ""

    def _refuse(self, k, l, n_inl, why, frame=None):
        """Record a loop that was not applied, in events (count -2), which health() reads, and in the log."""
        frame = self.kf_frame[k] if frame is None else frame
        self.events.append(dict(kf=k, frame=frame, cand=l, inliers=n_inl, count=-2, why=why))
        if self.log:
            self.log(f"loop refused: keyframe {k} to {l}, {n_inl} inliers: {why}")

    def _linked(self, k, l):
        """Does the odometry reach from keyframe l to k: one tree without the loops, and no lost frame made a keyframe between."""
        n = len(self.parent)
        e = np.array([(i, p) for i, p in enumerate(self.parent) if p >= 0]).reshape(-1, 2)
        lab = connected_components(sp.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1]
        a, b = sorted((k, l))
        return bool(lab[k] == lab[l]) and not any(self.st["lost"][f] for f in self.kf_frame[a + 1:b + 1] if f < len(self.st["lost"]))

    def _correction(self, k, l, T_cw_new, n_inl):
        """What close() would write, without writing it: (why not, (keyframe poses T_CW, map points, loop edges, record), the loop if it is to be held)."""
        cfg = self.cfg
        n = len(self.kfT)
        act = self.active()
        Twc = np.array([self.kf_pose_wc(j) for j in range(n)])
        W = covisibility(self.ob.kf[:self.ob.n][self.ob.good[:self.ob.n]], self.ob.pt[:self.ob.n][self.ob.good[:self.ob.n]],
                         n, len(self.M.X))
        Wk = W[k].toarray().ravel()
        nb = [j for j in np.flatnonzero(Wk >= cfg.theta_conn) if act[j]]
        T_k_new = inv_T(T_cw_new)
        Z = inv_T(Twc[l]) @ T_k_new
        new = [(l, k, Z)]
        loops = self.loops + new
        t0 = time.time()
        edges = essential_edges(W, self.parent, act, cfg.theta)
        scene = self._scene_depth()
        depth = scene if cfg.eg_depth is None else cfg.eg_depth
        X, h = correct_loop(Twc, Twc, edges, loops, l, nb, T_k_new, k, cfg.eg_iters, depth)
        why = loop_refusal(Twc, X, h, edges, loops, self._linked(k, l), scene, cfg.loop_agree, cfg.drift)
        if why and not loop_refusal(Twc, X, h, edges, loops, False, scene, cfg.loop_agree, cfg.drift):     # nothing but the size speaks against it
            for i, j, Y in reversed(self.held):
                a, b = self._anchor(i), self._anchor(j)                   # a keyframe culled since then hangs on another
                other = a, b, inv_T(Twc[a]) @ Twc[i] @ Y @ inv_T(Twc[j]) @ Twc[b]
                alike = Wk[b] >= cfg.theta_conn and W[l].toarray().ravel()[a] >= cfg.theta_conn        # the same two places: no second witness
                if alike or not loops_agree(Twc, other, new[0], scene, cfg.loop_agree, cfg.drift):
                    continue
                both = self.loops + [other, *new]
                X, h = correct_loop(Twc, Twc, edges, both, l, nb, T_k_new, k, cfg.eg_iters, depth)
                if not loop_refusal(Twc, X, h, edges, both, False, scene, cfg.loop_agree, cfg.drift, 2):
                    why, new, loops = "", [other, *new], both
                    break
            else:
                return why, None, new[0]
        if why:
            return why, None, None
        ev = dict(k=k, l=l, frame=self.kf_frame[k], frame_l=self.kf_frame[l], inliers=n_inl, n_edges=len(edges),
                  n_nodes=int(act.sum()), sec=time.time() - t0, iters=len(h["cost"]) - 1, converged=h["converged"],
                  jump=float(np.linalg.norm(T_k_new[:3, 3] - Twc[k][:3, 3])),
                  before=Twc[:, :3, 3].copy(), after=X[:, :3, 3].copy(), active=act.copy(), sweep={}, Z=Z,
                  inputs=dict(Twc=Twc, edges=edges, loops=loops, nb=nb, T_k_new=T_k_new, depth=depth))
        for th in cfg.sweep:                                              # the same loop, other graphs, not applied
            t1 = time.time()
            Xs, _ = correct_loop(Twc, Twc, essential_edges(W, self.parent, act, th), loops, l, nb, T_k_new, k,
                                 cfg.eg_iters, depth)
            ev["sweep"][th] = (Xs[:, :3, 3].copy(), len(essential_edges(W, self.parent, act, th)), time.time() - t1)
        # keyframes, then every map point with the correction of the keyframe that created it
        D = np.array([X[j] @ inv_T(Twc[j]) for j in range(n)])
        kfT = [inv_T(X[j]) if act[j] else self.kfT[j] for j in range(n)]
        ref = np.array([self._anchor(j) for j in range(n)])[self.M.kf - 1]
        Xh = np.c_[self.M.X, np.ones(len(self.M.X))]
        return "", (kfT, np.einsum("nij,nj->ni", D[ref], Xh)[:, :3], new, ev), None

    # -------------------------------------------- two maps
    def join(self, other):
        """Put another map, of the same camera and vocabulary, into this one. Every keyframe of `other` is looked up in this map as
        relocalise() looks up a lost frame. Where n_consistent of them agree on where the other map lies (loop_agree), it is moved there
        and each of them becomes a loop edge. Returns how many agree. 0: they were not made in the same place, or it was not recognised,
        and nothing has changed.
        The frames and keyframes of `other` are appended, as if its run had followed this one, and the next step() goes on from its last
        frame. The world is this map's. Points that both maps have are not merged. A piece of `other` that is not found stays a piece of
        its own. `other` is not changed.
        All or nothing: a correction that close() refuses, or a failure on the way, leaves this map as it was, returns 0 and
        is recorded in events, log and health()."""
        mine, its = self.voc, other.voc
        if mine is None or not (mine is its or isinstance(mine, place.Vocabulary) and isinstance(its, place.Vocabulary) and
                                all(np.array_equal(getattr(mine, s), getattr(its, s)) for s in ("centres", "word", "idf"))):
            raise ValueError("two maps can be joined only when both were made with the same vocabulary or place recogniser")
        if other is self or other.shape != self.shape or not np.allclose(other.K, self.K) or not np.isclose(other.b, self.b):
            raise ValueError("two maps can be joined only when they are different maps of one camera: the same K, baseline and image size")
        found, ob, oth = {}, self.ob, other.ob
        piece, its_piece, end = self.kf_pieces(), other.kf_pieces(), [*oth.start, oth.n]
        for j in np.flatnonzero(other.active()):
            o = slice(end[j], end[j + 1])
            r = self._find(other.bow[j], oth.z[o, :2], other.obD[o], np.rint(np.log(oth.s[o]) / np.log(1.2)).astype(int))
            if r is not None:
                found.setdefault((its_piece[j], piece[r[2]]), []).append((r[1], j, r[2], inv_T(r[0])))
        depth, groups = other._scene_depth() if found else 0, []
        for hits in found.values():
            # ponytail: one place for the whole piece, so of long maps that drift by more than loop_agree only the hits near the best one count
            near = [[g for g in hits if self._apart(h[3] @ other.kfT[h[1]], g[3] @ other.kfT[g[1]], inv_T(other.kfT[h[1]]), depth)
                     <= self.cfg.loop_agree * depth] for h in hits]
            groups.append(max(near, key=len))
        groups = sorted((g for g in groups if len(g) >= self.cfg.n_consistent), key=len, reverse=True)
        if not groups:
            return 0
        # ponytail: a copy of the whole map to work on, so this takes its memory twice; a join is rare
        trial = copy.deepcopy(self, {id(x): x for x in (self.voc, self.log, self.image) if x is not None})
        try:
            done, why = trial._append(other, groups)
        except Exception as e:
            done, why = 0, f"{type(e).__name__}: {e}"
            warnings.warn(f"the join failed and nothing was changed: {why}", RuntimeWarning, stacklevel=2)
        if why:
            inliers, j, c = max(groups[0])[:3]
            self._refuse(len(self.kfT) + j, c, inliers, why, frame=self.i - 1)
            return 0
        self.__dict__.update(trial.__dict__)
        return done

    def _append(self, other, groups):
        """join() on a copy: other's arrays behind these, then the corrections. Returns (loop edges, why not)."""
        ob, oth = self.ob, other.ob
        nk, n = len(self.kfT), ob.n
        loops = [[(c, nk + j, self.kfT[c] @ T, m) for m, j, c, T in sorted(g, key=lambda h: -h[0])] for g in groups]
        start, good = ob.start + [n + s for s in oth.start], np.r_[ob.good[:n], oth.good[:oth.n]]
        ob.add(oth.kf[:oth.n] + nk, oth.pt[:oth.n] + len(self.M.X), oth.z[:oth.n], oth.s[:oth.n])
        ob.good[:ob.n], ob.start = good, start
        self.obD, self.bow = np.r_[self.obD[:n], other.obD[:oth.n]], np.r_[self.bow[:nk], other.bow[:len(other.kfT)]]
        self.M.X, self.M.D, self.M.kf = np.r_[self.M.X, other.M.X], np.r_[self.M.D, other.M.D], np.r_[self.M.kf, other.M.kf + nk]
        self.alive, self.vis, self.found = (np.r_[getattr(self, s), getattr(other, s)] for s in ("alive", "vis", "found"))
        self.kfT, self.kf_frame = self.kfT + other.kfT, self.kf_frame + [f + self.i for f in other.kf_frame]
        self.parent, self.culled = self.parent + [q if q < 0 else q + nk for q in other.parent], self.culled + other.culled
        self.T_pc |= {c + nk: (q + nk, T) for c, (q, T) in other.T_pc.items()}
        self.loops, self.held = (x + [(i + nk, j + nk, Z) for i, j, Z in y] for x, y in ((self.loops, other.loops), (self.held, other.held)))
        self.ref, self.rel, self.ba_stats = self.ref + [k + nk for k in other.ref], self.rel + other.rel, self.ba_stats + other.ba_stats
        self.st = {s: x + other.st[s] for s, x in self.st.items()}
        self.v, self.v_gap, self.k_last, self.n_ref, self.since = other.v, other.v_gap, other.k_last, other.n_ref, other.since
        self.n_kf, self.i, self.pending, self.last_loop = self.n_kf + other.n_kf, self.i + other.i, None, len(self.kfT) - 1
        for (c, k, Z, m), *more in loops:                                 # the best moves the piece, then all are solved together
            why = self.close(k, c, inv_T(self.kf_pose_wc(c) @ Z), m)
            if more and not why:
                *rest, (c, k, Z, m) = more
                self.loops += [(i, j, Z_) for i, j, Z_, _ in rest]
                why = self.close(k, c, inv_T(self.kf_pose_wc(c) @ Z), m)
            if why:
                return 0, why
        self.T_cw = self.rel[-1] @ self.kfT[-1]
        return sum(map(len, loops)), ""

    # -------------------------------------------- the file
    def save(self, path):
        """Write the map to one .npz file: numbers only, no pickle, under exactly this name. It holds everything step(), localise() and
        trajectory() use, the calibration, the settings and the vocabulary: without the very same tree the words of the keyframes mean
        nothing, and it is 0.4 MB of the 9.6 of a flight of EuRoC. A place recogniser that is no Vocabulary is not in it, only its vectors
        are, and load() has to be given it. Not in it either: `log`, and what stats() keeps for figures (closures, events, snaps, timing).
        The names and types of the arrays are in _ARRAYS, readable with np.load: point_X in metres in the world,
        kf_T_cw world to camera. Each piece of the map has a world of its own: kf_piece and frame_piece name it for every keyframe and
        frame, as kf_pieces() and pieces() do. They are for readers of the file, load() works them out again.
        A map already at `path` is replaced only once the new one is complete."""
        if not self.kfT:
            raise ValueError("the map is empty: nothing to save")
        ob, M, voc, n, nk = self.ob, self.M, self.voc, self.ob.n, len(self.kfT)
        tree = isinstance(voc, place.Vocabulary)
        a = dict(K=self.K, baseline=self.b, T_cw=self.T_cw, velocity=self.v, point_X=M.X, point_desc=M.D, point_kf=M.kf,
                 point_alive=self.alive, point_visible=self.vis, point_found=self.found, obs_kf=ob.kf[:n], obs_point=ob.pt[:n],
                 obs_pixel=ob.z[:n], obs_sigma=ob.s[:n], obs_good=ob.good[:n], obs_desc=self.obD[:n], kf_T_cw=self.kfT,
                 kf_frame=self.kf_frame, kf_parent=self.parent, kf_culled=self.culled, kf_obs=ob.start,
                 kf_bow=np.zeros((nk, 1)) if voc is None else self.bow[:nk],
                 culled=[(c, p) for c, (p, _) in self.T_pc.items()], culled_T=[T for _, T in self.T_pc.values()],
                 loop=[(i, j) for i, j, _ in self.loops], loop_Z=[Z for _, _, Z in self.loops],
                 frame_kf=self.ref, frame_T=self.rel, ba_stats=self.ba_stats, **{f"frame_{s}": x for s, x in self.st.items()},
                 **(voc._arrays() if tree else dict(voc_centre=[], voc_word=[], voc_edge=[], voc_idf=np.zeros(1 if voc is None else voc.W))))
        a = {s: np.asarray(x, _ARRAYS[s][0]) for s, x in a.items()}
        a = {s: x if x.size else x.reshape([0 if isinstance(d, str) else d for d in _ARRAYS[s][1]]) for s, x in a.items()}
        meta = dict(settings=self.cfg._asdict(), pending=self.pending and (*self.pending[:3], self.pending[3].tolist()),
                    held=[(i, j, Z.tolist()) for i, j, Z in self.held], rows=None if self._rows is None else self._rows.tolist(),
                    voc=(voc.k, voc.L) if tree else None if voc is None else "own", **{s: getattr(self, s) for s in _SCALARS})
        a["meta"] = np.array(json.dumps(meta, default=lambda x: x.item()))                # NumPy's numbers as Python's
        part = f"{path}.part"
        with open(part, "wb") as f:
            np.savez_compressed(f, format=FORMAT, kf_piece=self.kf_pieces(), frame_piece=self.pieces(), **a)
        os.replace(part, path)

    @classmethod
    def load(cls, path, voc=None, **kw):
        """The map that save() wrote. step() goes on from it as if the run had never stopped, localise() asks it. voc: the place
        recogniser, if the map was made with one that is no place.Vocabulary, which the file brings along. kw: arguments of the
        constructor that are not in the file, `log` and those a subclass adds. A file that is damaged, is no map or has another format
        raises ValueError with its name. A map in several pieces is loaded as such: ask pieces(). Loading runs no code from the file."""
        with open(path, "rb") as f:
            try:
                z = np.load(f, allow_pickle=False)
                a = {s: z[s] for s in z.files}
            except Exception as e:                                       # zipfile, zlib and NumPy raise a dozen kinds for a damaged file
                raise ValueError(f"{path} is not a map, or is damaged: {e}") from e
        if "format" not in a:
            raise ValueError(f"{path} is not a map: it has no 'format'")
        if a["format"] != FORMAT:
            raise ValueError(f"{path} has map format {a['format']}, this version of slamfoundry reads {FORMAT}")
        try:
            _check_map(a)
            meta = json.loads(str(a["meta"]))
            cfg = Settings(**{s: tuple(x) if isinstance(x, list) else x for s, x in meta["settings"].items()})
            scalars = {s: meta[s] for s in _SCALARS}
            pending, tree, held = meta["pending"], meta["voc"], [(i, j, np.array(Z)) for i, j, Z in meta.get("held", [])]     # not in older files
            rows = None if meta.get("rows") is None else np.array(meta["rows"], float)
            if (voc is not None) != (tree == "own"):
                raise ValueError("it was made with a place recogniser that is not in the file: give it as voc" if voc is None else
                                 "it was not made with a place recogniser of your own: leave voc out")
            if tree == "own" and voc.W != len(a["voc_idf"]):
                raise ValueError(f"its place recogniser gave vectors of {len(a['voc_idf'])} numbers, this one gives {voc.W}")
            if tree and tree != "own":
                voc = place.Vocabulary._of(*tree, *(a[s] for s in ("voc_centre", "voc_word", "voc_edge", "voc_idf")))
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"{path} is not a map this version can read: {e}") from e
        s = cls(a["K"], float(a["baseline"]), voc, cfg, scalars.pop("max_depth"), scalars.pop("row_offset"), **kw)
        for name, x in scalars.items():
            setattr(s, name, tuple(x) if isinstance(x, list) else x)
        s.pending, s.held = pending and (*pending[:3], np.array(pending[3])), held
        if rows is not None:                                             # the offset was not final when it was saved
            s._rows = rows
        s.M.X, s.M.D, s.M.kf = a["point_X"], a["point_desc"], a["point_kf"]
        s.alive, s.vis, s.found, s.obD = a["point_alive"], a["point_visible"], a["point_found"], a["obs_desc"]
        s.ob.add(a["obs_kf"], a["obs_point"], a["obs_pixel"], a["obs_sigma"])
        s.ob.good[:s.ob.n], s.ob.start = a["obs_good"], a["kf_obs"].tolist()
        s.T_cw, s.v, s.kfT, s.n_kf, s.i = a["T_cw"], a["velocity"], list(a["kf_T_cw"]), len(a["kf_T_cw"]), len(a["frame_kf"])
        s.kf_frame, s.parent, s.culled = (a[n].tolist() for n in ("kf_frame", "kf_parent", "kf_culled"))
        s.T_pc = {c: (p, T) for (c, p), T in zip(a["culled"].tolist(), a["culled_T"])}
        s.loops = [(i, j, Z) for (i, j), Z in zip(a["loop"].tolist(), a["loop_Z"])]
        s.ref, s.rel, s.ba_stats = a["frame_kf"].tolist(), list(a["frame_T"]), list(a["ba_stats"])
        s.st = {n: a[f"frame_{n}"].tolist() for n in s.st}
        if voc is not None:
            s.bow = a["kf_bow"]
        return s

    # -------------------------------------------- output
    def trajectory(self, piece=None):
        """T_WC of every frame, put together from its reference keyframe as ORB-SLAM writes its frame trajectory. A lost frame has the
        pose that was predicted for it. In a map of several pieces the poses are those of one piece, and every frame that hangs on
        another is NaN: `piece` names it as pieces() does, and without it the piece with the most frames is taken, with a warning.
        T[s.pieces() == p] of T = s.trajectory(p) is what the piece p has measured."""
        n, kfp = len(self.kfT), self.kf_pieces()
        Tk = [inv_T(self.kf_pose_wc(j)) for j in range(n)]
        T = np.array([inv_T(R_ @ Tk[k_]) for R_, k_ in zip(self.rel, self.ref)])
        if piece is None and kfp.any():
            name, size = np.unique(self.pieces()[self.pieces() >= 0], return_counts=True)
            piece = name[np.argmax(size)]
            warnings.warn(f"the map is in {len(name)} pieces that no loop has joined: these are the poses of piece {piece}, "
                          "the other frames are NaN. See KeyframeSLAM.pieces", stacklevel=2)
        if piece is not None:
            if piece not in kfp:
                raise ValueError(f"the map has no piece {piece}, only {np.unique(kfp).tolist()}")
            T[kfp[self.ref] != piece] = np.nan
        return T

    def stats(self):
        out = {k: np.array(x) for k, x in self.st.items()}
        out["piece"], out["kf_piece"] = self.pieces(), self.kf_pieces()
        out["ba"] = np.array(self.ba_stats).reshape(-1, 5)
        out["kf_frame"], out["parent"], out["culled"] = np.array(self.kf_frame), np.array(self.parent), np.array(self.culled)
        out["closures"], out["events"] = getattr(self, "closures", []), self.events
        out["timing"], out["row_offset"] = self.timing, self.row_offset
        out["n_points"], out["n_alive"] = len(self.M.X), int(self.alive.sum()) if self.cfg.cull else len(self.M.X)
        n = len(self.kfT)
        good = self.ob.good[:self.ob.n]
        out["W"] = covisibility(self.ob.kf[:self.ob.n][good], self.ob.pt[:self.ob.n][good], n, len(self.M.X))
        out["kf_Twc"] = np.array([self.kf_pose_wc(j) for j in range(n)])
        out["snaps"] = self.snaps
        out["obs_kf"], out["obs_pt"] = self.ob.kf[:self.ob.n][good].copy(), self.ob.pt[:self.ob.n][good].copy()
        return out


def run(frames, K, b, voc, cfg=Settings(), log=None, max_depth=None, row_offset=None, snap_every=0):
    """The system over an iterable of rectified stereo pairs. Returns T_WC (N, 4, 4), as KeyframeSLAM.trajectory gives it, and
    statistics, with the piece of map of every frame as "piece"; with snap_every
    the keyframe positions every snap_every frames are kept in stats["snaps"] (for a video of the map)."""
    s = KeyframeSLAM(K, b, voc, cfg, max_depth, row_offset, log)
    s.snap_every = snap_every
    for imL, imR in frames:
        s.step(imL, imR)
    return s.trajectory(), s.stats()


# ---------------------------------------------------------------- Sim(3) pose graph (monocular loop correction)

class Sim3Graph:
    """Poses S_k in Sim(3) (camera in world, scale on the translation), factors (i, j, Z, L) with residual
    r = Log(Z^-1 S_i^-1 S_j) (eq-sys-sim3) and the right Jacobians of slamfoundry.graph.between; poses in `fixed` held.
    A problem object for opt.solve."""

    def __init__(self, n, factors, fixed=()):
        self.n, self.factors = n, list(factors)
        self.free = [k for k in range(n) if k not in set(fixed)]
        self.col = {k: c for c, k in enumerate(self.free)}

    def residual(self, X):
        return np.array([L @ graph.between(lie.Sim3, X[i], X[j], Z)[0] for i, j, Z, L in self.factors])

    def jacobian(self, X):
        rows, cols, vals = [], [], []
        a, c = np.repeat(np.arange(7), 7), np.tile(np.arange(7), 7)
        for b_, (i, j, Z, L) in enumerate(self.factors):
            _, Ji, Jj = graph.between(lie.Sim3, X[i], X[j], Z)
            for kk, Jk in ((i, Ji), (j, Jj)):
                if kk in self.col:
                    rows.append(7 * b_ + a); cols.append(7 * self.col[kk] + c); vals.append((L @ Jk).ravel())
        return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(7 * len(self.factors), 7 * len(self.free)))

    def retract(self, X, dx):
        X = X.copy()
        for k, d in zip(self.free, dx.reshape(-1, 7)):
            X[k] = X[k] @ lie.exp_sim3(d)
        return X
