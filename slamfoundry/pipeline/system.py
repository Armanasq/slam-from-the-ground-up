"""A keyframe SLAM system (chapter 16): chapter 12's tracking and local bundle adjustment, chapter 15's place
recognition and relocalisation, and ORB-SLAM's covisibility graph, keyframe and map-point culling, essential graph and
loop correction, run one after the other in a single Python loop.

Conventions (chapters 10, 12, 13): keyframe poses are stored as T_CW (world to camera) in `kfT`, as chapter 12's local
BA wants them; the pose graph works on T_WC (camera in world), residual Log(Z^-1 T_i^-1 T_j) of slamfoundry.graph. Map
point p was created by keyframe M.kf[p] - 1 (chapter 10's LocalMap counts keyframes from 1). Observation rows are
chapter 12's ba._Obs: keyframe, point, (u_L, v, u_R) with u_R NaN for a monocular observation, sigma = 1.2^level.
Nothing here reads ground truth.
"""
import time
from typing import NamedTuple
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from ..core import lie_single as lie
from ..optim import graph, opt
from ..frontend import place, vo
from ..estimation import ba
from ..core.pose import inv_T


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
    #                               or "newest" (before a9a7953: tracking overwrites it; chapter 12's policy)
    keep_velocity: bool = False # after a loss or a relocalisation, predict on with the last tracked motion instead of standing still
    eg_depth: float | None = None  # metres that weigh one radian there; None: the map's median depth, 1: identity (ORB-SLAM3)
    loop_agree: float = 0.1     # two verifications of one loop agree within this share of the median depth; np.inf: not compared,
    #                             and EuRoC MH_03 from frame 6 closes a wrong loop (chapter 16, loop_units.py)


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


# ---------------------------------------------------------------- the system

class KeyframeSLAM:
    """The state of the map and the three loops. One call to step() per stereo frame; trajectory() at the end."""

    def __init__(self, K, b, voc, cfg=Settings(), max_depth=None, row_offset=None, log=None):
        self.K, self.b, self.voc, self.cfg, self.log = K, b, voc, cfg, log
        if cfg.descriptor_policy not in ("representative", "newest"):
            raise ValueError(f"descriptor_policy is 'representative' or 'newest', not {cfg.descriptor_policy!r}")
        self.f = K[0, 0]
        self.max_depth = self.f * b if max_depth is None else max_depth
        self.row_offset = row_offset
        self.M, self.ob, self.kfT = vo.LocalMap(cfg.n_local), ba._Obs(), []
        self.obD = np.zeros((0, 32), np.uint8)          # descriptor of each observation row of self.ob
        self.alive, self.vis, self.found = np.zeros(0, bool), np.zeros(0), np.zeros(0)
        self.parent, self.culled, self.T_pc, self.kf_frame = [], [], {}, []
        self.bow = np.zeros((0, voc.W if voc is not None else 1), np.float32)
        self.loops, self.events, self.pending = [], [], None
        self.last_loop, self.ref, self.rel = -10 ** 9, [], []
        self.st = {k: [] for k in ("inliers", "keyframe", "lost", "reloc")}
        self.ba_stats, self.timing = [], {"track": 0.0, "mapping": 0.0, "loop": 0.0}
        self.T_cw, self.v, self.n_kf, self.n_ref, self.since, self.i = np.eye(4), np.eye(4), 0, None, 0, 0
        self.k_last, self.v_gap = -1, 1         # frame index of the last step; frames the velocity self.v spans
        self.snaps, self.snap_every = [], 0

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
        return place.bow(self.voc.transform(desc), self.voc.idf).astype(np.float32)

    def _verify(self, cands, pts, desc, oc):
        """Chapter 15's relocalisation as a verification: match the frame's descriptors to the points of each candidate
        keyframe and its two neighbours on either side, PnP in RANSAC and the robust refinement. Returns the best
        (T_CW, number of inliers, candidate, point ids, keypoint ids) or None."""
        best = None
        n = len(self.kfT)
        for c in cands:
            ks = [j for j in range(max(0, c - 2), min(n, c + 3)) if not self.culled[j]]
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
        """DBoW2's L1 score of v against keyframes 0..upto-1, as a sum of minima (eq-bow-min)."""
        return np.minimum(self.bow[:upto], v).sum(1)

    # -------------------------------------------- tracking
    def relocalise(self, pts, desc, oc):
        """Bag-of-words query of every active keyframe, the n_cand best verified by _verify."""
        if self.voc is None or len(self.kfT) == 0:
            return None
        s = self._scores(self._bow(desc), len(self.kfT))
        s[~self.active()] = -1
        return self._verify(np.argsort(-s)[:self.cfg.n_cand], pts, desc, oc)

    def step(self, imL, imR, k=None):
        """Track one stereo frame. k: its index in the camera's sequence (default: the frame after the last one).
        The constant-velocity prediction spans the k - k_last frames elapsed: the last motion, which spanned v_gap
        frames, raised to the power (k - k_last) / v_gap on SE(3). With no frame skipped the power is 1
        and the last motion is used as it is."""
        cfg, M, ob, K = self.cfg, self.M, self.ob, self.K
        t0 = time.time()
        k = self.k_last + 1 if k is None else int(k)
        gap, self.k_last = k - self.k_last, k
        pts, desc, oc = vo.orb_features(imL, cfg.n)
        lost, reloc, used, n_inl = False, False, np.zeros(len(pts), bool), 0
        im_g, ik = np.zeros(0, int), np.zeros(0, int)
        if self.i > 0:
            loc = M.local(self.n_kf)
            if cfg.cull:
                loc = loc[self.alive[loc]]
            v = self.v if gap == self.v_gap else lie.exp_se3(gap / self.v_gap * lie.log_se3(self.v))
            T_pred = v @ self.T_cw
            T, im, ik, _ = vo.track(M.X[loc], M.D[loc], pts, desc, oc, K, imL.shape, T_pred)
            if T is None or len(im) < 30:
                r = self.relocalise(pts, desc, oc) if cfg.reloc else None
                if r is None:
                    T, lost, ik = T_pred, True, np.zeros(0, int)
                else:
                    T, n_inl, _, im_g, ik = r
                    reloc, used[ik] = True, True
            else:
                used[ik], n_inl, im_g = True, len(im), loc[im]     # descriptors change only at keyframes
                if cfg.descriptor_policy == "newest":
                    M.D[loc[im]] = desc[ik]
                if cfg.cull:                                            # found / visible counts (MapPoint::GetFoundRatio)
                    u, z = vo.project_world(M.X[loc], T, K)
                    inside = (z > 0.1) & (u[:, 0] >= 0) & (u[:, 0] < imL.shape[1]) & (u[:, 1] >= 0) & (u[:, 1] < imL.shape[0])
                    self.vis[loc[inside]] += 1
                    self.found[loc[im]] += 1
            if not (lost or reloc):
                self.v, self.v_gap = T @ inv_T(self.T_cw), gap
            elif not cfg.keep_velocity:
                self.v, self.v_gap = np.eye(4), gap
            self.T_cw = T
            self.since += 1
            if self.n_ref is None:
                self.n_ref = n_inl
        kf = self.i == 0 or lost or reloc or vo.need_keyframe(cfg.rule, n_inl, self.n_ref, self.since)
        self.timing["track"] += time.time() - t0
        if kf:
            self._new_keyframe(pts, desc, oc, imL, imR, used, ik, im_g, lost)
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
    def _new_keyframe(self, pts, desc, oc, imL, imR, used, ik, im_g, lost):
        cfg, M, ob, K = self.cfg, self.M, self.ob, self.K
        t0 = time.time()
        if self.row_offset is None:
            self.row_offset = vo.stereo_row_offset(imL, imR, cfg.n)
        iL, z, d = vo.stereo(pts, desc, imL, imR, self.f, self.b, cfg.n, self.max_depth, self.row_offset)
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
        else:                                   # lost: the prediction links it (chapter 10), unless relocalisation failed
            self.parent.append(-1 if (lost and cfg.reloc) else k - 1)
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
    def _agrees(self, before, fix, k):
        """Do two verifications of a loop put keyframe k in the same place? before and fix are their corrections of the map.
        Repeated structure gives enough inliers to a wrong pose, but seldom to the same wrong pose twice. The scene, at its
        median depth, may move by loop_agree of that depth. ORB-SLAM3 also carries the last pose over to the next keyframe
        (LoopClosing::DetectAndReffineSim3FromLastKF)."""
        depth, T_wc = self._scene_depth(), inv_T(self.kfT[k])
        d = lie.SE3.log(inv_T(before @ T_wc) @ fix @ T_wc)
        return np.linalg.norm(d[:3]) + depth * np.linalg.norm(d[3:]) <= self.cfg.loop_agree * depth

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
        ok[max(0, k - cfg.n_local):] = False                             # the tracker's own keyframes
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
        l's map. Moves keyframes (essential graph) and map points (with their creating keyframe)."""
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
        self.loops.append((l, k, Z))
        t0 = time.time()
        edges = essential_edges(W, self.parent, act, cfg.theta)
        depth = self._scene_depth() if cfg.eg_depth is None else cfg.eg_depth
        X, h = correct_loop(Twc, Twc, edges, self.loops, l, nb, T_k_new, k, cfg.eg_iters, depth)
        ev = dict(k=k, l=l, frame=self.kf_frame[k], frame_l=self.kf_frame[l], inliers=n_inl, n_edges=len(edges),
                  n_nodes=int(act.sum()), sec=time.time() - t0, iters=len(h["cost"]) - 1, converged=h["converged"],
                  jump=float(np.linalg.norm(T_k_new[:3, 3] - Twc[k][:3, 3])),
                  before=Twc[:, :3, 3].copy(), after=X[:, :3, 3].copy(), active=act.copy(), sweep={}, Z=Z,
                  inputs=dict(Twc=Twc, edges=edges, loops=list(self.loops), nb=nb, T_k_new=T_k_new, depth=depth))
        for th in cfg.sweep:                                              # the same loop, other graphs, not applied
            t1 = time.time()
            Xs, _ = correct_loop(Twc, Twc, essential_edges(W, self.parent, act, th), self.loops, l, nb, T_k_new, k,
                                 cfg.eg_iters, depth)
            ev["sweep"][th] = (Xs[:, :3, 3].copy(), len(essential_edges(W, self.parent, act, th)), time.time() - t1)
        # apply: keyframes, then every map point with the correction of the keyframe that created it
        D = np.array([X[j] @ inv_T(Twc[j]) for j in range(n)])
        for j in range(n):
            if act[j]:
                self.kfT[j] = inv_T(X[j])
        ref = np.array([self._anchor(j) for j in range(n)])[self.M.kf - 1]
        Xh = np.c_[self.M.X, np.ones(len(self.M.X))]
        self.M.X = np.einsum("nij,nj->ni", D[ref], Xh)[:, :3]
        self.T_cw = self.kfT[-1]
        self.events.append(dict(kf=k, frame=self.kf_frame[k], cand=l, inliers=n_inl, count=-1))
        self.closures = getattr(self, "closures", []) + [ev]
        if self.log:
            self.log(f"loop closed: keyframe {k} (frame {self.kf_frame[k]}) to {l} (frame {self.kf_frame[l]}), "
                     f"{n_inl} inliers, jump {ev['jump']:.2f} m, {len(edges)} edges, {ev['sec']:.1f} s"
                     + ("" if ev["converged"] else f", NOT CONVERGED after {ev['iters']} iterations"))

    # -------------------------------------------- output
    def trajectory(self):
        """T_WC of every frame, put together from its reference keyframe as ORB-SLAM writes its frame trajectory."""
        n = len(self.kfT)
        Tk = [inv_T(self.kf_pose_wc(j)) for j in range(n)]
        return np.array([inv_T(R_ @ Tk[k_]) for R_, k_ in zip(self.rel, self.ref)])

    def stats(self):
        out = {k: np.array(x) for k, x in self.st.items()}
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
    """The system over an iterable of rectified stereo pairs. Returns T_WC (N, 4, 4) and statistics; with snap_every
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
