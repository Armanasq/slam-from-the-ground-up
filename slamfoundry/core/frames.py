"""A transform buffer: named frames in a tree, each edge a static extrinsic or a time-indexed pose, looked up at any
stamp by interpolation, and chained through the tree (ROS tf2's job, REP 105's map/odom/base_link, as code).

Edges. Each frame has at most one parent; the edge stores T_parent_child (maps child coordinates to the parent), either
- static: one 4x4 matrix (camera-IMU extrinsics, the Vicon marker offset), or
- dynamic: strictly increasing int64 ns stamps with one pose each (ground truth, odometry).

Interpolation between the two samples that bracket a stamp t, with s = (t - t_k) / (t_k+1 - t_k):
- method="se3" (default): the SE(3) geodesic T_k Exp(s Log(T_k^-1 T_k+1)) [@barfoot2026state, pdf p. 326, eq. 8.128;
  slamfoundry.core.lie.interp]. Exact when the body moves at constant twist (constant velocity and angular rate in the body
  frame) between samples; the translation follows a helix, not a chord.
- method="so3xr3": rotation along the SO(3) geodesic (SLERP) and translation along the straight chord. This is what tf2
  and evo do (evo.core.trajectory.PoseTrajectory3D.interpolate); it is exact for constant world-frame velocity and
  constant angular rate. The two differ by O(dt^2 |omega| |v|) between samples, measured in tests/test_frames.py.

Extrapolation beyond the first or last sample is refused by default (ExtrapolationError): an estimator that asks for a
pose the data do not cover has a timing bug, and extrapolating hides it. extrapolate="hold" returns the end sample;
"twist" continues the end segment's geodesic (constant twist). Stale data: an edge may carry max_gap_ns, the longest
interval it may interpolate across, so a lookup inside a dropout raises StaleDataError instead of bridging it; and
lookup_latest(..., now, max_age_ns) refuses a "latest" transform older than max_age_ns.
"""
import numpy as np
from . import lie
from .pose import rigid_fault
from .time import apart, int_ns

EXTRAPOLATE = ("raise", "hold", "twist")
METHODS = ("se3", "so3xr3")


class ExtrapolationError(LookupError):
    pass


class StaleDataError(LookupError):
    pass


def _check_stamps(stamps):
    stamps = int_ns(stamps)                                    # a copy, never the caller's array
    if stamps.ndim != 1 or not len(stamps):
        raise ValueError("stamps must be a non-empty 1-D array")
    if np.any(stamps[1:] <= stamps[:-1]):                      # a difference could wrap round
        raise ValueError("stamps must increase strictly")
    return stamps


def interpolate_poses(stamps, T, query, method="se3", extrapolate="raise", max_gap_ns=None, name="poses"):
    """Poses T (N, 4, 4) at int64 stamps (N,), evaluated at int64 query stamps (any shape) -> (..., 4, 4)."""
    if method not in METHODS or extrapolate not in EXTRAPOLATE:
        raise ValueError(f"method in {METHODS}, extrapolate in {EXTRAPOLATE}")
    stamps = _check_stamps(stamps)
    T = np.asarray(T, float)
    if T.shape != (len(stamps), 4, 4):
        raise ValueError(f"{name}: {len(stamps)} stamps need ({len(stamps)}, 4, 4) poses, got {T.shape}")
    q = int_ns(query, "query stamps")
    before, after = q < stamps[0], q > stamps[-1]
    outside = before | after
    if extrapolate == "raise" and np.any(outside):
        bad = q[outside].ravel()[0]
        raise ExtrapolationError(f"{name}: stamp {bad} ns outside [{stamps[0]}, {stamps[-1]}] ns")
    if len(stamps) == 1:
        if extrapolate == "twist" and np.any(outside):
            raise ExtrapolationError(f"{name}: one sample has no twist to extrapolate with")
        _gap_check(apart(q, stamps[0]), outside, max_gap_ns, name)
        return np.broadcast_to(T[0], q.shape + (4, 4)).copy()
    k = np.clip(np.searchsorted(stamps, q, "right") - 1, 0, len(stamps) - 2)
    t0, t1 = stamps[k], stamps[k + 1]
    span = apart(t0, t1)                                       # uint64: the two can be further apart than int64 holds
    if max_gap_ns is not None:
        inside_gap = (~outside) & (span > _gap(max_gap_ns)) & (q != t0) & (q != t1)  # a sample's own stamp bridges nothing
        if np.any(inside_gap):
            raise StaleDataError(f"{name}: stamp {q[inside_gap].ravel()[0]} ns falls in a "
                                 f"{span[inside_gap].ravel()[0]} ns gap > max_gap {max_gap_ns} ns")
        dist = np.where(before, apart(q, stamps[0]), np.where(after, apart(q, stamps[-1]), np.uint64(0)))
        _gap_check(dist, outside, max_gap_ns, name)
    since = apart(t0, q).astype(float)
    s = np.where(q < t0, -since, since) / span.astype(float)  # exact integers in, one rounding out
    if extrapolate == "hold":
        s = np.clip(s, 0.0, 1.0)
    A, B = T[k], T[k + 1]
    if method == "se3":
        out = lie.interp(lie.SE3, A, B, s)
    else:
        out = np.zeros(A.shape)
        out[..., :3, :3] = lie.interp(lie.SO3, A[..., :3, :3], B[..., :3, :3], s)
        out[..., :3, 3] = (1 - s)[..., None] * A[..., :3, 3] + s[..., None] * B[..., :3, 3]
        out[..., 3, 3] = 1.0
    # at a sample's own stamp (or a held end) return the sample itself, not Exp(Log(.)) of it rounded
    return np.where((s == 0)[..., None, None], A, np.where((s == 1)[..., None, None], B, out))


def _gap(max_gap_ns):
    """max_gap_ns as the uint64 that lengths of time are: NumPy would compare a uint64 with a signed integer as floats."""
    return np.uint64(int(max(0, min(max_gap_ns, 2**64 - 1))))


def _gap_check(dist, outside, max_gap_ns, name):
    if max_gap_ns is not None and np.any(outside & (dist > _gap(max_gap_ns))):
        raise StaleDataError(f"{name}: extrapolating {dist[outside].max()} ns past the data, > max_gap {max_gap_ns} ns")


def _check_rigid(T, name):
    fault = rigid_fault(T) if np.isfinite(T).all() else "not finite"
    if fault:
        raise ValueError(f"{name}: not a rigid transform: {fault}")


class TransformBuffer:
    """Frames in a tree; lookup(target, source, stamp) returns T_target_source (maps source coordinates to target)."""

    def __init__(self, method="se3", extrapolate="raise"):
        if method not in METHODS or extrapolate not in EXTRAPOLATE:
            raise ValueError(f"method in {METHODS}, extrapolate in {EXTRAPOLATE}")
        self.method, self.extrapolate = method, extrapolate
        self._parent = {}                 # child -> parent
        self._edge = {}                   # child -> ("static", T) or ("dynamic", stamps, T, max_gap_ns)

    # ---------------- building the tree ----------------

    def _attach(self, parent, child):
        if parent == child:
            raise ValueError("a frame cannot be its own parent")
        if child in self._parent and self._parent[child] != parent:
            raise ValueError(f"{child} already has parent {self._parent[child]}; a frame has one parent (tf2's rule)")
        f = parent
        while True:                                           # refuse a cycle: child must not be above parent
            if f == child:
                raise ValueError(f"{parent} -> {child} would close a cycle")
            if f not in self._parent:
                break
            f = self._parent[f]
        self._parent[child] = parent

    def set_static(self, parent, child, T):
        T = np.array(T, float)                                # a copy: what was checked stays
        if T.shape != (4, 4):
            raise ValueError("a static transform is one 4x4 matrix")
        _check_rigid(T, f"{parent} -> {child}")
        self._attach(parent, child)
        self._edge[child] = ("static", T)

    def set_dynamic(self, parent, child, stamps, T, max_gap_ns=None):
        stamps = _check_stamps(stamps)
        T = np.array(T, float)
        if T.shape != (len(stamps), 4, 4):
            raise ValueError(f"need ({len(stamps)}, 4, 4) poses, got {T.shape}")
        _check_rigid(T, f"{parent} -> {child}")
        self._attach(parent, child)
        self._edge[child] = ("dynamic", stamps, T, max_gap_ns)

    def add(self, parent, child, stamp, T, max_gap_ns=None):
        """Append one sample to a dynamic edge (streaming). Stamps must arrive in increasing order."""
        stamp = int(int_ns(stamp, "stamp"))
        if child not in self._edge:
            return self.set_dynamic(parent, child, [stamp], np.asarray(T, float)[None], max_gap_ns)
        e = self._edge[child]
        if e[0] != "dynamic" or self._parent[child] != parent:
            raise ValueError(f"{parent} -> {child} is not an existing dynamic edge")
        if stamp <= e[1][-1]:
            raise ValueError(f"stamp {stamp} ns not after the last one, {e[1][-1]} ns")
        _check_rigid(np.asarray(T, float), f"{parent} -> {child}")
        self._edge[child] = ("dynamic", np.r_[e[1], np.int64(stamp)], np.concatenate([e[2], np.asarray(T, float)[None]]),
                             e[3] if max_gap_ns is None else max_gap_ns)

    def frames(self):
        return set(self._parent) | set(self._parent.values())

    # ---------------- lookups ----------------

    def _chain(self, frame):
        """[frame, parent, grandparent, ..., root]."""
        if frame not in self.frames():
            raise LookupError(f"unknown frame {frame!r}; known: {sorted(self.frames())}")
        out = [frame]
        while out[-1] in self._parent:
            out.append(self._parent[out[-1]])
        return out

    def _common(self, target, source):
        """The chains of both frames and the lowest frame that is above both."""
        a, b = self._chain(target), self._chain(source)
        common = next((f for f in a if f in set(b)), None)
        if common is None:
            raise LookupError(f"{target!r} and {source!r} are in different trees")
        return a, b, common

    def _edge_at(self, child, stamp, extrapolate):
        e = self._edge[child]
        if e[0] == "static":
            return e[1] if stamp is None else np.broadcast_to(e[1], np.shape(stamp) + (4, 4))
        if stamp is None:
            raise ValueError(f"{self._parent[child]} -> {child} is time-indexed: give a stamp")
        return interpolate_poses(e[1], e[2], stamp, self.method, extrapolate, e[3],
                                 f"{self._parent[child]} -> {child}")

    def _down(self, path, stamp, extrapolate):
        """T_path[-1]_path[0] by composing the edges from the ancestor down to path[0]."""
        T = np.eye(4) if stamp is None else np.broadcast_to(np.eye(4), np.shape(stamp) + (4, 4))
        for child in reversed(path[:-1]):                      # path = [frame, ..., ancestor]
            T = T @ self._edge_at(child, stamp, extrapolate)
        return T

    def lookup(self, target, source, stamp=None, extrapolate=None):
        """T_target_source at int64 stamp(s) (any shape), through the lowest common ancestor of the two frames; edges
        above it are not evaluated, so they need not cover the stamp. stamp=None is allowed when every edge on the
        path is static."""
        extrapolate = extrapolate or self.extrapolate
        if extrapolate not in EXTRAPOLATE:                    # a path of static edges would never look at it
            raise ValueError(f"extrapolate in {EXTRAPOLATE}")
        if stamp is not None:
            stamp = int_ns(stamp)
        a, b, common = self._common(target, source)
        T_c_target = self._down(a[:a.index(common) + 1], stamp, extrapolate)
        T_c_source = self._down(b[:b.index(common) + 1], stamp, extrapolate)
        return lie.inv_se3(T_c_target) @ T_c_source

    def latest_stamp(self, target, source):
        """The newest stamp every dynamic edge between the two frames covers (None if all are static)."""
        a, b, common = self._common(target, source)
        edges = a[:a.index(common)] + b[:b.index(common)]
        ends = [self._edge[c][1][-1] for c in edges if self._edge[c][0] == "dynamic"]
        return min(ends) if ends else None

    def lookup_latest(self, target, source, now, max_age_ns):
        """(stamp, T_target_source) at the newest common stamp, refusing it with StaleDataError when it is older than
        max_age_ns at time `now` (a stream that stopped)."""
        t, now = self.latest_stamp(target, source), int(int_ns(now, "now"))
        if t is not None and now - int(t) > max_age_ns:
            raise StaleDataError(f"{target} <- {source}: newest data at {t} ns is {now - int(t)} ns old "
                                 f"> {max_age_ns} ns")
        return t, self.lookup(target, source, None if t is None else np.int64(t), extrapolate="raise")
