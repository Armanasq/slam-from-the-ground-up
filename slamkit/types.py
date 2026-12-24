"""The two data types every slamkit 2 reader returns and every estimator consumes.

- Measurement: one reading of one sensor at one time, in one frame. stamp is int64 nanoseconds (slamkit.core.time):
  the time the event happened on the sensor's own clock, before any offset correction.
- Trajectory: poses T_frame_child (4x4, mapping child coordinates to `frame`) at strictly increasing int64 stamps,
  with interpolation through slamkit.core.frames (geodesic by default, no extrapolation unless asked).
"""
from dataclasses import dataclass, field
from typing import Any
import numpy as np
from .core import frames as _frames
from .core.time import to_sec


@dataclass(frozen=True)
class Measurement:
    sensor_id: str          # e.g. "cam0", "imu0": which device produced it
    stamp: int              # int64 ns on the sensor's clock
    frame: str              # the frame the data are expressed in (often the sensor's own)
    data: Any               # the reading: an array, a path to an image, a scan

    def __post_init__(self):
        if not isinstance(self.stamp, (int, np.integer)):
            raise TypeError(f"stamp must be integer nanoseconds, got {type(self.stamp).__name__}")


@dataclass(frozen=True)
class Trajectory:
    stamps: np.ndarray      # (N,) int64 ns, strictly increasing
    T: np.ndarray           # (N, 4, 4) T_frame_child
    frame: str = "world"    # the fixed frame the poses are expressed in
    child: str = "body"     # the moving frame
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        stamps = _frames._check_stamps(self.stamps)
        T = np.asarray(self.T, float)
        if T.shape != (len(stamps), 4, 4):
            raise ValueError(f"T must be ({len(stamps)}, 4, 4), got {T.shape}")
        R = T[:, :3, :3]
        err = np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3)).max(initial=0.0)
        bad = np.flatnonzero(~np.isfinite(T).all((1, 2)))                       # a comparison with NaN is never true
        if len(bad):
            raise ValueError(f"{len(bad)} of {len(T)} poses are not finite, first pose {bad[0]} at stamp {stamps[bad[0]]}")
        if err > 1e-6 or np.any(np.abs(T[:, 3] - [0, 0, 0, 1]) > 0):
            raise ValueError(f"not rigid transforms (|R R^T - I| = {err:.1e})")
        object.__setattr__(self, "stamps", stamps)
        object.__setattr__(self, "T", T)

    def __len__(self):
        return len(self.stamps)

    def seconds(self, epoch=None):
        """Float seconds after epoch (default: this trajectory's own first stamp), at full float64 precision. Two
        trajectories compared in seconds need the same epoch; matches() takes care of that."""
        return to_sec(self.stamps, self.stamps[0] if epoch is None else epoch)

    def matches(self, other, max_dt=0.02, offset=0.0):
        """Index arrays (i_self, i_other) of the poses taken at the same time: eval.associate on one clock. max_dt in
        seconds; offset, also in seconds, is added to other's stamps."""
        from .eval import associate
        return associate(self.seconds(self.stamps[0]), other.seconds(self.stamps[0]), max_dt, offset)

    def at(self, stamps, method="se3", extrapolate="raise", max_gap_ns=None):
        """Poses at int64 stamps, interpolated (slamkit.core.frames.interpolate_poses)."""
        return _frames.interpolate_poses(self.stamps, self.T, stamps, method, extrapolate, max_gap_ns,
                                         f"{self.frame} -> {self.child}")

    def __getitem__(self, idx):
        """A sub-trajectory: a slice or an index array (kept 1-D)."""
        idx = np.atleast_1d(np.arange(len(self))[idx])
        return Trajectory(self.stamps[idx], self.T[idx], self.frame, self.child, self.meta)
