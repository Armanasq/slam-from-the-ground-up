"""The data types that slamfoundry's readers and estimators share.

- Measurement: one reading of one sensor at one time, in one frame. stamp is int64 nanoseconds (slamfoundry.core.time):
  the time the event happened on the sensor's own clock, before any offset correction.
- Trajectory: poses T_frame_child (4x4, mapping child coordinates to `frame`) at strictly increasing int64 stamps,
  with interpolation through slamfoundry.core.frames (geodesic by default, no extrapolation unless asked). It keeps its own
  copies of both, which NumPy will not make writeable again, so what was checked stays (136 bytes per pose).
- Health: what an estimator says about its last pose, returned by its health().
"""
from dataclasses import dataclass, field
from typing import Any, NamedTuple
import numpy as np
from . import frames as _frames
from .pose import rigid_fault
from .time import check_step, int_ns, to_sec


@dataclass(frozen=True)
class Measurement:
    sensor_id: str          # e.g. "cam0", "imu0": which device produced it
    stamp: int              # int64 ns on the sensor's clock
    frame: str              # the frame the data are expressed in (often the sensor's own)
    data: Any               # the reading: an array, a path to an image, a scan

    def __post_init__(self):
        if not isinstance(self.stamp, (int, np.integer)):
            raise TypeError(f"stamp must be integer nanoseconds, got {type(self.stamp).__name__}")
        int_ns(self.stamp, "stamp")                            # and one that int64 holds


def one_of(name, value, words):
    """ValueError unless value is one of words: an option given as a word is never taken for another one."""
    if value not in words:
        raise ValueError(f"{name} is one of {', '.join(map(repr, words))}, not {value!r}")


class Health(NamedTuple):
    """How far the last pose of an estimator can be trusted: health() of lio.Odometry, lio.LIO, lidar_slam.LidarSLAM, system.KeyframeSLAM and
    vio.StereoInertial. An estimator knows only what it can see: a wrong pose that fits its measurements is "ok" here."""
    state: str              # "ok"; "weak": measured, but not in every direction or not by every sensor; "lost": a prediction, or not to be trusted
    piece: int = 0          # poses of two pieces have no measured relation; a loop can join two pieces, and then the number falls
    why: str = ""           # the reason in words, empty when all is well


def _sealed(a):
    """A copy of a that cannot be written to: its memory is a bytes object, and then setflags(write=True) refuses, on the array and on its base."""
    return np.frombuffer(a.tobytes(), a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class Trajectory:
    stamps: np.ndarray      # (N,) int64 ns, strictly increasing
    T: np.ndarray           # (N, 4, 4) T_frame_child
    frame: str = "world"    # the fixed frame the poses are expressed in
    child: str = "body"     # the moving frame
    meta: dict = field(default_factory=dict, compare=False)

    def __post_init__(self):
        stamps = _frames._check_stamps(self.stamps)
        T = np.array(self.T, float)
        if T.shape != (len(stamps), 4, 4):
            raise ValueError(f"T must be ({len(stamps)}, 4, 4), got {T.shape}")
        bad = np.flatnonzero(~np.isfinite(T).all((1, 2)))                       # a comparison with NaN is never true
        if len(bad):
            raise ValueError(f"{len(bad)} of {len(T)} poses are not finite, first pose {bad[0]} at stamp {stamps[bad[0]]}")
        fault = rigid_fault(T, 1e-6)
        if fault:
            raise ValueError(f"not rigid transforms: {fault}")
        object.__setattr__(self, "stamps", _sealed(stamps))
        object.__setattr__(self, "T", _sealed(T))

    def __reduce__(self):                  # a pickle or a deep copy would hold writeable arrays: it is built and checked anew
        return type(self), (self.stamps, self.T, self.frame, self.child, self.meta)

    def __len__(self):
        return len(self.stamps)

    def seconds(self, epoch=None):
        """Float seconds after epoch (default: this trajectory's own first stamp), at full float64 precision. Two
        trajectories compared in seconds need the same epoch; eval.associate takes care of that. Warns when the stamps are too
        close together to be nanoseconds (core.time.check_step)."""
        check_step(self.stamps)
        return to_sec(self.stamps, self.stamps[0] if epoch is None else epoch)

    def at(self, stamps, method="se3", extrapolate="raise", max_gap_ns=None):
        """Poses at int64 stamps, interpolated (slamfoundry.core.frames.interpolate_poses)."""
        return _frames.interpolate_poses(self.stamps, self.T, stamps, method, extrapolate, max_gap_ns,
                                         f"{self.frame} -> {self.child}")

    def __getitem__(self, idx):
        """A sub-trajectory: a slice or an index array (kept 1-D)."""
        idx = np.atleast_1d(np.arange(len(self))[idx])
        return Trajectory(self.stamps[idx], self.T[idx], self.frame, self.child, self.meta)
