"""Dataset readers that return slamkit.types (Measurement, Trajectory) and slamkit.core.frames.TransformBuffer, with
stamps parsed exactly from the files' text as int64 ns. Built on slamkit.datasets (paths, calibration parsing); its
v1 functions stay as they are for the chapters."""
from . import euroc, kitti, tum   # noqa: F401
