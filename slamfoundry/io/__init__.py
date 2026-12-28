"""Dataset readers that return slamfoundry.types (Measurement, Trajectory) and slamfoundry.core.frames.TransformBuffer, with
stamps parsed exactly from the files' text as int64 ns. Built on slamfoundry.datasets (paths, calibration parsing); its
v1 functions stay as they are for the chapters."""
from . import bag, euroc, kalibr, kitti, tum   # noqa: F401
