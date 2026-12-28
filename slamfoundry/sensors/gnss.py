"""Positions on the earth as metres in a local frame, and back.

A receiver reports latitude and longitude in degrees and a height in metres above the WGS 84 ellipsoid (not above the sea: the two differ
by up to about 100 m, and some receivers report the other). An estimator wants metres on straight axes. Local(lat, lon, h) is the frame
that touches the earth at one point: x east, y north, z up. The step between is ECEF, metres from the centre of the earth.

The axes are straight and the earth is not: at a distance d from the origin, level ground lies d^2 / 2R below z = 0, 8 m at 10 km.

Rows are (latitude, longitude, height), the order of ROS's NavSatFix and of KITTI. A file with longitude first gives places that are wrong
without any error, unless a latitude leaves +-90."""
import numpy as np

A = 6378137.0                   # WGS 84: semi-major axis (m)
F = 1 / 298.257223563           # and flattening
E2 = F * (2 - F)


def _rows(llh):
    llh = np.asarray(llh, float)
    if llh.shape[-1:] != (3,):
        raise ValueError(f"rows of latitude, longitude, height are needed, not shape {llh.shape}")
    if not np.isfinite(llh).all():
        raise ValueError("a position that is not finite: receivers write NaN when they have no fix")
    if (np.abs(llh[..., 0]) > 90).any():
        raise ValueError("a latitude beyond 90 degrees: is longitude first?")
    return llh


def to_ecef(llh):
    """(..., 3) latitude, longitude (degrees), height (m) to ECEF (m)."""
    llh = _rows(llh)
    lat, lon, h = np.radians(llh[..., 0]), np.radians(llh[..., 1]), llh[..., 2]
    N = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)                             # from the surface to the axis, along the normal
    return np.stack([(N + h) * np.cos(lat) * np.cos(lon), (N + h) * np.cos(lat) * np.sin(lon), (N * (1 - E2) + h) * np.sin(lat)], -1)


def from_ecef(x):
    """The inverse. The latitude is a fixed point whose error shrinks about 150 times per round near the surface, so eight rounds reach
    rounding. Within some 50 km of the centre of the earth it means nothing."""
    x = np.asarray(x, float)
    p, z = np.hypot(x[..., 0], x[..., 1]), x[..., 2]
    lat = np.arctan2(z, p)
    for _ in range(8):
        s = np.sin(lat)
        lat = np.arctan2(z + E2 * A / np.sqrt(1 - E2 * s * s) * s, p)
    s = np.sin(lat)
    h = p * np.cos(lat) + z * s - A * np.sqrt(1 - E2 * s * s)              # no division by cos(lat), so the poles are ordinary places
    return np.stack([np.degrees(lat), np.degrees(np.arctan2(x[..., 1], x[..., 0])), h], -1)


class Local:
    """East, north, up at one place, usually the first fix. Give every trajectory that is to share a map the same origin."""

    def __init__(self, lat, lon, h):
        self.origin = to_ecef([lat, lon, h])
        a, o = np.radians([lat, lon])
        self.R = np.array([[-np.sin(o), np.cos(o), 0],                     # rows: east, north, up in ECEF
                           [-np.sin(a) * np.cos(o), -np.sin(a) * np.sin(o), np.cos(a)],
                           [np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]])

    def to_enu(self, llh):
        return (to_ecef(llh) - self.origin) @ self.R.T

    def from_enu(self, x):
        return from_ecef(np.asarray(x, float) @ self.R + self.origin)
