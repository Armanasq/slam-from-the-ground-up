"""TUM formats as slamfoundry 2 types: the trajectory file 'time tx ty tz qx qy qz qw' (Hamilton quaternion, scalar LAST)
[@sturm2012benchmark], read and written with stamps exact to the nanosecond, and the RGB-D sequence lists."""
import warnings
from pathlib import Path
import numpy as np
from ..core.time import check_step, parse_sec, NS
from ..core.pose import quat_to_R, R_to_quat
from ..core.types import Measurement, Trajectory


def read_trajectory(path, frame="world", child="body", ns=False):
    """ns: the stamps are nanoseconds, as ORB-SLAM3's SaveTrajectoryEuRoC writes them, and not seconds. That function also writes the last pose
    again, stamp and all, for each frame after tracking was lost. A line equal to the one before is left out, with a warning."""
    rows = [l.replace(",", " ").split() for l in Path(path).read_text().splitlines() if l.strip() and l[0] != "#"]
    if any(len(r) != 8 for r in rows):
        raise ValueError(f"{path}: a TUM trajectory line has 8 fields")
    if not rows:
        raise ValueError(f"{path}: no poses")
    own = [r for k, r in enumerate(rows) if k == 0 or r != rows[k - 1]]
    if len(own) < len(rows):
        warnings.warn(f"{path}: {len(rows) - len(own)} of {len(rows)} lines repeat the line before them and are left out, as ORB-SLAM3 writes them for frames it has no pose of")
        rows = own
    a = np.array([r[1:] for r in rows], float)
    T = np.tile(np.eye(4), (len(a), 1, 1))
    T[:, :3, 3] = a[:, :3]
    T[:, :3, :3] = [quat_to_R(q[[3, 0, 1, 2]]) for q in a[:, 3:7]]
    t = [r[0] for r in rows]
    return Trajectory(np.array([int(s.split(".")[0]) for s in t], np.int64) if ns else parse_sec(t), T, frame, child)


def _sec_text(ns):
    ns = int(ns)
    sign, ns = ("-", -ns) if ns < 0 else ("", ns)
    return f"{sign}{ns // NS}.{ns % NS:09d}"


def write_trajectory(path, traj):
    """Stamps written as exact decimals (9 places), poses to 17 significant digits, so read_trajectory gives back the
    same stamps exactly and the same poses to the quaternion round trip (~1e-16)."""
    check_step(traj.stamps)
    lines = ["# timestamp tx ty tz qx qy qz qw"]
    for t, T in zip(traj.stamps, traj.T):
        w, x, y, z = R_to_quat(T[:3, :3])
        lines.append(" ".join([_sec_text(t)] + [repr(float(v)) for v in (*T[:3, 3], x, y, z, w)]))
    Path(path).write_text("\n".join(lines) + "\n")


def rgbd_list(path, sensor):
    """rgb.txt or depth.txt of a TUM RGB-D sequence: Measurements with data = the image path, which must exist."""
    path = Path(path)
    rows = [l.split() for l in path.read_text().splitlines() if l.strip() and l[0] != "#"]
    out = [Measurement(sensor, parse_sec(r[0]), sensor, path.parent / r[1]) for r in rows]
    missing = [m.data for m in out if not m.data.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files listed in {path} missing, first {missing[0]}")
    return out
