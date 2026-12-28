"""ros2/lidar_odometry_node.py without ROS, which has a Python of its own. It takes one message at a time where odometry.lidar takes a bag, so the
two must give the same poses and stamps, bit for bit, on the same clouds. The clouds are test_odometry's room, laid out as PointCloud2 lays them out."""
from types import SimpleNamespace as Msg

import numpy as np
import pytest

from slamfoundry import odometry
from test_odometry import CLOUD, bag, scans
from test_ros_live_nodes import ROS2, feed, load, work

pytestmark = pytest.mark.skipif(not ROS2.exists(), reason="needs ros2/ of the repository")


@pytest.fixture
def node(monkeypatch):
    return load(monkeypatch, "lidar_odometry_node")


def message(m):
    d = m.data
    kinds = {"f4": 7, "u4": 6}                                          # PointField's numbers
    fields = [Msg(name=n, offset=d.dtype.fields[n][1], datatype=kinds[d.dtype[n].str[1:]], count=1) for n in d.dtype.names]
    return Msg(header=Msg(stamp=Msg(sec=m.stamp // 10**9, nanosec=m.stamp % 10**9), frame_id=m.frame), height=1, width=len(d), fields=fields,
               is_bigendian=False, point_step=d.itemsize, row_step=d.itemsize * len(d), data=d.tobytes())


@pytest.mark.parametrize("timed, deskew", ((False, True), (True, True), (True, False)))
def test_the_node_gives_the_poses_of_the_function(node, monkeypatch, timed, deskew):
    room = scans(8, timed)
    bag(monkeypatch, {"/points": CLOUD}, room)
    traj, _ = odometry.lidar("x", deskew=deskew)
    core = node.Scans(deskew=deskew)
    feed(core, [("points", message(m)) for m in room])
    got, _ = core.trajectory()
    assert np.array_equal(got.stamps, traj.stamps) and np.array_equal(got.T, traj.T)


def test_a_message_that_cannot_be_used_changes_nothing(node, monkeypatch):
    room = scans(4, True)
    bag(monkeypatch, {"/points": CLOUD}, room)
    traj, _ = odometry.lidar("x")
    core = node.Scans()
    feed(core, [("points", message(m)) for m in room[:2]])
    again, flat, empty = message(room[1]), message(room[2]), message(room[2])
    flat.fields = flat.fields[:2] + flat.fields[3:]                     # no z
    empty.header.stamp = Msg(sec=0, nanosec=0)
    cut = message(room[2])
    cut.data = cut.data[:-1]
    for wrong, says in ((again, "does not come after"), (flat, "z"), (empty, "no stamp"), (cut, "holds")):
        with pytest.raises((ValueError, KeyError), match=says):
            core.add("points", wrong)
    feed(core, [("points", message(m)) for m in room[2:]])
    assert np.array_equal(core.trajectory()[0].T, traj.T) and core.count["refused_points"] == 4


def test_a_node_that_is_too_slow_says_what_it_left_out(node):
    """All the scans arrive before the first is worked on: the last `keep` stay and the others are counted. One that never came is counted as missing."""
    room = scans(12, False)
    core = node.Scans(keep=3)
    for m in room[:8] + room[9:]:
        core.add("points", message(m))
    assert core.waiting() == 3 and core.trouble() == {"dropped_scans": 8, "missing_points": 1}
    work(core)
    assert core.trajectory()[0].stamps.tolist() == [m.stamp for m in room[9:]] and core.count["poses"] == 3 and not core.waiting()


def test_a_scan_without_a_point_in_range(node):
    """It cannot start the odometry. Later it is a scan like any other, as for the function, and the pose is a guess."""
    room = scans(4, False)
    core, far = node.Scans(), node.Scans(nearest=1e6, farthest=2e6)
    with pytest.raises(ValueError, match="no point between"):
        far.add("points", message(room[0]))
    feed(core, [("points", message(m)) for m in room[:3]])
    core.nearest, core.farthest = 1e6, 2e6
    assert feed(core, [("points", message(room[3]))])[0].health.state == "lost"
