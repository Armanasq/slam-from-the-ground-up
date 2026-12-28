"""ros2/lidar_odometry_node.py without ROS, which has a Python of its own. It takes one message at a time where odometry.lidar takes a bag, so the
two must give the same poses and stamps, bit for bit, on the same clouds. The clouds are test_odometry's room, laid out as PointCloud2 lays them out."""
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace as Msg
from unittest.mock import MagicMock

import numpy as np
import pytest

from slamfoundry import odometry
from test_odometry import CLOUD, bag, scans

NODE = Path(__file__).resolve().parents[1] / "ros2/lidar_odometry_node.py"
pytestmark = pytest.mark.skipif(not NODE.exists(), reason="needs ros2/ of the repository")


@pytest.fixture
def node(monkeypatch):
    for name in ("rclpy", "rclpy.executors", "rclpy.node", "rclpy.qos", "diagnostic_msgs", "diagnostic_msgs.msg", "geometry_msgs", "geometry_msgs.msg",
                 "nav_msgs", "nav_msgs.msg", "sensor_msgs", "sensor_msgs.msg", "tf2_ros"):
        monkeypatch.setitem(sys.modules, name, MagicMock(Node=object))
    spec = importlib.util.spec_from_file_location("lidar_odometry_node", NODE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def message(m):
    d = m.data
    kinds = {"f4": 7, "u4": 6}                                          # PointField's numbers
    fields = [Msg(name=n, offset=d.dtype.fields[n][1], datatype=kinds[d.dtype[n].str[1:]], count=1) for n in d.dtype.names]
    return Msg(header=Msg(stamp=Msg(sec=m.stamp // 10**9, nanosec=m.stamp % 10**9), frame_id=m.frame), height=1, width=len(d), fields=fields,
               is_bigendian=False, point_step=d.itemsize, row_step=d.itemsize * len(d), data=d.tobytes())


@pytest.mark.parametrize("timed", (False, True))
def test_the_node_gives_the_poses_of_the_function(node, monkeypatch, timed):
    room = scans(8, timed)
    bag(monkeypatch, {"/points": CLOUD}, room)
    traj, _ = odometry.lidar("x")
    live = node.Scans()
    stamps, poses = zip(*[live.step(message(m)) for m in room])
    assert np.array_equal(stamps, traj.stamps) and np.array_equal(poses, traj.T)


def test_a_message_that_cannot_be_used_changes_nothing(node, monkeypatch):
    room = scans(4, True)
    bag(monkeypatch, {"/points": CLOUD}, room)
    traj, _ = odometry.lidar("x")
    live = node.Scans()
    live.step(message(room[0]))
    live.step(message(room[1]))
    again, flat, empty = message(room[1]), message(room[2]), message(room[2])
    flat.fields = flat.fields[:2] + flat.fields[3:]                     # no z
    empty.header.stamp = Msg(sec=0, nanosec=0)
    cut = message(room[2])
    cut.data = cut.data[:-1]
    for wrong, says in ((again, "does not come after"), (flat, "z"), (empty, "no stamp"), (cut, "holds")):
        with pytest.raises((ValueError, KeyError), match=says):
            live.step(wrong)
    assert np.array_equal([live.step(message(m))[1] for m in room[2:]], traj.T[2:])
