"""The three nodes of ros2/ in ROS 2 itself, each a process of its own under ros2 launch and in a ROS_DOMAIN_ID of its own, on this machine only.
Skipped where ROS 2 is not installed. What the nodes do with a message is tested without ROS in test_ros_live_nodes.py; here: what the middleware adds.

A second process (the driver below) publishes made-up recordings and writes down what comes back; then one SIGINT goes to the launch process, as one
Ctrl-C, and the trajectory file is read. The six cases run side by side. ROS_SETUP names the setup.bash to use; else the newest under /opt/ros."""
import json
import os
import shlex
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path

import numpy as np
import pytest

from slamfoundry.io import tum
from test_ros_live_nodes import T_IL, T0, blocked_and_elsewhere, imu_of_the_path, room_scans, within_the_motion
from test_stereo_inertial import BASE, K, SIZE, T_BC, fly

ROOT = Path(__file__).resolve().parents[1]
SETUP = os.environ.get("ROS_SETUP") or next(iter(sorted(glob("/opt/ros/*/setup.bash"), reverse=True)), None)
PYTHON = "/usr/bin/python3"                                             # the one a ROS 2 from the distribution is built for


def under_ros(command):
    return ["bash", "-c", f"source {shlex.quote(SETUP)} && export PYTHONPATH={shlex.quote(str(ROOT))}:$PYTHONPATH && exec {command}"]


pytestmark = pytest.mark.skipif(
    not (ROOT / "ros2").exists() or not SETUP or subprocess.run(under_ros(f"{PYTHON} -c 'import rclpy, launch'"), capture_output=True).returncode,
    reason="needs ros2/ of the repository and ROS 2")

DRIVER = r'''
import json, sys, time
import numpy as np
import rclpy
from rclpy.qos import QoSProfile
from diagnostic_msgs.msg import DiagnosticArray
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, PointCloud2, PointField
from tf2_msgs.msg import TFMessage

spec = json.load(open(sys.argv[1]))
data = np.load(spec["messages"])
rclpy.init()
node = rclpy.create_node("driver")
heard = {"odometry": [], "at": [], "raw": [], "states": [], "cov": [], "keyframes": 0, "tf": [], "said": [], "levels": [], "values": {}}
ns = lambda h: h.stamp.sec * 10**9 + h.stamp.nanosec


def odometry(m):
    heard["odometry"].append([ns(m.header), m.header.frame_id, m.child_frame_id])
    heard["cov"].append([min(m.pose.covariance[::7]), max(m.pose.covariance[::7])])
    heard["at"].append([m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z])


def diagnostics(m):
    for s in m.status:
        heard["said"].append(s.message)
        heard["levels"].append([s.level[0], s.message])
        heard["values"] = {v.key: v.value for v in s.values}
        if "state" in heard["values"]:
            heard["states"].append([ns(m.header), heard["values"]["state"]])


deep = QoSProfile(depth=100000)
node.create_subscription(Odometry, "odometry", odometry, deep)
node.create_subscription(Odometry, "odometry_untrusted", lambda m: heard["raw"].append([ns(m.header), m.header.frame_id]), deep)
node.create_subscription(Odometry, "keyframes", lambda m: heard.__setitem__("keyframes", heard["keyframes"] + 1), deep)
node.create_subscription(TFMessage, "/tf", lambda m: heard["tf"].extend([ns(t.header), t.header.frame_id, t.child_frame_id] for t in m.transforms), deep)
node.create_subscription(DiagnosticArray, "/diagnostics", diagnostics, deep)


def cloud(stamp, P):
    m = PointCloud2(height=1, width=len(P), point_step=12, row_step=12 * len(P), is_dense=True,
                    fields=[PointField(name=c, offset=4 * i, datatype=7, count=1) for i, c in enumerate("xyz")])
    m.data = P.astype("<f4").tobytes()
    return m


def imu(stamp, x):
    m = Imu()
    for v, values in (m.angular_velocity, x[:3]), (m.linear_acceleration, x[3:]):
        v.x, v.y, v.z = map(float, values)
    return m


def image(stamp, im):
    return Image(height=im.shape[0], width=im.shape[1], encoding="mono8", step=im.shape[1], data=im.tobytes())


MAKE = {"points": (PointCloud2, cloud, "lidar"), "imu": (Imu, imu, "imu"), "left": (Image, image, "cam"), "right": (Image, image, "cam")}
topics = sorted({name.split("_")[0] for name in data.files})
out = []                                                               # (stamp, kind, message), made before anything is sent
for kind in topics:
    message, make, frame = MAKE[kind]
    for stamp, x in zip(data[kind + "_stamps"], data[kind + "_data"]):
        m = make(int(stamp), x)
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(int(stamp), 10**9)
        m.header.frame_id = frame
        out.append((int(stamp), kind, m))
out.sort(key=lambda m: (m[0], m[1] != "imu"))
publish = {kind: node.create_publisher(MAKE[kind][0], kind, deep) for kind in topics}


def until(done, seconds):
    end = time.time() + seconds
    while time.time() < end and not done():
        rclpy.spin_once(node, timeout_sec=0.05)
    return done()


assert until(lambda: all(p.get_subscription_count() for p in publish.values())
             and all(node.count_publishers(t) for t in ("odometry", "/tf", "/diagnostics")), 60), "the node did not come up"
until(lambda: False, 0.5)                                              # the node's side of the discovery
for run in range(spec["runs"]):
    for _, kind, m in out:
        publish[kind].publish(m)
        rclpy.spin_once(node, timeout_sec=0)
    if spec["poses"]:
        until(lambda: heard["values"].get("poses") == str(spec["poses"]), 60)
    elif spec["expect"]:
        until(lambda: len(heard["odometry"]) >= spec["expect"] * (run + 1), 40)
    else:                                                               # a flood: until nothing new comes
        seen = [-1]
        while len(heard["odometry"]) != seen[-1]:
            seen.append(len(heard["odometry"]))
            until(lambda: False, 2.0)
if spec["quiet"]:                                                       # nothing more is sent: the node has to say so
    until(lambda: any(level == 2 and "no message on" in said for level, said in heard["levels"]), 20)
until(lambda: False, 0.5)
json.dump(heard, open(spec["heard"], "w"))
'''


def run(tmp, domain, name, node, params, data, expect, runs=1, poses=0, quiet=False):
    """The node under ros2 launch, the driver beside it, then one SIGINT to the launch process. Returns what was heard, the launch log and the file."""
    env = {"HOME": os.environ.get("HOME", str(tmp)), "PATH": "/usr/bin:/bin", "ROS_DOMAIN_ID": str(domain), "ROS_LOCALHOST_ONLY": "1",
           "ROS_LOG_DIR": str(tmp / "log"), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
    traj, spec, launch = tmp / f"{name}.txt", tmp / f"{name}.json", tmp / f"{name}.launch.py"
    np.savez(tmp / f"{name}.npz", **data)
    spec.write_text(json.dumps({"messages": str(tmp / f"{name}.npz"), "heard": str(tmp / f"{name}_heard.json"), "expect": expect, "runs": runs, "poses": poses, "quiet": quiet}))
    cmd = [PYTHON, str(ROOT / "ros2" / f"{node}.py"), "--ros-args"] + [a for k, v in {**params, "trajectory": traj}.items() for a in ("-p", f"{k}:={v}")]
    launch.write_text("from launch import LaunchDescription\nfrom launch.actions import ExecuteProcess\n\n\n"
                      f"def generate_launch_description():\n    return LaunchDescription([ExecuteProcess(cmd={cmd!r}, output='screen')])\n")
    log = tmp / f"{name}.log"
    with open(log, "w") as sink:
        process = subprocess.Popen(under_ros(f"ros2 launch {launch}"), env=env, stdout=sink, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            driver = subprocess.run(under_ros(f"{PYTHON} {tmp / 'driver.py'} {spec}"), env=env, capture_output=True, text=True, timeout=150)
            assert driver.returncode == 0, driver.stderr[-2000:] + log.read_text()[-2000:]
            process.send_signal(signal.SIGINT)                          # the launch process alone
            process.wait(30)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
    return json.loads((tmp / f"{name}_heard.json").read_text()), log.read_text(), traj


def counts(log):
    line = [l[l.index("counts: ") + 8:] for l in log.splitlines() if "counts: " in l][-1]
    body, waiting = line.rsplit(", waiting ", 1)
    return json.loads(body.replace("'", '"')), int(waiting)


def clouds(scans):
    P = [np.frombuffer(m.data, [(c, "f4") for c in "xyz"]) for _, m in scans]
    n = min(map(len, P))
    return {"points_stamps": np.array([t for t, _ in scans]), "points_data": np.array([np.stack([p[c][:n] for c in "xyz"], 1) for p in P])}


def samples(imu, seconds):
    imu = [m for m in imu if m[0] - imu[0][0] <= seconds * 1e9]
    return {"imu_stamps": np.array([t for t, _, _ in imu]), "imu_data": np.array([np.r_[w, a] for _, w, a in imu])}


def camchain():
    def cam(n, head):
        return (f"cam{n}:\n{head}  camera_model: pinhole\n  distortion_model: radtan\n  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]\n"
                f"  intrinsics: {[float(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])]}\n  resolution: {list(SIZE)}\n  timeshift_cam_imu: 0.0\n")

    def rows(T):
        return "".join(f"  - {[float(v) for v in r]}\n" for r in T)
    T_CC0 = np.eye(4)
    T_CC0[0, 3] = -BASE
    return cam(0, "  T_cam_imu:\n" + rows(np.linalg.inv(T_BC))) + cam(1, "  T_cn_cnm1:\n" + rows(T_CC0))


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    if signal.getsignal(signal.SIGINT) == signal.SIG_IGN:                  # so a shell starts what it runs with &, ros2 launch would inherit it
        signal.signal(signal.SIGINT, signal.default_int_handler)
    tmp = tmp_path_factory.mktemp("ros")
    (tmp / "driver.py").write_text(DRIVER)
    (tmp / "imu.yaml").write_text("accelerometer_noise_density: 0.002\naccelerometer_random_walk: 0.003\ngyroscope_noise_density: 0.0002\n"
                                  "gyroscope_random_walk: 0.00002\n")
    (tmp / "chain.yaml").write_text(camchain())
    scans, imu = room_scans()[:40], imu_of_the_path()
    (t, gyro, acc), images = fly(1.3)
    at = 10**18 + np.rint(t * 1e9).astype(np.int64)
    stereo = {"imu_stamps": at, "imu_data": np.c_[gyro, acc]}
    for side, k in ("left", 1), ("right", 2):
        stereo |= {f"{side}_stamps": 10**18 + np.rint(np.array([i[0] for i in images]) * 1e9).astype(np.int64), f"{side}_data": np.array([i[k] for i in images])}
    blocked = clouds(blocked_and_elsewhere(room_scans()))
    base = 40 + os.getpid() % 5 * 6                                      # six domains between 40 and 70
    cases = {
        "lidar": ("lidar_odometry_node", {"keep": 1000}, clouds(scans[:25]), 25, 2),
        "lio": ("lidar_inertial_node", {"keep": 1000, "voxel": 0.25, "imu_noise": tmp / "imu.yaml",
                                        "T_imu_lidar": [float(v) for v in np.round(T_IL, 12).ravel()], "use_sim_time": "true"},
                clouds(scans) | samples(imu, 3.9), 30, 1, 0, True),
        "stereo": ("stereo_inertial_node", {"keep": 1000, "cameras": tmp / "chain.yaml", "imu_noise": tmp / "imu.yaml"}, stereo, 61, 1),
        "flood": ("lidar_odometry_node", {"keep": 5}, clouds(scans[:1] * 200) | {"points_stamps": 10**18 + np.arange(200) * 10**8}, 0, 1),
        "blocked": ("lidar_odometry_node", {"keep": 1000}, blocked, 0, 1, 45),
        "stop": ("lidar_odometry_node", {"keep": 1000, "stop_on_new_piece": "true"}, blocked, 0, 1),
    }
    with ThreadPoolExecutor(len(cases)) as pool:
        jobs = {name: pool.submit(run, tmp, base + k, name, *case) for k, (name, case) in enumerate(cases.items())}
    return jobs


def frames(heard, child):
    """odometry and /tf arrived, one transform per message, from odom to child, each pose with a covariance that was estimated: not zero, and not the
    1e6 of nothing."""
    assert all(0 < low and high < 1e5 for low, high in heard["cov"])
    assert {(f, c) for _, f, c in heard["odometry"]} == {("odom", child)}
    assert sorted(heard["tf"]) == sorted(heard["odometry"])


def whole(traj, log):
    """The file reads back and has the number of poses the node's last line names; the node ended by itself."""
    n = int([l for l in log.splitlines() if "poses written" in l][-1].split("poses written")[0].split()[-1])
    assert len(tum.read_trajectory(traj).T) == n and "SIGKILL" not in log and "Traceback" not in log, log[-3000:]
    return n


def test_the_lidar_node_and_its_clock_jumping_back(ran):
    """The same 25 scans twice: odometry and /tf for each, the jump said, and two files with the same bytes, the second written at the Ctrl-C. The
    second run is a new start, so it has a frame of its own."""
    heard, log, traj = ran["lidar"].result()
    assert [f for _, f, _ in heard["odometry"]] == ["odom"] * 25 + ["odom_2"] * 25 and {c for _, _, c in heard["odometry"]} == {"lidar"}
    assert sorted(heard["tf"]) == sorted(heard["odometry"]) and all(0 < low and high < 1e5 for low, high in heard["cov"])
    assert len(heard["odometry"]) == 50 and any("jumped back" in s for s in heard["said"])
    c, waiting = counts(log)
    assert c["clock_jumps"] == 1 and c["poses"] == 50 and not c["missing_points"] and not c["refused_points"] and not waiting, c
    second = traj.with_name("lidar.2.txt")
    assert whole(second, log) == 25 and second.read_bytes() == traj.read_bytes()


def test_the_lidar_inertial_node(ran):
    """Also: with use_sim_time and no /clock the clock of ROS never moves, and the node still says that its sensors have stopped."""
    heard, log, traj = ran["lio"].result()
    errors = [said for level, said in heard["levels"] if level == 2]
    assert any("no message on imu for" in said and "no message on points for" in said for said in errors), heard["levels"][-5:]
    frames(heard, "imu")
    assert whole(traj, log) == len(heard["odometry"]) == 30                  # 40 scans, the first 10 in the second of rest


def test_the_stereo_node(ran):
    heard, log, traj = ran["stereo"].result()
    frames(heard, "imu")
    assert len(heard["odometry"]) >= 61 and heard["keyframes"] > 20 and whole(traj, log) > 20


def test_a_flooded_node_says_what_it_lost(ran):
    """200 scans at once into a node that keeps 5: every one is worked on, left out, counted as missing, or gone before the first or after the last
    that arrived, and that it says."""
    heard, log, traj = ran["flood"].result()
    c, waiting = counts(log)
    assert c["poses"] + c["dropped_scans"] == c["received_points"] and not waiting, c
    assert c["received_points"] + c["missing_points"] <= 200 and c["dropped_scans"] + c["missing_points"] > 0, c
    assert any("missing_points" in s or "dropped_scans" in s for s in heard["said"]), heard["said"][-5:]
    assert whole(traj, log) == c["poses"]


def test_blocked_scans_reach_no_consumer_and_a_new_piece_has_its_own_frame(ran):
    """blocked_and_elsewhere: nothing of a lost pose on odometry or /tf, and nothing of the blocked scans; odometry_untrusted has all 45; a frame per piece,
    one after the other, and /tf with them; no step within a frame longer than the motion allows."""
    heard, log, traj = ran["blocked"].result()
    out = heard["odometry"]
    stamps = [t for t, _, _ in out]
    lost = {t for t, state in heard["states"] if state == "lost"}
    blocked = {T0 + k * 10**8 for k in range(15, 18)}
    assert blocked <= lost and not set(stamps) & lost and sorted(heard["tf"]) == sorted(out)
    assert [t for t, _ in heard["raw"]] == [T0 + k * 10**8 for k in range(45)]
    frame = [f for _, f, _ in out]
    assert frame[0] == "odom" and len(set(frame)) >= 2 and frame == sorted(frame) and stamps[-1] == T0 + 44 * 10**8
    within_the_motion(stamps, frame, heard["at"])
    assert whole(traj, log) == 45


def test_a_node_told_to_stop_at_a_new_piece_ends(ran):
    """The same scans with stop_on_new_piece: the node says why, writes its file and ends by itself, and nothing of the new piece goes out."""
    heard, log, traj = ran["stop"].result()
    c, waiting = counts(log)
    assert {f for _, f, _ in heard["odometry"]} == {"odom"} == {f for _, f in heard["raw"]} and heard["odometry"]
    assert any("stop_on_new_piece" in s for s in heard["said"]), heard["said"][-3:]
    assert c["poses"] < 45 and c["poses"] + waiting == c["received_points"] and whole(traj, log) == c["poses"]
    assert "process has finished cleanly" in log, log[-2000:]
