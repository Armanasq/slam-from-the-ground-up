"""slamfoundry.io.kalibr. Known answers, written down before the first run:

- OpenVINS' calibration of EuRoC and EuRoC's own sensor.yaml describe the same cameras, in different files and read by different code: K, distortion,
  size and IMU noise equal, T_BC within 1e-9 (both hold twelve digits)
- PyYAML and numpy.linalg.inv for every Kalibr file that is held: the same numbers, T_BC within 1e-3 (some files hold four decimals), or refused by name
- a camera placed by hand
- a transform under the wrong name fails the first comparison, and is refused where the file holds T_cn_cnm1 as well"""
import os
import re
from pathlib import Path

import numpy as np
import pytest
from slamfoundry import camera, vio
from slamfoundry.io import euroc, kalibr

EXTRA = Path(os.environ.get("SLAM_EXTRA", "/nonexistent"))
OPENVINS = EXTRA / "src_survey/open_vins/config"
HELD = sorted(p for d in ("open_vins/config", "dm-vio/configs", "voxblox/voxblox_ros/cfg") for p in (EXTRA / "src_survey" / d).rglob("*chain.yaml"))
has_euroc = pytest.mark.skipif(not (OPENVINS / "euroc_mav").exists() or not (EXTRA / "euroc/V2_01_easy/mav0").exists(), reason="needs OpenVINS and EuRoC V2_01_easy")


def differs(cams):
    """How far the cameras are from EuRoC's sensor.yaml: the largest entry of T_BC, and whether the rest is equal."""
    T, worst, same = euroc.extrinsics("V2_01_easy", EXTRA / "euroc"), 0.0, set(cams) == {"cam0", "cam1"}
    os.environ["SLAM_EUROC"], keep = str(EXTRA / "euroc"), os.environ.get("SLAM_EUROC")
    try:
        for name, c in cams.items():
            K, dist, size = camera.euroc_camera("V2_01_easy", name)[:3]
            same &= np.array_equal(c.K, K) and np.array_equal(c.dist, dist) and tuple(c.size) == tuple(size) and c.model == "radtan"
            worst = max(worst, np.abs(c.T_BC - T[name]).max())
    finally:
        os.environ.pop("SLAM_EUROC") if keep is None else os.environ.update(SLAM_EUROC=keep)
    return worst, same


@has_euroc
def test_openvins_and_euroc_describe_the_same_cameras(tmp_path):
    f = OPENVINS / "euroc_mav/kalibr_imucam_chain.yaml"
    worst, same = differs(kalibr.cameras(f))
    assert same and worst < 1e-9
    wrong = tmp_path / "c.yaml"
    wrong.write_text(f.read_text().replace("T_imu_cam", "T_cam_imu"))
    assert differs(kalibr.cameras(wrong))[0] > 0.01                          # the comparison does see a wrong direction
    text = (EXTRA / "euroc/V2_01_easy/mav0/imu0/sensor.yaml").read_text()
    sheet = {k: float(re.search(rf"^{k}: *(\S+)", text, re.M)[1]) for k in ("gyroscope_noise_density", "accelerometer_noise_density",
                                                                            "gyroscope_random_walk", "accelerometer_random_walk")}
    got = kalibr.imu(OPENVINS / "euroc_mav/kalibr_imu_chain.yaml")
    assert vio.Noise(**got.noise) == vio.Noise(*sheet.values()) and got.rate == 200 and got.topic == "/imu0"


@pytest.mark.skipif(not HELD, reason="no Kalibr files here")
@pytest.mark.filterwarnings("ignore:.*not used. flip_camera")
def test_every_held_file_against_pyyaml(tmp_path):
    yaml = pytest.importorskip("yaml")
    assert len(HELD) >= 31
    for f in HELD:
        ref = yaml.safe_load(re.sub(r"^%.*", "", f.read_text()))
        if "imu0" in ref:
            r = ref["imu0"]
            assert list(kalibr.imu(f).noise.values()) == [float(r[k]) for k in ("gyroscope_noise_density", "accelerometer_noise_density",
                                                                                "gyroscope_random_walk", "accelerometer_random_walk")], f
            continue
        got = kalibr.cameras(f)
        assert set(got) == {k for k in ref if re.fullmatch(r"cam\d", k)}, f
        for name, c in got.items():
            r = ref[name]
            assert [c.K[0, 0], c.K[1, 1], c.K[0, 2], c.K[1, 2]] == r["intrinsics"] and list(c.dist) == r["distortion_coeffs"], f
            assert list(c.size) == r["resolution"] and c.topic == r.get("rostopic") and c.t_d == r.get("timeshift_cam_imu") and c.model == r["distortion_model"], f
            T = np.array(r["T_imu_cam"]) if "T_imu_cam" in r else np.linalg.inv(r["T_cam_imu"])
            assert np.abs(c.T_BC - T).max() < 1e-3, f
            if "T_cn_cnm1" in r:
                assert np.abs(c.T_CC0 - r["T_cn_cnm1"]).max() < 1e-3, f
                right, wrong = ("T_cam_imu", "T_imu_cam") if "T_cam_imu" in r else ("T_imu_cam", "T_cam_imu")
                (tmp_path / "wrong.yaml").write_text(f.read_text().replace(right, wrong))
                with pytest.raises(ValueError, match="inverse of what their name says"):               # TUM-VI's differ by 1.7 mm only
                    kalibr.cameras(tmp_path / "wrong.yaml")


BY_HAND = """\
cam0:
  T_cam_imu:
  - - 0.0
    - -1.0
    - 0.0
    - 0.0
  - - 0.0
    - 0.0
    - -1.0
    - 0.0
  - - 1.0
    - 0.0
    - 0.0
    - -0.5
  - [0.0, 0.0, 0.0, 1.0]
  cam_overlaps: [1]
  camera_model: pinhole
  distortion_coeffs: [0.1, 0.2, 0.3,
    1e-05]
  distortion_model: equidistant
  intrinsics: [400.0, 500.0, 320.0, 240.0]
  resolution: [640, 480]
  rostopic: '/left'      # a comment
  timeshift_cam_imu: -0.0025
cam1:
  T_cn_cnm1:
  - [1.0, 0.0, 0.0, -0.2]
  - [0.0, 1.0, 0.0, 0.0]
  - [0.0, 0.0, 1.0, 0.0]
  - [0.0, 0.0, 0.0, 1.0]
  T_cam_imu:
  - [0.0, -1.0, 0.0, -0.2]
  - [0.0, 0.0, -1.0, 0.0]
  - [1.0, 0.0, 0.0, -0.5]
  - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.1, 0.2, 0.3, 0.4]
  distortion_model: equidistant
  intrinsics: [401.0, 501.0, 321.0, 241.0]
  resolution: [640, 480]
"""
IMU = "accelerometer_noise_density: 0.01\naccelerometer_random_walk: 2e-4\ngyroscope_noise_density: 0.003\ngyroscope_random_walk: 4.0e-05\nrostopic: /imu\nupdate_rate: 200.0\n"


@pytest.fixture
def write(tmp_path):
    return lambda text: (tmp_path / "f.yaml").write_text(text) and tmp_path / "f.yaml"


def test_a_camera_placed_by_hand(write):
    """The IMU has x forward, y left, z up. The left camera looks forward from 0.5 m in front of it: a point 2 m ahead of the IMU and 0.1 m
    to the left is at (-0.1, 0, 1.5) in the camera. The right one is 0.2 m to the right of it."""
    cams = kalibr.cameras(write(BY_HAND))
    a, b = cams["cam0"], cams["cam1"]
    assert np.allclose(a.T_BC @ [-0.1, 0, 1.5, 1], [2, 0.1, 0, 1], atol=1e-15) and np.allclose(a.T_BC[:3, 3], [0.5, 0, 0])
    assert np.allclose(b.T_BC[:3, 3], [0.5, -0.2, 0])
    assert a.K.tolist() == [[400, 0, 320], [0, 500, 240], [0, 0, 1]] and a.dist.tolist() == [0.1, 0.2, 0.3, 1e-5]
    assert (a.model, a.size, a.topic, a.t_d, b.topic, b.t_d) == ("equidistant", (640, 480), "/left", -0.0025, None, None)
    assert np.isclose(camera.rectifying_rotations(b.T_CC0[:3, :3], b.T_CC0[:3, 3])[2], 0.2)              # b > 0: camera 1 on the right
    only = kalibr.cameras(write(re.sub(r"  T_cam_imu:\n(  - .*\n|    - .*\n)+", "", BY_HAND)))                 # a camchain without an IMU
    assert only["cam0"].T_BC is None and only["cam1"].T_BC is None and only["cam1"].T_CC0[0, 3] == -0.2
    n = kalibr.imu(write(IMU))
    assert n == kalibr.Imu({"g": 0.003, "a": 0.01, "bg": 4e-5, "ba": 2e-4}, 200.0, "/imu")


@pytest.mark.parametrize("old, new, message", [
    ("T_cam_imu", "T_imu_cam", "cam1: T_cn_cnm1 and the transforms to the IMU disagree"),
    ("T_cam_imu", "T_ci", "cam0: the direction of T_ci is not known"),
    ("distortion_model: equidistant", "distortion_model: fov", "cam0 has the lens model pinhole-fov"),
    ("camera_model: pinhole", "camera_model: omni", "cam0 has the lens model omni-equidistant"),
    ("  camera_model: pinhole\n", "", "cam0 has no camera_model"),
    ("[0.0, 0.0, 0.0, 1.0]", "[0.0, 0.0, 0.0, 0.0]", "not a rigid transform"),
    ("    - 0.0\n", "", "T_cam_imu: needs 16 finite numbers"),
    ("400.0", "four", "intrinsics: could not convert"),
    ("400.0", "nan", "intrinsics: needs 4 finite numbers"),
    ("cam1:", "cam2:", "needs cam0, cam1 and so on"),
    ("cam1:", "cam0:", "cam0 is there twice"),
    ("  resolution: [640, 480]\n", "  resolution: [640, 480]\n  resolution: [320, 240]\n", "resolution is there twice"),
])
def test_what_is_refused(write, old, new, message):
    assert old in BY_HAND
    with pytest.raises(ValueError, match=re.escape(message)):
        kalibr.cameras(write(BY_HAND.replace(old, new)))


def test_a_wrong_direction_on_a_tiny_baseline(write):
    """0.4 mm between the cameras: as named or inverted, everything agrees within 1 mm, and only the comparison of the two tells."""
    text = BY_HAND.replace("-0.2]", "-0.0004]")
    assert np.allclose(kalibr.cameras(write(text))["cam1"].T_CC0[:3, 3], [-0.0004, 0, 0])
    with pytest.raises(ValueError, match="by up to 0.0004, and by"):
        kalibr.cameras(write(text.replace("T_cam_imu", "T_imu_cam")))


def test_an_unused_key_is_named(write):
    with pytest.warns(RuntimeWarning, match="cam0: not used: flip_camera"):
        kalibr.cameras(write(BY_HAND.replace("  cam_overlaps: [1]", "  flip_camera: true")))


@pytest.mark.parametrize("text, message", [
    (IMU.replace("0.003", "0"), "gyroscope_noise_density is 0"),
    (IMU.replace("rostopic", "gyroscope_random_walk"), "is there twice"),
    (IMU.replace("accelerometer_random_walk: 2e-4\n", ""), "has no accelerometer_random_walk"),
    (IMU + "time_offset: 0.01\n", "time_offset is not zero"),
    ("imu0:\n  " + IMU.replace("\n", "\n  ") + "Tw:\n    - [1.0, 0.0, 0.0]\n    - [0.0, 1.01, 0.0]\n    - [0.0, 0.0, 1.0]\n", "Tw is not the identity"),
    ("imu0:\n  " + IMU.replace("\n", "\n  ") + "gyroscopes:\n    M:\n    - [1.0, 0.0, 0.0]\n", "scale and misalignment"),
    ("imu0:\n  rostopic: /a\nimu1:\n  rostopic: /b\n", "needs one IMU"),
])
def test_what_is_refused_of_an_imu(write, text, message):
    with pytest.raises(ValueError, match=message):
        kalibr.imu(write(text))
