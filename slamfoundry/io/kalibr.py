"""Calibration files of Kalibr (github.com/ethz-asl/kalibr): camchain.yaml and camchain-imucam.yaml for the cameras, imu.yaml for the
noise of the IMU; also the variant of OpenVINS, which stores the inverse transform under another name.

Frames: B is the body, which is the IMU (imu0), and Cn is camera n: x right, y down, z forward. T_XY takes coordinates in Y to coordinates
in X. What the names in a file mean:

    T_cam_imu            T_CB, from the IMU to the camera. Kalibr writes this one
    T_imu_cam            T_BC, from the camera to the IMU. OpenVINS writes this one
    T_cn_cnm1            from camera n-1 to camera n
    timeshift_cam_imu    t_d in seconds: t_imu = t_cam + t_d, the sign of chapter 21 and of core.time.shift

`cameras` returns T_BC, whichever of the two the file holds. Any other name for a transform is refused, because its direction would be a guess.

What a file cannot tell, so that nothing here can warn of it:

- whether a transform stands under the right name. With T_cn_cnm1 beside it a wrong direction shows, since the two then disagree, and it is
  refused. With one camera, or without T_cn_cnm1, it is believed. Look at T_BC[:3, 3], the place of the camera seen from the IMU,
  and compare it with the robot
- whether the images are still the ones that were calibrated. Compare `size` with an image; one that was rectified or cropped and scaled back has the same size
- whether the driver turns the axes of the IMU, or whether it is the same IMU
- whether t_d holds today. Without a common trigger it can change at every start
- whether the noise is the continuous density, as it should be, or the standard deviation of a sample, which is sqrt(rate) times larger"""
import re
import warnings
from pathlib import Path
from typing import NamedTuple
import numpy as np
from ..core.pose import inv_T, project_to_SO3

LENSES = {("pinhole", "radtan"): "radtan", ("pinhole", "equidistant"): "equidistant"}     # Kalibr's names -> the `model` of sensors.camera


class Camera(NamedTuple):
    K: np.ndarray               # 3x3, pixels
    dist: np.ndarray            # (4,): k1 k2 p1 p2 for radtan, k1 k2 k3 k4 for equidistant
    model: str                  # "radtan" or "equidistant", as slamfoundry.camera takes it
    size: tuple                 # (width, height) of the calibrated images
    T_BC: np.ndarray            # this camera in the body frame, or None if the file holds no IMU
    T_CC0: np.ndarray           # from cam0 to this camera, or None if the file does not say; its R and t are the input of camera.rectifying_rotations
    t_d: float                  # seconds, t_imu = t_cam + t_d, or None if the file does not say
    topic: str                  # the ROS topic it was calibrated from, or None


class Imu(NamedTuple):
    noise: dict                 # g, a, bg, ba: vio.Noise(**noise). rad/s/sqrt(Hz), m/s^2/sqrt(Hz), rad/s^2/sqrt(Hz), m/s^3/sqrt(Hz)
    rate: float                 # Hz, or None
    topic: str                  # or None


def _sections(path):
    """{section: {key: text}}, the two outer levels of the file; "" is the section of keys without one. This reads the YAML that Kalibr
    writes, not all of YAML: what it does not understand ends up in the text of a number, which _numbers refuses."""
    out, name, key, indent = {}, "", "", None
    for i, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = re.sub(r"(^|\s)#.*", "", line).rstrip()
        if not line or line.startswith("%") or line == "---":
            continue
        m = re.match(r"( *)(\w+) *:(?:\s+(.*))?$", line)
        if m and not m[1] and m[3] is None:                                         # a section
            name, key, indent, new = m[2], "", None, m[2] not in out
            out.setdefault(name, {})
        elif m and (not m[1] or indent in (None, len(m[1]))):                       # a key
            name, indent, key = ("", None, m[2]) if not m[1] else (name, len(m[1]), m[2])
            new = key not in out.setdefault(name, {})
            out[name][key] = m[3] or ""
        elif name in out and not (m and len(m[1]) < indent):                        # more of the value before
            out[name][key] = out[name].get(key, "") + " " + line
        else:
            raise ValueError(f"{path}:{i}: cannot read {line!r}")
        if not new:
            raise ValueError(f"{path}:{i}: {m[2]} is there twice")
    return out


def _numbers(where, text, shape):
    """The numbers of a YAML list, or list of lists, in the order of the file. Anything else in it, or another count, is an error."""
    try:
        a = np.array([float(w) for w in re.sub(r"[\[\],]", " ", text).split() if w != "-"])
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    if a.size != np.prod(shape) or not np.isfinite(a).all():
        raise ValueError(f"{where}: needs {np.prod(shape):g} finite numbers, not {a.size}: {text.strip()[:60]!r}")
    return a.reshape(shape)


def _rigid(where, text):
    """A 4x4 rigid transform. Its rotation may be off by the rounding to four decimals, and is then made exact."""
    T = _numbers(where, text, (4, 4))
    R = T[:3, :3]
    if np.abs(R @ R.T - np.eye(3)).max() > 1e-3 or np.linalg.det(R) < 0 or not np.array_equal(T[3], [0, 0, 0, 1]):
        raise ValueError(f"{where}: not a rigid transform")
    T[:3, :3] = project_to_SO3(R)
    return T


def cameras(path):
    """{"cam0": Camera, "cam1": ...} from a camchain or camchain-imucam file. ValueError for a lens model that slamfoundry.camera does
    not have, for a transform under an unknown name, and where T_cn_cnm1 contradicts the transforms to the IMU: by over 1e-3
    (metres, or an entry of the rotation; four decimals explain no more), or by more than it would if these were inverted. Keys without a use here are named in a warning."""
    chain = {k: v for k, v in _sections(path).items() if re.fullmatch(r"cam\d+", k)}
    if not chain or set(chain) != {f"cam{n}" for n in range(len(chain))}:
        raise ValueError(f"{path}: needs cam0, cam1 and so on, and has {sorted(chain) or 'no camera'}")
    out = {}
    for n in range(len(chain)):
        name, c = f"cam{n}", chain[f"cam{n}"]
        at = f"{path}: {name}"
        for need in "camera_model", "distortion_model", "intrinsics", "distortion_coeffs", "resolution":
            if need not in c:
                raise ValueError(f"{at} has no {need}")
        lens = c["camera_model"].strip("\"' "), c["distortion_model"].strip("\"' ")
        if lens not in LENSES:
            raise ValueError(f"{at} has the lens model {'-'.join(lens)}; slamfoundry.camera has {', '.join('-'.join(k) for k in LENSES)}")
        known = {"T_cam_imu", "T_imu_cam", "T_cn_cnm1"}
        odd = [k for k in c if k.startswith("T_") and k not in known]
        if odd or {"T_cam_imu", "T_imu_cam"} <= set(c):
            raise ValueError(f"{at}: the direction of {', '.join(odd)} is not known" if odd else f"{at} has T_cam_imu and T_imu_cam; keep one")
        unused = set(c) - known - {"camera_model", "distortion_model", "intrinsics", "distortion_coeffs", "resolution", "timeshift_cam_imu", "rostopic", "cam_overlaps"}
        if unused:
            warnings.warn(f"{at}: not used: {', '.join(sorted(unused))}", RuntimeWarning, stacklevel=2)
        T = {k: _rigid(f"{at} {k}", c[k]) for k in known & set(c)}
        T_BC = inv_T(T["T_cam_imu"]) if "T_cam_imu" in T else T.get("T_imu_cam")
        before, T_BC0 = out.get(f"cam{n - 1}"), T_BC if n == 0 else out["cam0"].T_BC
        T_CC0 = np.eye(4) if n == 0 else inv_T(T_BC) @ T_BC0 if T_BC is not None and T_BC0 is not None else None
        if "T_cn_cnm1" in T and before is not None and before.T_CC0 is not None:
            chained = T["T_cn_cnm1"] @ before.T_CC0
            if T_CC0 is not None:                                    # against the transforms as named, and as if they were named the wrong way round
                off, turned = np.abs(chained - T_CC0).max(), np.abs(chained - T_BC @ inv_T(T_BC0)).max()
                if off > 1e-3 or off > 1e-9 and turned < off:
                    raise ValueError(f"{at}: T_cn_cnm1 and the transforms to the IMU disagree by up to {off:.2g}"
                                     + (f", and by {turned:.2g} if these are the inverse of what their name says" if turned < off else ""))
            T_CC0 = chained if T_CC0 is None else T_CC0
        fx, fy, cx, cy = _numbers(f"{at} intrinsics", c["intrinsics"], 4)
        out[name] = Camera(np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), _numbers(f"{at} distortion_coeffs", c["distortion_coeffs"], 4),
                           LENSES[lens], tuple(int(v) for v in _numbers(f"{at} resolution", c["resolution"], 2)), T_BC, T_CC0,
                           float(_numbers(f"{at} timeshift_cam_imu", c["timeshift_cam_imu"], 1)[0]) if "timeshift_cam_imu" in c else None,
                           c["rostopic"].strip("\"' ") if "rostopic" in c else None)
    return out


def imu(path):
    """Imu from an imu.yaml, Kalibr's input (keys at the top) or a result (below imu0). ValueError for more than one IMU, for a frame, clock or
    axes of its own (T_i_b, time_offset, and the scale and misalignment matrices, which no estimator here models), and for a noise that is not positive."""
    s = _sections(path)
    if len(s) != 1:
        raise ValueError(f"{path}: needs one IMU, and has the sections {sorted(s)}")
    (c,) = s.values()
    for key, plain in ("T_i_b", np.eye(4)), ("Tw", np.eye(3)), ("Ta", np.eye(3)), ("R_IMUtoGYRO", np.eye(3)), ("R_IMUtoACC", np.eye(3)), \
            ("Tg", np.zeros((3, 3))), ("time_offset", np.zeros(1)):
        if key in c and not np.array_equal(_numbers(f"{path}: {key}", c[key], plain.shape), plain):
            raise ValueError(f"{path}: {key} is not {'zero' if not plain.any() else 'the identity'}, and slamfoundry has no model for that")
    if {"gyroscopes", "accelerometers"} & set(c) or "scale" in c.get("model", ""):
        raise ValueError(f"{path}: a calibration of scale and misalignment, and slamfoundry has no model for that")
    noise = {}
    for short, key in ("g", "gyroscope_noise_density"), ("a", "accelerometer_noise_density"), ("bg", "gyroscope_random_walk"), ("ba", "accelerometer_random_walk"):
        if key not in c:
            raise ValueError(f"{path} has no {key}")
        noise[short] = float(_numbers(f"{path}: {key}", c[key], 1)[0])
        if noise[short] <= 0:
            raise ValueError(f"{path}: {key} is {noise[short]:g}; a noise density is positive")
    return Imu(noise, float(_numbers(f"{path}: update_rate", c["update_rate"], 1)[0]) if "update_rate" in c else None,
               c["rostopic"].strip("\"' ") if "rostopic" in c else None)
