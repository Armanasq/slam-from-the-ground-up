"""StereoInertial of slamfoundry.vio: stereo-inertial odometry that takes one IMU sample or image pair at a time.
A part of slamfoundry.vio."""
import collections
import warnings
import math
import numpy as np
from ..sensors.imu import ImuCheck
from ..core.types import Health
from ..core.lie_single import hat
from ..core.pose import carry_covariance, odometry_covariance, step_covariance
from ..sensors import preint as pre
from ._vio_sim import Cam, Noise, State
from ._vio_imu import _ON, check_input, imu_between
from ._vio_window import Window, _keyframe
from ._vio_start import _check_extrinsic, init_at_rest, init_from_vision
from ._vio_tracker import StereoTracker, _check_stereo
from ._vio_smooth import _smooth

# ---------------------------------------------------------------- one object, one image pair at a time

START_SIG = (0.01,) * 3 + (1e-3,) * 3 + (0.05,) * 3 + (5e-3,) * 3 + (0.05,) * 3       # chapter 20's prior on EuRoC


def _carried(P, R, pim, walk):
    """(30, 30): the covariance of the errors, each as in Window.covariance, of a state with rotation R and covariance P (15, 15) and of the state predicted
    from it through the IMU preintegrated from it, pim, whose cov is that of the noise; walk: the densities of the biases' random walks (gyro, acc). The
    first state comes first. To first order."""
    F = np.eye(15)
    F[0:3, 0:3], F[0:3, 9:12], F[3:6, 6:9] = pim.dR.T, pim.dR_dbg, pim.dt * np.eye(3)
    for row, delta, by_bg, by_ba in (3, pim.dp, pim.dp_dbg, pim.dp_dba), (6, pim.dv, pim.dv_dbg, pim.dv_dba):
        F[row:row + 3, 0:3], F[row:row + 3, 9:12], F[row:row + 3, 12:15] = -R @ hat(delta), R @ by_bg, R @ by_ba
    G = np.zeros((15, 9))                                           # pim.cov is of (phi, v, p)
    G[0:3, 0:3], G[6:9, 3:6], G[3:6, 6:9] = np.eye(3), R, R
    after = F @ P @ F.T + G @ pim.cov[:9, :9] @ G.T
    after[9:, 9:] += np.diag(np.repeat(np.square(walk), 3)) * pim.dt
    return np.block([[P, P @ F.T], [F @ P, after]])


class LiveState(State):
    """A State with two marks from StereoInertial. lost: nothing was tracked for 0.5 s, so it is the IMU's alone, and off by metres after 10 s.
    piece: 0 from the first start, one more after every new one. Positions and yaws of two pieces have no known relation. _replace drops the marks."""
    lost, piece = False, 0


class StereoInertial:
    """Stereo-inertial odometry beside the sensors: give it every IMU sample and every image pair in the order of their stamps, and images returns
    the newest state. It joins what this module has (chapter 20): rectification, row offset, StereoTracker, a start, and Window.

        est = vio.StereoInertial(io.kalibr.cameras("camchain-imucam.yaml"), vio.Noise(**io.kalibr.imu("imu.yaml").noise))
        est.imu(t, gyro, acc)                 # s, rad/s, m/s^2, in the axes of the IMU
        x = est.images(t, left, right)        # a State, or None before the start

    calibration: {"cam0": the left, "cam1": the right io.kalibr.Camera}, as io.kalibr.cameras reads or camera.euroc_cameras; both lenses radtan,
    or both equidistant (vo.stereo_rectify says what is kept of a fisheye view). cam0 needs T_BC, cam1 T_CC0. Stamps are seconds; t_d of cam0 is
    added to the images' (t_imu = t_cam + t_d), and all times in here are the IMU's.

    images returns the state (body in a z-up world) at the time of the image. At a keyframe, every `every`-th image, it is the newest in the window;
    in between the IMU carries that one on. The same keyframe gets better while it is in the window: `window.out` holds (t, State) of those that have
    left it, which is what run_window returns, `window.flush()` adds the rest at the end, and `window.covariance()` is that of the newest.

    The pair's row offset (vo.stereo_row_offset) is measured on the first pair with a match. If that one has fewer than 80 matches that agree (dark,
    blurred, a bare wall), the measurement goes on over the following keyframes and there is no start until it rests on enough; the keyframes that
    waited are then given the stereo matches that the final offset allows.

    The start is looked for at every keyframe. If the body was at rest for the last second, init_at_rest gives it. If not, and there are 21 keyframes
    with at least 15 tracks each, init_from_vision gives it from the motion. The keyframes since then go into the window at once, so
    that one image takes as long as 5 others after a rest and 20 after a motion. The origin of the world is the first place of the body after a rest,
    of the left camera after a motion; the yaw is arbitrary. x0, the State at the first image pair with a stereo match, skips the search. The first
    estimate waits for 50 IMU samples in any case, which give their spacing.

    ValueError, and the image or sample is not used: stamps that do not increase, an image before the first IMU sample or one that the IMU has not
    reached yet, more than half of the IMU missing between two keyframes, an image of another size or type than calibrated, a NaN. The next good one
    goes on. A shorter gap in the IMU is bridged by interpolation with a RuntimeWarning; check_input's warnings come at the start. ValueError also for a
    T_CC0 that puts the second camera on the left, at construction, and for a T_BC that is turned round, once the body has turned enough to tell;
    states returned before that are wrong.

    Lost tracks: a keyframe sees when it shares 15 tracks, as many as a start needs, with the one before. When none did for 0.5 s, the states that
    images returns are marked `lost`. After 5 s, or at once if the IMU had a gap in that time, the window is given up and the start is looked for again:
    images returns None until there is one, and then the states of a new piece, with their number in `piece`, in a world of its own: where it lies relative to the earlier ones is not known.
    `window` is then a new one that goes on with the same `out`, in which the last 5 s of the old piece are the IMU's alone; `pieces` holds the
    time of the first keyframe of each, `ends` the last time that a piece given up saw something. A RuntimeWarning says both.
    Only the number of tracks is looked at: a view that moves with the body, or tracks on noise, is not noticed.

    The IMU's samples are checked as they come (sensors.imu.ImuCheck): imu_faults lists what was found, with the time and the reason, and a
    RuntimeWarning says it; for a gap the warning is the one above. The sample that shows a jump or a reading at the end of the range is left
    out, and the IMU is interpolated there. Only that first one: a step that stays is used from the next sample on. While an axis is stuck or
    stays at the end of its range, that sensor is given the noise ImuCheck.BLIND, as large as a motion it may hide, and the images decide; both sensors
    are given it between the two keyframes around a gap, if these share the tracks to decide with. imu_range: (gyro in rad/s, acc in m/s^2), the full
    scale of the sensor from its data sheet or settings; without it, range is not checked.

    equal_exposure: as in klt_tracks. None corrects the brightness of a pair of images only where it differs by more than 5 %.
    fej: as in Window. Mono-inertial use is untested, and an image without a right one is not taken.
    keep: keep what smooth needs, of the newest piece: the tracks of every keyframe, the left image of every second one and every IMU sample. At the
    size of EuRoC (752 x 480) that is about 190 kB per keyframe, 1.9 MB per second of flight at 10 keyframes per second, and nothing is given up before a
    new piece. smooth itself takes about 1 GB more while it runs on 1174 keyframes, and several on longer flights (vio.smooth says). The states are the same bit for bit with and without keep.
    covariance: keep what odometry gives. It costs one more solve of the window's normal equations at every keyframe.
    COV_SCALE: what odometry multiplies the variances of position and rotation by. The window takes its matches for independent and they are not, so its
    own covariance is far too small. On EuRoC V1_01, V2_01 and MH_03 the mean NEES per degree of freedom of the motion over 50 and 100 frames goes up to
    280 (position) and 240 (rotation), where 1 is meant: sigmas 17 and 15 times too small. These are upper bounds, measured against references whose own
    errors on those lengths are too large to say how much lower the truth is."""

    ENOUGH, LOST, GIVE_UP = 15, 0.5, 5.0                              # tracks; s without a keyframe that sees
    COV_SCALE = 280.0, 240.0
    DROP = ("range", "jump")                                          # the faults whose sample is left out

    def __init__(self, calibration, noise=Noise(), x0=None, prior_sig=START_SIG, every=2, equal_exposure=None, fej=True, imu_range=None,
                 covariance=False, keep=False):
        from ..frontend.vo import stereo_rectify
        left, right = calibration["cam0"], calibration["cam1"]
        if left.T_BC is None or right.T_CC0 is None:
            raise ValueError("cam0 needs T_BC and cam1 T_CC0: this calibration does not say where the cameras are")
        self.maps, K, b, T_BC = stereo_rectify(left, right)
        if not b > 0:
            raise ValueError(f"the baseline is {b:.3g} m: cam1 must sit to the right of cam0. Is T_CC0 turned round, or are the cameras swapped?")
        self.cam, self.size, self.t_d = Cam(K, b, T_BC), left.size, left.t_d or 0.0
        self.x0, self.prior_sig, self.every, self.equal_exposure = x0, prior_sig, every, equal_exposure
        self.window, self.tracker = Window(self.cam, noise, fej=fej), None
        # None: the tracker's row offset is final. Else what it rests on while that is too little (vo._row_offset_from), and the matches of the
        # keyframes that wait for it
        self._rows, self._matched = np.zeros(0), []
        self._imu, self._dt = ([], [], []), None                      # samples since the last keyframe; their median spacing
        self._kfs = []                                                # keyframes that wait for the start; afterwards the last one
        self._tables = None                                           # the maps on the card
        self._t = -np.inf                                             # the last image
        self._blind = False                                           # whether that was said
        self.pieces, self.ends = [], []
        self._seen, self._lost = -np.inf, False                       # the last keyframe that saw; whether that is too long ago
        self._turns = collections.deque(maxlen=20)                    # for _check_extrinsic; None once it has decided
        self._watch, self.imu_faults = ImuCheck(*(imu_range or ())), []
        self._given = -np.inf                                         # the last IMU stamp, of a sample left out too
        self._hid = [-np.inf, -np.inf]                                # when the gyro and the acc last had a stuck or saturated axis
        self._gap = -np.inf, -np.inf                                  # the samples before and after the last gap
        self.covariance, self._cov, self._now = covariance, None, None
        self.keep, self._kept, self._kept_imu = keep, None, None      # (keyframe, image or None, noise before it) and the samples of the piece
        self._waiting = {}                                            # keep: the images of the keyframes in _kfs, by their stamps

    def imu(self, t, gyro, acc):
        """One IMU sample at t (s): gyro (3,) in rad/s and acc (3,) in m/s^2, the specific force, +9.8 upwards at rest."""
        times = self._imu[0]
        x = np.array([gyro, acc], float)                              # a copy: the caller may use its buffer again
        if x.shape != (2, 3) or not (np.isfinite(x).all() and math.isfinite(t)):
            raise ValueError(f"IMU sample at {t}: gyro and acc must be three finite numbers each, not {gyro} and {acc}")
        if t <= self._given:
            raise ValueError(f"IMU sample at {t:.6f} s out of order: the last one was at {self._given:.6f} s")
        self._given, faults = float(t), self._watch.step(t, *x)
        if not any(f.kind in self.DROP for f in faults):
            for log in (self._imu, self._kept_imu or ()):
                for a, v in zip(log, (self._given, *x)):
                    a.append(v)
            if len(times) == 50 and self._dt is None:
                self._dt = float(np.median(np.diff(times)))
            self._hid = [self._given if off else last for off, last in zip(self._watch.blind(), self._hid)]
        for fault in faults:
            self.imu_faults.append(fault)
            if fault.kind == "gap":
                self._gap = fault.t, fault.t + fault.value
            if fault.kind != "gap":                                   # _check says a gap, with what it does about it
                out = "; this sample is left out" if fault.kind in self.DROP else ""
                warnings.warn(f"IMU: {fault}{out}", RuntimeWarning, stacklevel=2)

    def images(self, t, left, right):
        """One image pair, uint8 as the cameras gave it, taken at t (s) on the camera's clock. Returns the State at t, or None before the start."""
        import cv2
        t = float(t) + self.t_d
        self._check(t, left, right)
        card = self.tracker and self.tracker.card()                   # the first pair is needed as arrays, for the row offset
        if card:
            self._tables = self._tables or [card.Maps(*m) for m in self.maps]
            rectify = lambda im, c: card.Image(im, self._tables[c])
        else:
            rectify = lambda im, c: cv2.remap(im, *self.maps[c], cv2.INTER_LINEAR)
        L = rectify(left, 0)
        key = self.tracker is None or self.tracker.at_keyframe
        R = rectify(right, 1) if key else None
        if key and self._rows is not None:
            from ..frontend.vo import _row_offset_from
            off, rows = _row_offset_from(self._rows, *(x if isinstance(x, np.ndarray) else x.numpy() for x in (L, R)))
            if not math.isfinite(off):                                # nothing to see: try the next pair
                if not self._blind:
                    warnings.warn("no stereo match in the first images, so no row offset and no start: are they dark, or left and right swapped?",
                                  RuntimeWarning, stacklevel=2)
                self._blind = True
                return None
            if self.tracker is None:
                self.tracker = StereoTracker(off, every=self.every, equal_exposure=self.equal_exposure)
            self.tracker.row_offset, self._rows = off, rows
        self._t = t
        kf = self.tracker.step(t, L, R)
        imu, w = tuple(np.array(a) for a in self._imu), self.window
        if kf is not None:
            if self._kfs and self._turns is not None and self._rows is None and \
                    _check_extrinsic(self._turns, self._kfs[-1], kf, self.cam, imu, self.window.noise, self._dt):
                self._turns = None
            if w.X:
                w = self._look(kf)
            started = bool(w.X)
            self._kfs = [kf] if started else self._kfs + [kf]
            if self._rows is not None:                                # no start before the offset is final: the window never sees a provisional one
                self._matched.append(self.tracker._right)
            elif self._matched:                                       # just fixed: the waiting keyframes as a tracker with this offset would have them
                self._kfs[:-1] = [(s, ids, np.c_[z[:, :2], self.tracker._on_rows(m)]) for (s, ids, z), m in zip(self._kfs, self._matched)]
                self._matched = []
            if self.keep:
                self._waiting[kf[0]] = L if isinstance(L, np.ndarray) else L.numpy()
            x0 = None if started or self._rows is not None else self._start(imu)
            if started or x0 is not None:
                if not started:
                    self.pieces.append(self._kfs[0][0])
                    self._seen, self._lost = t, False
                    if self.keep:                                     # what was kept of an earlier piece goes
                        self._kept, self._kept_imu = [], [list(a) for a in self._imu]
                for k in self._kfs:
                    noise = self._noise(w, k[0])
                    _keyframe(w, k, imu, x0, self.prior_sig, self._dt, noise)
                    if self.keep:                                     # smooth looks at every second image
                        self._kept.append((k, None if len(self._kept) % 2 else self._waiting[k[0]], noise))
                self._kfs = [kf]
                if self.covariance:
                    self._keep_covariance(new=not started)
            if self.keep:
                self._waiting = {} if w.X else {k[0]: self._waiting[k[0]] for k in self._kfs}
            oldest = self._kfs[0][0] if self._kfs else t                  # none is left when this one saw too little to start from
            i = max(np.searchsorted(imu[0], oldest - _ON) - 1, 0)         # one before, to interpolate at the keyframe
            for a in self._imu:
                del a[:i]
        if not w.X:
            self._now = None
            return None
        x = w.X[-1]
        pim = None
        if kf is None:
            pim = imu_between(*imu, w.t[-1], t, x.bg, x.ba, w.noise, self._dt)
            R, v, p = pre.predict(x.R, x.v, x.p, pim, x.bg, x.ba)
            x = State(R, p, v, x.bg, x.ba)
        self._now = x, w.X[-1], pim
        x = LiveState(*x)
        x.lost, x.piece = self._lost, len(self.pieces) - 1
        return x

    def smooth(self):
        """The newest piece adjusted at once, with old points found again: vio.smooth on what keep=True has kept. Returns times (K,) and States (K,) of its
        keyframes, the points {track id: (3,)} and the SolveReport, in the world of the states that images returned, the first keyframe held near its
        state. None before the second keyframe of the start. Nothing of the estimator changes, so it may be asked at any time; it takes much longer than a keyframe (vio.smooth says
        how long). ValueError without keep=True."""
        if not self.keep:
            raise ValueError("smooth: make StereoInertial with keep=True; without it nothing is kept to adjust")
        if len(self._kept or ()) < 2:
            return None
        w = self.window
        at = dict(w.out + list(zip(w.t, w.X)))                        # every keyframe of the piece is in one of the two
        frames, images, noises = zip(*self._kept)
        return _smooth(list(frames), self.cam, [at[f[0]] for f in frames], tuple(np.array(a) for a in self._kept_imu), list(noises),
                       np.asarray(self.prior_sig, float), images.__getitem__, 100)

    def _keep_covariance(self, new):
        """After a keyframe: (the covariance of its pose gathered over the path of this piece, without COV_SCALE; that of its state (15, 15)). The steps
        of pose.step_covariance, carried along as pose.carry_covariance does: an error in the world that the window set at its start is not in it."""
        w = self.window
        if new or len(w.X) < 2:
            self._cov = 1e-6 * np.eye(6), w.covariance()
            return
        joint, a, b = w.joint_covariance(), w.X[-2], w.X[-1]
        self._cov = carry_covariance(self._cov[0], b.p - a.p) + step_covariance(a, b, joint), joint[15:, 15:]

    def odometry(self):
        """(covariance (6, 6) of the pose that images last returned, twist (6,), its covariance (6, 6)) as nav_msgs/Odometry has them: the pose's in the
        world, the twist, linear then angular, in the IMU's frame. None before the start and without covariance=True. The pose's covariance has gathered
        since the start of the piece; between keyframes it and the twist's are carried through the IMU. The variances are multiplied by COV_SCALE, which
        was found for the pose: nothing here has judged the twist's."""
        if self._now is None or self._cov is None:
            return None
        (x, kf, pim), w, (cov, P) = self._now, self.window, self._cov
        if pim is not None:
            joint = _carried(P, kf.R, pim, (w.noise.bg, w.noise.ba))
            cov, P = carry_covariance(cov, x.p - kf.p) + step_covariance(kf, x, joint), joint[15:, 15:]
        D = np.repeat(np.sqrt(self.COV_SCALE), 3)
        _, v_body, v_cov = odometry_covariance(x.R, x.v, P)
        twist_cov = np.zeros((6, 6))
        twist_cov[:3, :3], twist_cov[3:, 3:] = v_cov, w.noise.g ** 2 / self._dt * np.eye(3) + P[9:12, 9:12]
        return cov * np.outer(D, D), np.r_[v_body, self._imu[1][-1] - x.bg], twist_cov * np.outer(D, D)

    def health(self):
        """types.Health of the last images. weak: too few tracks since a keyframe less than LOST s ago, or a stuck or saturated axis of the IMU since the
        keyframe before the last. Before the start, and after a piece was given up, there is no pose, and the piece is the one to come."""
        w, n = self.window, len(self.pieces)
        if not w.X:
            return Health("lost", n, "given up, the start is looked for again" if n else "not started yet")
        if self._lost:
            return Health("lost", n - 1, f"fewer than {self.ENOUGH} tracks since {self._seen:.3f} s, the pose is the IMU's alone")
        why = [f"fewer than {self.ENOUGH} tracks since {self._seen:.3f} s"] if self._seen < w.t[-1] else []
        why += [f"the {name} has a stuck or saturated axis" for name, hid in zip(("gyro", "acc"), self._hid) if hid > w.t[max(len(w.t) - 2, 0)]]
        why += ["the IMU had a gap"] if self._gap[1] > w.t[max(len(w.t) - 2, 0)] else []
        return Health("weak" if why else "ok", n - 1, "; ".join(why))

    def _noise(self, w, t):
        """The noise for the IMU from the last keyframe of window w to the one at t: BLIND for a sensor that had a stuck or saturated axis in that time,
        and for both over a gap, where the samples are only interpolated, if the images tie the two keyframes. If they do not, the interpolation is all
        that does, and it keeps its weight."""
        if not w.X:
            return w.noise
        gap = self._seen >= t and self._gap[0] < t and self._gap[1] > w.t[-1]
        hidden = [hid > w.t[-1] or gap for hid in self._hid]
        if not any(hidden):
            return w.noise
        g, a = (max(n, b) if hid else n for n, b, hid in zip((w.noise.g, w.noise.a), ImuCheck.BLIND, hidden))
        return w.noise._replace(g=g, a=a)

    def _look(self, kf):
        """Does keyframe kf still see what the one before saw? Returns the window to go on with, an empty one when nothing did for too long."""
        t, w = kf[0], self.window
        if len(np.intersect1d(self._kfs[-1][1], kf[1])) >= self.ENOUGH:
            self._seen = t
        dark, was = t - self._seen, self._lost
        self._lost = dark > self.LOST
        if self._lost and not was:
            warnings.warn(f"fewer than {self.ENOUGH} tracks from one keyframe to the next since {self._seen:.3f} s: the states are the IMU's alone, marked "
                          "lost", RuntimeWarning, stacklevel=3)
        blind = self._lost and self._gap[1] > self._seen              # neither the images nor the IMU say how far the body has moved
        if dark > self.GIVE_UP or blind:
            warnings.warn(f"nothing tracked since {self._seen:.3f} s{', and the IMU had a gap' if blind else ''}: given up at {t:.3f} s. The start is looked "
                          f"for again, and what follows is piece {len(self.pieces)}, whose position and yaw relative to what came before are not known",
                          RuntimeWarning, stacklevel=3)
            w.flush()
            self.ends.append(self._seen)
            self.window = Window(self.cam, w.noise, fej=w.fej)
            self.window.out = w.out
            self.x0, self._kfs = None, []                             # x0 was for the first start
        return self.window

    def _check(self, t, left, right):
        """Refuse an image pair before anything has changed."""
        times = self._imu[0]
        for im in np.asarray(left), np.asarray(right):
            if im.dtype != np.uint8 or im.shape != self.size[::-1]:
                raise ValueError(f"image of {im.dtype} and size {im.shape[::-1]}: the calibration is for uint8 grey images of size {tuple(self.size)}")
        if not t > self._t:
            raise ValueError(f"image at {t:.6f} s out of order: the last one was at {self._t:.6f} s")
        if not times or t < times[0] - _ON:
            raise ValueError(f"image at {t:.6f} s before the first IMU sample" + (f", at {times[0]:.6f} s" if times else ""))
        if self._given < t - _ON:
            raise ValueError(f"image at {t:.6f} s, and the IMU has only reached {self._given:.6f} s: give imu every sample up to an image before it")
        if self._kfs and self.tracker.at_keyframe:
            t0 = self._kfs[-1][0]
            s = np.array(times)
            s = s[max(np.searchsorted(s, t0 - _ON) - 1, 0):]
            gaps, dt = np.diff(s), self._dt or float(np.median(np.diff(s)))
            k = int(np.argmax(gaps))
            if gaps[k] > 2.5 * dt:                                    # two samples in a row are missing
                said = f"IMU gap of {gaps[k]:.3f} s after {s[k]:.6f} s"
                if gaps[k] > 0.5 * (t - t0):
                    raise ValueError(f"{said}: more than half of the time between two keyframes, too long to bridge")
                warnings.warn(f"{said}, bridged by interpolation", RuntimeWarning, stacklevel=3)

    def _start(self, imu):
        """The state at self._kfs[0], or None as long as there is no start. Drops the keyframes before the one it starts from."""
        kfs = self._kfs
        if self._dt is None:
            return None
        x0 = self.x0
        if x0 is None:
            i = sum(kf[0] <= kfs[-1][0] - 1 + 1e-3 for kf in kfs) - 1              # the last one a second ago
            x0 = init_at_rest(kfs[i:], self.cam.K, imu) if i >= 0 else None
            if x0 is not None:
                del kfs[:i]
            else:
                k = max((n + 1 for n, kf in enumerate(kfs) if len(kf[1]) < self.ENOUGH), default=0)
                del kfs[:k]
                if len(kfs) < 21:
                    return None
                x0 = init_from_vision(kfs, self.cam.K, self.cam.b, self.cam.T_BC, imu)
        check_input(kfs, self.cam, imu)
        _check_stereo(kfs, 3)
        return x0
