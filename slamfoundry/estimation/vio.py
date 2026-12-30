"""Visual-inertial estimation (chapter 20): a simulator with exact truth, visual-inertial initialisation (gyro bias,
gravity, velocity, scale), a sliding-window optimiser with preintegrated IMU factors, stereo reprojection factors and
Schur marginalisation, an MSCKF with the landmark null-space projection and an optional first-estimates Jacobian (FEJ),
a loosely coupled EKF, a KLT stereo front end, the observability matrix of the linearised filter, and StereoInertial, which
joins rectification, front end, start and window into one object that takes one image pair at a time.

This file is the public module. What it holds is written in the files _vio_*.py beside it, one part each:
sim, imu, start, window, smooth, filter, tracker and live. Replacing a name here (vio.imu_between = mine) replaces it in the parts too.

Conventions (chapters 01, 03, 19):
- States are body (IMU) poses in a z-up world, R = R_WB, p = p_WB, v in the world frame; biases (b_g, b_a) as in
  slamfoundry.imu and slamfoundry.preint, g_W = (0, 0, -GRAVITY).
- The camera is a rectified stereo pair: T_BC is the left camera in the body frame, z = (u_L, v_L, u_R) in pixels,
  u_R = NaN when the point has no stereo match.
- Window: per keyframe the perturbation is (phi, p, v, b_g, b_a), 15 numbers, with R <- R Exp(phi) (right, as
  slamfoundry.lie and slamfoundry.preint) and the others additive.
- Filters (MSCKF, loose EKF): the error state is (theta, p, v, b_g, b_a) with R = Exp(theta) R_hat, a world-frame
  (left) attitude error, as Huang et al. 2014 choose it so that the propagation Jacobian is a transition matrix
  [@huang2014towards, pdf p. 4]. A clone holds (theta, p) of the body at an image time.
"""
# the imports below are used by the parts; they stay here because vio had these names as one file
import collections
import functools
import warnings
import math
import sys
import types
from typing import NamedTuple
import numpy as np
from scipy.linalg import cho_factor, cho_solve, qr
from scipy.stats import chi2
from ..sensors.imu import GRAVITY, ImuCheck, strapdown, strapdown_step
from ..core.lie_single import exp_so3, log_so3, hat, jr_so3
from ..core.pose import inv_T
from ..core.types import Health
from .. import _native
from ..sensors import preint as pre
from . import _vio_sim, _vio_start, _vio_imu, _vio_window, _vio_smooth, _vio_filter, _vio_tracker, _vio_live
from ._vio_sim import (
    GW, Cam, Noise, State, _rz, _ry, _rx, trajectory, Sim, default_cam, project, simulate, sim_state)
from ._vio_start import (
    gyro_bias, align, gravity_rotation, init_from_vision, init_at_rest)
from ._vio_imu import (
    _ON, _check_cover, check_input, imu_steps, imu_between, _whiten, _exp, _log, imu_residual, _imu_jac, _so3_poly, _so3_coef,
    _imu_jac_exact, _Pim)
from ._vio_window import (
    BEHIND, _inv3, _pinv3, _ginv, _minus, Window, _pack, _Flat, _keyframe, run_window)
from ._vio_smooth import smooth
from ._vio_filter import (
    _chi2_ppf, _I3, triangulate, nullspace_project, Filter, run_msckf, run_loose, obs_matrix, null_basis, truth_records)
from ._vio_tracker import (
    _lk, _on_card, _lk_both_ways, match_exposure, StereoTracker, _check_stereo, klt_tracks)
from ._vio_live import (
    START_SIG, LiveState, StereoInertial)


class _Vio(types.ModuleType):
    """Each part looks a name up among its own globals. So a name that is replaced here (by a test, a tool or a chapter) is replaced in every
    part that holds it, as when this was one file."""

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        for part in (_vio_sim, _vio_start, _vio_imu, _vio_window, _vio_smooth, _vio_filter, _vio_tracker, _vio_live):
            if not name.startswith("__") and name in vars(part):
                setattr(part, name, value)


sys.modules[__name__].__class__ = _Vio


# ---------------------------------------------------------------- inputs of the chapter's exercise

def exercise_feature(d):
    """One recorded feature track as (Hx, Hf, r): Hx has 6 columns per observing clone (theta, p), r is a fixed
    test vector sin(1), sin(2), ... so that the exercise needs no random numbers."""
    Hth, Hp, Hf = (np.array(d[k], float) for k in ("Hth", "Hp", "Hf"))
    m = Hth.shape[1]
    Hx = np.zeros((m * len(Hth), 6 * len(Hth)))
    for i in range(len(Hth)):
        Hx[m * i:m * i + m, 6 * i:6 * i + 3], Hx[m * i:m * i + m, 6 * i + 3:6 * i + 6] = Hth[i], Hp[i]
    return Hx, Hf.reshape(-1, 3), np.sin(np.arange(1, m * len(Hth) + 1))


def exercise_pims(d):
    """Preintegrated (dR, dv, dp, dt) of the exercise's initialisation window, as Preint tuples without Jacobians."""
    z = np.zeros((3, 3))
    return [pre.Preint(np.array(a), np.array(b), np.array(c), t, np.zeros(3), np.zeros(3), z, z, z, z, z, None)
            for a, b, c, t in zip(d["dR"], d["dv"], d["dp"], d["dt"])]
