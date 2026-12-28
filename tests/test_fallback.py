"""What the README promises: without a compiled kernel and without Numba, slamfoundry still runs and gives the right answer.
Each test starts a new Python, in which `import numba` raises, as on a machine that does not have it."""
import os
import subprocess
import sys
from pathlib import Path

import slamfoundry

NO_NUMBA = "import sys; sys.modules['numba'] = None\n"        # import numba now raises ModuleNotFoundError


def run(code):
    env = {**os.environ, "SLAMFOUNDRY_NATIVE": "0", "PYTHONPATH": str(Path(slamfoundry.__file__).parents[1])}
    r = subprocess.run([sys.executable, "-c", NO_NUMBA + code], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_lidar_odometry_runs_without_kernels_and_numba():
    run("""
import numpy as np
from slamfoundry import lio
rng = np.random.default_rng(0)
walls = []
for axis, at in ((0, 8.0), (0, -6.0), (1, 7.0), (2, -1.7)):
    q = rng.uniform(-10, 10, (4000, 3)); q[:, axis] = at; walls.append(q)
P = np.vstack(walls)
od = lio.Odometry()
od.step(P)
T = od.step(P + [0.1, 0, 0])                       # the same room 0.1 m further in x: the sensor went 0.1 m back
assert np.abs(T[:3, 3] - [-0.1, 0, 0]).max() < 0.01 and np.abs(T[:3, :3] - np.eye(3)).max() < 1e-3, T
""")


def test_a_loop_for_numba_runs_as_python_and_warns_once():
    out = run("""
import warnings
from slamfoundry.core._lazy import njit
@njit(cache=True)
def double(x):
    return 2 * x
@njit(cache=True)
def quadruple(x):
    return double(double(x))
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    print(quadruple(1.5), quadruple(2), double(3))
print(len(seen), seen[0].category.__name__, seen[0].message)
""")
    values, warning = out.splitlines()
    assert values == "6.0 8 6" and warning.startswith("1 RuntimeWarning Numba cannot be imported") and "s per scan" in warning
