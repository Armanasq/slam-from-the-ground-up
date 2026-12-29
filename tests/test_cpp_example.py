"""examples/cpp: the headers of slamfoundry/_native/core built by CMake alone give the numbers of the kernels in Python, bit for
bit. The clouds are three planes and a known motion, so the pose has an answer of its own, and register() is a second one."""
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from slamfoundry import _native, lie, preint, registration as rg

SOURCE = Path(__file__).resolve().parents[1] / "examples" / "cpp"
pytestmark = pytest.mark.skipif(not SOURCE.is_dir() or not shutil.which("cmake") or not (shutil.which("g++") or shutil.which("clang++"))
                                or not all(map(_native.load, ("tree", "registration", "preint"))), reason="needs examples/cpp, cmake, a C++ compiler and the kernels")
DT, SIG = 0.005, ((1.7e-4, 2.0e-3), (1.9e-5, 3.0e-3))


def run(*command):
    r = subprocess.run([str(c) for c in command], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


def build(at):
    said = run("cmake", "-S", SOURCE, "-B", at, "-DCMAKE_CXX_FLAGS=-Wall -Wextra") + run("cmake", "--build", at)
    assert "warning" not in said.lower(), said
    return at / "align_and_integrate"


def example(program, at, target, source, imu):
    for name, a in (("target", target), ("source", source), ("imu", imu)):
        np.savetxt(at / f"{name}.txt", a, fmt="%.17g")                  # 17 digits bring back the same double
    out = run(program, at / "target.txt", at / "source.txt", at / "imu.txt", DT)
    return {line.split()[0]: np.array(line.split()[1:], float) for line in out.splitlines()}


def by_python(target, source, imu):
    """The same steps with the kernels of the library, in the order of operations of the example."""
    src, tgt = rg.Cloud(source), rg.Cloud(target)
    tree = tgt.tree.twin()

    def moved(R, t):
        return source[:, :1] * R[:, 0] + source[:, 1:2] * R[:, 1] + source[:, 2:] * R[:, 2] + t

    R, t = np.eye(3), np.zeros(3)
    for it in range(1, 61):
        normal, diff, jac, n = tree.pairs(moved(R, np.zeros(3)), t, tgt.N, 2.0)
        J, u, d = jac[:n], normal[:n], diff[:n]
        r = u[:, 0] * d[:, 0] + u[:, 1] * d[:, 1] + u[:, 2] * d[:, 2]
        H = np.cumsum(J[:, :, None] * J[:, None, :], 0)[-1].tolist()        # cumsum adds row after row
        g = np.cumsum(J * r[:, None], 0)[-1].tolist()
        L, x = [[0.0] * 6 for _ in range(6)], [0.0] * 6
        for i in range(6):
            for j in range(i + 1):
                s = H[i][j]
                for k in range(j):
                    s -= L[i][k] * L[j][k]
                L[i][j] = s / L[j][j] if i > j else math.sqrt(s)
        for i in range(6):
            s = g[i]
            for k in range(i):
                s -= L[i][k] * x[k]
            x[i] = s / L[i][i]
        for i in range(5, -1, -1):
            s = x[i]
            for k in range(i + 1, 6):
                s -= L[k][i] * x[k]
            x[i] = s / L[i][i]
        x = [-a for a in x]
        w = x[3:]
        th = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
        A, B = (math.sin(th) / th, (1 - math.cos(th)) / (th * th)) if th > 1e-8 else (1.0, 0.5)
        K = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]
        E = [[(i == j) + A * K[i][j] + B * (K[i][0] * K[0][j] + K[i][1] * K[1][j] + K[i][2] * K[2][j]) for j in range(3)] for i in range(3)]
        R, t = (np.array([[E[i][0] * float(R[0, j]) + E[i][1] * float(R[1, j]) + E[i][2] * float(R[2, j]) for j in range(3)] for i in range(3)]),
                np.array([E[i][0] * float(t[0]) + E[i][1] * float(t[1]) + E[i][2] * float(t[2]) + x[i] for i in range(3)]))
        if math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) < 1e-6 and th < 1e-6:
            break
    scan = moved(R, t)
    j = tree.query(scan, 1, 2.0)[1]
    i = np.nonzero(j < len(target))[0]
    H, g = _native.load("registration").gicp(scan, src.C, R, target, tgt.C, i, j[i])
    p = preint.preintegrate(imu[:, :3], imu[:, 3:], DT, np.zeros(3), np.zeros(3), *SIG)
    want = {"iterations_pairs": [it, n], "R": R, "t": t, "gicp_H": H, "gicp_g": g}
    want.update((name, getattr(p, name)) for name in ("dR", "dv", "dp", "dR_dbg", "dv_dbg", "dv_dba", "dp_dbg", "dp_dba", "cov"))
    return {name: np.ravel(np.asarray(a, float)) for name, a in want.items()}, src, tgt


def test_the_example_gives_the_numbers_of_python(tmp_path):
    rng = np.random.default_rng(5)
    target = np.r_[np.c_[rng.uniform(-10, 10, (1500, 2)), rng.normal(0, .02, 1500)], np.c_[rng.uniform(-10, 10, 900), rng.normal(5, .02, 900), rng.uniform(0, 4, 900)],
                   np.c_[rng.normal(-8, .02, 900), rng.uniform(-10, 10, 900), rng.uniform(0, 4, 900)]]
    R, t = lie.exp_so3([0.01, -0.02, 0.03]), np.array([0.3, -0.2, 0.05])
    source = (target - t) @ R                                            # its points are those of the target: T is (R, t)
    imu = np.c_[rng.normal(0, 0.5, (201, 3)), rng.normal([0, 0, 9.8], 1.0, (201, 3))]
    got = example(build(tmp_path / "build"), tmp_path, target, source, imu)
    want, src, tgt = by_python(target, source, imu)
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].tobytes() == want[name].tobytes(), (name, np.abs(got[name] - want[name]).max())
    T = rg.register(src, tgt)[0]
    pose = np.c_[got["R"].reshape(3, 3), got["t"]]
    assert np.abs(pose - np.c_[R, t]).max() < 1e-6 and np.abs(pose - T[:3]).max() < 1e-12
