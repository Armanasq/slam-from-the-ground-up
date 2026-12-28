"""Every name on docs/where-to-look.md exists, and the page's one-line recipe for a covariance is right."""
import importlib
import re
from pathlib import Path

import numpy as np
from slamfoundry import graph, opt
from slamfoundry.factors import Noise

PAGE = (Path(__file__).resolve().parents[1] / "docs/where-to-look.md").read_text()


def test_every_name_exists():
    names = set(re.findall(r"`(?:slamfoundry\.)?([a-z_]+(?:\.[a-z_]+)*?)\.([A-Za-z_]\w*)\b", PAGE)) - {("cv2", "remap"), ("graph", "col"), ("core", "lie")}
    names = {(m, n) for m, n in names if m not in "ab"}            # a and b stand for the reader's two trajectories
    assert len(names) > 40
    missing = [f"{m}.{n}" for m, n in names if not hasattr(importlib.import_module(f"slamfoundry.{m}"), n)]
    assert not missing


def test_the_covariance_of_a_pose_by_its_own_number():
    """A chain of three poses with 0.1 m per step from a held pose 0: the variances add, 0.01 and 0.02 m^2."""
    n, Z = Noise.sigmas([0.1, 0.1, 0.01]), np.eye(3)
    g = graph.PoseGraph(graph.SE2, 3, [(0, 1, Z, n), (1, 2, Z, n)], fixed=[0])
    X = np.tile(np.eye(3), (3, 1, 1))
    assert np.allclose([opt.marginal_cov(opt.hessian(g, X), [g.col[k]], 3)[0][0, 0] for k in (1, 2)], [0.01, 0.02])


def test_the_table_of_error_states_says_what_the_code_does():
    """Order and side are read from the page. A unit step on each coordinate, pushed through the function that applies it, must move the
    part of the state that the page names, and the rotation from the side it names."""
    from slamfoundry import lie, lio, registration, vio
    R, p, z = lie.exp_so3([0.3, -0.5, 0.8]), np.array([1.0, 2.0, 3.0]), np.zeros(3)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p

    def window(d):
        w = vio.Window(vio.default_cam())
        w.X = [vio.State(R, p, z, z, z)]
        return w._retract(d, [], [])[0][0]

    def filter_(d):
        f = vio.Filter(vio.State(R, p, z, z, z), np.eye(15))
        f._correct(d)
        return f.state()
    pose = lambda T: (T[:3, :3], T[:3, 3])
    apply = {"graph.PoseGraph": lambda d: pose(graph.PoseGraph(lie.SE3, 1, [(0, 0, np.eye(4), np.eye(6))]).retract(T[None], d)[0]),
             "registration.register": lambda d: pose(registration.apply_update(d, T)),
             "vio.Window": window, "vio.Filter": filter_, "lio.LIO": lambda d: lio.boxplus((R, p, z, z, z), d)}
    part = {"rho": 1, "p": 1, "v": 2, "b_g": 3, "b_a": 4}
    for name, move in apply.items():
        row, = [r.split("|") for r in PAGE.splitlines() if r.startswith("| `") and f"`{name}`" in r and re.search(r"\((rho|phi|theta), ", r)]
        order, side = row[2].strip(" ()").split(", "), row[3].strip()
        for k, what in enumerate(order):
            e = np.array([0.01, -0.02, 0.03])
            d = np.zeros(3 * len(order))
            d[3 * k:3 * k + 3] = e
            new = move(d)
            if what in ("theta", "phi"):
                assert np.allclose(new[0], {"right": R @ lie.exp_so3(e), "left": lie.exp_so3(e) @ R}[side], atol=1e-15), (name, side)
            else:
                old = (R, p, z, z, z)[part[what]]
                assert np.allclose(new[part[what]] - old, R @ e if "pose" in row[4] else e, atol=1e-15), (name, what)
                assert np.array_equal(new[0], R)
