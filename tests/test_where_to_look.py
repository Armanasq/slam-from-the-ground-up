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
