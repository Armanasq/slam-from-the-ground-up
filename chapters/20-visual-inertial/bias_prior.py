"""Does the prior on the accelerometer bias decide whether the window survives? The first 600 frames of V2_01 (30 s), as in the first
smoke run, with the prior's sigma from the lab's 0.05 to 0.5 m/s^2. Usage: python chapters/20-visual-inertial/bias_prior.py

The ledger's entry L1/M3 said yes: 2323 m of error with 0.1. The version of the window that did this was never committed. The first
committed one (c93d7a7), replayed on 2026-12-25 with its own start, gives 26 to 27 mm for 0.05, 0.1 and 0.2. This script measures the current one.
Known answer: sigma 0.05 has to give the ATE that validate.py --smoke reports for the same frames."""
import multiprocessing as mp
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cv2
import numpy as np
from _common import diagnostic
from slamfoundry import datasets, features as ft, repro, vio, vo
from slamfoundry.pose import inv_T

SEQ, NF, N_INIT, SIGMAS = "V2_01_easy", 600, 21, (0.05, 0.1, 0.2, 0.5)
src = (HERE / "validate.py").read_text()                            # the lab's own reader, front end and start
for name in ("euroc_load", "job_frontend", "init_from_vision"):
    a = src.index(f"def {name}(")
    exec(compile(src[a:src.index("\n\n\n", a)], name, "exec"))
assert re.search(r"^N_INIT = 21\b", src, re.M)


def ate(job):
    sd, fe = job
    imu = datasets.euroc_imu(SEQ)
    ts, xs = vio.run_window(fe["tracks"], vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0), init_from_vision(fe, imu)["x0"], imu=imu,
                            prior_sig=[0.01] * 3 + [1e-3] * 3 + [0.05] * 3 + [5e-3] * 3 + [sd] * 3)
    T = np.tile(np.eye(4), (len(xs), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = [x.R for x in xs], [x.p for x in xs]
    tg, Tg, _ = datasets.euroc_groundtruth(SEQ)
    return 1000 * repro.score(tg, Tg, ts, T)["ate"]


if __name__ == "__main__":
    fe = job_frontend(SEQ)
    with mp.get_context("fork").Pool(len(SIGMAS)) as pool:
        r = pool.map(ate, [(s, fe) for s in SIGMAS])
    print({s: f"{e:.1f} mm" for s, e in zip(SIGMAS, r)})
    diagnostic(__file__, {f"bp_{str(s).replace('.', 'p')}_mm": f"{e:.1f}" for s, e in zip(SIGMAS, r)})
