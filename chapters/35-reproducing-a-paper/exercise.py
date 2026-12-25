"""Chapter 35, the reader's lab: score one ORB-SLAM3 run with your own reading of the paper's protocol.

data/orbslam3_si_V2_02.txt is the median stereo-inertial run on EuRoC V2_02 from the chapter's lab, exactly as
ORB-SLAM3's SaveTrajectoryEuRoC wrote it. Fill in the three functions from your reading of the protocol (the paper,
pdf p. 11 and p. 12, and the code that wrote the file), then run
    python chapters/35-reproducing-a-paper/exercise.py
Your numbers are printed beside the book's. With --reference the slamfoundry functions are used; that run must print
"all agree", which is how we know this harness is right.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import datasets, pose, repro
from slamfoundry import eval as ev

REFERENCE = "--reference" in sys.argv
RUN = Path(__file__).resolve().parent / "data" / "orbslam3_si_V2_02.txt"


def read_run(path):
    """Return t in seconds (N,) and poses T (N, 4, 4) from the file.
    Protocol item 'data': what unit is the first column in, and in which order are the four quaternion numbers?"""
    if REFERENCE:
        return repro.read_orbslam3_euroc(path)
    raise NotImplementedError("protocol-data: read System::SaveTrajectoryEuRoC in src/System.cc; "
                              "slamfoundry.pose.quat_to_R wants (w, x, y, z)")


def pair(t_gt, t_est):
    """Index arrays (i_gt, i_est) of matched samples.
    Protocol item 'metric': the paper does not give a maximum time difference. Pick one from the two sampling
    rates (camera 20 Hz, ground truth 200 Hz) and say why it cannot change the result here."""
    if REFERENCE:
        return ev.associate(t_gt, t_est, max_dt=0.01)
    raise NotImplementedError("protocol-metric: slamfoundry.eval.associate(t_gt, t_est, max_dt)")


def ate_as_published(T_gt, T_est):
    """ATE RMSE (m) of paired poses, aligned the way the paper says it aligned stereo-inertial runs, and the scale
    c of a Sim(3) fit (for the paper's scale error |1 - c|).
    Protocol item 'alignment': pdf p. 11 names it. Which of 'se3', 'yaw', 'sim3' is it?"""
    if REFERENCE:
        A, _ = ev.align(T_gt, T_est, "se3")
        return ev.ate(T_gt, A)[1], ev.umeyama(T_est[:, :3, 3], T_gt[:, :3, 3])[0]
    raise NotImplementedError("protocol-alignment: slamfoundry.eval.align(T_gt, T_est, mode), then slamfoundry.eval.ate")


if __name__ == "__main__":
    t_gt, T_gt, _ = datasets.euroc_groundtruth("V2_02_medium")
    t_est, T_est = read_run(RUN)
    i, j = pair(t_gt, t_est)
    ate, c = ate_as_published(T_gt[i], T_est[j])
    A, _ = ev.align(T_gt[i], T_est[j], "yaw")
    ate_yaw = ev.ate(T_gt[i], A)[1]       # for comparison: the 4-DoF alignment chapter 02 recommends
    A, _ = ev.align(T_gt[i], T_est[j], "se3")
    rot = np.median([np.degrees(pose.rotation_angle(a.T @ b)) for a, b in zip(T_gt[i, :3, :3], A[:, :3, :3])])
    print(f"{len(t_est)} poses in the file, {len(i)} paired; ATE {1000 * ate:.1f} mm; scale error {100 * abs(1 - c):.2f} %\n")
    ok = compare([("ex_pairs", len(i), 0, 0),
                  ("ex_ate_se3_m", f"{ate:.6f}", 1e-3, 1e-6),
                  ("ex_ate_yaw_m", f"{ate_yaw:.6f}", 1e-3, 1e-6),
                  ("ex_scale", f"{c:.6f}", 0, 1e-5),
                  ("ex_rot_median_deg", f"{rot:.3f}", 0, 2e-3)], __file__)
    sys.exit(0 if ok else 1)
