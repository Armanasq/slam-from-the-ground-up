"""Effect of the accelerometer density x10 on chapter 20's sliding window (known answer: base reproduces results.json)."""
from multiprocessing import get_context
from diag import *


def f(a):
    seq, k = a; fe = frontend(seq); imu = datasets.euroc_imu(seq); n = vio.Noise()
    ts, xs = vio.run_window(fe["tracks"], vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0), init(fe, imu), imu=imu, prior_sig=SIG_EU, noise=n._replace(a=k * n.a))
    T = np.tile(np.eye(4), (len(xs), 1, 1)); T[:, :3, :3] = [x.R for x in xs]; T[:, :3, 3] = [x.p for x in xs]
    tg, Tg, _ = datasets.euroc_groundtruth(seq)
    return seq, k, round(1e3 * repro.score(tg, Tg, ts, T, "se3", 0.01)["ate"], 1)


if __name__ == "__main__":
    with get_context("fork").Pool(2) as P:
        for r in P.imap_unordered(f, [("V2_01_easy", 1), ("V2_01_easy", 10), ("V2_02_medium", 10)]):
            print(*r, flush=True)
