"""Why R3 of likelihood.py fails on V2_03 (ATE 1.65 m at a = 13.24). Suspected: its image tracks, not the IMU noise.
Written before running: with the real IMU, the same tracks, gaps and stereo flags and a = 13.24, but ideal pixels (1 px white,
`syn1` of swap.py), the ATE is below 0.15 m and the velocity NEES between 1.5 and 6. If not, the tracks are not the cause.
Control: `real`, the measured pixels with the same start at the ground truth, must stay bad (ATE above 1 m). `synmad` drops the tracks whose worst residual against the
ground truth is 2 px or more: a diagnosis with the answer in hand, never a filter setting."""
from swap import *


def one(q):
    if q[0] == "stats":
        return stats(q[1])
    kind, seq = q
    tr, _, cam = build(seq, kind)
    tg, Tg, raw = datasets.euroc_groundtruth(seq)
    k = np.argmin(np.abs(tg - tr[0][0]))
    x0 = vio.State(Tg[k, :3, :3], Tg[k, :3, 3], raw[k, 8:11], raw[k, 11:14], raw[k, 14:17])
    ts, xs, Ps, _, nis = run(tr, cam, x0, np.diag(SIG_EU ** 2), datasets.euroc_imu(seq), vio.Noise()._replace(a=13.237 * vio.Noise().a))
    o = score(seq, ts, xs, Ps, nis)
    return dict(kind=kind, seq=seq, ate=o["ate_se3"], nees=o["nees_se3"], speed=o["nees_speed"], gated=o["gated"], points=int(np.median([len(f[1]) for f in tr])))


if __name__ == "__main__":
    J = [(k, "V2_03_difficult") for k in ("real", "syn1", "synmad", "stats")] + [("syn1", "V2_02_medium"), ("real", "V2_02_medium"), ("stats", "V2_02_medium")]
    with get_context("fork").Pool(7) as P:
        for o in P.imap(one, J, chunksize=1):
            print(json.dumps(o), flush=True)
