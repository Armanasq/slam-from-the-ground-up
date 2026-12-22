"""Smoke test. PASS: (1) FilterX without calibration states equals vio.run_msckf on the first 30 s of V2_01 to 1e-6 m;
(2) on full V2_01 its ATE is chapter 20's published 174.0 mm and its velocity NEES chapter 32's 139.27 (1 %);
(3) in simulation an injected camera-to-IMU rotation error of about 5 mrad is recovered within 3 sigma, sigma < 2 mrad."""
from multiprocessing import get_context
from diag import *


def j1(_):
    fe = frontend("V2_01_easy"); imu = datasets.euroc_imu("V2_01_easy"); cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    x0 = init(fe, imu); P0 = np.diag(SIG_EU ** 2); tr = fe["tracks"][:300]
    a = vio.run_msckf(tr, cam, x0, P0, imu, fej=True)[1]; b = run(tr, cam, x0, P0, imu)[1]
    return max(np.abs(p.p - q.p).max() for p, q in zip(a, b))


def j2(_):
    return euroc("V2_01_easy", "base")


def j3(_):
    sim = vio.simulate(20.0, seed=900); T = sim.cam.T_BC.copy(); d = np.array([4e-3, -3e-3, 2e-3])
    T[:3, :3] = T[:3, :3] @ exp_so3(d).T                       # the filter is told a rotation off by Exp(-d)
    sd = np.zeros(NC); sd[:3] = 5e-3
    P0 = np.diag(np.r_[np.full(6, 1e-3), np.full(3, 1e-2), np.full(3, 1e-3), np.full(3, 1e-2)] ** 2)
    r = run([(k * sim.dt, i, z) for k, i, z in sim.frames], sim.cam._replace(T_BC=T), vio.sim_state(sim, 0), P0,
            (sim.t, sim.gyro, sim.acc), cal_sd=sd)
    return d, r[3][-1][:3], np.sqrt(np.diag(r[2][-1])[15:18])


if __name__ == "__main__":
    print(vio.__file__); frontend("V2_01_easy")
    with get_context("fork").Pool(3) as P:
        r = [P.apply_async(j, (0,)) for j in (j1, j2, j3)]
        d1 = r[0].get(); d, est, sd = r[2].get(); s = r[1].get()
    print(f"(1) max |dp| {d1:.1e} m", "PASS" if d1 < 1e-6 else "FAIL")
    print(f"(2) {s}", "PASS" if abs(s["ate_se3"] - 174.0) < 0.15 and abs(s["nees_ch32"] / 139.27 - 1) < 0.01 else "FAIL")
    print("(3) true", d, "est", est, "sd", sd, "PASS" if (np.abs(est - d) < 3 * sd).all() and (sd < 2e-3).all() else "FAIL")
