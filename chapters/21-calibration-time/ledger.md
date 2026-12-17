# Chapter 21 ledger

## Smoke run 1 (2026-12-18, V2_01 first 600 frames, 20 simulations): FAIL on C1, M2, S2 (t_d), V2

Criteria were written in validate.py before this run and were not changed afterwards. Work stopped after the smoke
until each failure had a test that found its cause.

C1. t_d = 2.41 ms (sd 0.07 ms) against |t_d| <= 2 ms. Test: the same solve with the IMU stamps moved back by half a
sample (2.5 ms) gives -0.09 ms; with the ground-truth orientations in place of the camera rotations, 3.06 ms becomes
0.56 ms under the same change. Cause: slamkit.calib integrates the gyro with a zero-order hold, each sample applied
over the interval that follows it. If a sample is the rate at its own stamp, the hold delays the integrated rotation by
half a sample, and the estimator puts that 2.5 ms into t_d. The rotation estimate does not move (0.2617 deg either
way). The integration scheme was kept, because it is the one slamkit.imu and slamkit.preint use and the simulations
are built on; the shifted solve is recorded as the post hoc value c1_mid_td_ms. Status: cause found, open (owner
decides whether the library's convention or the check's expectation is the one to change).

M2. A 10 ms offset raised the window's ATE from 26.2 to 45.0 mm, against a predicted change below the 9.3 mm floor.
The prediction assumed the estimate would only lag by v t_d. Tests: (a) scored at the instants the images were taken,
the ATE is 45.6 mm, so the lag is not the cause; (b) the window on shifted stamps started from the unshifted
initialisation gives 45.0 mm, and the shifted initialisation followed by the window on correct stamps gives 26.2 mm,
so the window, not the initialisation, carries the damage; (c) a 0.01 deg extrinsic perturbation leaves 26.2 mm, so
the window is not chaotic and the change belongs to the offset; (d) -10 ms gives 32.5 mm. If the window adds an error
proportional to the effective offset in quadrature, and the effective offset already includes the 2.5 ms of C1
(slamkit.preint uses the same zero-order hold), then +10 ms and -10 ms are 12.5 and 7.5 ms effective; a single
coefficient fitted to +10 ms predicts 33.6 mm for -10 ms, against 32.5 measured. The dose response over 5, 10, 20 and
40 ms is 34.4, 45.0, 65.6 and 127.6 mm. Cause found at the level of the check: the prediction left out the
conflict between the IMU factors and the vision inside the window. Which residual carries that conflict was not
separated. Status: open.

S2 (t_d). Mean NEES 2.85 against the band 0.37 to 2.00; R_BC passes (2.36 of 3). Tests on 60 runs: the estimates are
unbiased (mean error -0.007 ms) and the residual sigma matches the white-noise prediction (5.38e-5 against 5.37e-5
rad), but the spread is 1.59 times the reported sd; without the Huber weight 1.62; at a tenth of the gyro noise 0.92.
Cause: the excess grows faster than the noise, which points at the gyro samples read at the interval ends by the t_d
Jacobian (eq-td-rot-jac uses the measured rate there): an errors-in-variables effect that vanishes at low noise. The
reported t_d sd is therefore about 1.6 times too small at EuRoC's gyro noise on this simulation. Post hoc values
s2_sd_ratio and s2_sd_ratio_low. Status: cause found, open.

V2. The Vicon marker rotation is 1.14 deg from the ground truth's rotation, against 0.5 deg. Test: the solve on the
whole flight gives 0.49 deg; on the smoke's 30 s the weakest direction's sd is 0.49 deg, as large as the bound. Cause:
the smoke's 30 s cannot resolve the check (Vicon rotation noise of 3 mrad per 0.1 s against 0.26 mrad for the
camera). The full run decides. Status: cause found; the full run's outcome is below.

Cost: smoke run 3 min; diagnosis 4 min of runs (one script, 12 processes) and about 30 minutes of reading. Earliest
detection: all four at smoke run 1.

## Full run (2026-12-18, all of V2_01): FAIL on C1, M2, S2 (t_d); V2 passes at its bound

C1. t_d = 2.52 ms (sd 0.04 ms); with the IMU stamps moved back half a sample, 0.02 ms (c1_mid_td_ms). Same cause as
the smoke entry. Open.

M2. ATE 42.4 -> 62.3 mm at 10 ms (change +19.9 against the 9.3 mm floor). At the true capture times 63.1 mm; from the
unshifted initialisation 62.3 mm; at -10 ms 61.7 mm. The smoke's asymmetry between +10 and -10 ms (45.0 against
32.5 mm), and with it the smoke entry's quadrature-with-2.5-ms account, does not hold on the whole flight: the full
run is symmetric within 0.6 mm. That account is withdrawn. What stands: neither the lag nor the initialisation; the
window's own IMU-vision conflict. Open.

S2. Same values (simulations do not depend on the smoke flag): spread 1.66 times the reported sd at EuRoC's gyro noise,
1.01 at a tenth. Open.

V2. 0.500 deg against <= 0.5 deg on the whole flight: it passes at the third decimal. The smoke entry's cause (30 s
cannot resolve the bound) is consistent with this. Recorded as a pass at the bound; a reader should not read it as a
margin.

Finding without a check (a meaningless number in the output). o2_rot_ratio came out -0.4, impossible for an
information matrix. Test: with a constant rate, all three eigenvalues of the R_BC marginal information are at
rounding level (1e-16), and so are their ratio's numerator and denominator. Cause: under a constant rate the gyro
bias absorbs any change of R_BC, so the whole rotation is unobservable, not one direction. The ratio is 0/0. Post
hoc value o2_rot_max_rel (largest eigenvalue against O3's) replaces it in the text. O2's check, on t_d only, is
unaffected.

Cost: two full runs (8 min each, one killed by a pkill that matched its own shell) and one more for the post hoc value.
