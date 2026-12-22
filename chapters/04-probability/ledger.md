# Ledger, chapter 04

## 2026-12-17 F1 (EKF linearised far from the truth turns overconfident): FAIL in the smoke run, open

- Criterion, written before the first run: tuning B started 120 deg from the truth with sigma0 = 120 deg; the first
  NEES below 9.35, and within 5 s a NEES above 100 while the smallest attitude sigma is below 12 deg.
- Result (smoke, first 30 s of V2_01): first recorded NEES 5.98, the largest in 5 s; smallest sigma then 29 deg.
  The filter did not become overconfident.
- Test that found the cause (a trace of error, sigma and NEES over the first 1000 updates, at two values of sigma_f):
  with tuning B's sigma_f = 5.2 m/s^2 the first update shrinks the tilt sigma only from 120 to 28 deg, and the error
  falls 120, 72, 45, 32, 17, 10 deg over the first 10 updates at the same pace as sigma, so NEES stays between 0.5 and
  6. With sigma_f = 0.5 m/s^2 the first update collapses sigma to 3 deg while the error is still 69 deg; NEES stays near
  400 to 500 and the error stalls at 22 deg for 5 s. The failure the check was written for needs an update that is
  very informative compared with the prior at a bad linearisation point; tuning B's measurement is too weak for that.
  My criterion paired the bad start with the wrong tuning.
- Also: `run_attitude` records each sample after its update, so "first NEES" is after one update, not the
  NEES of the starting state (which is 1.0 by construction). The check was not changed.
- What changed: nothing in F1. Post hoc checks PF1 and PF2 (labelled so in results.json) repeat F1 and F2 with
  sigma_f = 0.5 m/s^2 and the same thresholds.
- Open: F1 stays failed as written. The owner may waive it and accept PF1, or ask for a new criterion.
- Cost: about 15 minutes. Detectable before the run: yes, by computing the first update's sigma for tuning B's
  sigma_f by hand (120 deg prior against a 5.2 / 9.81 rad measurement gives about 28 deg).
- Correction, 2026-12-18: the hand estimate in "Cost" used the smoke run's sigma_f (5.19 m/s^2, results.smoke.json
  sf_B). The same formula, sqrt(sigma_f^2 + 0.2^2) / 9.81 rad against a 120 deg prior, gives 29.4 deg for 5.19, not
  "about 28"; with the full run's sigma_f of 3.79 m/s^2 (results.json sf_B) it gives 21.8 deg, the value the chapter
  prints. Either way the update is too weak to collapse sigma, so the cause and the status of F1 are unchanged. The
  smoke run itself recorded 29 deg after one update (results.smoke.json f1_smin_after1), 1 deg from the trace's 28 deg
  in "Test that found the cause"; that line is left as written.

## 2026-12-20 F1: retired by the owner, replaced by F1r (PASS)

- Ruling (owner, 2026-12-20, decisions.json): F1 retired; it paired the bad start with tuning B's weak measurement,
  whose first update leaves the tilt sigma at 21.8 deg, so P never collapsed.
- F1r, written into validate.py before it ran: EuRoC V2_02 and V2_03 (not used by this chapter before), first 20 s,
  start 120 deg off about the world y axis, sigma_f = 0.5 m/s^2. Hand value first: (1/sigma0^2 + 9.81^2 /
  (0.5^2 + 0.2^2))^-1/2 = 3.144 deg < 12 deg. Pass if the filter's sigma after one update equals it to 1e-6 relative
  and within 5 s a sample has NEES > 100 with sigma < 12 deg, on both sequences.
- Result, full run: sigma after one update 3.1442 deg on both (hand 3.1442); max NEES in 5 s 1697 (V2_02) and 532
  (V2_03); 1001 qualifying samples each. PASS. Smoke (E cut to 30 s; F1r unchanged): 1694 and 531, PASS.

## 2026-12-22 review: two statements corrected, one alternative cause excluded (no code or result changed)

- The hand NEES example tested the sum of five consecutive NEES values of one run against chi-square with 10 degrees
  of freedom. They are not independent. 4,000 runs of `linear_chain(5, seed)` with the correct filter: mean 10.12,
  variance 63.9 (20 if independent), 76 % inside [3.247, 20.48], 95 % of the sums in [1.50, 31.5].
- The V2_01 score's reference is not independent of the filter: `state_groundtruth_estimate0` is a batch solution over
  Vicon and the same IMU. Stated in the text.
- Alternative cause for the bad-start failure: the reset Jacobian taken as the identity. Test: the same filter with
  P <- G P G^T, G = J_r(dtheta), 120 deg start, sigma_f = 0.5, gyro noise 0.03 rad/s. NEES at 3 s with and without:
  V2_01 467 and 467, V2_02 803 and 770, V2_03 479 and 479; tilt error 21 to 27 deg in all six. Excluded.
