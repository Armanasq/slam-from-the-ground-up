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
