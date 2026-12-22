# Ledger, chapter 00

## 2026-12-17 chapter 00, C2 drift check: smoke FAIL, closed

- Criterion: RMS position error after k frames within +-10 % of sqrt(3k) sigma_t, sized for 200 Monte Carlo runs.
- Smoke result: ratio 1.155 with 20 runs.
- Cause, found by a test: 4,000 runs over the same 200 frames give 1.0086, so the model and the code are right; the
  RMS of 20 runs has a 9.1 % relative standard deviation, which the +-10 % bound cannot hold. My smoke mode cut the
  number of runs, which is part of the criterion's own statistic, not only the amount of data.
- Change: smoke mode keeps 200 runs and cuts frames only. The bound was not moved. Smoke then passed (1.042), and the
  full run passed (0.958).
- Cost: about 10 minutes. Detectable before the run: yes, from the stated sample size.

## 2026-12-22 review: two text errors corrected (no code or result changed)

- The heading-noise slope over frames 2 to 30 was explained by the car's acceleration. The exact discrete sum
  (k-1)k(2k-1)/6 at constant speed, fitted over the same frames, already has slope 1.623; with the true positions it
  is 1.637; over frames 100 to 400 it is 1.504. The excess over 3/2 is the small k, not the speed.
- |e_k|^2 / sigma_t^2 was called chi-square with three degrees of freedom; the variable is |e_k|^2 / (k sigma_t^2).
  The 9.1 % and 2.9 % spreads do not depend on it and stand.
