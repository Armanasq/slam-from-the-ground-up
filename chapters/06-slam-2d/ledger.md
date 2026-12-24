# Ledger, chapter 06

The first smoke run (2026-12-17, 35 s, levels 0.1, 0.4, 1.6 deg per step, spacings 2.0, 0.7, 0.35 m, every Monte
Carlo at its full count) failed J1b, E1b, E1d, G1, Q1a, A1a, A1b, A1c and X1. No warnings. Work stopped until a test
found each cause. The tests are in the scratch folder `ch06-tests` (t_a1.py, t_a1b.py, t_rest.py, t_more.py, t_x2.py);
their findings are copied here. Every check stays as written; the post hoc checks named below were written before
they were run, and those that test a pattern seen in the smoke use fresh seeds.

## 2026-12-20 decision and the replacement checks

- Decision (decisions.json): J1b, E1b, G1, Q1a, A1a, A1b, A1c, X1 and X2 are retired, each replaced by a check named
  with an r and registered after the ruling, written in the docstring before its first run, on seeds no earlier run
  used. E1d stays open: its wrong minimum is a true local minimum of the cost from that start (entry below), a limit
  of starting LM from dead reckoning.
- Smoke run (2026-12-20, 9.5 min on a machine shared with other jobs, load about 270): J1br, G1r, A1ar, A1cr, A1br,
  X1r and X2r passed; E1br and Q1ar failed. No warnings. Every old check had the same outcome as in its earlier smoke
  run (Q1a, a wall-clock slope, measured 3.40 this time).
- E1br (smoke FAIL): the EKF was above the band (7.02) as required, but the ideal EKF, the control, was 3.86, above
  the band's 3.72. Test (scratch `e1br_test.py`, ideal EKF only, 1.6 deg per step, pose k_c + 2): on 500 further
  seeds (5600 to 6099) the ideal EKF's mean NEES is 3.68, not 3; its per-run values have a heavy tail (up to 14.7 in
  the 50 runs of E1br), so the standard deviation of a 50-run mean is 0.57 against the 0.35 the chi-square band
  assumes, and 4 of 10 disjoint 50-run means lie above 3.72. The control is not consistent at the closure, where the
  update's mean is still evaluated at the estimate; the condition "ideal inside the band" fails about 40 % of the
  time whatever the EKF does. The full run uses the same seeds at the same level, so E1br will fail there; it is not
  changed and stays open. E1e passed on seeds 5000 + r by the same chance.
- Q1ar (smoke FAIL): the update's slope was 1.927, inside [1.901, 2.099], but the control that must pass, np.outer,
  gave 1.773. Test (scratch `q1r_test.py`): tracemalloc counts np.outer's array exactly (8 N^2 bytes) plus a constant
  132,288 bytes at every size (a fixed internal buffer of numpy), and a plain vector exactly 8 N plus 200 bytes. The
  counter is right; the derivation in the docstring left out a constant term c, which at N = 203 is 40 % of the
  array and flattens the slope. At the full run's sizes (N = 803 to 3203) the same constant is 2.6 % at the smallest
  size and the expected np.outer slope is 1.979, inside [1.975, 2.025]. The check is not changed; the full run decides.
- Full run (2026-12-20, 14 min under a load of about 270 from other jobs, no warnings): every old check gave its
  earlier result except Q1a, which passed this time (slope 2.26, inside [1.7, 2.3]; it had failed at 2.30). Because
  Q1a passes in results.json, the decision on it cannot be recorded (collect_results.py refuses a ruling on a
  passing check); Q1ar stands beside it as the operation count Q1a should have been, and Q1a's pass says only that
  the load allowed it this time. New checks: J1br, G1r, Q1ar (slope 1.994; np.outer 1.983, vector 0.983), A1ar,
  A1cr, A1br, X1r and X2r passed; E1br failed (EKF 7.02, ideal 3.86, as in the smoke, same seeds) and stays open.
- Still open: E1d (a true local minimum from dead reckoning, no ruling) and E1br (its control is not consistent at
  the closure, entry above).

## 2026-12-17 J1b: Julier and Uhlmann's "less than 6 %" is one run, not the median, open

- Criterion: median over 50 runs of the final heading variance over the initial, after 2000 updates, below 0.06
  (their printed value, pdf p. 5).
- Result: median 0.223.
- Test (t_rest.py): the spread over the 50 runs is wide: minimum 0.008, 10th percentile 0.097, median 0.223, 90th
  percentile 0.299; 5 of the 50 runs end below 0.06. After 20000 updates the median is 0.152, so the variance keeps
  falling. Their figure shows one realisation, which my criterion compared with a median. The ideal EKF (J1a) keeps
  the variance to machine precision, as their theorem says, and the EKF's heading NEES is 22.5 against a band to 1.43
  (J1c), so the spurious information is reproduced; its size in one run is not a property of the method.
- Cost: 10 minutes. Detectable before the run: yes, by asking what a single run's number is evidence of.

## 2026-12-17 E1b: in this world the EKF is back inside the band by the last pose, open

- Criterion: EKF mean final-pose NEES above the band [2.36, 3.72] at 1.6 deg per step.
- Result: 3.32 (smoke); 3.12 (full run).
- Test (t_more.py): the EKF's mean NEES over the run peaks just after the loop closes, 9.98 at pose 169, and is 6.97
  at pose 170, 5.18 at 180 and 2.70 at 190. The EKF's own heading sigma never exceeds 3.0 deg (median at the end
  1.2 deg, batch 1.2 deg): the robot sees landmarks at every pose, so the 22 deg that odometry alone would accumulate
  never builds up. A quarter lap of re-observation after the closure repairs what the closure did. The final pose,
  which I chose before knowing the curve, is the wrong time to look.
- Post hoc E1e, on 50 fresh runs: NEES at pose k_c + 2.
- Cost: 15 minutes. Detectable before the run: partly, by computing the heading sigma the landmarks allow.

## 2026-12-17 E1d and G1: one run of LM from dead reckoning ends in a wrong minimum, open

- Criteria: E1d batch NEES inside the band at every level; G1 LM from dead reckoning and from the truth reach the same
  cost in at least 49 of 50 runs, gradient below 1e-6.
- Result: at 1.6 deg the batch mean NEES is 53.5 (smoke) and 56.6 (full run); G1 49/50 at 1.6 deg, gradients up to
  7.5e-5 (smoke) and 6.6e-5 (full run).
- Test (t_rest.py): run 27 at 1.6 deg dominates the mean: its dead reckoning ends 55 deg off, LM from there stops at
  cost 7749 with the last pose 4.2 m and 52 deg off, while LM from the truth and from the EKF's estimate both reach cost
  686. Without that run the mean NEES is 3.0. For the gradient (t_more.py): 7 of 100 runs at 0.1 and 0.4 deg stop with
  a largest gradient entry above 1e-6 (worst 8.9e-6, with mu at 6e5); ten more Gauss-Newton steps take it to 5e-11
  and change the cost by 0, below its rounding (1.5e-13 on 673). The 1e-6 gradient part of G1 is tighter than the
  stopping accuracy of opt.solve, as in chapter 05's G1b.
- Post hoc G1b and E1f: LM from the EKF's estimate.
- Cost: 20 minutes. Detectable before the run: the wrong minimum yes, from the 22 deg of accumulated heading noise;
  the tolerance yes, from chapter 05's ledger.

## 2026-12-17 Q1a: memory hierarchy and machine load, not the algorithm, open

- Criterion: log-log slope of ekf_update time over the three largest sizes in [1.7, 2.3].
- Result: first smoke (n = 100, 200, 400) 2.54; an earlier full run (n = 400, 800, 1600) 1.98; the full run whose
  numbers the chapter shows 2.30, above 2.3 before rounding (load average about 25 on 32 cores from other jobs).
- Test 1 (t_more.py, smoke): timing P - K S K^T alone, the time per entry is 1.5 ns at n = 100 and 4.1 to 5.9 ns from
  n = 200 on (P is 1.3 MB at n = 200, past the L2 cache per core).
- Test 2 (t_q1.py, t_q1b.py, under the same load as the full run): ten repeats of the full run's timing give slopes
  2.60 to 2.92; per entry, ekf_update costs 3.7 ns at n = 400 and 6.3 ns at n = 1600, and a plain P.copy() costs
  0.23 to 0.26 ns from n = 200 to 800 and 1.49 ns at 1600, where P (82 MB) exceeds the 36 MB L3 cache. The update is
  memory bound, the largest size crosses the last-level cache, and on a shared machine the cost of that crossing
  depends on the other jobs. The check cannot isolate the O(n^2) growth on this machine; it is unchanged.
- Cost: 25 minutes. Detectable before the run: yes, by comparing the matrix sizes with the cache sizes.

## 2026-12-17 A1a and A1c: at 2 m the errors are first sightings, not swaps, open

- Criteria: NN's wrong-scan rate at 0.35 m exceeds its rate at 2.0 m by 0.2; both rates at most 0.05 at 2.0 m.
- Result: NN 0.515 at 2.0 m and 0.495 at 0.35 m; JCBB 0.115 at 2.0 m.
- Test (t_a1.py, 40 runs): at 2.0 m, 15 of the 16 wrong pairings are a landmark measured for the first time at the
  loop-closure pose and paired with its twin, already in the map; the right answer was "new". The twins of a site 2 m
  apart enter the 6 m range at different poses. At 0.35 m all 20 are swaps between twins. No other site's landmark is
  within 1.5 m of any landmark at either spacing. My criterion assumed every error would be a swap between two mapped
  landmarks; a gate cannot tell a new landmark from a mapped one inside it.
- Cost: 15 minutes. Detectable before the run: yes, by listing what a measurement inside the gate can be.

## 2026-12-17 A1b: one old site in view at the loop closure, open

- Criterion: where NN errs in at least 20 % of scans, JCBB errs in at most half as many.
- Result: 0.7 m NN 0.275, JCBB 0.280; 0.35 m NN 0.495, JCBB 0.380.
- Test (t_a1b.py, 200 trials each): the loop-closure pose measures exactly one old site in all 200 trials at 0.7 and
  0.35 m. The other measurements at that pose are of recently mapped landmarks, whose prediction errors move with the
  robot, so they carry no information about the loop's error; with one old site, joint compatibility has nothing to
  check one pairing against. Robot sigma there: 1.9 deg, 0.80 m.
- Post hoc A2: the loop first closed at the first pose with two old sites in view (old measurements in between
  withheld). Smoke: NN 0.740 and JCBB 0.045 at 0.7 m; 0.905 and 0.060 at 0.35 m.
- Cost: 15 minutes. Detectable before the run: yes, by counting the old sites in view at k_c.

## 2026-12-17 X1: the EKF recovers from one wrong pairing when the rest are right, open

- Criterion: one wrong pairing at the loop closure, everything else known: median fraction of landmarks outside
  their 99 % ellipse at least 0.25, and 0.2 above the clean runs.
- Result: median 0.00 for both (17 of 50 corrupted runs have some landmark outside).
- Test (t_more.py): the wrong update moves the robot by 1.09 m (median; its sigma before was 0.50 m), but the final
  pose differs from the clean run's by 0.039 m and the largest landmark difference is 0.099 m: the next quarter lap of
  correct measurements pulls the map back. 80 % of the injected pairings pass the individual gate, so nearest
  neighbour could have made them. The folklore that one wrong association ruins an EKF map holds when the error
  feeds later associations, not here.
- Post hoc X2: association in the loop.
- Cost: 10 minutes. Detectable before the run: no.

## 2026-12-17 X2 (post hoc, smoke): association in the loop duplicates the map, open

- Criterion, written before it ran: with NN in the loop at d = 0.7 m, median fraction of map slots outside the 99 %
  ellipse of their creating landmark at least 0.25 and 0.2 above known association.
- Result (smoke): known 0.00, NN 0.14, JCBB 0.14.
- Test (t_x2.py, 30 runs): both NN and JCBB in the loop make about 20 wrong pairings per run (median 20 and 19) and
  leave 74 and 75 map slots for 60 landmarks: 14 duplicates, created when a mapped landmark failed the gate. NN's
  first wrong pairing is at pose 74 (median), JCBB's at 155; JCBB never pairs a first sighting with a mapped
  landmark, NN does 6 times per run. The final position error is 0.29 m (NN) and 0.23 m (JCBB), at most 1.9 m. The
  map is damaged by duplicates and wrong merges, but most slots stay near the landmark that created them, which is
  what my metric measured.
- Cost: 15 minutes. Detectable before the run: partly.

## 2026-12-17 Full run

The full run (99 s, no warnings) failed J1b, E1b, E1d, G1, Q1a, A1a, A1b, A1c, X1 and X2, and passed T1, J1a, J1c,
E1a, E1c, E2, C1a to C1c, Q1b, Q1c, F1a, F1b and the post hoc E1e, G1b, E1f and A2. Q1a passed in an earlier full run
(1.98) and failed in this one (2.30, entry above). In the full run, E1b's NEES peaks at 11.5 at pose 169; E1d's wrong
minimum is a run whose dead reckoning ends 18 deg off (pose NEES 2707, the other runs 2.52), while another run with
74 deg of dead-reckoning heading error converges, so the heading error alone does not predict it. X2: 19 (NN) and 18
(JCBB) wrong pairings per run, 76 map slots for 60 landmarks with either. exercise.py --reference: all agree.

## 2026-12-22 chapter review: two statements corrected

1. "The EKF has marginalised every past pose, and that makes its covariance dense." Wrong cause. Test: one run of the
   30-landmark world at 0.4 deg per step (noise seed 1). Share of normalised entries above 1e-2: EKF covariance 99.2 %;
   inverse of the batch normal matrix with all 236 poses kept 98.5 %; the batch normal matrix itself 2.4 % non-zero.
   Marginalising the poses fills the information matrix: after it, 96 % of the entries exceed 1e-12, 58 % exceed 1e-6 and
   21 % exceed 1e-2. The text now separates the two.
2. "One [outlier] is not enough" was stated for least-squares maps in general and contradicts chapter 05, where one false
   loop closure bends the route. It holds here because correct measurements from the same poses outvote the wrong one.

## 2026-12-22 chapter review: the duplicates of X2 come from the gate, open

The chapter said a duplicate appears when "a mapped landmark fails the gate after a bad update". Test: nearest neighbour
at every pose, 0.4 deg per step, 20 runs (noise seeds 500 to 519, world seed 0), medians. The gate is also the
new-landmark rule.

| world | gate | duplicates per run | measurements | final position error (known association) |
|---|---|---|---|---|
| 30 single landmarks, 3 m apart | 99 % | 6 | 708 | 0.152 m (0.130) |
| same | 99.99 % | 0 | 708 | 0.122 m (0.130) |
| 30 pairs, twins 0.7 m apart | 99 % | 21 | 1418 | 0.254 m (0.130) |
| same | 99.99 % | 2 | 1418 | 0.261 m (0.130) |

With no ambiguity at all, 1 % of the measurements still become new landmarks, which is the gate's own false-rejection
rate. X2r's control has known association and no gate, so it could not see this. The text is corrected; X2r's verdict
(duplicates exist, the map is worse) stands, its attribution does not. Open: rerun X2r with a control that keeps the gate
and removes the ambiguity, or with a separate, looser threshold for new landmarks.

## 2026-12-23 X2r's control is confounded; a control with the gate separates the two causes (post hoc, no verdict changed)

- Defect confirmed. X2r's control has the true pairings and no gate, so "known association" differs from nearest neighbour
  in both the gate and the pairings. X2r's verdict stands as written; the text no longer reads a cause into it.
- Post hoc run on X2r's own 50 runs (world seed 0, twins 0.7 m apart, noise seeds 63000 to 63049): the control "known + gate"
  has the true pairings, refuses them outside the 99 % gate and then opens a new slot.

| filter | duplicates | wrong pairings | landmarks outside 99 % at their best slot | final position error (m) |
|---|---:|---:|---:|---:|
| known, no gate (X2r's control) | 0 | 0 | 0.000 (mean 0.009) | 0.120 (mean 0.139) |
| known + gate 99 % | 14 | 0 | 0.000 (mean 0.011) | 0.144 (mean 0.160) |
| nearest neighbour, 99 % | 16.5 | 20 | 0.108 (mean 0.283) | 0.189 (mean 0.300) |
| nearest neighbour, 99.99 % | 3 | 44 | 0.433 (mean 0.407) | 0.306 (mean 0.571) |

  Medians over the 50 runs. Nearest neighbour against known + gate: more landmarks outside in 30 runs, fewer in 2, equal in 18
  (one-sided sign test 1e-7); position error larger in 31, smaller in 15, equal in 4.
- Reading: the gate alone makes 14 of the 16.5 duplicates and none of the misplaced landmarks. A looser gate removes duplicates and
  lets through twice the wrong pairings, and the map gets worse. The seeds had been used, so this is not a check:
  A check on fresh seeds is proposed.

## 2026-12-23 X2r2 registered, before any run on its seeds

- The check is in `validate.py`'s docstring with the
  proposal's two criteria: (a) one-sided sign test at 5 %, nearest neighbour worse than the true pairing with the same gate among the
  runs that differ; (b) the gated control's median duplicate count at least half of nearest neighbour's. 50 runs, seeds 66000 to 66049. X2r keeps its PASS.
- Seeds: searched in every worktree, every branch and the scratch scripts that call `assoc.simulate`; none uses 66000 to 66049.
- Smoke: the same code on the used seeds 63000 to 63049 must give the pilot's stored numbers: worse in 30 runs, better in 2; median duplicates
  0, 14, 16.5; median wrong pairings of nearest neighbour 20; median position errors 0.120, 0.144, 0.189 m. Only then the full run, once.
- Prediction: (a) passes, worse in 25 to 38 runs and better in 0 to 5; (b) passes, 12 to 16 against 14 to 20.
- What the outcomes mean, from the proposal: if (a) fails, the text says that no damage from wrong pairings was shown in this world; if (b)
  fails, the gate explanation of the duplicates is withdrawn. It covers one world and one twin spacing.
- Smoke (seeds 63000 to 63049): every stored pilot number came back, 30 worse and 2 better, medians 0, 14, 16.5 duplicates, 20 wrong pairings, position
  errors 0.120, 0.144, 0.189 m. The old checks failed as in the smoke of 2026-12-20. No warnings.
- Full run, once (seeds 66000 to 66049): **(a) PASS**, nearest neighbour worse than the gated control in 25 runs, better in 2, equal in 23, sign test
  p = 2.8e-6, mean difference of the fraction 0.222 +- 0.041. **(b) PASS**, median duplicates 13 (gated control) against 15 (nearest neighbour).
  Medians, true pairing without gate / with gate / nearest neighbour: wrong pairings 0 / 0 / 18, fraction outside 0 / 0 / 0.033, position error
  0.118 / 0.132 / 0.172 m. The gated control's mean fraction is 0.008 above the ungated one, under the 0.02 that would have qualified (a).
- The effect is smaller than in the pilot: 27 runs differ (32), 0.22 (0.27), and the median fraction is 0.033 (0.108). The pilot's seeds were the ones the
  question came from.
- It does not show that the 13 duplicates are the same ones nearest neighbour makes, nor anything about other spacings, other worlds or JCBB. No criterion was
  written for the position error.
- Side effects of the full `validate.py` (6 processes, load about 20 from other jobs): no old verdict and no value changed except timings, which are
  faster than the recorded ones (largest update 577.9 ms to 82.4 ms, slope 2.26 to 2.06, total 846 s to 726 s), so the earlier file held the more loaded ones. The new ones were
  not taken on an idle machine either.

## 2026-12-23 full run on an idle machine: Q1a fails, and the decision is now recorded

Slope 2.45, outside [1.7, 2.3]. At 800 landmarks the update fell from 34.5 to 13.0 ms, at 1600 from 82.4 to 69.2 ms, against the last loaded run: the largest map is bound by
memory. I retired Q1a on 2026-12-20 (first entry); `decisions.json` could not hold the ruling while the check passed. No other verdict changed.

## 2026-12-24 EKF-SLAM told the wrong noise (`wrong_noise.py`, `wrong_noise_cause.py`)

- Question: what a wrong Q or R does to the EKF of this chapter, whether the NIS shows it, and whether both can be found without ground truth. Until now every filter
  here was given the true noise.
- Answerability, before any filter ran on data (`--plan`): covariance recursion along the true path with the filter's gains and the true noise (chapter 32's
  expected NEES). 50 runs see a factor 1.37 in the covariance; predicted NEES 9.19 for half the odometry sigmas and 7.28 for half the measurement
  sigmas, against 3. Not detectable with 50 runs: twice the measurement sigmas (2.36, the edge of the band) and most differences in the position error.
- Criteria N0 to N3 in the docstring, written before the first run on data. Seeds 90000 to 90049. Smoke (6 runs): all pass.
- Full run: N0 PASS (it tests the code's algebra, C and P share their formulas), **N1 FAIL**, 24 of 25 inside, N2 PASS (mean log factors -0.0079 +- 0.0170 and
  -0.0044 +- 0.0024), N3 PASS (3.00).
- N1, the point outside: odometry told 4 times too noisy, measurements 4 times too precise. Mean NEES 72.22, interval 24.61 to 51.11, median 32.82; three drives have 286, 346 and
  1088. Suspected before testing: linearisation. Test: all noise divided by 10 with the same draws and ratios gives 27.95, inside; the full noise with Jacobians at the truth
  gives 28.08, inside. The criterion is unchanged and the check stays failed.
- It covers one world, 0.1 degrees per step, known association, and one factor per sensor. White Gaussian noise is what the likelihood assumes and what the simulator draws.
- Measured for the text, on the same seeds (no check): H P H^T is 0.32 of R on average over an update's two channels, median 0.24, at most 9.6. The spread of the two log factors is 0.159 and
  0.025 after 120 steps, 0.141 and 0.020 after 160, 0.120 and 0.017 after 235. Both fall about as one over the root of the length, so the loop closure is not what separates the noises, as
  a first draft of the text said. The search runs the filter 72 times (median), at most 86.
