## Chapter 14: outliers and robust back ends

### Review, 2026-12-22: text corrections (no code, check or result changed)

- The Handbook page cited for the causes of false closures names moving objects and sensor failure or degradation. The
  text said "miscalibrated"; corrected.
- "Holds" in the two break-point tables was printed without its strength. Three draws cannot exclude a failure rate of
  63 % at the 95 % level (0.37^3 = 0.05); the text now says so.
- "The published method and the one GTSAM implements" hid a third DCS. g2o at commit fd65627 uses the derivative of
  s^2 chi^2 as the weight, 4 Phi^2 (Phi - chi^2)/(Phi + chi^2)^3 (checked symbolically), which is negative above Phi.
  The text now names the three.

### M2 fails in the smoke run (first smoke run, 2026-12-17)

- What failed: M2 requires the fraction of true loop-closure pairs whose PCM statistic exceeds the 99 % gate to lie
  in [0.5, 2] % over 20 KITTI noise draws (seeds 1 to 20). The smoke cut (250 keyframes, 13 loop closures, 78 pairs
  per draw) gave 0.45 % of 1560 pairs, mean statistic 5.68 against 6 expected
- Test that found the cause: `scratch/ch14-fail/t_m2.py` repeated the measurement on the same cut with 2000 fresh
  noise draws (seeds 1000 to 2999). Mean statistic 5.98 (6 expected), 1.01 % above the 99 % gate, 9.93 % above the
  90 % gate; per-pair means 5.82 to 6.21 against a sampling spread of about 0.08. With the noise scaled down ten
  times the numbers are the same (5.98, 1.00 %), so the first-order covariance is not the cause. Cut into 100
  independent blocks of 20 draws, M2's own statistic has mean 1.01 % and spread 0.70 %, and 24 % of the blocks fall
  below 0.5 %. The pairs inside one draw share the same odometry noise, so 1560 pairs carry far less information
  than 1560 independent samples. The covariance is right; the check, as written, fails about one time in four on
  this cut
- Post hoc: none added to validate.py; the 2000-draw numbers above are reported beside M2 in the chapter
- Status: open (M2 stays failed in the smoke run until the course owner decides)

### P1 fails in the smoke run: switchable constraints on M3500 leave X* at every ratio, 1 % included

- What failed: P1 asks switchable constraints (Xi = 1) on M3500 with random false loop closures up to 30 % to end
  within 0.1 of X*, the least-squares optimum without false closures. Smoke cut (1000 poses): every seed at every
  ratio failed, largest deviation 13
- Test that found the cause: `scratch/ch14-fail/t_p.py` with no false loop closures at all. SC from dead reckoning
  ends 10.2 from X* with 144 of 405 true loop closures above the gate; from X* itself it moves 4.05 away and rejects
  63. Its cost there is 139.8 against 264.1 at X*, and Geman-McClure with c^2 = 1 (the same cost, check K2) behaves the
  same (4.27 from X*, cost 140.3). `ch14-fail/t_p2.py` (c) repeated it in GTSAM: LM with GemanMcClure(1) noise models,
  started at X*, moves 3.71 and lowers GTSAM's error from 266.3 to 140.8. With Phi = 1 the minimum of the SC cost on
  this graph is not X*, false closures or not, so P1's threshold measures the kernel's bias on true loop closures. The
  1 % result equals the 0 % one (10.2, 144 rejected)
- The 62 solves that stopped at the 300-iteration cap were mostly SC on M3500. `t_p2.py` (b) ran one of them (5 %,
  seed 2) to convergence: 324 iterations, the same deviation (12.7) and cost to 2e-6 relative. The cap is now 1000
  for every solve (a runtime setting, no check changed)
- Post hoc: P1b measures SC's distance from its own answer on the graph without false closures, from the same start
- Status: open

### P2 fails in the smoke run: GNC-TLS on intel keeps a false loop closure at 1 % and 5 %

- What failed: GNC-TLS from dead reckoning on intel (600 poses) ended more than 0.1 from X* at 1 % (all three seeds),
  5 % (two), 30 % and 40 % (one each); 10 % and 20 % held
- Test that found the cause: `ch14-fail/t_p.py` and `t_p2.py` (a). In each failing case one false loop closure is kept
  at weight 1 and the final cost (76.9 at 1 %, seed 0) is above that at X* (15.0): the continuation, not the cost,
  went wrong. The first least-squares solve absorbs that closure: its chi2 there is 2.61 (seed 0) and 0.27 (seed 1),
  below the band where the TLS weight is 1 at the starting mu (5.23 and 6.38), while the solve is 17 m and 10 m from
  X*. GNC never reconsiders a closure whose weight starts at 1 and whose residual the trajectory has already absorbed.
  It can absorb it because intel's loop information is weak against its odometry: true loop closures have mean chi2
  0.03 at X*, a hundredth of what calibrated noise gives, so least squares bends the trajectory to fit a false closure
  at little cost. Removing the cost-change stop changes nothing: the weights were already 0 or 1
- Status: open

### A runtime change that was not neutral: GNC with loose inner solves (second smoke run)

- Not a check. To fit the full run in time, GNC's inner least-squares solves were stopped at a step of 1e-4 or 20
  iterations (then one solve to 1e-6). The second smoke run added a P2 failure (intel, 20 %, seed 0, 12.7 from X*)
- Test: `ch14-fail/t_p2fast.py` ran GNC-TLS on four intel graphs with both settings. At 20 %, seed 0, the tight solves
  keep no false closure and end 5e-8 from X*; the loose ones keep one and end 12.7 away. On the other three graphs both
  agree. Stopping an inner solve early leaves a false closure's residual partly absorbed, which is the failure P2 already
  shows; Yang et al. solve the variable update to optimality. The setting was reverted (1e-6, 100 iterations)
- P1b, added after the first smoke run, failed in the second: from dead reckoning, switchable constraints with false
  closures end up to 6.9 from their own answer without them. So on M3500 the false closures do move SC, on top of the
  bias that P1's ledger entry describes

### P3 fails in the smoke run: DCS on intel accepts a group of 20 false closures

- What failed: DCS on intel, grouped false closures at 10 %, seed 0: 0.40 from X*
- Test that found the cause: `ch14-fail/t_p.py`. From dead reckoning and from X* DCS converges to the same answer, which
  keeps all 20 closures of one group (and rejects no true one). Its DCS cost there is 19.8, against 38.8 at X*. The
  DCS cost prefers the group: the group is consistent with the odometry and, under intel's weak loop information,
  outweighs the true closures it contradicts. Not a solver failure
- Status: open

### Design error found in the full run: the 0.1 threshold assumed that a perfect rejector returns X*

- Not a check by itself, but it bears on every "holds" in the chapter. The answerability note (A0) said a method that
  drops every false loop closure and keeps every true one returns X* to solver tolerance. On the full KITTI 00 graph
  2.4 % of the true closures (2 of 82) already exceed chi2_6(0.99) at X*, so the rejection rule drops them under any
  method, and the fold experiment shows GNC-TLS and PCM rejecting 3 and 4 true closures and ending 0.94 m from X* with
  the false closure rejected. On this graph, 0.1 m from X* is out of reach for a method that uses the 99 % gate
- Detectable before the first run: X*'s own loop chi2 is computed in the loading step. The smoke cut (13 closures, none
  above the gate) could not show it
- Post hoc: the dev0 distance (from the method's own answer without false closures) and the break table built on it
- Status: open

### Penalty: P1 was built without its 0 % row

- P1 compares a method's answer with the least-squares optimum. Whether SC's own optimum coincides with it on M3500
  without false closures was not computed before the check was written, although the answerability note (A0) names
  the 0 % row as the measure of exactly that bias. One SC solve from X* on the clean graph would have shown it

### Penalty: M2's band was set without computing its false-fail rate

- The answerability rule asks for the instrument floor before a check is built. M2's band was chosen without
  computing the spread of a 20-draw fraction under correlated pairs. The error was detectable before the first run
  (the commit-free working copy of validate.py at its first smoke); about 20 minutes of work went into it
- Credit is for a reviewer to grant, not this ledger

### Continuation by a second writer (2026-12-17, evening): state found, and what was checked

- State found: smoke FAIL (M2, P1, P2, P3, P1b), no results.json, the text with placeholders for the sweep, the
  initialisation study, the lab narrative and the check outcomes. The scratch tests the entries above cite
  (`ch14-fail/t_m2.py`, `t_p.py`, `t_p2.py`, `t_p2fast.py`) were in a scratch folder and no longer
  exist; their numbers cannot be re-run from this folder. Without version control there is no way to confirm that no
  threshold changed between runs; the docstring's list of changes and the thresholds in `validate.py` agree with the
  checks table in the text and with the first smoke's `results.smoke.json` names and bands
- `validate.py` was newer than `results.smoke.json` (13:48 against 13:47), so the smoke was re-run before the full run
  with no change to the script

### P1b fails in the smoke run: the cause is a flat, many-minimum SC cost on M3500, not accepted false closures

- What failed: P1b (post hoc) asks SC on M3500 from dead reckoning to end within 0.1 of its own answer on the graph
  without false closures. Second smoke: 14 of 15 (ratio, seed) cases above 0.1, largest 6.9
- Test that found the cause: `scratch/ch14-fail2/t_p1b.py` on the smoke cut (1000 poses),
  three failing cases (1 % seed 1, 5 % seed 0, 10 % seed 2), graphs rebuilt with `make()`'s seeds. In all three SC
  accepts no false closure (smallest false-closure chi2 at the answer 4761, 8254, 22028; gate 11.3). Its final cost is
  higher than that of its clean answer evaluated on the same graph (143.7 against 141.1; 151.5 against 149.6; 169.7
  against 161.6), so the cost does not prefer the false closures: the solve from dead reckoning stops in a different
  stationary point. Started from the clean answer itself, SC on the graph with false closures moves 2.0, 2.6 and 1.4
  and lowers its cost, with every false closure still rejected. On the clean graph alone, the clean answer is a
  stationary point when the switches start at s* (no move in 2 iterations), but restarting the same poses with every
  switch at 1 moves 0.79 to a lower cost (139.12 to 138.52). SC with Xi = 1 on M3500 has many stationary points within
  a few units of each other, and which one a solve reaches depends on the path; the near-zero gradients of rejected
  false closures are enough to change it
- Consequence for the text: on M3500, SC's distance from X* or from its own clean answer measures the start and the
  path, not outlier rejection; the rejection counts (precision and recall) are the measure that holds
- Status: open

### Full run (2026-12-17, 45 min on a machine shared with other runs, load average about 44 on 32 cores)

- Smoke re-run first: SMOKE FAIL with the same checks and the same values as the first writer's last smoke (only
  timings differed). Full run: K1, K2, G1, G2, M1, M2, M2b, P4 pass; P1, P2, P3, P1b fail. M2, which failed the
  smoke, passes on the full graph (0.78 % of 66420 pairs); its smoke failure is explained above and the full pass does
  not close it. Seven solves stopped at the 1000-iteration cap (GM and SC on M3500 at 20 to 40 %); the run raised no
  warning. Over the 20-minute target because of the shared machine; the smoke took 10 min against 15 min earlier

### P3 fails in the full run: DCS on intel at 70 % ends 0.11 from X* without accepting anything

- What failed: DCS on intel, 70 % random seed 1 and 70 % grouped seeds 0 and 2: 0.107 to 0.25 from X* (threshold 0.1)
- Test that found the cause: `scratch/ch14-fail2/t_full_p2p3.py`. In the two cases run, DCS accepts no false
  closure and rejects no true one, ends at the same answer from dead reckoning and from X*, and its DCS cost there is
  below the cost at X* (2770.04 against 2770.05; 2769.44 against 2769.48). The weight of a rejected closure is small
  but not zero (4 Phi^2 / chi2^2 in the tail), and 1832 of them pull the answer by about 0.1 against intel's weak true
  closures. The cost's minimum moved, not the decision
- Status: open

### P2 fails in the full run at 10 %, 30 % and 40 %: two different causes

- What failed: GNC-TLS on intel from dead reckoning, random, (10 %, seed 0), (30 %, seed 1), (40 %, seed 0); largest
  8.3 from X*. The smoke's failing cases (1 %, 5 %) hold on the full graph
- Test that found the cause: `t_full_p2p3.py`. At 10 %, seed 0, GNC keeps one false closure whose chi2 after the first
  least-squares solve is 3.7, above the edge of the weight-1 band at the starting mu (0.25), so the smoke's explanation
  (absorbed below the band) does not apply. The final truncated cost is lower than at X* (515.2 against 516.0): the TLS
  cost itself prefers keeping that closure, which intel's weak loop information makes cheap to fit. At 40 %, seed 0,
  GNC keeps two false closures and ends with a cost above that at X* (2990.8 against 2989.2): there the continuation,
  not the cost, failed. The 30 % case was not run
- Status: open

### Owner's ruling (2026-12-20): P1 retired and replaced by P1r; P2 not acted on; P1b and P3 open

- Ruling (Arman, 2026-12-20): P1 retired (wrong reference, `decisions.json`); P2 a finding (intel's loop information
  about 90 times underconfident); P1b and P3 stay open. `results.json` keeps every check as measured.
- P2 was not recorded as a finding. The ruling was checked against this ledger and does not cover every failing case:
  at 40 %, seed 0, GNC-TLS ends at a cost above X*'s (2990.8 against 2989.2), so the continuation failed, which is
  the method; the 30 % case was never run. intel's underconfidence (mean loop chi2 0.033 at X* against 3) is a fact,
  but no test shows it causes all three failures. The test that would decide it: rerun the three failing cases with
  intel's loop information scaled by 3 / 0.033; if all hold, P2 is a finding about the file. P2 stays open until the
  owner rules again.
- P1r, written in the docstring before its first run: SC on M3500 (1500-pose cut), random false closures at 1 to
  30 %, held-out draws seeds 3, 4, 5, from dead reckoning; in every case recall 1, distance from SC's own clean answer
  at most d0, and true closures rejected within t0 of the clean count, where d0 and t0 are how far SC's clean answer
  and its count move between the two starts (dead reckoning and X*) in the same run. The P1r solves are kept out of
  `n_unconverged` and counted in `p1r_unconverged`.
- Smoke (1000 poses): P1r PASS: recall 1.000 in all 15 cases, distance up to 6 against d0 = 6.6, true closures
  rejected 140 to 188 against 144 clean, t0 = 81. The floor t0 is wide because the start alone moves SC's count by
  81 closures: P1r can see an accepted false closure or a move beyond the start's effect, not a change of a few true
  rejections. The smoke failed M2, P1, P2, P3, P1b as before.
- Full run (1500-pose M3500 cut, load averages near 100): P1r FAIL. Recall 1.000 in all 15 cases (no false closure
  accepted); true closures rejected 239 to 348 against 258 clean, inside t0 = 151; distance from SC's clean answer up
  to 19 against d0 = 5.9, failing (10 %, seed 5), (20 %, seed 5), (30 %, seed 5). Two P1r solves stopped at the
  1000-iteration cap. P1r stays open and unchanged. Reading, not tested: with every false closure rejected this is
  P1b's many-minimum behaviour; two starts on the clean graph underestimate how far the path moves SC on M3500, so a
  distance bound built from them cannot hold. The rejection counts are the part of the claim that held.
- Other checks: M2 passed in the full run as before; P1, P2, P3, P1b failed as before; no warning.

### Smoke size reduced: rows 14-a, 14-b applied, 14-c withdrawn (2026-12-22, docs/plan/2026-12-21-smoke-sizes.md)

- Change (smoke only): the sweep runs seed 0 only (SEEDS), P1r seed 3 only (P1R_SEEDS): 68 jobs instead of 174. With
  SMOKE False the script's syntax tree is identical to the previous commit's, so the full run is unchanged.
- 14-c (100 instead of 400 M2b draws) was applied, measured and reverted. The plan put M2b's smoke error at about
  0.1 %; this ledger's M2 entry measured a spread of 0.70 % over blocks of 20 draws, so 100 draws have about 0.31 %
  and the lower band edge (0.5 %, mean 1.0 %) sits at -1.6 SE: about 5 % false failure, against under 0.1 % at 400.
  The 100-draw smoke gave 1.38 % (400 draws: 0.86 %). It saved no wall time.
- Measured (before and after side by side, load 7 to 47; 32 cores, re-pinned to 31 from about half way): 1187 s
  before, 1169 s after; no wall time saved. The bulk of the jobs finishes far earlier (60 jobs at 377 s against
  160 at 923 s), but the run waits for its longest fixed jobs (initialisation study and video), which these rows do
  not touch. Saved: CPU time only (about 60 % fewer sweep jobs).
- Every check has the same verdict (8 pass; M2, P1, P2, P3, P1b fail as before). Changed values are the seed-0
  subsets: P1, P2, P1b list exactly the seed-0 cases of the three-seed lists; P4 counts 8 graphs instead of 24, M1
  20 instead of 52; P1r reads seed 3 only (distance 2.3 instead of 6); medians and break ratios over one seed. No
  warnings.

### Review of 22 December, item 6 of the fix list: what three draws and an exact covariance allow (text only)

- Confirmed from the code: a table entry is the first of eight ratios at which one of three seeds passes 0.1
  (`SEEDS`), and `solve_method` gives PCM `d["Codo"]`, the covariance `opt.kitti_pose_graph` drew the noise from.
  `PHI = 1.0` is the only value run for DCS and switchable constraints.
- Text: the comparison after the two tables now says they do not rank; PCM's rows on KITTI 00 are its best case, with
  the arithmetic for an understated covariance (mean 6 becomes 24 at k = 4 when odometry dominates); the conclusion
  on DCS and switchable constraints is limited to Phi = 1; the explanation of PCM on intel is now a candidate with the
  run that would test it; "M3500 breaks everything early" removed (PCM and Geman-McClure contradict it); the method
  list is said to be incomplete.
- No code, check or number changed and nothing was rerun. Proposals, none of them run: `docs/plan/proposals/14-B1.md`
  (30 paired draws for four fixed comparisons), `14-B2.md` (covariance misstated by k), `14-B3.md` (Phi = 10, and PCM
  on intel with rescaled loops).

### B3 registered: switchable constraints and DCS at Phi = 10, PCM on intel with rescaled loops (2026-12-23)

- Proposal `docs/plan/proposals/14-B3.md`, approved with one condition. Question: is "rejects every true closure on
  KITTI 00" a property of the two methods or of Phi = 1? Code, criterion and smoke checks are in `b3.py`, committed
  before its first run.
- Scope. The proposal counts 54 graphs: 6 clean ones (three graphs, two starts) and the 48 of the KITTI 00 sweep. The
  intel and M3500 sweeps are not run at Phi = 10, so nothing is claimed about them. Phi = 1 is solved again beside
  Phi = 10 because the stored results keep no per-draw values for seeds 1 and 2.
- Criterion, per method, clean KITTI 00 from dead reckoning: at most 6 of 82 true closures rejected means the
  parameter was the cause, 41 or more means the start is, between them both. Prediction in the proposal: open from
  dead reckoning; from X* within a few of least squares' 2.
- Intel: PCM at 10 % random, seeds 0 to 2 (the proposal says "the two runs"; three draws because which of them breaks
  PCM is not stored). The weak information explains the failure if PCM accepts a false closure before the rescaling
  and none after.
- Code moved for this: the graphs, methods and scoring of `validate.py` are now in `bench.py`, imported by both, with
  Phi and the noise draw as arguments whose defaults are the old constants. A full run of `validate.py` at the end
  has to give the old values.

### B3 outcome: Phi = 1 was the cause for DCS, both causes for switchable constraints; intel's weak information does not explain PCM (2026-12-23)

- Smoke PASS before the full run. Known answers: 12.35 % of 32,800 calibrated closures above 10 (12.47 % expected) and
  98.62 % above 1 (98.56 %); Phi = 1 gives the stored counts (82, 82, 49, 25) and distances; Phi = 1e12 gives least
  squares (2 rejected, poses within 5.4e-10 m, verdict "parameter"), Phi = 1 the verdict "start"; PCM on intel gives
  the stored median. No warning. Full run 55 s for 227 solves (one core each, 12 processes), no warning, no solve at
  the cap. The stored times per solve in this chapter are about ten times longer: they were measured under load 44
  to 100.
- KITTI 00 clean, from dead reckoning, Phi = 10: DCS rejects 2 of 82 (parameter), SC 31 (both). From X*: 2 and 6. The
  prediction from X*, "within a few of 2", holds for DCS and is at its edge for SC.
- KITTI 00 sweep at Phi = 10: neither method accepts a false closure in 48 graphs each. DCS stays at its clean
  answer throughout. SC keeps its own answer with random closures and leaves it at 40 % grouped, where the count of
  rejected true closures jumps between 6, 31, 39 and 74 without a false closure accepted; in four of those seven draws
  the new answer rejects fewer true closures than the clean one.
- Intel, PCM at 10 % random: 3, 4 and 5 false closures accepted with the stored information, 3, 4 and 4 with it
  multiplied by 100. The candidate explanation is wrong and its sentence is out of the text; no other cause was tested.
- Text: new section on Phi with a table, two rows in the clean table, the sentence that Phi = 1 was the only value run
  removed, "a redescending kernel drops both" limited to a narrow scale in three places, exercise 1 replaced because
  the table now answers it.
- Not shown: another value than 10, a noise model that is not exact, the intel and M3500 sweeps. On clean M3500 DCS
  with Phi = 10 still depends on the start (6.1 from X* against 0.0034).

### B2 registered: PCM with the odometry covariance misstated by k = 0.25 and 4 (2026-12-23)

- Proposal `docs/plan/proposals/14-B2.md`, approved with one condition (an independent known answer in the smoke test:
  a synthetic pair whose covariance is all odometry). Code, criterion and smoke checks are in `b2.py`, committed before
  its first run.
- One reading of the proposal had to be fixed. It says "seeds 10 to 29" and does not say whether a seed draws the
  graph's noise or only the false closures. Here it draws both. The lab's graph has a single noise draw, so with only
  the false closures redrawn the 20 clean graphs would be one graph, and the count of rejected true closures would be
  nearly one number repeated 20 times in the sign test. Seed 0 is then the lab's own graph, as the smoke test needs.
- Criterion, for each k, 20 graphs at 30 % grouped: the advantage survives if no false closure is accepted in at least
  17 and at most 8 more true closures than at k = 1 are rejected in at least 15; otherwise it rests on the exact
  covariance.
- `robust.pcm_consistency` got an optional second output, the odometry's share of the pair covariance, with a test.
  Its default return is unchanged.

### B2 outcome: PCM's result does not survive an odometry covariance understated four times; overstated four times it improves (2026-12-23)

- Smoke PASS before the full run. Independent known answer, a synthetic pair whose covariance is all odometry, 10,000
  draws: 64.94 % above the gate at k = 0.25 (64.92 % expected), 1.06 % at k = 1 (1.00 %), odometry share 1. Seed 0 at
  30 % grouped gives the lab's stored PCM answer exactly. On the smoke graphs (seeds 0 to 3) the paired change of the
  rejected true closures spreads by 9.3 at k = 0.25 and 0.8 at k = 4. No warning.
- Full run, 20 s, 300 solves, no warning, all converged. The odometry's share of the pair covariance is 93 % at the
  median (10th percentile 49 %).
- k = 0.25: no false closure accepted, but 30 to 61 of 82 true closures rejected (median 45.5, against 4 at k = 1), 0
  of 20 graphs within 8 of k = 1. Verdict "rests on the exact covariance". 44 % of the true pairs fail the gate; 65 %
  was the limit for a covariance that is all odometry.
- k = 4: no false closure accepted in any of the 80 graphs with false closures, 0 or 1 true closure rejected, fewer
  than at k = 1 in 19 of 20 (sign test p = 3.8e-6) and more in none. Verdict "survives". The chapter had called the exact
  covariance PCM's best case; that was wrong and is corrected.
- PCM rejects the same true closures in all five cells of a draw at each k, so the five cells are not five
  independent confirmations.
- The full run was repeated once to add a description of the input to the raw file's header (how far the false
  closures are from the truth, post hoc); its 300 rows are identical to the first run's.
- Not shown: what a high guess costs with false closures close to the truth. One draw in twenty has a group within 5 m.

### B1 registered: 30 paired draws for four fixed comparisons of back ends (2026-12-23)

- Proposal `docs/plan/proposals/14-B1.md`, approved with three conditions. The failure rule and the comparisons are the
  functions `fails` and `compare` of `b1.py`, committed before the first solve; the discordant counts of all four
  comparisons are reported whatever Holm says; "not separated" is not called "equal".
- An error in the proposal, found while writing the rule: Holm's first step at 0.05 / 4 needs eight discordant draws in
  one direction, not seven (7 of 7 has p = 0.0156). With 30 draws and a method A that never fails, 80 % power needs B to
  fail in 33 % of draws, not 26 %. The design stays as approved; its resolution is a little worse than stated.
- One reading fixed: a seed draws the false closures only, and KITTI 00 keeps the lab's noise draw, since a failure is
  counted against the method's answer on the clean graph and its floor. So the KITTI 00 rows speak about one noisy
  graph with 30 sets of false closures. B2 draws the noise as well, for the reason given there.
- With Phi = 1, Geman-McClure, DCS and switchable constraints reject all 82 true closures of the clean KITTI 00 graph,
  so the rule cannot fail them on it. None of the four comparisons uses them there.
- Smoke: seed 10 on the cut KITTI 00 graph; and the lab's own seeds 0 to 2 at 10 % on the full graphs, whose medians are
  stored and whose times give the cost of the full run.

### B1 outcome: one of four comparisons separated, DCS fails less than PCM on intel with grouped closures (2026-12-23)

- Smoke PASS before the full run: the rule gives the known answers on made-up tables; seed 10 on the cut KITTI 00 graph,
  GNC-TLS and PCM accept no random false closure at 10 % (that cell holds a single false closure, so this is a weak
  test); all 54 stored medians at 10 % (seeds 0 to 2, nine methods) are reproduced. No warning.
- Full run: 4860 solves and 54 clean ones, 2 h 3 min on 12 processes, no warning, 20 solves at the 1000-iteration cap
  (least squares and Huber on KITTI 00 7, Huber and PCM on intel 4, Geman-McClure and SC on M3500 9). They are scored
  like the others.
- Discordant draws at 30 % (only A fails / only B fails), 30 pairs each: DCS against GNC-TLS on intel, random, 0 / 4,
  p = 0.12, not separated; PCM against GNC-TLS on KITTI 00, random, 0 / 0, not separated; the same grouped, 0 / 0, not
  separated; DCS against PCM on intel, grouped, 0 / 29, p = 3.7e-9, DCS fails less.
- The proposal expected a gap near 33 points between GNC-TLS and DCS on intel. Measured 6 and 2 failures of 30, 13
  points, below what 30 draws can resolve.
- Correction to the sweep's reading: "DCS holds on intel up to 70 %" came from three draws. On thirty it accepts a
  false closure in 2 (random) and 1 (grouped) at 30 % and in 2 and 3 at 50 %. The text now says so.
- A weakness of the rule, visible only in the descriptive table: the floor is up to 221 closures for Geman-McClure, DCS
  and SC on M3500 and 0 for GNC and PCM, so its rejection half cannot fail the former and fails the latter on one
  closure. The four tested comparisons are not touched by it (every floor in them is 0). The rule was not changed.
- Not shown: anything about noise draws on KITTI 00 (one draw), or about DCS at Phi = 10, which B1 did not run.

### `validate.py` run again after the three experiments (2026-12-23)

- Full run, 12 processes, 44 min, no warning. Every check has the same verdict and the same detail line as before
  the code moved to `bench.py`; of the old values only the solve times and `run_min` changed. The values of B1 to B3
  recomputed from `data/` equal those the scripts wrote.
