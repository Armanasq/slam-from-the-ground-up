## Chapter 13: factor graphs, pose graphs and incremental smoothing

### Review, 2026-12-22: two text errors corrected (no code, check or result changed)

- "The file's Omega is used as it stands" was stated as if the units matched. The order does; the rotation units do not.
  g2o's EdgeSE3 residual is (t, q_xyz), half the rotation vector for small errors (read at commit fd65627:
  `edge_se3.cpp:58-64`, `isometry3d_mappings.cpp:80-102`; its sphere generator draws q_xyz with sigma 0.005 and writes
  40000). Read as the information of Log, as `graph.read_g2o` and GTSAM do, rotation weighs four times as much.
  Test: sphere2500 and parking-garage solved twice, with the file's Omega and with its rotation block divided by four.
  The largest pose moves are 3.3 m and 3.0 m. No check is affected, since both sides of every comparison read Omega the
  same way, but tbl-graph-bench is not g2o's chi-square and the text now says so. Whether `read_g2o` should convert is
  open: a change moves every number of @tbl-graph-bench, and the published SE-Sync optima use the file's values.
- B3 and B4 were stated of GTSAM without a version limit. At commit f29bfa4 (19 December 2026) the exact between
  Jacobian and the Log residual of Pose2 are both on by default. The text now says so.

### R1 fails on manhattan (first smoke run, 2026-12-17)

- What failed: R1 required `gtsam.readG2o` to return no vertices for a file that has none (manhattan, M3500). It
  returned 3500. Measurements, keys and information matrices agreed (3.5e-18, 2.2e-16 relative)
- Test that found the cause: `scratch/ch13-fail/t_r1.py` printed the counts (factors 5453 = 5453, key mismatches
  0, values 3500). GTSAM 4.2's `dataset.cpp` (lines 536 to 541, read) inserts a vertex for every edge endpoint of a
  pure-odometry file, composing the measurements from the identity. The check's expectation was wrong, not the reader
- Post hoc: R1b compares those vertices with `graph.odometry_chain`
- Status: open (R1 stays failed until the course owner decides)

### B3 fails on all four benchmarks (first smoke run, 2026-12-17)

- What failed: slamkit's `exact=False` Gauss-Newton and GTSAM's `GaussNewtonOptimizer`, both from slamkit's exact
  optimum, differed by 6e-4 m (intel), 5e-3 m (manhattan), 4e-4 (sphere2500) and 1e-5 m (parking-garage), against a
  threshold of 1e-6; KITTI A passed at 1.0e-6 m
- Tests that found two causes:
  - `ch13-fail/t_b3_iters.py`: GTSAM's optimizer ran one iteration and stopped with "error increased". From the
    exact optimum the approximate step raises the cost, and GTSAM's convergence test treats a rise as convergence.
    `ch13-fail/t_b3.py` ran GTSAM one iteration per optimizer call: on sphere2500 the two fixed points then agree to
    2.7e-13
  - `ch13-fail/t_b3_chart.py`: GTSAM 4.2's Pose2 `BetweenFactor` residual is (x, y, theta) of Z^-1 Ti^-1 Tj, equal to
    it to 1e-16 on random poses and different from Log by up to 0.5; Pose3's is Log. Source: `Pose2.cpp`,
    `ChartAtOrigin::Local`, lines 111 to 121 (read at tag 4.2.0). On SE(2) GTSAM minimises a different cost, so B3's
    expectation was wrong there too
- Post hoc: B3b runs GTSAM without the early stop and gives slamkit GTSAM's Pose2 residual
- Status: open

### A measurement that looked wrong: online iSAM2 worse than dead reckoning (smoke, seed 0)

- Not a check. In the smoke run the online iSAM2 error (9.12 m RMS) exceeded dead reckoning (7.47 m), and the
  smoothed error (7.48 m) did not improve on it
- Test: `ch13-fail/t_online.py`. At each loop closure the dead-reckoned pose of the revisited frame was further from
  the truth than the dead-reckoned current pose (6.60 m against 4.66 m at 382 to 2432); the closure ties the present
  to the worse estimate. Over 20 other seeds the smoothed error is below dead reckoning in 20 of 20 (mean 4.03 m
  against 11.37 m), the online error in 20 of 20 (6.72 m). Seed 0 is an unlucky draw, not a bug
- Action: validate.py reports the 20-seed means beside seed 0

### Design error found before the full run: the 1000-frame lag

- Not a check. The text said a lag of 1000 frames reaches most loop closures. `ch13-fail/t_spans.py`: on the full
  graph B only 8 of 42 loop closures span less than 1000 frames (spans 932 to 4449), and none in the smoke cut. The
  text was corrected to the measured count

### I2 fails in the full run (2026-12-17)

- What failed: the log-log slope of a batch Levenberg-Marquardt solve per step, warm-started from iSAM2's estimate,
  was 0.60 against a bound of at least 0.7 (iSAM2's slope, -0.00, passed). The smoke run had passed at 0.73
- Tests that found the cause: `ch13-fail/t_i2.py` timed one linearise + eliminate of the graph so far at the same 25
  steps: slope 1.00. `ch13-fail/t_i2b.py` repeated validate.py's measurement with the LM iteration count: from step
  87 to step 1470 LM made 0 iterations, because iSAM2's estimate of a chain without loop closures is already the
  optimum, and LM spent its time on rejected trial solves while raising its damping (about thirteen solves by the time ratio) (77 ms at step 1470
  against 5.8 ms for one solve); after the first loop closure it makes one or two iterations (14 ms at step 1774). The
  measured quantity was LM's rejection loop, not the cost of a batch solve, and its count changes by about ten times
  across the range
- Three full runs gave batch LM slopes of 0.60, 0.54 and 0.69, all below the bound; the slope of one linearise +
  eliminate was 1.00 (test), 0.96 and 1.13
- Post hoc: I2b checks the slope of one linearise + eliminate against I2's bound
- Status: open

### Owner's ruling (2026-12-20): R1 and B3 findings, I2 retired and replaced by I2r

- Ruling (Arman, 2026-12-20), recorded in `decisions.json`; `results.json` keeps all three as measured. R1: a finding
  about `gtsam.readG2o`, which composes vertices for a file without them (R1b: equal to `graph.odometry_chain`). B3:
  a finding about GTSAM 4.2, whose Gauss-Newton stops when the error rises and whose Pose2 between residual is
  (x, y, theta) of the error pose (B3b: the fixed points then agree to 5e-12 m). I2: retired; it timed LM's rejection
  loop once per step on a loaded machine.
- I2r, written in the docstring before its first run: graph B rebuilt with noise seed 1000 (never drawn before; seeds
  0 to 20 were), iSAM2 step-time slope at most 0.3 (I2's first half), and the slope of one linearise + eliminate,
  best of 5, at least 0.7 (Kaess et al.'s O(1) against O(n)); the load average at the start and end and the core count
  are recorded with the result. `run_isam` gained optional arguments for the graph, the repetitions and skipping LM;
  with its defaults it runs exactly as before.
- Smoke (2500 frames, 2494 s at load averages of 250 to 800 from other jobs): I2r PASS, iSAM2 slope +0.00,
  linearise + eliminate slope +1.29, load 249 at the start and 250 at the end on 32 cores. The smoke failed R1 and B3
  as before.
- Full run: I2r PASS, iSAM2 slope -0.03, linearise + eliminate slope +1.06 (best of 5), load average 67 at the start
  and 68 at the end on 32 cores. R1, B3 and I2 failed as before (I2's batch LM slope 0.47 this time, a fourth value
  below the bound); I2b passed at 1.04.

- 2026-12-21, idle re-timing (load 3.7 at start, 3.5 at end, 32 cores): I2 still fails (batch slope +0.59 against
  0.7) on a quiet machine, so load was not its cause; the retirement's reason (warm-started LM does almost no work per
  step, I2b) stands. I2r passes (+1.03). No other outcome changed.

## 2026-12-22 The optimum under g2o's own units (a reported value, no check)

- `graph.read_g2o` gained `rot_info="quaternion"` (default unchanged). Before the chapter's run a scratch script solved
  both 3D files with it: on sphere2500 the cost goes from 675.70 to 363.64 and the poses move 1.99 m in the median, 3.32 m
  at most; on parking-garage 0.6342 to 0.6193, 2.09 m and 3.01 m. Starting from the file's poses and from the other
  optimum gives the same answer (2e-8 m), so this is one minimum moving, not two minima of one cost.
- Known answer for the conversion: `tests/test_core_fixes.py` computes g2o's residual (t, q_xyz) directly and compares
  its cost. All checks of the chapter keep the default reading.
- Expected from the run: the same numbers, and every check's outcome as on 2026-12-21.
- Full run (2026-12-23): `q_*` as expected; no verdict and no other value changed except rounding residuals and timings. The timings were taken at
  load 12 to 17 with other jobs running and are 2 to 3 times slower than on 2026-12-21. To repeat on an idle machine.

## 2026-12-23 full run on an idle machine

Load 2 before and after. Timings are 1.5 to 3.5 times shorter; every verdict is the same. Four rounding-level differences (1e-11 to 1e-15) moved as well.
