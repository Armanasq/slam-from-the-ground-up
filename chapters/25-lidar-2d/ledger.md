# Chapter 25 ledger

One entry per failed check. Status stays open until the course owner closes it. Numbers below are from the full run of
2026-12-17. The smoke run uses the same stretch for the odometry, loops and graph and gave the same C6, C8 and C9
values; only the pair-based numbers (48 pairs in the full run, 12 in the smoke) differ.

## Answerability: C6 was set without measuring the reference floor (penalty entry)

- What happened: C6 was written to test a covariance of about 0.9 cm and 0.013 deg per step against KITTI ground truth
  without first measuring the ground truth's own step-to-step noise. A prototype run before the checks were fixed
  already held 3D ICP results against ground truth from which the floor could have been estimated
- Earliest point at which the failure was detectable: before the first smoke run (no commits; the prototype's 3D ICP
  comparison)
- Cost: about 1 h (two smoke runs and two diagnosis runs)
- Status: open, for review by the course owner

## C6: score-surface covariance consistency

- Found: first smoke run. Mean NEES 17.9, median 8.5 over 1599 odometry steps against the threshold [1.5, 6]
- Test that found the cause: chapter 24's 3D point-to-plane ICP on the full scans (no chapter 25 code) as a third
  estimate of the 48 test steps, and a three-cornered hat on the three pairwise differences (post hoc). It attributes
  1.38 cm (x), 1.26 cm (y) and 17 mdeg per step to the ground truth, above the Laplace standard deviations under test
  (median 0.92 cm, 0.83 cm, 12.8 mdeg), and 1.15 cm, 0.88 cm and 14 mdeg to the correlative matcher. Against 3D ICP
  instead of ground truth, the mean NEES on the same pairs is 7.0 (12.5 against ground truth). The hat's ICP variance
  in y came out negative, so its independence assumption does not hold exactly (both matchers read the same scans).
  Found on the way: frames 346 to 360 of the ground truth repeat one step (-0.172 deg, 0.71 m) to 1e-3 deg and 2 mm,
  an interpolation; both matchers disagree with it there
- Cause: the reference's per-step error is as large as the covariance under test, so the check could not decide
  consistency. Residual risk: the hat assumes independent errors, and both matchers read the same scans, so a shared
  scan error is booked to the ground truth
- Effect on the chapter: the covariance is reported as somewhat optimistic, by much less than C6's NEES suggests, and
  not as validated
- Status: open

## C8: loop closures against ground truth

- Found: first smoke run. 16 of 18 candidates accepted, 5 within 0.5 m and 1 deg; errors up to 225 cm and 1.68 deg
- Test that found the cause: every accepted loop re-estimated by 3D point-to-plane ICP on the full Velodyne scans,
  started once from the ground-truth relative pose and once from the correlative result. Both starts converge to the
  same pose, within 0.3 to 5.5 cm of the correlative loop closure (median 2.9 cm) and up to 223 cm from ground truth
- Cause: the KITTI 00 ground truth is not consistent with itself across the two revisits in frames 100 to 1700
  (around 580 against 1370 to 1410, and 100 to 200 against 1540 to 1650), as chapter 28 found at a later revisit.
  C8 measured the reference, not the loop closures
- Status: open

## C9: pose-graph ATE below a third of the odometry's

- Found: first smoke run. ATE RMSE 3.73 m for the odometry, 2.19 m for the pose graph (threshold 1.24 m)
- Test that found the cause: the same graph with every loop edge replaced by the ground-truth relative pose, held
  tight, reaches 2.12 m; with only the 5 loops that agree with ground truth, 2.31 m
- Cause: with loop closures at only two places, the graph cannot remove the odometry's length excess (about 1.6 %)
  and heading drift between them; perfect loop edges do no better than the measured ones. The threshold was not
  reachable on this route
- Status: open
