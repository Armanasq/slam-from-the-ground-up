# Ledger

What went wrong while the course was written: failed checks, errors and corrections. Each entry says what failed, the test that
found its cause where one was found, and what changed. The entries are kept with the chapter they belong to. What is still open for
the course as a whole is in [known issues](docs/known-issues.md).

<!-- chapters: written by tools/integrate.py -->
- [Chapter 00: The SLAM problem](chapters/00-slam-problem/ledger.md)
- [Chapter 01: Frames, poses and conventions](chapters/01-frames/ledger.md)
- [Chapter 02: Scoring a trajectory](chapters/02-scoring/ledger.md)
- [Chapter 03: Lie groups and the Jacobians you will need](chapters/03-lie-groups/ledger.md)
- [Chapter 04: Probability and recursive estimation](chapters/04-probability/ledger.md)
- [Chapter 05: Batch estimation: least squares on manifolds](chapters/05-batch-estimation/ledger.md)
- [Chapter 06: The SLAM problem in 2D: EKF-SLAM, FastSLAM and data association](chapters/06-slam-2d/ledger.md)
- [Chapter 07: Camera models and calibration](chapters/07-cameras/ledger.md)
- [Chapter 08: Features and matching](chapters/08-features/ledger.md)
- [Chapter 09: Two-view geometry](chapters/09-two-view/ledger.md)
- [Chapter 10: Visual odometry](chapters/10-visual-odometry/ledger.md)
- [Chapter 11: Direct and semi-direct methods](chapters/11-direct-methods/ledger.md)
- [Chapter 12: Bundle adjustment](chapters/12-bundle-adjustment/ledger.md)
- [Chapter 13: Factor graphs, pose graphs and incremental smoothing](chapters/13-factor-graphs/ledger.md)
- [Chapter 14: Outliers and robust back ends](chapters/14-robust-backends/ledger.md)
- [Chapter 15: Place recognition, loop closure, relocalisation and multi-session maps](chapters/15-loop-closure/ledger.md)
- [Chapter 16: A keyframe SLAM system (milestone M2)](chapters/16-keyframe-slam/ledger.md)
- [Chapter 17: Running in real time](chapters/17-real-time/ledger.md)
- [Chapter 18: The IMU](chapters/18-imu/ledger.md)
- [Chapter 19: Preintegration](chapters/19-preintegration/ledger.md)
- [Chapter 20: Visual-inertial estimation (milestone M3)](chapters/20-visual-inertial/ledger.md)
- [Chapter 21: Calibration and time offset](chapters/21-calibration-time/ledger.md)
- [Chapter 22: Continuous-time trajectories](chapters/22-continuous-time/ledger.md)
- [Chapter 23: Wheels, legs and GNSS](chapters/23-wheels-legs-gnss/ledger.md)
- [Chapter 24: Point cloud registration](chapters/24-registration/ledger.md)
- [Chapter 25: 2D LiDAR SLAM with occupancy grids](chapters/25-lidar-2d/ledger.md)
- [Chapter 26: 3D LiDAR and LiDAR-inertial odometry](chapters/26-lidar-3d/ledger.md)
- [Chapter 27: Radar and event cameras](chapters/27-radar-events/ledger.md)
- [Chapter 28: Maps for a purpose](chapters/28-maps-for-purpose/ledger.md)
- [Chapter 29: Dynamic scenes and lifelong maps](chapters/29-dynamic-lifelong/ledger.md)
- [Chapter 30: Semantic maps and spatial AI](chapters/30-semantic-maps/ledger.md)
- [Chapter 31: Learned SLAM and differentiable optimisation](chapters/31-learned-slam/ledger.md)
- [Chapter 32: Consistency and uncertainty](chapters/32-consistency/ledger.md)
- [Chapter 33: Initialisation, global optimality and certificates](chapters/33-certificates/ledger.md)
- [Chapter 34: Failure atlas](chapters/34-failure-atlas/ledger.md)
- [Chapter 35: Reading and reproducing a paper](chapters/35-reproducing-a-paper/ledger.md)
- [Chapter 36: Exam](chapters/36-exam/ledger.md)
- [Chapter 37: Programming a GPU](chapters/37-gpu/ledger.md)
<!-- end of chapters -->

## Downloads (`tools/fetch_data.py`)

2026-12-21: three checks of the new sequences failed, and all three were changed after the failure (`tools/smoke_fetch_data.py`).

- EuRoC V2_03 cam0 has a rate of 16.45 Hz instead of 20. The median interval is 50 ms and exactly 414 intervals are 100 ms: single frames
  are missing in the published archive. The check uses the median interval now and prints the number of missing frames
- EuRoC V2_02 lasts 117.3 s on the camera, 115 s in the paper's table. The ground truth lasts 115.45 s, so the table gives that span, and the
  check compares it now. The table's values were typed from memory, so this is a weak check
- KITTI 07's `calib.txt` in the grey-image archive lacks `Tr`, which the calibration archive has. The reader takes the file from there now
