# Evidence and versions

## What has been checked, module by module

Three kinds of evidence are counted, and nothing else:

- independent answer: a test that compares with something that is not slamfoundry, such as another library, a closed form, a value worked out by
  hand or data with a known truth
- real data: a run on a recording whose result is written down, in a chapter of the course (`chapters/NN-slug/validate.py` with its `results.json`), in a
  test or in one of these pages
- held back: a check on data that was not used while the code was written

`none` means that no such evidence was found, not that the module is wrong. A cell says what was compared, not that it agreed: failed checks are
named in the chapters and in [known issues](known-issues.md). The evidence is of the module as a whole and need not cover each of its functions.
`tests/test_api.py` asks for one row per module and follows the pointers; [the reference](api.md) repeats each row beside its module.
The row of `slamfoundry.vio` stands for `estimation/vio.py` and the parts it is written in, `_vio_sim.py`, `_vio_imu.py`, `_vio_start.py`,
`_vio_window.py`, `_vio_smooth.py`, `_vio_filter.py`, `_vio_tracker.py` and `_vio_live.py`.

| Module | Independent answer | Real data | Held back |
|---|---|---|---|
| `slamfoundry.core.frames` | `tests/test_frames.py`: mpmath at 50 digits, evo | `tests/test_frames.py`: EuRoC V1_03 Vicon | `tests/test_frames.py`: interpolation on EuRoC V1_03 |
| `slamfoundry.core.lie` | `tests/test_core_lie.py`: SciPy, GTSAM | none | none |
| `slamfoundry.lie` | `tests/test_lie.py`: SciPy's expm, GTSAM, central differences | course chapters 03 and 05, KITTI | none |
| `slamfoundry.pose` | `tests/test_pose.py`: SciPy | course chapter 01, KITTI and EuRoC | none |
| `slamfoundry.spline` | `tests/test_spline.py`: SciPy, hand-derived matrices | course chapter 22, EuRoC V2_01 | none |
| `slamfoundry.core.time` | `tests/test_time.py`: digits written by hand | `tests/test_time.py`: EuRoC V1_03 stamps | `tests/test_time.py`: EuRoC V1_03 stamps |
| `slamfoundry.types` | `tests/test_contracts.py`: values counted by hand, SciPy | none | none |
| `slamfoundry.io.bag` | `tests/test_bag.py`: a bag written and read by ROS 2 Humble | `docs/known-issues.md`: a LiDAR and IMU recording, Hilti 2022 exp14 | none |
| `slamfoundry.datasets` | `tests/test_io.py`: the files' own text split by hand | course chapter 01, KITTI and EuRoC | none |
| `slamfoundry.io.euroc` | `tests/test_io.py`: the files' own text split by hand | `tests/test_io.py`: EuRoC V2_01 | none |
| `slamfoundry.io.kalibr` | `tests/test_kalibr.py`: PyYAML, EuRoC's own calibration files | `tests/test_kalibr.py`: calibration files of EuRoC and others | none |
| `slamfoundry.io.kitti` | `tests/test_io.py`: the files' own text split by hand, KITTI 00's published length | `tests/test_io.py`: KITTI 00 | none |
| `slamfoundry.io.tum` | `tests/test_io.py`: a file written by hand | none | none |
| `slamfoundry.camera` | `tests/test_camera.py`: OpenCV | course chapter 07, KITTI and EuRoC | none |
| `slamfoundry.exotic` | `tests/test_exotic.py`: hand calculations, Monte Carlo | course chapter 27: events made from EuRoC images (the radar is simulated) | none |
| `slamfoundry.gnss` | `tests/test_gnss.py`: a published example, the ellipsoid | `docs/known-issues.md`: two KITTI raw drives, one of them FAILS | none |
| `slamfoundry.imu` | `tests/test_imu.py`: SciPy, closed-form Allan variance | course chapter 18, EuRoC | course chapter 18: segments of 1 s not used before; `docs/known-issues.md`: no false report on TUM-VI room 3 |
| `slamfoundry.preint` | `tests/test_preint.py`: SciPy, hand-derived covariances | course chapter 19, EuRoC | `docs/native-kernels.md`: the kernel on EuRoC V1_03 |
| `slamfoundry.certify` | `tests/test_certify.py`: dense LAPACK, noise-free graphs | course chapter 33, pose-graph benchmarks | none |
| `slamfoundry.factors` | `tests/test_factors.py`: GTSAM, central differences | `docs/native-kernels.md`: the kernel on pose graphs | `docs/native-kernels.md`: the kernel against NumPy on three pose graphs |
| `slamfoundry.graph` | `tests/test_graph.py`: SciPy, central differences | course chapter 13, pose graphs | none |
| `slamfoundry.learned` | `tests/test_learned.py`: closed form, central differences | none | none |
| `slamfoundry.opt` | `tests/test_opt.py`: GTSAM, NumPy least squares | course chapter 05, KITTI pose graph | none |
| `slamfoundry.robust` | `tests/test_robust.py`: GTSAM, networkx, brute force | course chapter 14, three pose graphs | none |
| `slamfoundry.solve` | `tests/test_solve.py`: dense solve, SciPy | `docs/native-kernels.md`: pose graphs | `docs/native-kernels.md`: speed on three pose graphs |
| `slamfoundry.direct` | `tests/test_direct.py`: rendered images with known warp and pose | course chapter 11, KITTI 00 and EuRoC V2_02 | `docs/native-kernels.md`: the kernel against NumPy on KITTI 07 |
| `slamfoundry.features` | `tests/test_features.py`: OpenCV, hand calculations | course chapter 08, KITTI and EuRoC | none |
| `slamfoundry.minimal` | `tests/test_minimal.py`: OpenCV, known poses | `docs/known-issues.md`: pairs of KITTI 00 and 05 | none |
| `slamfoundry.place` | `tests/test_place.py`: hand calculations, DBoW2's score written out | course chapter 15, KITTI 00 | `docs/native-kernels.md`: the kernel against NumPy on KITTI 07 |
| `slamfoundry.registration` | `tests/test_registration.py`: a worked example of Barfoot, known transforms | course chapter 24, KITTI 00 | `docs/native-kernels.md`: kernels on scans, KITTI drive 0009 and TUM |
| `slamfoundry.twoview` | `tests/test_twoview.py`: OpenCV, known poses | course chapter 09, KITTI and EuRoC | none |
| `slamfoundry.vo` | `tests/test_vo.py`: poses that made the data, a closed form | course chapter 10, KITTI and EuRoC | course chapter 10: KITTI 00 from frame 1000 on |
| `slamfoundry.assoc` | `tests/test_assoc.py`: exhaustive search, SciPy | none | none |
| `slamfoundry.ba` | `tests/test_ba.py`: central differences, dense solve, synthetic truth | course chapter 12, BAL, KITTI 00 and EuRoC V2_01 | course chapter 12: KITTI 00 from frame 1000 on; `docs/native-kernels.md`: BAL 49-7776 |
| `slamfoundry.calib` | `tests/test_calib.py`: simulations with exact truth, closed forms | course chapter 21, EuRoC V2_01 | none |
| `slamfoundry.filters` | `tests/test_filters.py`: NumPy least squares, closed forms | course chapter 04, EuRoC | none |
| `slamfoundry.fusion` | `tests/test_fusion.py`: GTSAM, SciPy, circle geometry | none: course chapter 23 takes KITTI 00's true poses and simulates wheels and GNSS | none |
| `slamfoundry.lio` | `tests/test_lio.py`: LAPACK, brute force, textbook Kalman update | course chapter 26, KITTI 00; `docs/known-issues.md`: `LIO` with an IMU on Hilti 2022 exp14 | `docs/native-kernels.md`: the kernel on KITTI 00 scans 1000 to 1149 |
| `slamfoundry.vio` | `tests/test_vio.py`: GTSAM, finite differences, simulator truth; `tests/test_smooth.py` for `smooth`: simulator truth, rendered images, finite differences | course chapter 20, EuRoC; `smooth`: five EuRoC flights; fisheye pairs: `docs/known-issues.md`, TUM-VI rooms 1 and 2 | `docs/msckf-diagnosis.md`: EuRoC V1_03, opened once (not `smooth`); `docs/known-issues.md`: a fisheye pair on TUM-VI rooms 3 to 6, tested once |
| `slamfoundry.dynamic` | `tests/test_dynamic.py`: OpenCV, TUM's associate.py, closed forms | course chapter 29, TUM fr3 | none |
| `slamfoundry.grid` | `tests/test_grid.py`: GTSAM, brute force, synthetic scenes | course chapter 25, KITTI 00 | `docs/native-kernels.md`: the kernel on scans not used before |
| `slamfoundry.maps` | `tests/test_maps.py`: Open3D, brute-force sampling | course chapter 28, KITTI 00 | `docs/native-kernels.md`: the kernel on scans not used before |
| `slamfoundry.semantic` | `tests/test_semantic.py`: scikit-learn, SciPy, brute-force Bayes | course chapter 30, KITTI 00 with SemanticKITTI labels | none |
| `slamfoundry.tsdf` | `tests/test_tsdf.py`: distances from formulas, Open3D's PLY reader | `docs/native-kernels.md`: TUM fr3 and KITTI 00 | `docs/native-kernels.md`: the CUDA kernel against Open3D on TUM walking_halfsphere |
| `slamfoundry.lidar_slam` | `tests/test_lidar_slam.py`: a made-up town with a known path | `docs/known-issues.md`: KITTI 00, 05, 06, 07 | `docs/known-issues.md`: KITTI 05, 06, 07, run once |
| `slamfoundry.odometry` | `tests/test_odometry.py`: made-up bags with known motion | `docs/known-issues.md`: 30 s of EuRoC V2_01 written into a bag | none |
| `slamfoundry.profile` | `tests/test_profile.py`: hand values, queueing formulas | course chapter 17, KITTI | none |
| `slamfoundry.system` | `tests/test_system.py`: hand values, numerical differences | course chapter 16, KITTI and EuRoC | none |
| `slamfoundry.compare` | `tests/test_compare.py`: p-values counted by hand and by SciPy | `docs/known-issues.md`: ORB-SLAM3 runs on three EuRoC sequences | none |
| `slamfoundry.eval` | `tests/test_eval.py`: evo, a worked example of Umeyama | course chapter 02, KITTI and EuRoC | none |
| `slamfoundry.exam` | `tests/test_exam.py`: GTSAM, a published hash | course chapter 36, EuRoC | none |
| `slamfoundry.reference` | `tests/test_reference.py`: made-up recordings with a known clock and scale | `docs/known-issues.md`: EuRoC V1_03 and TUM-VI, first checks FAILED | `docs/known-issues.md`: TUM-VI room3, after repairs |
| `slamfoundry.repro` | `tests/test_repro.py`: answers worked out by hand | course chapter 35, ORB-SLAM3 runs | none |
| `slamfoundry.score` | `tests/test_score.py`: evo, errors counted by hand | none | none |
| `slamfoundry.stress` | `tests/test_stress.py`: made-up recordings with faults counted by hand | none | none |
| `slamfoundry.consistency` | `tests/test_consistency.py`: closed forms, Monte Carlo | course chapter 32, EuRoC V2_01 | none |
| `slamfoundry.faults` | `tests/test_faults.py`: hand answers | course chapter 34, EuRoC V2_01 and V2_02 | course chapter 34: the runs on V2_02 |

## Versions

The version is in `pyproject.toml`, as MAJOR.MINOR.PATCH.

- public are the names of [the reference](api.md), the commands of `python -m slamfoundry` with their options and exit codes, and the files they
  write; names that start with `_`, `slamfoundry._native` and anything not listed there are not
- before 1.0: a PATCH release does not remove or rename a public name and does not change what a call means. A MINOR release may, and says so
- deprecation: a public name that is to go keeps working for one MINOR release and gives a `DeprecationWarning` that names what to use instead, then it
  is removed
- numbers: a repair that changes a result for the same input is named in the release, with the size of the change
- the names that the course's chapters use are frozen in `tests/surface.json` and do not go through this: they stay
