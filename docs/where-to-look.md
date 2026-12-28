# Which function do I call?

For someone who has a task and does not know the library yet. Each name is written as you import it: `vio.run_window` is `from slamfoundry import vio`,
then `vio.run_window(...)`. The docstring says what goes in and in which units, and the chapter explains why it works. Where the files
are, and which module may use which, is in [How slamfoundry is put together](architecture.md).

## Data of my own

| I have | I want | Call |
|---|---|---|
| a ROS bag, 1 or 2 | what is in it, and whether its stamps can be used | `io.bag.topics`; it warns of a clock that is not the recorder's and of headers without a stamp |
| the same | the messages as arrays | `io.bag.read`; its table `io.bag.DECODE` says what each type becomes |
| a scan from a bag | the time of every point | `io.bag.point_times` |
| `/tf_static` | where the sensors sit | `io.bag.static_transforms`, then `lookup` |
| a camchain of Kalibr | cameras, their place on the robot and the time offset | `io.kalibr.cameras`; compare `T_BC[:3, 3]` with the robot, and `size` with an image |
| an imu.yaml of Kalibr | the noise for an estimator | `vio.Noise(**io.kalibr.imu(path).noise)` |

## Sensors to motion

| I have | I want | Call | Chapter |
|---|---|---|---|
| stereo images and an IMU | the state at every keyframe | `vio.klt_tracks`, then `calib.init_from_vision`, then `vio.run_window`; `calib.run_vio` does the last two | 20 |
| the same, and little time per image | the same from a filter, with a covariance | `vio.run_msckf` | 20 |
| two calibrated cameras, not rectified | rectified images | `camera.rectifying_rotations`, `camera.rectify_map`, then `cv2.remap` | 07 |
| a rectified pair | the row offset that is left in it | `vo.stereo_row_offset`; `vio.klt_tracks` needs it | 10 |
| stereo images | odometry, or a map with loop closing | `vo.stereo_vo`, `system.run` | 10, 16 |
| matches between two images of one camera | the relative pose, without scale | `twoview.ransac_essential` on normalised points, then `twoview.relative_pose` | 09 |
| LiDAR scans | odometry | `lio.Odometry`; look at `lost` afterwards | 26 |
| LiDAR scans and an IMU | odometry with bias estimates | `lio.LIO` | 26 |
| two point clouds and a rough guess | the pose between them | `registration.register`; look at `stopped` and `weakest` | 24 |
| 2D scans | a relative pose with its covariance, an occupancy grid | `grid.match`, `grid.Grid` | 25 |
| radar returns with Doppler | the sensor's velocity | `exotic.doppler_ransac`; look at the size of the mask | 27 |
| an IMU log at rest | its noise densities | `imu.allan_deviation` | 18 |
| IMU samples between two images | one factor | `vio.imu_between` | 19 |
| a gyro and a camera | their rotation and time offset | `calib.calibrate_rotation` | 21 |

## Maps, with the poses given

| I have | I want | Call | Chapter |
|---|---|---|---|
| scans | which space is free, occupied or unknown | `maps.build`, then `state` of the map | 28 |
| depth images | distances to the surface, or a mesh | `tsdf.TSDF(v, trunc)`, then `integrate_depth` per image, `query` and `mesh` | |
| LiDAR scans | the same | `integrate_scan` per scan, with `registration.Cloud(P).N` as the normals. Without them distances on level ground come out about twice too large | |
| a mesh | a file that other programs read | `tsdf.save_ply` | |

## Graphs and least squares

| I want | Call | Chapter |
|---|---|---|
| a pose graph in the plane or in space | `graph.PoseGraph` with `factors.Noise`, then `opt.solve` | 13 |
| to read a g2o file | `graph.read_g2o` | 13 |
| a start for a pose graph whose odometry is far off, or whose solve does not converge | `certify.chordal_start` | 33 |
| a problem of my own, with several kinds of variables | a subclass of `factors.Factor`, `solve.Problem`, `solve.solve` | 13 |
| to know whether my Jacobian is right | `factors.check_factor` | 03 |
| to know whether the graph holds every variable | the `nullity` in the report of `solve.solve` | 23 |
| to survive wrong loop closures | `robust.gnc`; give `robust.fixed(w)` as the kernel when you ask for a covariance afterwards | 14 |
| proof that a pose graph's solution is the best one | `certify.sync_edges`, `certify.data_matrix`, `certify.from_rotations`, then `certify.certify` | 33 |
| bundle adjustment | `ba.BA`, `ba.solve` | 12 |

## Is the answer any good?

| I want | Call | Chapter |
|---|---|---|
| to read or write a TUM trajectory | `slamfoundry.io.tum.read_trajectory`, `write_trajectory` | 02 |
| to pair two trajectories in time | `eval.associate`; it takes two trajectories, or two arrays of seconds on the same clock | 02 |
| the ATE with alignment and pairing done | `repro.score(a.seconds(t0), a.T, b.seconds(t0), b.T)` with one `t0`, say `a.stamps[0]`. Otherwise each trajectory counts from its own first stamp, and a perfect estimate that starts late scores badly | 35 |
| the parts | `eval.align`, `eval.ate`, `eval.rpe`, `eval.kitti_score` | 02 |
| to know whether the noise I gave fits | compare twice the last cost of `opt.solve` with `dof` in its history | 05 |
| the covariance of a pose | `opt.marginal_cov(opt.hessian(graph, X), [graph.col[k]], 6)[0]` for pose `k` | 05 |
| to know whether a covariance is honest | `filters.nees` over many runs, against `consistency.band` | 32 |
| to compare a published error with repeated runs of my own | `repro.compare`, which can answer "cannot tell" | 35 |

## Two names for nearly the same thing

These pairs exist because the chapters build the first and the library outgrew it. In new code:

| Use | Rather than | Because |
|---|---|---|
| `graph.PoseGraph` | `opt.PoseGraph` | it does both SE(2) and SE(3) and accepts a `Noise` |
| `solve.solve` | `opt.solve` | for anything that is not a pose graph: several variable types, a rank test, a report object |
| `slamfoundry.core.lie` | `lie` | it takes stacks of poses, and SE(2), Sim(3) and SE_2(3) as well |
| `consistency.marginals` | `opt.marginal_cov` | for many poses of a large graph: it works from the sparse factor |
