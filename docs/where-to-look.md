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
| a bag with LiDAR scans, or with two cameras and an IMU | a trajectory file, without writing code | `slamfoundry odometry BAG -o out.txt`; in Python `odometry.lidar`, `odometry.stereo_inertial` |
| a LiDAR on a running ROS 2 system | odometry, tf and diagnostics as topics | `ros2/lidar_odometry_node.py` of the repository; how to start it stands at its head |
| the same, with an IMU | the same, of the IMU's pose and with z up | `ros2/lidar_inertial_node.py`; it has to start at rest, and under ROS has run on made-up recordings only |
| two cameras and an IMU on a running ROS 2 system | odometry, the keyframes, tf and diagnostics as topics | `ros2/stereo_inertial_node.py`; its two files are Kalibr's |
| `/tf_static` | where the sensors sit | `io.bag.static_transforms`, then `lookup` |
| `/tf` | where one frame is in another at a time | `io.bag.transforms`, then `lookup` with a stamp |
| a camchain of Kalibr | cameras, their place on the robot and the time offset | `io.kalibr.cameras`; compare `T_BC[:3, 3]` with the robot, and `size` with an image |
| an imu.yaml of Kalibr | the noise for an estimator | `vio.Noise(**io.kalibr.imu(path).noise)` |

## Sensors to motion

| I have | I want | Call | Chapter |
|---|---|---|---|
| stereo images and an IMU | the state at every keyframe | `vio.klt_tracks`, then `calib.init_from_vision`, then `vio.run_window`; `calib.run_vio` does the last two | 20 |
| the same, one image pair at a time, beside the sensors | the newest state | `vio.StereoInertial(io.kalibr.cameras(path))`, then its `imu` and `images`; it rectifies, tracks and starts by itself, and marks each state with `lost` and `piece` | 20 |
| the same, once the run is over | every keyframe's state from all of it | `vio.smooth` after `vio.run_window`, or `vio.StereoInertial(..., keep=True)` and its `smooth()`: one adjustment of the whole run, with points found again | 20 |
| the same, and little time per image | the same from a filter, with a covariance | `vio.run_msckf` | 20 |
| two calibrated cameras, not rectified | rectified images | `camera.rectifying_rotations`, `camera.rectify_map`, then `cv2.remap` | 07 |
| a rectified pair | the row offset that is left in it | `vo.stereo_row_offset`; `vio.klt_tracks` needs it | 10 |
| stereo images | odometry, or a map with loop closing | `vo.stereo_vo`, `system.run` | 10, 16 |
| matches between two images of one camera | the relative pose, without scale | `minimal.ransac_five_point` on normalised points, then `twoview.relative_pose`. It takes a plane and many wrong matches, and raises `ValueError` where unrelated matches would agree as well. The chapter builds `twoview.ransac_essential`, from eight points | 09 |
| the same, of a plane or from a camera that only turned | every pose that explains it | `twoview.ransac_homography`, then `twoview.decompose_homography` | 09 |
| points of a map and where an image shows them | the camera's pose | `minimal.ransac_p3p`, in the library's own code; `vo.pnp_ransac` is OpenCV's and about 25 times faster | 10 |
| samples of five matches, or of three points | every pose each sample allows, for a RANSAC of my own | `minimal.five_point`, `minimal.p3p`; whether a consensus beats chance: `minimal.false_alarms` | 09 |
| LiDAR scans | odometry | `lio.Odometry`, indoors with `voxel_src=0.25, voxel_merge=0.25`; look at `lost` afterwards | 26 |
| LiDAR scans of a drive that comes back to old places | a trajectory with loop closures | `lidar_slam.LidarSLAM`; print it afterwards, it says what was kept and why the rest was not. A LiDAR that does not see all round finds its loops too, where it comes back about the same way. `save` and `lidar_slam.LidarSLAM.load` carry a drive over to another process | |
| LiDAR scans and corrected poses | a map without the doubled walls of the drift | `tsdf.build(slam.trajectory(), scans, v, trunc)`, or `maps.build` for occupancy. Built again after loops: a map fused with old poses cannot be bent | |
| LiDAR scans and an IMU | odometry with bias estimates | `lio.LIO` | 26 |
| two point clouds and a rough guess | the pose between them | `registration.register`; look at `stopped` and `weakest` | 24 |
| 2D scans | a relative pose with its covariance, an occupancy grid | `grid.match`, `grid.Grid` | 25 |
| that grid | a map for a robot running ROS | `Grid.save("map.yaml")` | |
| radar returns with Doppler | the sensor's velocity | `exotic.doppler_ransac`; `ValueError` where chance would do as well | 27 |
| an IMU log at rest | its noise densities | `imu.allan_deviation` | 18 |
| IMU samples between two images | one factor | `vio.imu_between` | 19 |
| latitude, longitude and height | metres to the east, north and up | `gnss.Local(*first_fix).to_enu(fixes)` | 23 |
| an IMU and position fixes, from GNSS for example | the state and its covariance | `vio.Filter`: `propagate_interval` over `vio.imu_steps` up to the stamp of the fix, then `update_position` | 20 |
| keyframes and an IMU of a body that may stand still | the start of an estimator, or None if it moves | `vio.init_at_rest` | 20 |
| a gyro and a camera | their rotation and time offset | `calib.calibrate_rotation` | 21 |

## Maps, with the poses given

| I have | I want | Call | Chapter |
|---|---|---|---|
| scans | which space is free, occupied or unknown | `maps.build`, then `state` of the map | 28 |
| depth images | distances to the surface, or a mesh | `tsdf.TSDF(v, trunc)`, then `integrate_depth` per image, `query` and `mesh`. `SLAMFOUNDRY_CUDA=1` for the GPU | |
| LiDAR scans | the same | `integrate_scan` per scan, with `registration.Cloud(P).N` as the normals. Without them distances on level ground come out about twice too large | |
| a mesh | a file that other programs read | `tsdf.save_ply` | |

## Maps made from stereo images

| I have | I want | Call | Chapter |
|---|---|---|---|
| a map in a `system.KeyframeSLAM` | it in a file, and back in another process | its `save(path)`, then `system.KeyframeSLAM.load(path)`; `step` goes on where it stopped | 16 |
| such a map and one left image | where the camera was | its `localise(image)`, which returns `T_WC`, the number of points and the piece of the map; `T_WC` is `None` when the image is not found, which [happens often](known-issues.md) from another viewpoint | 16 |
| a run that lost its place | which poses belong together | its `pieces()`: frames of two pieces share no world until a loop joins them, and -1 is a lost frame; `trajectory(piece)` gives the poses of one | 16 |
| two such maps of one place, same camera and vocabulary | one map | `join(other)` of the first; it returns how many keyframes agree, 0 when the maps were not joined | 16 |
| a depth camera, or a network that gives depth | the same map with loops | `step(image, depth=metres)`, with a baseline of your choice in the constructor | |
| a place recogniser of my own | loops and relocalisation with it | an object with `W`, `describe(image, desc)` and `scores(v, V)` in place of the vocabulary; see `system.KeyframeSLAM` | 15 |
| a `place.Vocabulary` | it in a file | its `save(path)`, then `place.Vocabulary.load(path)` | 15 |

## Graphs and least squares

| I want | Call | Chapter |
|---|---|---|
| a pose graph in the plane or in space | `graph.PoseGraph` with `factors.Noise`, then `opt.solve` | 13 |
| to read or write a g2o file | `graph.read_g2o`, `graph.write_g2o`; for g2o itself with `rot_info="quaternion"` | 13 |
| a start for a pose graph whose odometry is far off, or whose solve does not converge | `certify.chordal_start` | 33 |
| a problem of my own, with several kinds of variables | a subclass of `factors.Factor`, `solve.Problem`, `solve.solve` | 13 |
| to use the position of an antenna that does not sit at the origin of the body | `factors.Position(..., arm=l)`, `l` in body axes | 13 |
| to know whether my Jacobian is right | `factors.check_factor` | 03 |
| to know whether the graph holds every variable | the `nullity` in the report of `solve.solve` | 23 |
| to know why a solve ended with NaN | `failures` in the same report: it names the factor and the measurement | 13 |
| to survive wrong loop closures | `robust.gnc`; give `robust.fixed(w)` as the kernel when you ask for a covariance afterwards | 14 |
| proof that a pose graph's solution is the best one | `certify.sync_edges`, `certify.data_matrix`, `certify.from_rotations`, then `certify.certify` | 33 |
| bundle adjustment | `ba.BA`, `ba.solve` | 12 |

## Is the answer any good?

| I want | Call | Chapter |
|---|---|---|
| to read or write a TUM trajectory | `slamfoundry.io.tum.read_trajectory`, `write_trajectory` | 02 |
| to pair two trajectories in time | `eval.associate`; it takes two trajectories, or two arrays of seconds on the same clock | 02 |
| the ATE with alignment and pairing done | `repro.score(a.seconds(t0), a.T, b.seconds(t0), b.T)` with one `t0`, say `a.stamps[0]`. Otherwise each trajectory counts from its own first stamp, and a perfect estimate that starts late scores badly | 35 |
| to know whether the reference itself can be trusted: its clock, its frame, the length of its steps | `reference.against_gyro` with a gyroscope, `reference.against_poses` with LiDAR or visual odometry; print the report | 21 |
| the errors of one estimate, how much of the reference it covers, and whether the reference holds | `slamfoundry score ref est`, from trajectories `score.score` | 02 |
| to know whether one system is better than another, or whether my runs cannot tell | `slamfoundry compare runs/ --ref ref/`; from numbers `compare.judge`, from trajectories `compare.compare` | 35 |
| how often a system lost its way and how long it took to come back | `slamfoundry score ref est --losses`; from trajectories `score.losses`, which also takes the `lost` flags of `lio.Odometry` | 02 |
| to know whether the stamps of an estimate are early or late | `slamfoundry score ref est --offset`, `score.offsets` | 21 |
| what a system makes of black images, missing frames, blocked scans, a gap or an offset of the IMU | `slamfoundry stress module:function`, `stress.stress`; `stress.kiss_icp` runs KISS-ICP on the same scans | 34 |
| to say what a verdict's sequences were used for | `slamfoundry compare --registry uses.csv`, a CSV file with `sequence,use,by,date,note` | 35 |
| the parts | `eval.align`, `eval.ate`, `eval.rpe`, `eval.kitti_score` | 02 |
| to know whether the noise I gave fits | compare twice the last cost of `opt.solve` with `dof` in its history | 05 |
| the covariance of a pose | `graph.PoseGraph.covariance(X, [k])` for pose number `k`; it warns when the residuals contradict the noise you gave | 05 |
| to know whether a covariance is honest | `filters.nees` over many runs, against `consistency.band` | 32 |
| to know whether an estimator claims a position or yaw it never measured | `consistency.gauge_info` with `vio.null_basis`, from a start that is known badly; the NEES cannot show it | 20 |
| to compare a published error with repeated runs of my own | `repro.compare`, which can answer "cannot tell" | 35 |

## Two names for nearly the same thing

These pairs exist because the chapters build the first and the library outgrew it. In new code:

| Use | Rather than | Because |
|---|---|---|
| `graph.PoseGraph` | `opt.PoseGraph` | it does both SE(2) and SE(3) and accepts a `Noise` |
| `solve.solve` | `opt.solve` | for anything that is not a pose graph: several variable types, a rank test, a report object |
| `slamfoundry.core.lie` | `lie` | it takes stacks of poses, and SE(2), Sim(3) and SE_2(3) as well |
| `slamfoundry.core.lie.SE2` | `graph.SE2` | for factors and `solve.solve`. `graph.PoseGraph` takes either; `graph.SE2` keeps the last digits of chapters 06 and 13 |
| `graph.PoseGraph.covariance` | `opt.marginal_cov` | it takes the numbers of the poses. `marginal_cov` counts only the free ones, so with pose 0 held it answers for the neighbour |
| `consistency.marginals` | `opt.marginal_cov` | for many poses of a large graph: it works from the sparse factor. It counts the free poses too: `graph.col[k]` is the block of pose `k` |
| `eval.associate` with two trajectories | two arrays from `seconds()` | the integer stamps share a clock, whereas `seconds()` counts from each trajectory's own start |

## In which order are the errors, and on which side?

A covariance, an information, a list of standard deviations or a prior only means something with the order of its rows and the side on which the rotation error acts.
Right means R_true = R Exp(phi), an error in the axes of the body; left means R_true = Exp(phi) R, in the axes of the world. The two agree only while R is near the
identity: phi_left = R phi_right. Rotation is in radians. No check notices a covariance in the wrong order, so compare with this table before you pass
one from one function to the next.

| Functions | Order | Rotation error | Translation error |
|---|---|---|---|
| `factors`, `solve.solve`, `opt.solve`, `graph.PoseGraph`, `ba.BA`, `graph.read_g2o` | (rho, theta) | right | in the axes of the pose, T Exp(d) |
| `registration.register`, its `H` | (rho, phi) | left | in the axes of the target, T <- [Exp(phi), rho] T; the turn is about the target's origin |
| `preint.preintegrate`, `vio.imu_between` | (phi, v, p), then (b_g, b_a) | right | in the axes of the first body frame |
| `vio.run_window`, `vio.Window`, `calib.run_vio` | (phi, p, v, b_g, b_a) | right | added, in the axes of the world |
| `vio.Filter`, `vio.run_msckf`, `vio.run_loose` | (theta, p, v, b_g, b_a) | left | added, in the axes of the world |
| `lio.LIO` | (theta, p, v, b_g, b_a) | right | added, in the axes of the world |
| `filters.run_attitude` | (theta, b_g, b_a) | right | none |
| `grid.match` | (x, y, theta) | the same in the plane | added, in the axes of the reference; `grid.cov_tangent` turns it into the first row's |
| `calib.calibrate_rotation` | (t_d, phi, b_g) | left | none |

GTSAM puts the rotation first: `lie.GTSAM_PERM` reorders a pose, `preint.GTSAM_PERM9` and `preint.GTSAM_PERM15` a preintegrated state.
