# Known issues

What is known to be wrong, untested or limited, beyond the failed checks that each chapter names at its top.

## Data

- EuRoC V2_01 to V2_03 do not match their published stereo calibration: rows are 1.8 px apart, where V1 and MH agree. One rotation between the
  cameras repairs all three; its cause is open (`tools/stereo_calib_check.py`). What it does to odometry cannot be settled on these flights:
  the three together show an effect of 4.3 mm over 2 s, and the same rotation changes V1_01 by 0.6 mm, at most 3.1. Chapters 10, 11, 12, 16, 20,
  21 and 32 use these flights
- The ground truth of KITTI 00 is too long at its start: 5.16 m over the first six frames, where scan registration gives 4.19 m and stereo cameras 4.28 m.
  At frames 100 and 1000 the three agree within about 2 %. How far the fault lasts has not been measured
- The orientation in EuRoC's reference of V1_01 is wrong by over 2 deg, as OpenVINS' documentation says: at rest the accelerometer's mean is 2.85 deg from its vertical, and 0.59 deg
  from that of the reference OpenVINS recomputed. On V2_01, V2_02 and MH_03 it is 0.5 to 1.0 deg. EuRoC's reference explains it by a bias of the accelerometer, 0.55 m/s^2 along y, where the same
  sensor has 0.04 to 0.14 on four other flights. A bias cannot turn the body's axes away from the gyro's, and they are 1.1 deg apart in both halves of V1_01, at most 0.2 deg on the others. The positions are not concerned
- Chapter 15 has no loop-closure data from outside KITTI and EuRoC
- Chapter 26, M4: rests on the sequence it was developed on, and a third of the frames stop at the iteration cap
- `gnss` was compared with GeographicLib and a published example, not with a surveyed track. On two KITTI drives the receiver's own velocities, summed,
  end up to 1.1 m from the converted fixes. GeographicLib's conversion gives the same distance, so the receiver disagrees with itself.
  The check allows 0.5 % and fails on drive 0052 of 2011_09_26: 0.26 m in 8.2 m, 3.1 %, with either conversion. On drive 0009 it passes, 0.33 % at most
- `graph.write_g2o`: in the plane GTSAM 4.2 gives another cost than `graph.PoseGraph` for the same file (275.87 and 277.00 on intel), because its residual is
  (x, y, theta) and not the logarithm (chapter 13). The check that both costs agree to 1e-6 therefore fails in the plane and passes in space. GTSAM gives the original and
  the written file the same cost on all four graphs tried. g2o itself has not read a written file
- `io.kalibr` finds a transform that stands under the wrong name only where the file holds `T_cn_cnm1` too. Of the 17 camera chains it was tried on, 8 do
- `io.bag`: on one recording of a real LiDAR (Hilti 2022, exp14_basement_2, a Hesai PandarXT-32, ROS 1) the message counts equal those of the bag's own index, the points and their times equal a decode of the raw bytes
  on six scans, and the times of each of the first 200 scans span 0.098 to 0.102 s in the order of its azimuth. The time per point of no other LiDAR was tried, and no ROS 2 recording of a real one.
  Compressed images were compared on 15 frames of the three cameras of Oxford Spires (JPEG) and on payloads of every kind that image_transport 2.5.5 writes: the same pixels as its own subscriber
  gives. A damaged place inside a JPEG file that still reaches its end is not seen, and comes out as a picture with wrong pixels: JPEG has no checksum, and OpenCV only remarks on it on stderr.
  A JPEG file of a Bayer mosaic is demosaiced after the loss of the compression. compressedDepth is read as PNG only, not RVL; its encoder has already set depth beyond 10 m to 0 (16UC1).
  Bayer and YUV were checked against cv_bridge and on mosaics made by hand, on no recording of such a camera; nv12, nv21, uyvy and yuyv by hand only. Livox' CustomMsg was read from messages
  packed by hand and from Hesai scans rewritten into it (odometry: the same 100 poses), on no recording of a Livox; offset_time is taken to count from the stamp of the header, so a driver
  whose stamp is not the message's timebase would shift the scan by the difference. `transforms` agrees with tf2 to 2e-15 m and 1e-15 rad on 2000 lookups in the /tf of M2DGR-plus Parking_02;
  it interpolates over any gap, as tf2 does, and reads the whole of /tf into memory. The ROS nodes of ros2/ take neither compressed images nor CustomMsg. A clock off by less than a second is not reported, because that looks like a slow message
- `io.bag` was checked in a simulator's recording: with the simulator's poses the points of 198 scans lie 1.6 mm (median) from the surfaces they form, and stamps shifted by 20 ms make that 2.4 to 2.9 mm. An error of the stamps well below 20 ms would not have shown
- The first check of the reader FAILED: `lio.Odometry` on its scans gave a path of 3.00 m where the robot had walked 1.16 m, and 5 % was allowed. The cause is the odometry's setting, below, and a robot that hardly moved: Open3D's registration gave 1.64 m on the same scans

## Estimators

- Chapters 20 and 32, MSCKF: overconfident in flight, because the accelerometer's white-noise density from the data sheet is too small there
  (`docs/msckf-diagnosis.md`). The default is still the data sheet's. The likelihood of the innovations finds a
  better value without ground truth: 10 to 17 times the sheet's on five EuRoC flights, where the velocity NEES falls from between 58 and 186 to between 1.3 and 4.4 (3 is right).
  Its check on a sixth flight, V2_03, fails: that flight needs a still larger value (steps 10 to 13 there)
- `vio.klt_tracks` and `vio.StereoTracker` assume images of equal brightness unless told otherwise. On V2_03 the right one is half as bright for long stretches, and the MSCKF is off by up to metres.
  `equal_exposure=False` corrects every pair and `equal_exposure=None` those whose mean or spread differs by more than 5 %, which is what `vio.StereoInertial` does. One gain for the whole image: vignetting is not covered
- `vio.StereoInertial` has run on nine EuRoC flights, on TUM-VI rooms 1 to 6 and on rendered images. On the recordings the camera and the IMU share a
  trigger or their stamps are aligned, so a time offset and stamps between the IMU's samples are tested on rendered images alone. Mono-inertial use is
  untested, and a pair of one radtan and one equidistant lens is refused
- With equidistant (fisheye) lenses `vio.StereoInertial` keeps 90 deg of the view (`vo.stereo_rectify`). The first rule, the lens' own focal length (107 deg
  on TUM-VI), FAILED its limit of 0.10 m: 0.111 m on room 1 and 0.103 m on room 2. The present rule was chosen on these two rooms, where it gives 0.08 to
  0.09 m, and then met rooms 3 to 6 once: 0.095 m on room 3, and on rooms 4, 5 and 6, opened for this test only, medians of three runs of 0.051, 0.080 and
  0.045 m. No stretch is lost for 1 s or more, but up to 24 states of a run are marked `lost` where a dim bare wall fills the view. ORB-SLAM3 publishes
  about 0.01 m. `vio.smooth` on the same tracks gets 0.009 to 0.019 m, so the error is the drift of tracks that live 2 to 3 keyframes. One lens pair and
  one building: where little is straight ahead, the part of the view that is given up may be the part that was needed
- `vio.StereoInertial` marks its states `lost` when nothing was tracked for 0.5 s, and starts a new piece after 5 s. It counts tracks and nothing else: corners tracked on noise, or on something that moves with the body, pass for sight. Up to
  0.5 m of error is there before 5 s are over (V1_01). A new piece has its own origin and yaw, and nothing joins it to the one before; `odometry.stereo_inertial` and
  `slamfoundry odometry` give out the piece with the most keyframes and name the times of the rest in their notes
- `vio.StereoTracker` with `equal_exposure=False` gains nothing from `SLAMFOUNDRY_CUDA=1`: `match_exposure` works on arrays, so all of its image work stays on the processor. With `None` only the pairs that differ go there,
  12 % of the stereo pairs of V1_01, V2_01 and V2_02
- `sensors.imu.imu_faults`, which `vio.StereoInertial` runs on every sample, names a reading at the end of the range, an axis stuck for 10 samples, a gap and a step of
  more than 5 rad/s or 40 m/s² between two samples. It reports nothing on five EuRoC flights and TUM-VI rooms 1 to 3, but the margin is small: on MH_01 the
  accelerometer itself steps by up to 35.9 m/s² and reads up to 60.1. A smaller step passes, and so does a smooth excursion: the 55 m/s² that sends `lio.LIO` off
  (below) changes by at most 7.3 m/s² between two samples and is inside the ADIS16448's 18 g, so it is found only with an `acc_range` under its 46.5 m/s² on one
  axis, a limit of the car and not of the sensor. Data without noise is reported as stuck, and a stuck axis whose driver adds dither is not. No fault of a real
  sensor was among the recordings: the faults it was tried on were put in by hand. `StereoInertial` leaves out the one sample of a jump or a full-scale reading.
  While an axis is stuck or stays at the end of its range it takes that sensor for so noisy that the images decide. An axis held for 1 s then cost nothing that shows: twelve cases on V1_01 and
  MH_03, not used before, ended at 0.045 to 0.047 m and 0.19 to 0.20 m, clean 0.045 and 0.19; without it two of them ended 4 and 9.5 km off. With no images in that time nothing holds the pose, and
  a sensor of a smaller range than `imu_range` says is trusted at its limit until the reading has stood still for 10 samples. A real jolt over 40 m/s² loses its first sample too
- `vio.StereoInertial` and `KeyframeSLAM` measure the row offset on further pairs until 80 matches that agree within half a row stand behind it. With the first 10 pairs blurred and a known offset put in, the first estimate was off by 0.13 to 1.4 rows and the final one by
  at most 0.025 (EuRoC MH_01 and V2_01, KITTI 07; KeyframeSLAM on KITTI 07 went from 8 pieces to the 3 it has when told the offset). One pair's estimate moves from pair to pair however many matches it has: 0.04 to 0.14 row (standard deviation) on good pairs of
  seven recordings, 0.24 on V2_02 and 0.47 on V2_01, so "right within 0.1 row" holds against the pair a run starts on, not against the flight. The 80 was chosen after a look at these numbers. Open: a camera at rest with a poor view counts the same features again and again; KeyframeSLAM keeps the points it made
  under a provisional offset; `vo.stereo_vo` and `ba.stereo_vo_ba` still measure once, on the first pair
- `vio.init_at_rest` cannot separate a tilt from the accelerometer's bias across gravity: 0.4 to 0.9 deg at the start of three EuRoC flights,
  up to 1.6 deg at a later rest. Its check allows 1 deg and fails on V1_01 with 2.7 deg,
  against the reference whose orientation is wrong there (above). It sees a turn or a motion of the points above 0.0025 rad/s: at 20 m from everything
  in view a drift of 5 cm/s is taken for rest. Its limits were set on the flights it was tested on
- `vio.StereoInertial` finds a `T_BC` that is turned round after 2 to 7 s on five EuRoC flights, once the body has turned enough; the states before that are wrong. It cannot find one whose rotation is its own
  inverse, such as none at all, or any other error of `T_BC`
- One run of the tracker per flight says little about small differences: on MH_01 noise of one grey level in the images moves the MSCKF's ATE by 13.5 % (standard deviation, six runs)
- Until 28 December 2026 `vio.Window`, `vio.Filter` and `vio.run_msckf` gained information along global position and yaw that no measurement gives, and with `fej=False` they still do: after 20 s of
  simulated flight 211 to 529 times (window) and 1028 to 1632 times (MSCKF) what a start known to 1 rad, 1 m and 10 m/s held, against 1.0003 and 1.0000 at most with first estimates, now the default
  (`tests/test_first_estimates.py`). This list said before that the window's covariance is honest without them. That holds only for a start that is known well, and there the NEES cannot show the fault: over 64 flights
  of 30 s it is the same with and without (`tools/window_nees.py`), because the start's own information is larger than the one gained.
  On V1_01, V2_01, MH_01 and MH_03, six tracking runs each, first estimates move the window's ATE by -2.7 to +2.8 mm and lower its yaw error on all four, by 28 to 33 % (`tools/window_flights.py`). Four flights do not show
  that this holds on others. The velocity's NEES on them stays 20 to 40 times too high
- `faults.loop_stage` and `faults.loop_test` call a loop false by the odometry's one-step noise, which has to come from the same kind of flight. With the noise of clean V2_01 runs, four of six clean V2_02 runs have a true loop over the
  99 % bound, and one of six had one while the window was worse on V2_01 (chapter 34, `gate_cause.py`). Steps are added as independent, and the window's drift over 75 keyframes is up to 2.1 times that
- `vio.Window(imu=False)` keeps `fej=False` unless told otherwise. Over six tracking runs each, first estimates are better on V1_01 (0.83 to 0.61 m) and MH_03 (0.30 to 0.13 m) and make no difference that is seen on V2_01,
  MH_01 and V2_02
- `vio.Window` with an IMU marginalises every landmark of its oldest keyframe. Keeping those the newest keyframe sees, as the stereo-only window does, was tried on 29 December 2026 and is worse: ATE 1.37 times as large over five EuRoC
  flights in `run_window` (12 runs each) and 1.40 times in `StereoInertial` (4 runs each), with the yaw NEES further from 1 and the position NEES closer. Why is not known
- No square-root form is used by `vio.Window`, `vio.Filter` or `lio.LIO`, and in double precision none is needed (compared on 29 December 2026). Against 60-digit arithmetic on EuRoC V1_01, V2_01,
  V2_02, MH_01 and MH_03 and on made-up rest, straight line and pure rotation, the window's prior and step are within 2e-8 (the step in units of its sigma) and its sigmas within 3e-5, the MSCKF's step
  and sigmas within 1e-10, and the LiDAR-inertial filter's, on made-up scenes only, within 2e-12, with no rank decided differently. The 60 digits ran over all of V1_01, V2_01 and the made-up motion
  and over parts of the other flights, and the window was compared at every 25th marginalisation (every 10th made-up). One window failed, for lack of information and not of digits: stereo-only on
  V2_01, at marginalisation 1075 at the landing, the newest keyframe shares two landmarks with the others. `covariance` still returns finite sigmas there, up to 6000 (rad or m), which mean nothing;
  `report.weakest` says weak. Single precision was tried on double Jacobians rounded to float32, not in a float32 estimator. With an IMU today's formulas fail on every run, while a QR form stays
  within 0.2 % of a sigma in the step and 0.03 % in the sigmas. Stereo-only, today's formulas are off by more than 1 % at some windows of six of the eight runs from rounding alone; the sigmas of the
  QR form are within 5e-6 of those of the same rules in double (the window above apart), but single precision's rank cuts and the lack of the landmark ridge move them by up to 73 %, and other cuts
  were not tried. The window takes about a fifth of the time of `vio.StereoInertial` (MH_01, V2_01), so single precision could save at most about a tenth of that time, and the roughly doubled
  arithmetic of QR would take that back (counted, not measured)
- `vio.StereoInertial` on EuRoC (six runs each), where its ATE comes from: on MH_01 (105 mm) the path is 1.8 % short, and a fit that may scale leaves 73 mm; on MH_03 (180 mm) scale does not matter (180 mm), and with the reference's
  translation from image to image and the estimate's orientation 79 mm remain, so most of it is in the translation steps. On neither do a few bad seconds carry it (the worst 1 % of them hold 6 to 7 % of the squared step error)
- Chapters 10, 12 and 29: a tracked point keeps its latest descriptor. For odometry this is no loss that one run per dataset shows: chapter 16's
  system without loops has an ATE of 8.74 m with it and 7.04 m with a representative descriptor on KITTI 00, and 0.049 and 0.064 m on EuRoC V2_01.
  It costs matches when the camera comes back to a place, which these odometries never use; `slamfoundry.system` keeps the representative one
- `slamfoundry.system` asks since 25 December 2026 that the verifications of a loop agree (`Settings.loop_agree`, chapter 16). This refuses the wrong loop that bent EuRoC MH_03 by 24 cm, but the share of 0.1 was
  chosen on that flight, and a refusal delays a loop: the median of V2_02 rose by 5.6 mm, 0.1 mm more than the limit set before the test. A wrong pose that is confirmed twice still passes. In one of 54 runs of MH_01 with one grey level of noise
  added to the images, one of the 27 with the second matching of the next point, two loops 0.82 and 1.14 m off the reference were accepted: ATE 0.23 m, no other run above 0.05 m. The loop check does not use the tracker
- Since 29 December 2026 `KeyframeSLAM` and `LidarSLAM` apply a solve of the pose graph only if it passes `optim.graph.refusal`. The test guards the map against a failed or stopped solve and against a correction that the odometry
  cannot account for. It is weak against a wrong loop over a long way, where a right correction can be larger than a wrong one. Each recorded loop of KITTI 00 and EuRoC V1_01, V2_01 and MH_03 (58 loops) was moved by a fault and closed
  again: `KeyframeSLAM` refused 4 of 58 moved by 0.8 m, 36 of 58 moved by 5 m and 57 of 58 turned by 180 degrees. All on KITTI 00 that were moved by 0.8 or 5 m passed, because right loops there correct up to 12 m. A loop that joins two
  pieces has no way between its ends, so its size is not judged. `Settings.drift`, 0.05 m per metre and 0.05 degrees per metre, was chosen, not fitted; the right loops needed at most 0.42 % of the way. `LidarSLAM` on KITTI 00 with one
  loop only (14 loops tried) applied all of them when moved by 0.8 or 5 m, which shifted keyframes by up to 7.3 m, and stopped all of them when turned by 180 degrees; a wrong copy of one loop added to its 139 (three loops, the three faults) is dropped by the choice of the loops
- That check made `KeyframeSLAM` worse between 29 and 30 December 2026. On EuRoC V2_02 the tracker sometimes slips by 10 to 28 degrees without noticing it, and the check then refused the right loops that would have repaired the map (each within
  0.14 m of the reference): of 20 draws with one grey level of image noise, four ended at 0.25 to 1.19 m instead of 0.10 to 0.22. Now a loop refused only for the size of its correction is held, and a second one, of another
  place, that says the same about the odometry (`pipeline.system.loops_agree`) lets both in: the four end at 0.07 to 0.20 m. On twelve of the 20 draws, not looked at before, the rule was judged; only one of them needed it (0.25 to 0.07 m, 0.10 without any check).
  33 other runs (V2_02, V1_01, V2_01, MH_01, MH_03, KITTI 00) kept every bit, and the wrong loop of 1.04 m that the check had stopped on MH_01 is still refused. Of 28260 pairs of loops with independent errors 2 agreed. What stays: until the second loop comes the map is bent, a right loop with no second one is
  refused for good, and two loops that take the same two places for one another are told apart from a slip only while they see the same map points, so a long building with repeated rooms can pass
- `LidarSLAM` can refuse a right loop when it is the only one and the odometry drifts more than `Settings.odo_sigma` allows times `Settings.doubt`. On the simulated town of the tests every one of the 17 loops alone is refused with a
  doubt of 5 (the default) and of 7, and accepted with 8; all 17 together are applied. On KITTI 00 none was refused
- How often a wrong loop passes that check was counted on 29 December 2026: 48 runs of `KeyframeSLAM` (V1_01, V2_01, V2_02, MH_01, MH_03 and KITTI 00, eight draws of one grey level of image noise each) accepted 645 loops.
  Against the reference, 21 are more than 3 deg, or more than 0.3 m and 5 % of the scene's depth, off. In 17 of them, all on MH_01 and MH_03 and all by rotation alone (3.0 to 3.9 deg, at most 2 cm), an estimate from the two stereo pairs
  alone agrees with the loop within 0.4 deg, so the reference is most likely off there: do not judge a loop's rotation to a few degrees against it on these two flights. Of the other four, that estimate calls one wrong too (V2_02,
  0.48 m and 5.7 deg) and cannot decide three. At one to three wrong loops in 48 runs, showing that a change of the check halves them takes several hundred pairs of runs. No change to the check has been tried
- `KeyframeSLAM` by default looks for the map's points in a frame once, where the constant-velocity prediction puts them. On EuRoC V2_02 4.4 % of the poses it gives while it runs take a step that differs from the reference's by more than 5 cm or
  2 deg (mean of 13 runs). `Settings(rematch=True)` matches the map again from the pose found, refines on the pairs within 8 px and keeps the pose with the most inliers; the keyframe rule still counts what the first matching found. On V2_02 that took
  the share to 1.4 %, the median ATE from 8.6 to 7.0 cm and the lost frames from 7.5 to 0.9 a run; V2_02 and MH_01 chose the rule. On fresh draws of one grey level of image noise (29 December 2026), such steps a run fell from 3.4 to 2.3 on MH_01
  (70 pairs of runs), from 4.3 to 2.9 on V2_01 (50), from 19.9 to 5.8 on V1_01 (13), from 24.7 to 12.8 on MH_03 (6) and from 197 to 61 on V2_03_difficult (6). The geometric mean ratio of ATE was 1.00, 1.05, 1.04, 0.97 and 0.55, the upper
  95 % bound on the first three 1.07, 1.12 and 1.10. On V2_03 both forms lose 45 to 46 % of the frames and their ATE, over the frames that are left, is 0.4 to 0.9 m in the median. A frame takes 1.24 times as long on MH_01 and V2_02 (totals, one thread).
  It is off by default: chapters 16 and 17 were measured without it
  Whether it should be on by default was measured again on 30 December 2026, 19 runs with and 19 without. It stays off. On V2_02 (12 draws) the ATE was 1.14 times as large in the median (limit set before: 0.80), 0.04 to 0.15 m against
  0.04 to 0.10, and on MH_03 one of 5 runs took a loop that is 0.63 m wrong (0.096 m against 0.055). It is better at not getting lost: 5 frames in all against 204, 189 of these in three runs of V2_02. On KITTI 00 the ATE fell from 1.52 and 1.55 m to 1.40 and 1.37. So turn it on where
  a lost frame costs more than a few centimetres
- With the second matching, one blurred frame near the end of MH_01 was still lost in 7 of 70 runs, against 2 of 70 without it. With the keyframe rule counting the final inliers it was lost in 23 of 27: the rule then fired later and the newest
  keyframe was 3 or 4 frames old there instead of 1 or 2. A second rule, a keyframe also when the first matching found under 0.7 of the final count, gave 0.7 % and 3.7 cm on V2_02 and was not taken, because it makes more keyframes and the choice
  had been fixed that way before the runs; it has not been run on fresh draws. In one of the 70 MH_01 runs with the second matching a loop 1.04 m and 10.8 deg off was accepted and the ATE went from about 3 to 20 cm. That was before the test of a loop's correction (`optim.graph.refusal`): run again with it, the loop
  is refused, its correction being 1.26 times what the odometry's noise allows, and the ATE is 3.4 cm. One case, and no wide margin
- `KeyframeSLAM.localise` finds an image only from near where the map was made. In the map of V2_01 it found 81 of 82 frames of V2_01 between keyframes, but 178 of 462 images (39 %) of V2_02, another flight in the same room. No pose found was
  wrong by more than 0.21 m, and none of 200 images of the machine hall was found. Of 100 of those images 64 were missed: 3 of them are found when every keyframe is a candidate instead of the three with the most similar words; for the other 61 no keyframe
  gives the 50 points that are asked for. Their nearest keyframe is 1.4 m and 9 deg away (medians), against 0.5 m and 4 deg for the images that were found. Asking for 12 points gave 29 more right poses and 5 wrong ones.
  All this is one room and one pair of flights
  On 30 December 2026 the cause was looked for, first with 2000 features an image instead of the 1200 above. The words are not at fault: with 10 or 30 candidates instead of 3, or with the five keyframes nearest by the reference, no more than 1 % more images are found. A missed image has 36 matches to the map in the
  median and 8 that agree, a found one 169 and 106. With 1200 again, searching the map a second time round the rough pose found 269 instead of 178 of the 462, four of them 0.27 to 0.42 m off; giving a pose only where its own standard deviation is at most 0.5 % of the
  depth left 232, the worst 0.21 m off. On flights not used for that choice it did not hold: 290 against 271 of 526 images of MH_03 in the map of MH_01, and 121 against 135 of 609 images of KITTI 00 (156 of them within 10 m of the map), so it is not in the library.
  On MH_03 the present code gave two poses about 1 m off, which the uncertainty would have shown: do not take a single answer of `localise` for certain
- `KeyframeSLAM`: until a loop joins two pieces of a map, nothing says where one lies in the other. After 60 black images from frame 800 of KITTI 00, frames 0 to 1499 come out as two pieces that score 0.99 and 0.63 m each on
  their own. Before 28 December 2026 they were given as one trajectory, 19.58 m off, without a word. `trajectory()` now gives one piece, NaN for the frames of the others, and a warning; `pieces()` and `localise` name the piece
- A lost frame keeps a predicted pose, which can be far off: with the 60 dark frames in it, that drive has an ATE of 4.8 m after the loop at frame 1569 joined the pieces, and 2.7 m without them. Score the frames where `pieces()` is not negative
- `Settings.grace`, 5 lost frames before a new piece may start, and `min_seed`, 100 stereo points, were chosen, not fitted. They cost five frames when the place really changed: chapter 16's jump from frame 199 to 4400 now loses
  6 frames, not 1, and its ATE with them is 14.3 m, 0.43 m without them (0.41 m before)
- `KeyframeSLAM` is lost for the last 4.7 s of EuRoC V2_01, after the landing, and says so. The camera then stands in front of a carpet that fills the lower part of the image: 93 % of
  the corners lie on it, and 12 to 52 points find a stereo match where a new piece asks for 100, against 566 to 754 in flight. A larger limit on the disparity gives no more. `vio.StereoInertial` goes on there
- With `Settings(reloc=False)` a lost frame still becomes a keyframe at its predicted pose, as in chapter 10's odometry, and the map counts as one piece
- `KeyframeSLAM.join` needs both maps to be good. Of V2_01 and V2_02 in one Vicon frame it found 87 keyframes that agree, each within 0.17 m of the reference, but the second flight begins 0.31 m and 4.8 deg off in the joined map, where 0.21 m
  and 2.28 deg were allowed before the run: its own map is wrong by 9.5 deg after 300 frames. On the start of KITTI 00 the joined half is 3.11 m and 2.13 deg off, where 1.5 m and 2.0 deg were allowed. Joined with matches
  taken from the reference instead of found, the errors are 0.34 m and 4.8 deg, and 2.73 m and 2.5 deg: the drift of the two maps, not the matching. Points that both maps have are not merged, and of two long maps only the keyframes near the best agreement count
- `KeyframeSLAM.step` takes depth images, but only for ORB features, and `profile.TwoThreadModel` passes on stereo pairs only
- `KeyframeSLAM.localise` refuses an image of another size, not one of the same size from another camera or not rectified
- `KeyframeSLAM` has more error than ORB-SLAM3 over all of KITTI 00: ATE 1.54 against 1.19 m and KITTI translation 0.85 against 0.68 %, medians of 5 and 3 runs, loops on in both
  (`benchmarks.md`). On two drives that no part of the library had seen it is 1.68 against 1.05 % on KITTI 09 and 0.63 against 0.66 % on KITTI 10, where the runs cannot tell the two apart. Its distances are too long: over pieces of
  100 frames the path is 1.2 % longer than the reference's on KITTI 05 and 1.4 % on 06, where that of LiDAR odometry is within 0.2 %, 0.7 % on 09 (ORB-SLAM3 0.4 %) and 0.0 % on 00 (the next entry has the cause). On V2_01 and V2_02 five runs cannot tell the two apart, and on V2_02 one grey level of image noise moves our ATE from 4.7 to 22 cm
- `KeyframeSLAM` takes the calibration of a stereo pair as given, and a small turn of one camera against the other makes every distance wrong. A disparity off by 0.1 px makes a path on KITTI some 0.7 % longer or shorter. On KITTI 05 and 06 the
  disparities are about 0.2 to 0.3 px smaller than the LiDAR's points say, on 00 and 07 by less than 0.1 px (good to 0.1 px), though 05, 06 and 07 share one calibration file; the matcher is right to 0.02 px on images moved by a known amount.
  With the LiDAR's correction the length error falls from 1.5 to -0.1 % on 05 and from 1.4 to -0.8 % on 06. The images alone can find such a turn from near and far points that must fit together, but not well enough: with that estimate
  the drift on 06 fell from 1.62 to 1.01 % and rose on 07 from 1.14 to 1.24 %, because the estimate is itself off by about 0.08 px on three of four drives. So nothing is corrected. Why ORB-SLAM3's path on 09 is less too long than ours
  is not explained. If lengths matter, compare a few depths with a measured distance, and calibrate the pair again if they differ
- `vio.StereoInertial` has more error than ORB-SLAM3 with two cameras and an IMU on V2_01 and V2_02: 4.4 against 3.6 cm and 4.1 against 2.2 cm with loop closing off there. ORB-SLAM3's
  file holds poses as corrected after the run and ours are as given out. With both corrected, ours by `smooth()` and at its keyframes, it is 3.0 against 3.7 cm on V2_01 (p = 0.008), and
  on V2_02, 1.3 against 1.4 cm, and V2_03, 5.5 against 3.7 cm, five and ten runs cannot tell the two apart (`benchmarks.md`). What is left of the gap is in the poses given out during the flight: an old place is not recognised there. Running `smooth()` during the flight does not close it. On
  31 December 2026 it was called every 10 s of V1_01, V2_01 and V2_02, and the live poses were moved by its newest result: the ATE went from 4.5 to 4.0, 4.6 to 5.3 and 4.1 to 5.4 cm with results 10 s old, and fell by 3 % in the mean with
  results without any delay. The adjusted past has the right shape, but its newest end still moves by 0.3 to 7 cm as later images come in, and that is the end from which a live pose starts
- Where the two cameras differ in brightness, `vio.StereoInertial` corrects the pair (from 5 % on). On V2_03, where the right image is half as bright for long stretches, the ATE of the keyframes is 96 to 115 mm with it and was
  2.0 to 3.1 m without (five runs each). It was found on V2_03, and on three flights not looked at before, MH_02, MH_04 and MH_05, it does no harm: the medians of eight runs are 0.998, 1.055 and 0.963 times those without it. No fresh
  flight with such a difference in brightness was at hand, so the gain itself rests on V2_03 alone, and a share of the pairs there still finds too few matches
- `vio.smooth` is a batch job after the run, not a loop closer beside it: one core solves, and the cost grows faster than the length of the run. V2_02 (117 s, 1174 keyframes) takes under a minute and
  about 0.7 GB, MH_01 (184 s, 1841 keyframes) a few minutes and 1.9 GB for the whole process (1.0 and 3.9 GB before 31 December 2026, the same results to the last bit). The peak is now reached while the reduced matrix is factorised.
  On MH_01 half of the time is its sparse Cholesky factorisation and a fifth its assembly (`native-kernels.md`, "The reduced camera matrix"). `StereoInertial(keep=True)` keeps about 190 kB per keyframe for it and gives none back before a new piece. It looks for a lost point only from views within 1 m and 32
  degrees of where the point was tracked, so a place passed in the other direction gives nothing. It starts from the states it is given and drops what does not fit them, so states that are far off
  lose their points. It corrects the newest piece only, and gives no covariance
- `lio.Odometry` reports scans `lost` that are not: on KITTI 09, held out until then, 1.25 s, because the scans matched 0.46 to 0.49 of their points and `min_share` is 0.49, set on KITTI 00. Their steps were off by 1 to 5 cm, as before
  and after. And it misses errors: with a handheld LiDAR alone in a basement (Hilti 2022 exp14) 196 of 669 scans end a second whose turn is wrong by more than 2 deg, and 28 scans are marked. How far a scan's pose lies from the
  predicted one goes with the error there (rank correlation 0.85), the matched share hardly (0.24). A start of the registration from the true motion leaves 174 of the 196.
  Since 30 December 2026 such a pose, more than 4 deg or 1 m from the prediction, is in doubt: `jumped`, and `weak` in `health()`. It was meant to count as lost. On a second recording kept back for that question (exp18) this found
  40 of 50 wrong stretches where `lost` found 25, but marked 5 of 316 good scans, 1.6 % where 1 % had been allowed beforehand. At all five the reference's own motion changes by 3.3 to 7.0 deg from one scan to the next: no
  fixed limit tells a wrong registration from a fast hand. On exp14, where the limit was chosen, it found 33 of 35 and marked none of 316. The limit is for some 10 scans a second. For a handheld LiDAR use `lio.LIO` with the IMU
- The reference of KITTI 00 has a constant step of 0.86 m for its first 14 scans, where the cameras, `lio.Odometry` and KISS-ICP all find the car gaining speed from 0.69 to 0.85 m a scan
- `lio.Odometry` drifts more than KISS-ICP on KITTI 00, 1.00 against 0.91 % in KITTI's translation measure, although its ATE is lower (3.66 against
  3.95 m, without loop closing). That is on the scans as KITTI gives them; with the vertical angle of their beams corrected on both sides ours is at
  0.52 and KISS-ICP at 0.53 %. KITTI 09 and 10, which nothing here had seen, say the same: 1.10 against 0.87 and 1.43 against 1.39 % as published, 0.52 against 0.54 and 0.51 against 0.51 % corrected. The larger part of the gap is which point a voxel of the registration cloud keeps: the first in array order, in KITTI's
  files the highest beam's. On the first half of the drive KISS-ICP, given our two thinnings, drifts in rotation as much as we do.
  `src_central=True` takes the point nearest the voxel's centre; on frames 2270 to 4540 it gives 0.83 % against 0.97, KISS-ICP 0.78. It is off by
  default, so that results stay as they were, and it moves the footing of the share limit: one of 150 scans from elsewhere in the city then matched
  0.50 of its points, where `min_share` is 0.49 (by default at most 0.47 on the same scans). With the times of the scans given to `step`
  it drifts less in all of 16 drives, 15 of them with 10 or 30 % of the scans left out, and loses fewer scans, 137 against 196. Without the times it finds its way after a gap less often, at 724 of 800 gaps of 1 to 5 scans against 748.
  `LidarSLAM` takes it with `odometry=lio.Odometry(src_central=True)`; `odometry.lidar` does not offer it.
  With an IMU (`lio.LIO`) no run has judged it. On 31 December 2026 it was tried as the default, with the scans' times and `min_share` 0.51 found as 0.49 was, on KITTI 00, 05, 06 and 07, three starts each. It FAILED: on the scans as published the drift falls
  on every drive, by 4.9 % in the mean where 5 were asked, but the ATE rises by 6.6 % (5 allowed) and 15 scans are lost instead of 8. So it stays an option
- The maps of `KeyframeSLAM` and `LidarSLAM` grow with every keyframe and have no limit: the keyframes are what a loop is closed against. Over all of KITTI 00 (4541 scans, 3.7 km) `LidarSLAM` ended near 530 to
  580 MB in two runs and grew by 79 MB per 1000 scans, most of it the points of the keyframes. Over the first 2000 stereo pairs (1.5 km) `KeyframeSLAM` ended near 380 MB and grew by 106 to 111 MB per km over the
  second half; it was not run further. The odometry's map is bounded by `max_range` (70 000 to 150 000 points on this drive): over the whole drive `lio.Odometry` took 100 to 160 MB and `lio.LIO`, with an IMU made up
  from the odometry's path, 150 to 180 MB. After scan 500 `lio.Odometry` still grew by about 5 MB per 1000 scans, of which the arrays and objects alive are 0.5 (poses and judgements); the rest is freed memory that
  glibc keeps, and `malloc_trim` gave all of it back. `python tools/map_memory.py` measures it
- Chapter 06, N1: an EKF told odometry 4 times too noisy and measurements 4 times too precise is worse than the linear prediction allows
- Chapter 07: beside the road, stereo and Velodyne differ by a median of 7 to 8 cm at 3 to 7.5 m, on hedges and parked cars; why is only partly known
- Chapter 11: no semi-direct odometry works. The direct alignment without a motion prediction loses to features at low contrast (X2r); started from the previous motion, as `direct_vo` does, it does not
- Chapter 26: `lio.Odometry` and `lio.LIO` keep a scan out of their map when it matches less than 0.49 of its points and a fifth less than the last scan that went in, or less than a fifth below min(largest share in the map, 0.49). So a scan with a share between
  0.39 and 0.49 is reported `lost` and can still go in. The limit is not strict because a strict one changes clean runs: on KITTI 00, with only scans of 0.49 or more let in, 8 scans are lost instead of 2, the drift goes from 0.513 to 0.527 % and poses move by up to 1.8 m.
  With `min_share` above every share that a sensor reaches, the floor lies a fifth below the best share in the map: on the first 500 scans of KITTI 00 with `min_share` 0.999 this begins a second new map, at scan 296. Both limits come from one drive. A foreign scan that matches more goes in: in a simulated room one with
  a share of 0.52 did, and the next pose was 5 m off. With half of the points of 150 scans of KITTI 00 taken from elsewhere in the city, 18 (`Odometry`) and 17 (`LIO`) of them matched 0.49 to 0.53 and went in; no limit on the share separates these from right scans. In a made-up room
  or corridor, where the foreign half lies on the same floor and walls, most went in. Their harm on KITTI is small or none: at every 5th scan of six stretches of 600, 43 of them, up to 10 to a
  stretch, left the position error 0.04 m above that with the same scans forced out (higher in five of six), and 155, up to 31 to a stretch, 0.005 m below it. A test by free space was tried on 30 December 2026
  and is not in the library: keep a scan out of the map if more than 1.7 % of its points lie in front of surfaces that the map holds. Judged against a map that it had not touched, it refused 57 of 57 such scans of
  KITTI 00 and none of 2271 right ones. Run over the whole drive it refused 21 right scans, up to 11 in a row, because the map stands still while it refuses; 25 scans were lost where 1 was, and a new map
  began. Leaving out only the points in front let 91 to 94 % of the foreign points in. In the corridor the test found 20 of 150. After three refused scans in a row the next one begins a new map and a new piece, and the old map is taken up again only if a scan matches it before any has matched the new one.
  Of 40 places of KITTI 00 the odometry was back on its path after 1, 3 and 10 scans from elsewhere at 40, 35 and 10
- A scan whose pose is in doubt still changes the map: one that jumped from the prediction (`Odometry.jumped`), or one that leaves up to three directions open. Both rules that
  keep such scans out were tried on 31 December 2026 and FAILED on two handheld recordings (Hilti 2022, exp14 and exp18, from three starts each). Asked was fewer wrong scans, over 0.5 m or 2 deg in 1 s, in 5 of 6 runs. Without the scans
  that jumped it was 1 of 6, and 325 wrong scans instead of 240 on exp18 at worst. Without the scans that leave something open it was 3 of 6, and a tunnel fell into three maps. A true fast turn jumps as well, and the map then lacks what the next scans see.
  On drives of KITTI with 10 to 30 scans taken out and no times given, keeping jumped scans out helped on 00 and 07 (8 to 7 and 33 to 9 lost scans) and not on 05 and 06
- A scan that sees only something round or rough close to the sensor can be registered metres off with a high share and no more than three weak directions, and it is then used: with shells 0.4 to 4 m around the sensor in a made-up room, 40 runs, the pose jumped more than 0.5 m in 22
- `lio.Odometry` keeps one point per 1.5 m by default (`voxel_src`), which suits a street. Indoors that is too few: on two stretches of 20 s of a walking robot, neither used to find this, `voxel_src=0.25, voxel_merge=0.25` lowered the ATE from 16.8 to 4.9 mm and from 10.3 to 2.6 mm, at 1.3 to 2 times the time. `lio.Odometry` does not choose the size by itself; `odometry.lidar` and the command do, by the number of points left on the first scan
- `slamfoundry odometry` has run on one simulated LiDAR recording (758 scans, ATE 7.6 mm) and on 30 s of EuRoC V2_01 written into a bag (17.8 mm; 18.8 mm before first estimates became the default). Scans whose points carry their time were made up, not recorded. It corrects them by the motion of the scan before, and has no loop closure
- `ros2/stereo_inertial_node.py` gave the file of `slamfoundry odometry`, byte for byte, on 30 s of EuRoC V2_01 played at its own rate on one machine, with every message arriving and no pair left out. ROS 2 alone need not deliver
  that: with the history of 10 that `ros2 bag play` publishes with, up to 57 of 6001 IMU samples never reached the node in five plays. It counts what is lost between two messages that arrive (140 of 140 in those plays), not what
  is lost before the first one (16 more in one of the five), which can shift which images become keyframes. The IMU also arrived up to 1.5 s late, the same at a subscriber that does nothing else. On a machine too busy for it, the node
  leaves pairs out and says so; its poses are then not those of the command. Played many times faster than recorded, images are written over in ROS before the node takes them and others are left without a partner; both are counted
- The ROS 2 nodes hold a bounded history of each topic (KEEP_LAST). What is written over before the first message of a topic reaches the node cannot be seen or counted: with 9 s of a made-up recording played in a quarter of a second, the LiDAR-inertial node never saw the first 73 of 93 scans. At the recorded rate nothing was missing on any topic. The count from the stamps also falls short when most messages are lost: with 50, 60 and 70 % taken out at random of recorded stamps it was about 2, 10 and 30 % low
- The ROS 2 nodes start the estimator anew when the clock jumps back by more than 1 s. The new run has a map and origin of its own and nothing carries over, and a jump of 1 s or less is not noticed as one: the messages are refused until the stamps have caught up
- The covariances that the odometry gives (`lio.Odometry(covariance=True)`, `vio.StereoInertial(covariance=True)`, the ROS 2 nodes) are far too small as the estimators compute them, and are inflated by a fixed factor on the variances.
  For LiDAR alone it is 32 (position) and 34 (rotation), from KITTI 00 against ORB-SLAM3 with two cameras; for stereo with IMU 280 and 240, from EuRoC V1_01, V2_01 and MH_03. The aim was a NEES per degree of freedom between 0.5 and 2 on data the factor was not fitted on, and it could not be tested: over 10 to 100 frames the
  poses of KITTI 00 differ from LiDAR odometry and from ORB-SLAM3 by two to three times as much as these two differ from each other, and the ground truth of V1_01, the flight to fit on, differs from the estimate as much as from a second one. So the factors are upper bounds. They come from one LiDAR in streets and one drone.
  For LiDAR most of the factor is not the estimator's (31 December 2026). Two halves of a scan registered to one map differ by 2.1 times the variance that is claimed for them (blocks of 4 m, 194 scans each of KITTI 05, 06 and 07), and a scan against two maps, from the odd and the even scans, by 1.1 to 1.3 times.
  A covariance that sums the residuals by clusters of 1 to 8 m, meant for matches that depend on one another, left 1.6 to 2.2 of the 2.1 and is not in the library. Over 100 scans the NEES of 05 and 06 was 25 to 107 (position) and 16 to 109 (rotation). With the beam angle of KITTI's scanner corrected by its
  known 0.205 degrees it was 16 to 34 and 3 to 7, and with the reference turned by 0.2 degrees, an angle taken from 07, 9 to 17. On 00 neither helps as much (position 70 and 81 to 67 and 75 with the beams corrected). So the default suits a scanner as delivered, in streets, and no fixed factor suits every drive or length. Set `COV_SCALE` for a calibrated sensor of your own.
  Nothing has judged the covariance of the twist, or anything of `lio.LIO`, whose filter's own covariance is given out as it is
- `lio.LIO`, driven by the class of `ros2/lidar_inertial_node.py` without ROS, has run on one real recording with an IMU: Hilti 2022 exp14_basement_2 (handheld PandarXT-32 and Alphasense IMU, a basement, 74 s, 38 m), five runs from five
  consecutive start scans, against the dataset's reference poses (10 Hz; the estimates inside its ten holes of 0.6 s are left out). The position error (RMSE after rigid alignment) was 5.3 to 7.7 cm, median 6.3, and the
  relative error over 1 s 2.4 to 2.75 cm. `lio.Odometry` on the LiDAR alone, as `slamfoundry odometry` runs it, had 12 to 20 cm and 9.0 to 9.6 cm, and in one run its rotation over 1 s was wrong by more than 2 deg in 161 of 614 cases.
  Each marked 18 to 29 of about 730 scans lost, for directions that the scan does not hold. The recording's calibration has no IMU noise: the values were 2.4e-4 rad/s/sqrt(Hz) and 1.4e-3 m/s^2/sqrt(Hz) for the white noise,
  2e-5 and 3e-4 for the walks, typical of such a sensor and not fitted. One recording is one sample, and its reference is probably not independent of the IMU: in the first 20 s its rotation over 0.1 s agrees with the gyro's to 0.03 deg.
  At rest the accelerometer read 9.66 m/s^2 where the calibration has 9.80 and gives a bias; the node takes 9.66 for gravity, starts with no bias and takes none from outside. What that costs was not measured.
  One scan took the node 49 ms (median) and 88 ms (95 %) in one process on a desktop that was busy with other work, where the LiDAR gives one every 100 ms. The other recordings of the set were not judged.
  One check before these runs FAILED: the turn between LiDAR and IMU, found from scan to scan, was 2.55 deg from the calibration, and 1 was allowed. The scans had not been corrected for the motion within a sweep; with that it is 0.85 deg.
  Without any registration, the surfaces of 40 s of scans, put together by the reference's poses, are thinnest 0.13 deg from the calibration
- `ros2/lidar_inertial_node.py` has run under ROS on made-up recordings only, a room with a known path; its estimator has run on one real recording without ROS (above). It starts only after a second of rest,
  takes a steady speed for rest, and corrects a sweep with the motion of the step before, not with the IMU. On exp14_basement_2 that correction lowered the 1 s error from 3.5 cm without any to 2.7 cm, and the position error
  from 6.7 to 6.3 cm (medians of five runs). A correction by the integrated gyro and the filter's velocity, tried outside the library, gave 2.8 and 5.9 cm, and one by the reference's own motion, interpolated between its poses, 2.6 and 6.9 cm. Taken second by second,
  over 65 of them, the error with the gyro's differed from the present one by -1 % (95 %: -10 to +8 %) and with the reference's by -4 % (-13 to +5 %). The points of the gyro's correction lay 1.4 mm (median) from those of the
  reference's, the present one's 7 mm, both well below the 5 cm that the filter allows a point. The gyro's correction was therefore not built into the library
- `ros2/lidar_odometry_node.py` gave the file of `slamfoundry odometry`, byte for byte, on 40 scans of KITTI 00 (at most 0.16 m from the ground truth on 17 m). Played 40 times too fast with `keep:=5` it worked on 7, left out 6 and counted 25 as missing, and said so; 2 more were gone before the first arrived, which it cannot see
- A sweep is corrected with the motion of the scan before, by `slamfoundry odometry` and both LiDAR nodes. A recording that starts while the robot drives has none for its first two scans. With a sweep put into 40 scans of KITTI 00 at each of
  five places, the last pose was then 0.31, 0.39, 0.83, 0.33 and 0.27 m off, and 0.15, 0.32, 0.87, 0.33 and 0.25 m with two first scans that have none
- Scans that are corrected already but still carry times are corrected twice unless `--no-deskew` (in the nodes `deskew:=false`) says so, and nothing notices. At the five places the worst pose was 0.54, 0.39, 0.81, 0.33 and 0.26 m off, and 0.16, 0.30, 0.86, 0.33
  and 0.25 m without the second correction. On a bag of the first place one check of the node fails for this reason: 0.40 m where 0.17 m is asked
- `lio.Odometry` allows for scans that are missing only when it is given their times (`step(..., t=...)`; `slamfoundry odometry` and the node give them, `LidarSLAM.step` takes `t`); without, it takes
  the scans to be evenly spaced. On KITTI 00, five draws each, the drift with 30 % of the scans taken out at random was 1.0 to 11 % without times and 0.52 to 0.59 % with them, and with 10 % taken out in bursts
  of five 8 to 31 % and 0.51 to 0.54 %, against 0.51 to 0.52 % with nothing taken out. The one draw above 0.54 % is from beginning a new map after three refused scans: with the scan taken into the old map instead, it gives 0.52 %. The flags do not fall in every case: three of the ten draws of single scans end with a few more scans `lost` or `slipped`, at
  places where the share lies near its limit of 0.49. With nothing missing the drift changes by under 1 %; the error of the heading went from 0.178 to 0.183 deg per 100 m, and shuffling the intervals between
  the times, four times, gave 0.182 to 0.186.
- `lio.Odometry` runs on at its last speed while nothing matches. On KITTI 00 it found its map again at 40 of 40 places after 1 s without a scan, at 36 after 2 s and at 18 after 4 s. Where it did not, the first three good scans are flagged and stay out of the map, and the next begins a new map and a new piece. With an IMU, `lio.LIO` found it at all 40 even after 4 s; that IMU was synthetic
- `lio.LIO` checks its IMU only when it is given `imu_range`. An axis held for 1 s then cost at most 2 cm for the accelerometer's x at eight places of KITTI 00 not used before, 0.9 to 59 m without, and for the gyroscope's z 0.97 m
  in a turn (4.9 m without) and at most 2 cm elsewhere. The IMU of these runs was made up from the odometry's path. An IMU that is wrong within its range is not found: with one made from a ground truth that jumps (up to 55 m/s²) the
  filter ends 30 m off within 60 scans, and 18 m with a limit of 30 m/s², where 1.5 m were asked, because only one of the wrong samples is beyond it. `share` falls from 0.6 to below 0.45, so `lost` says that something is wrong, not what
- `lio.LIO`: the place of the LiDAR on the IMU (`T_IMU_LIDAR`) and a time for every IMU sample were tested on simulated sensors and the one real recording above, with the place from its calibration. A wrong place is not noticed: with a lever of 1.5 m left out the pose was 3 m off after 40 m of
  street and one corner, no scan lost
- `lio.weak_directions`: its limits come from KITTI 00 and from simulated corridors with 2 cm of noise. With 1 and 2 cm no simulated tunnel without an end passed for held (120 runs, at most 1.3 % of the points where 4 % are asked). With 5 cm 27 of 80 did
  and with 8 cm all 80: planes through five neighbours half a metre apart are then tilted by the noise alone. Up to 2 cm most of the false part comes from planes through two walls along an edge, so a limit computed from the noise misses it. Counting
  only the planes that face the direction let none of the 80 pass at 5 cm, but 63 at 8 cm, and called 37 of 270 scans of small rooms weak that are held today, so it is not in the library
- An end wall with less than 4 % of the points is reported as weak and used by neither `lio.LIO` nor a loop. That is less of a loss than it seems: with walls of 0.5 to 4 % whose planes counted for 10 points or more, one registration was up to 11 cm off along the corridor, and more than 5 cm in 17 % of 202 runs
- `lio.Odometry` names a weak direction and, unless `hold_weak=True`, takes the registration's step along it all the same; in a tunnel without an end that step follows the noise (8 m of error over 30
  made-up scans at 0.3 m each, 2 mm with `hold_weak`). It is off by default because the same rule names directions that are partly measured: with LOAM's planar points (chapter 26) on KITTI 00 it raised the
  drift from 0.56 to 0.61 % and the absolute error from 6.24 to 7.57 m. With the default points no scan of KITTI 00 has a weak direction. It was not tried on a recording made in a tunnel
- `lidar_slam.LidarSLAM` was made on KITTI 00 and then run once on 05, 06 and 07, which had not been opened before: 144 loops kept, none wrong, a loop at every place seen again, position error 0.86 to 0.27 m on 05 and no visible change on 06 and 07, whose odometry is already as good as the ground truth. All four drives are streets with one kind of sensor. 05 and 07 were not run again after the changes of 28 December 2026; 06 gives the same bits as before them
- `LidarSLAM` on 06 was allowed 100 ms per scan besides the odometry and FAILED this until 31 December 2026, with 116 to 166 ms on a busy machine. On a quiet one (load below 3, one thread) it now takes 40 and 43 ms in two rounds over all 1101 scans, 60 loops, the same odometry bit for bit: PASS. Single scans are far later: 226 of the 1101 scans of 06 took over 100 ms, the longest 0.69 s, and 128 of 07, the longest 0.48 s,
  and 71 to 86 % of the slowest ones is the registration of loop candidates. On the first 470 scans of 06 every candidate was refused. On a robot use `background=True`: with 10 scans per second on two processors no scan of 06 or 07 took over 100 ms (longest 77 and 49 ms), and the loops were the same bit for bit. Two drives were tried, and a computer whose searches fall behind the drive waits for them again
- `LidarSLAM` with a LiDAR that does not see all round finds a place again only when it comes back about the same way. Scan Context sectors with no point in any keyframe within `reach` are left out of the comparison (at least 10 must be common). On KITTI 00, 05, 06 and 07 cut to the front 180 or 120 degrees, all the way, in the second half or in blocks of 150 scans, 99 to 100 % of the places seen again the same way got a loop, against none before at 180 and 120 degrees all the way; the whole scans give the same bits as before. The criterion was no loop more than 1 m off, and 00 FAILED it. No loop of 05, 06 and 07 is more than 0.66 m off; 00 has 19 to 20 kept loops over 1 m (largest 1.53 m) when cut and 23 (1.55 m) uncut, so those are not from the cut: the registration or the ground truth of 00 is that far off. On 00 cut to 120 degrees one candidate 16 m off passed the registration and was dropped by the graph only because other loops contradicted it. The KITTI cuts used the odometry of the whole scans, apart from one run of 06 cut to 180 degrees with the odometry on the cut scans: 61 loops, none over 1 m, ATE 1.80 m by odometry and 1.95 m with the loops. A sensor with a sector that is always blocked, by a mast for one, is now compared over the common sectors too; that was not tried. Fewer than 10 sectors (60 degrees) give no loop. The speed was not measured
- `LidarSLAM` holds the steps into and out of a scan that slipped (`odometry.slipped`) very loosely. With 30 scans taken out at a turn of KITTI 00 the error with loops is 1.1 m, and 15.1 m when these steps are trusted. A share that fades slowly, each scan above four fifths of the one before, is `lost` and never `slipped`, and such steps are trusted along every direction that the scans held
- `LidarSLAM` in a corridor: where the scans do not hold a direction (`odometry.weak`), the graph is loose along it, and two maps that leave a direction open make no loop. Judged on made-up circuits with a corridor only, 17 runs not used before: the position error at the scans that held everything
  fell from 7 to 102 m to 0.02 to 0.2 m in 16 of them, and of the whole trajectory from 7 to 95 m to 0.4 to 11 m. In the other the odometry had run 112 m off, and the error went from 57 to 53 m only. Two of the limits set beforehand FAILED, and the change was accepted
  all the same: in one run the largest error, inside the corridor, rose from 23.6 to 37.0 m where 1 m more was allowed, and in one a loop 2.2 m off was kept where 1 m was allowed, as before the change. What stays open:
  - inside the corridor nothing measures the way, and the correction is spread evenly over its steps, so poses there can be tens of metres off and further off than the odometry's
  - no place inside a plain corridor is found again. One end wall with less than 4 % of the points does not change that; two walls across did, in a made-up corridor
  - no real recording with an unheld direction and a place seen again: Hilti exp14 and exp18 have unheld directions and come nowhere twice. On KITTI 00, 05, 06 and 07 no scan and no loop leaves a direction open, so nothing changes there
- The pose graph of `LidarSLAM` stops about 1e-6 m short of its minimum on KITTI 00. Poses of keyframes that came without a loop are carried on by the odometry, so they can differ by that much from a solve over all of them
- `lidar_slam.Settings` are lengths of a street. In a building they have to be divided by about five by hand, and no recording of a building was tried
- `lio.Odometry` in a sharp turn: in made-up towns it now follows 7.2 and 10.7 degrees per scan, six towns that were not used to build this among them, but in one of the six two scans were 0.46 m off without a word
- `reference.against_poses`, the clock of a short recording: on made-up flat drives of 20 to 80 s, at 10 and 50 Hz, with 0.001 to 0.01 rad of noise of its own in each pose, the sigma of the offset and of the drift is right on average, but the sigma of one drive is rough, at 20 s and 10 Hz mostly
  0.7 to 1.9 times the right one. So a clock late by 5 times the right sigma is found in 82 to 95 % of drives (83 % at 20 s and 10 Hz), not in the 98 % that a sigma known exactly would give. Where the error of the reference walks instead, the sigma of the offset is about 1.25 times too small (4 false offsets and 5 false
  drifts in 300 drives of 20 s). On the twelve flat roads of
  the tests with 0.001 rad, 10 of 2400 faultless drives were called late, early or drifting, where 12 are meant; road 6 of `tests/test_reference.py` is one of the few that are
- `reference`: each rotation carries 0.1 deg of sigma that no single recording shows. Four EuRoC flights gave it: from one piece of 20 s to the next the frame moves by about that much, on V2_02 by 0.23 deg for 40 s, and the scatter within a piece does not
  show it. On made-up recordings with known truth that scatter is enough. What moves the frame is not known; it is not the Vicon frame against EuRoC's state estimate, not skewed axes of the gyroscope and not its reaction to acceleration. Another sensor may need another number
- `reference.against_gyro` FAILED its first two checks on held-out data, EuRoC V1_03 and TUM-VI room1, and a third in part, on room2, where the check itself was wrong. It had no answer for a reference that covers a part of the recording, held the clock's speed for equal, and took a wrong swing of a
  rhythmic motion for the right one. All three are repaired. The last check, on TUM-VI room3, passed: 0.12 deg and 0.2 ms from what its publishers state, two halves within 1 sigma of each other, 37 ms and 5 deg put in and found again. V1_03 was not run again
- The motion capture of TUM-VI and its IMU run at speeds that differ by 22 to 27 us per second in rooms 1 to 3: the stamps move by about 3.7 ms over a recording, and are right in its middle
- `reference.against_poses` finds the stamps of KITTI 00's poses 3 to 6 ms later than those of LiDAR odometry on six stretches out of six, and 8.0 to 8.2 ms later than those of ORB-SLAM3 with two cameras in six runs out of six, on every third of the drive. It is not the method: a noisy copy of the poses gives at most 0.5 ms, and 8 ms put in come back as 7.7. So the poses are late against both sensors; why is not known. At 10 m/s it is 8 cm along the road, in the score of every system: with ten poses per second the pairs stay the same, so `compare` can name the offset and not remove it
- `compare`: its rate of false verdicts (5.2, 2.4 and 1.9 % for three modes) and the size of difference it promises to show (found in 76 to 80 % of trials, 80 promised) were measured on ORB-SLAM3 runs on three EuRoC sequences only. With two or three runs per
  system and a failed one among them, the detectable difference is a rough number. Of the reference only the clock is examined, by the runs themselves: against the gyroscope of three EuRoC flights that was right to 2.3 ms, so offsets under 5 ms are not reported, and an error that both systems share is taken for the reference's. A trajectory of the camera scored against a reference of the IMU carries the distance between them as error
- `compare.compare` counts the runs of a system on a sequence as one where they are all one trajectory to the last bit. It does not see a copy in runs that differ in any digit (sums of threads or a graphics card are enough), in equal runs among unequal
  ones, or in runs without a trajectory against a system that varies: a system that crashes the same way every time counts each crash. `judge` and `p_value` take numbers and count every one: ten copies of a run's error are ten runs there, and `judge` only notes it.
  One run against ten that vary cannot give p below 0.18
- `score.losses` sees a loss only as a stretch without a trusted pose: a system that keeps giving wrong poses and flags none has no loss. The pieces between losses are each aligned on their own, so their errors do not hold the drift between them
- `score.offsets` warns at any best offset other than 0, also where the error is hardly smaller there: on ORB-SLAM3's run of EuRoC V2_01 the best is -9 ms with an ATE of 37.77 mm against 37.89 at 0. Between the poses of a sparse reference it reads off a straight line, checked on KITTI 00 only (5 Hz: no bias of the offset, 1.2 cm of ATE)
- `stress` on real data, `vio.StereoInertial` only, on 45 s of EuRoC V2_01 and of MH_03, two places per fault: after 2 s of black images it says lost within 0.6 s and ends at an ATE of 0.02 to 0.11 m (clean 0.03 and 0.08); after 1 s without images 0.03 to 0.11 m.
  A camera and IMU clock 20 ms apart gives 0.030 and 0.23 m (clean 0.028 and 0.076) and nothing says so: the offset is not estimated. An IMU gap of 0.5 s ran off by up to 571 m, marked lost for two states. Since the fix, gaps of 0.05, 0.2 and 0.5 s at four places
  on each flight (24 cases) all stay within 3 times the clean ATE plus 0.3 m in every piece; before, 8 did not. Five of the eight gaps of 0.5 s now end the piece, with about 2 s without a pose, one of them where the old code had been right.
  Open: images are refused until the gap is less than half of the time since the last keyframe, which makes about 1 s without images out of 0.5 s without the IMU and costs the tracks; a gap before the start is not treated; a window that goes wrong while it has
  tracks is still not noticed. `blocked` is for scans; no LiDAR system with an IMU, and no other estimator, was put through the IMU's faults. The faults of `diagnostics.faults` act on the feature tracks of one estimator and are not the same ones
- `minimal.ransac_five_point` on a plane: where only a point or two tell its two poses apart (points one of them puts behind a camera), noise can decide, and of 200 simulated planes it took the wrong one twice with 0.5 px of noise and once
  without. Where both poses keep the same matches at 3 thr, or no translation shows, it now warns (RuntimeWarning) and returns what it did before. With 0.5 px of noise it warned on 198 of 200 planes that OpenCV's decomposition calls
  two-posed, on 200 of 200 pure rotations, on none of 200 scenes in depth and none of 300 pairs of KITTI 00. It warns too on a few planes that OpenCV calls one-posed (6 to 8 of 200): the matches fit a second pose with the camera
  behind the plane. Two poses closer than 3 thr pixels are taken for one; on KITTI 00 one pose reached twice differed by up to 0.20 deg against that limit of 0.24
- The short test of `minimal.ransac_five_point` on noisy planes FAILED: 1.25 times the median rotation error of least squares on 10 scenes, where 1.2 was allowed. On 1000 new scenes the ratio is 1.07, and 1.02 to 1.14 in each 200, but 24 of 100 sets of 10 lie above 1.2.
  Ten scenes cannot judge it. The test now runs the 200 that its criterion names, with the same limit
- `minimal.ransac_five_point` refuses pairs whose matches agree by chance. On 300 pairs of KITTI 00 and 300 of KITTI 05, each more than 50 m apart, it answered none, and it refused one of 150 true revisits with ORB matches. Images of
  different places that look alike (corridors, facades) have not been tested
- `exotic.doppler_ransac` raises ValueError where returns with nothing static among them would agree as well. On 500 simulated scans per case with no static return it answered at most 5. The price is small scans and few static returns: a
  sensor that stands still needs 20 returns, with 12 returns nearly every scan is refused though all of them are static, and with 20 up to 6 % are; at one static return in five of 50 and one in ten of 100 most right answers are refused
  too. What it still answers wrongly is not a chance agreement: at one static return in ten of 200 it answered 60 to 68 % of the scans and 4 to 7 % of all scans were wrong by more than 1 m/s (5 to 9 % before), with the static returns in
  the mask and the error in the vertical, which a radar with 30 degrees of elevation hardly sees. Movers that share one velocity and outnumber the static returns are answered with theirs. The radar is simulated; no real radar was tried
- `vio.run_msckf` warns when its gate refuses more than half of the tracks. A smaller fault passes unseen: on V2_02 a start velocity wrong by 1 m/s kept about 90 % of the tracks in three of four directions, with an ATE of 0.4 to 0.7 m instead of below 0.1
- `solve.solve` finds a minimum near its start, not the lowest one: on GTSAM's w10000 it converges at 148.1 from the poses of the file and at 144.9 from `certify.chordal_start`. From the odometry of w20000 it does not converge in
  300 steps, from the chordal start in 42
- `fusion` has seen no real wheels and no real GNSS, only ones made from a true path. Its wheel model is white noise without a scale, and real wheels have one: on M2DGR-plus Parking_02 they read 8 % too long, and the robot moves sideways without
  turning, which `diff_drive` cannot describe. That recording, 41 m in 145 s, is too short to say how `fusion` does without GNSS: over 20 s the wheels alone drift by 0.4 m in the median of four gaps
- `opt.SolveReport` gives the same `status` for the same case from `solve.solve`, `opt.solve`, `ba.solve`, `certify.newton`, `robust.gnc` and `fusion.solve`. The check that every optimiser does so FAILS: on input that is not
  finite `calib.calibrate_rotation`, `vio.Window`, `vio.align` and `certify.staircase` raise an error that says "not finite", because a caller that ignores a report would go on with the answer, and `staircase` raises for a graph in two parts. `vio.Window` and
  `vio.align` run a fixed number of iterations and say `max_iter` on a good day. `registration`, `direct` and `lio` keep reports of their own
- `opt.SolveReport.weakest` judges with the columns of the Jacobian scaled to unit length, so a variable that only its own weak factor holds is not a weak direction there; `covariance` says how far it may move. Reading it does not
  always cost under a tenth of the solve: measured 2 to 9 % of `solve.solve`, `opt.solve` and a `ba.solve` of many iterations, 15 to 18 % of `ba.solve` on a well posed scene, 40 % with 7 unseen directions, a quarter to three quarters of
  `vio.Window.optimize`, and as much as the whole of `fusion.solve`. On `parking-garage` it says weak, rightly: at the stated noise the height of a pose is open by 444 m (1 sigma) in a graph 264 m wide
- `vio.Window(imu=False)` has no absolute pose to offer: it holds the start's prior on the oldest keyframe of the window, so `covariance` is relative to that keyframe and does not grow with the distance driven;
  its trajectories are not those of chapters 20 and 21, whose stereo-only figures were computed before 29 December 2026: on V2_01 the draw that had 158 mm has 225 mm, after one step of about 1 m at the landing
  (1.6 m before), where stereo itself fails; the mean of 6 draws went from 100 to 110 mm there, and fell by 14 to 53 % on V1_01, V2_02, MH_01 and MH_03
- `direct.align_affine` and `align_se3` say how they ended (`stop`, `converged`). A wrong minimum settles too and is not told from a right one: 4 of 10 wrong affine warps and 1 of 2 wrong poses of 60 pairs of KITTI 00 came with
  converged True. `align_se3` often ends because the cost rose by the noise of the images (steps of 0.1 mm): converged is then None, not judged, on 19 of 58 good pairs. It FAILED its criterion:
  90 % of the right pairs were to be reported as converged, and 39 of 58 are, 67 %
- Chapter 29: masking people who sit still costs 2.5 mm per frame pair, and no gain is shown on walking_static
- Chapter 30: 73 % of the voxels labelled car are cars. The summed log-probabilities of `semantic.fuse_logprob` state too high a confidence, 3.3 points from the truth on average; divided by the number of views they are 1.3 points from it
- `tsdf`: beside the outline of an object a voxel is also seen against what is behind it and then holds too large a distance. A surface that has gone stays until something is measured in
  its blocks again. Along the beam, without normals, distances on level ground of KITTI 00 are 2.2 times too large, with normals 1.27 times (length of the gradient, scans 1000 to 1149). The accuracy
  of `query` is checked on rendered spheres and planes only: no recording here has a surface that is known
- `tsdf` with normals and with depth minus z give different meshes on real depth images: 0.9 voxels of 1 cm apart on average on TUM walking_static. Which one is nearer to the room is not known
- Chapter 35: the declared verdict rule rejects a true reproduction about 30 % of the time and stays, because it was declared. `repro.compare` is the one to use: errors of 5 % by design, up to 8.3 % when the runs
  fall into two groups. Two ORB-SLAM3 configurations have not been run

## Numbers

- The OpenBLAS in NumPy 1.26 takes an i9-13980HX for a much older processor and runs matrix products at less than half speed. Published
  times with large dense products include this. `python -m slamfoundry` says whether it happens on your machine
- Chapter 19 gives GTSAM the gyro noise without the half cell before each stamp, 2.1e-3 of the covariance at rest. `slamfoundry` equals a sum by hand there

## Mistakes in the input that nothing reports

The library checks what it is given where a wrong value can be told from a right one. These cannot, or are not yet:

- A quaternion with w last given to `pose.quat_to_R`, and an angle in degrees given to an exponential map. Both give a valid rotation
- `Noise.sigmas(1 / sigma)`, and an information given as `Noise.cov` or the reverse. After the solve chi2 is far from `dof`, and `graph.PoseGraph.covariance` warns
- A diagonal information given to a `PoseGraph` as the whitener L. The solve is silent, because a wrong loop closure leaves the same trace; `covariance` warns
  when the deviations are below 0.1 m and rad.
  A covariance given as L is reported after the solve, unless its deviations are above about 0.2 m or rad
- An IMU clock that is 50 ms late in `calib.run_vio`: an ATE of 0.036 m on 19 s of EuRoC V2_01 where 0.010 m is right. A `T_BC` that is turned round is refused there as in `vio.StereoInertial`, once the body has turned enough;
  one whose rotation is its own inverse is not
- Integer stamps in milliseconds from zero, and one stamp alone, in any unit
- A trajectory of another sensor than the reference's, read from files: no file format here names its body frame, so `score` and `compare` count the
  distance between the two sensors as error. Frames that a caller names in `Trajectory` are compared
- A run with few poses. Coverage counts the seconds that hold a pose, so one pose a second covers everything, and its error is from those moments only.
  `compare` says so when one system is scored on more than twice as many poses as the other; two equally sparse systems, and a run that leaves out fewer
  than half of its poses where the drive is hard, pass without a word. `slamfoundry score` prints how many poses were matched and does not judge the number
- Input of the wrong kind to a compiled kernel that is called directly, past the Python function above it. The kernels take strings of numbers, drop
  imaginary parts, and some cut a list of floats given as indices to integers (`ba.normal_blocks(ci=[0.7, 0.2])`, `chol`). About 12,500 malformed calls to
  the C++ kernels ended without a memory error under AddressSanitizer; of the CUDA kernels only that of the tracker got such calls, 439, and without the sanitizer.
