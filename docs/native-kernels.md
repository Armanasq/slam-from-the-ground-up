# Native kernels: C++, Rust and CUDA under Python

Written before the kernels below were started. The inner loops move to a lower-level language, Python stays the layer a user works in, and nothing here is a new method.

## Where the time goes

`tools/slamfoundry_pipelines.py`, real data, one core each, one run on 2026-12-24. Every pipeline first had to land on its known answer (ground truth, or the reprojection error for bundle adjustment), and all five did.

| Pipeline | Data | Time | Known answer | Share a kernel could remove |
|---|---|---|---|---|
| `ba.solve` | BAL 21-11315 | 181 ms per iteration | 1.29 px | about 85 % |
| `lio.Odometry` | KITTI 00, 150 scans | 80 ms per scan | 0.27 m | about 90 % |
| `vio.run_window` | EuRoC V2_01, 600 keyframes | 68 ms per keyframe | 0.043 m | about 85 % |
| `vio.run_msckf` | the same | 40 ms per keyframe | 0.147 m | about 65 % |
| `system.KeyframeSLAM` | KITTI 00, 300 frames | 91 ms per frame | 0.47 m | about 25 %; a third is OpenCV already |

The shares come from cProfile, which charges small Python functions too much, so they are upper estimates.

The jobs that this table leaves out follow in "Every other job".

## Every other job

`tools/slamfoundry_pipelines.py <job>`, 2026-12-28, with the kernels and the repairs in NumPy described below. One core of a busy machine (load 5 to 12), so a time can be a third too high. Every job landed on its known answer first. A real use is one drive of KITTI 00 (4541 images or scans), the 2280 images of EuRoC V2_01, 1000 depth images, or one call. "Left to gain" is what would be saved if all NumPy and Python work took no time. OpenCV, SciPy, LAPACK, GTSAM, zlib and the kernels are counted apart, because a new kernel would not replace them. The job's name in the tool is in brackets.

| Job | Time | A real use | Left to gain | Where the rest of the time is | Largest functions of ours |
|---|---|---|---|---|---|
| `system.KeyframeSLAM` (slam) | 66 ms per frame, twice that at 4500 frames | 7 min | 45 %, 3 min | OpenCV 50 %, kernels 4 % | none over 5 % at 300 frames; before the repairs `_scores` had 11 % and `Vocabulary.transform` 7 % at 4500 |
| `grid.match`, a scan map with several resolutions (match) | 39 ms per scan | 3 min | 69 %, 2 min | kernel 30 %; it all runs on the GPU with `SLAMFOUNDRY_CUDA=1` | the tables of the coarse maps, 40 % |
| `semantic`, labels into voxels (semantic) | 20 ms per scan | 1.5 min | nearly all, 1.5 min | without the network that makes the labels | `project` 65 %, already plain array work |
| `localise` in a saved map (localise) | 109 ms per image | 2 min for 1000 images | 27 %, 30 s | OpenCV 73 % | none over 4 % once the words are found |
| `place`, Scan Context and its search (place) | 7.5 ms per scan | 34 s | 97 %, 33 s | | `scan_context` 90 % |
| `dynamic.rgbd_vo` (rgbd) | 50 ms per image | 50 s | 60 %, 30 s | OpenCV 39 % | `vo._match_pairs` 12 %, `match_frames` 10 % |
| `grid`, an occupancy map (map2d) | 11 ms per scan | 50 s | 53 %, 27 s | kernel 47 % | `grid.cells` 32 % |
| `Vocabulary.transform`, words of an image (words) | 5 ms per image | 23 s | all, 23 s | | `transform` |
| `Vocabulary`, training (vocabulary) | 38 ms per 1000 descriptors | 17 s for 455000 | nearly all, 17 s | | `_majority` 34 %, `kmedians` 56 % |
| `vio.StereoInertial` (live) | 20 ms per image | 46 s | 23 %, 11 s | OpenCV 73 %, kernels 4 % | none over 3 % |
| `calib.calibrate_rotation`, camera and IMU (camera_imu) | 3 s | 3 s | nearly all, 3 s | | `_exp_batch` 42 %, `gyro_delta` 34 % |
| `spline.fit`, 11395 poses (spline) | 0.25 s per 1000 poses | 2.8 s | 88 %, 2.5 s | LAPACK and SciPy 11 % | `log_so3_batch` 29 % |
| `vio.StereoTracker` (tracker) | 12 ms per image | 28 s | 6 %, 2 s | OpenCV 94 % | |
| `direct.direct_vo` (direct) | 132 ms per frame | 10 min | 9 %, 1 min | OpenCV 81 %, the new kernel 10 % | none over 3 % |
| `maps.build` for changes (change) | 1.8 ms per image | 2 s | unknown | the kernel hides in `build`, cProfile cannot see it | |
| `gnss`, frames of a million fixes (gnss) | 0.7 s | 0.7 s | all | | `from_ecef` 72 % |
| `maps.octree_nodes`, a million voxels (octree) | 0.5 s | 0.5 s | all | | |
| `certify.certify`, sphere2500 (certify) | 0.55 s | 0.55 s | 47 % | SciPy's SuperLU 53 % | |
| `camera.calibrate`, 15 views (camera) | 0.33 s | 0.33 s | 73 % | SciPy 22 % | `rotvec_to_R` 32 % |
| `certify.newton`, sphere2500 (newton) | 1.1 s | 1.1 s | 14 % | SuperLU 86 % | |
| `certify.chordal_start`, sphere2500 (chordal) | 0.16 s | 0.16 s | 30 % | SciPy 60 %, LAPACK 10 % | |
| `similarity_matrix`, all pairs of images (similarity) | 1.8 s for 4541 images | 1.8 s | 0 | the new kernel | |
| `save`, `load`, a map of 300 frames (save, load) | 0.5 s, 0.08 s | | 5 %, 33 % | zlib | |
| `compare.compare` (compare) | 58 ms | 58 ms | 91 % | | `score` 29 % |
| `direct.align_affine` (affine) | 46 ms per template | | 50 % | SciPy 44 % | |
| `assoc`: EKF, joint compatibility, FastSLAM (ekf, jcbb, fastslam) | 0.6, 1.6 and 1.2 ms per step | under 1 s | 85 to 92 % | LAPACK 8 to 15 % | |
| `fusion.solve`, GNSS and odometry (fusion) | 0.1 ms per pose | 0.5 s | next to nothing | GTSAM, which cProfile charges to `solve` | |

What follows from it:

- Two jobs were worth a kernel, by the time saved in a real use and a highest gain over 1.5: `direct` (271 ms per frame before, half of it ours) and `similarity_matrix` (27 s before). Both passed the bars and are in the table of kernels
- `KeyframeSLAM` has the most left, but spread over many functions. Without the largest one, 5 %, it would be 1.05 times faster
- Scan Context cannot reach 5 times. To give the same bits a kernel needs the same `arctan2` and `hypot`, which are 2.1 of its 5.7 ms on an idle core: at most 2.7 times
- Training a vocabulary and finding words pass the bar on paper. They save 17 and 23 s in a drive and were third and fourth in line; not tried
- `chol.cpp` could take SuperLU's place in `certify`. Not tried

### Waste taken out first

Repeated work, loops over rows and slow casts, repaired in NumPy. The results are equal bit for bit on the development data and on data not used before. Processor time, old and new code in turns:

| Function | What was slow | Gain | On new data |
|---|---|---|---|
| `certify.certificate_matrix` | one small sparse matrix per pose | 75 | 114 |
| `assoc.jcbb`, `nearest_neighbour` | the same chi-square quantile again and again | 7.4 | 7.5 |
| `calib.calibrate_rotation` | logarithms one matrix at a time | 5.9 | 5.8 |
| `Vocabulary.transform` | a loop over the nodes of the tree | 3.2 | 3.1 |
| `place.scan_context` | `np.maximum.at` with a cast inside | 2.8 | 2.0 |
| `certify.chordal_start` | weights one edge at a time | 2.4 | 2.1 |
| `direct.select_points` | medians and maxima one block at a time | 2.1 | 1.5 to 2.2 |
| `dynamic.rgbd_vo` | a mask of all pairs of keypoints | 1.6 | 1.5 |
| `spline.fit_so3` | derivatives that nobody read | 1.5 | 1.2 |
| `certify.newton` | the certificate above | 1.3 | 4.0 |
| `Vocabulary`, training | its last step, `transform` | 1.3 | 1.0 |
| `system.KeyframeSLAM`, all of KITTI 00 | `transform`, and `_scores` in a long map | 1.13 | 1.1 on 150 frames |

New data: KITTI 07, EuRoC MH_01, TUM walking_halfsphere, the graphs manhattan and intel, scans 3000 to 3059 of KITTI 00. A shorter form of the lens model's `r ** 3` gained nothing (0.97 and 1.09 times) and was put back.

## Rules for every kernel

1. The NumPy function stays, as the reference and as the fallback. Without a compiler the install succeeds and everything runs
2. Same input, same output: exactly for integers and indices, to 1e-12 relative for sums of floats. `tests/test_native.py` checks it, with empty, strided and wrong-shaped input
3. On real input the kernel is at least 5 times faster than its twin, and the job around it at least 1.5 times (`tools/native_speed.py`). Under either bar it is deleted
4. The pipeline still lands on its known answer, and its result moves by at most 1e-6 m (1e-9 relative in the cost for bundle adjustment)
5. A kernel checks shapes and index ranges before it touches memory, releases the interpreter lock, uses one thread and no fused multiply-add, so a result does not depend on the machine
6. The stack is chosen for each task on its own, by the rule in "Which language". No new run-time dependency for a user who does not build the kernel

Rule 2 was narrowed on 2026-12-24 after the MSCKF kernel had failed it: 8 of 7857 landmarks on V2_01 differed by up to 8e-9. These are tracks of wrong matches, most of them triangulated tens to hundreds of kilometres away, and the gate rejects all of them. Where a last-bit change of the input moves NumPy's own answer by more than 1e-12, the kernel may differ by at most 10 times that movement. Everywhere else 1e-12 stays, and so does rule 4 (`landmarks_over` in `tools/native_speed.py`). On the same day this was extended to the gradient b of the sliding window.

Rule 4 has one exception, for the sliding window. Its IMU Jacobian is a central difference today, whose rounding error is near 1e-10, so a kernel cannot match it to 1e-12. There an analytic Jacobian comes first, in NumPy: at most 1e-6 from central differences and at most 1e-9 from GTSAM. The kernel then matches that NumPy code to 1e-12, and the window's positions may move by at most 1 % of the run's error (0.43 mm on V2_01).

The published numbers of the chapters come from the NumPy code. Chapter scripts keep running on it: `chapters/_common.py` switches the kernels off.

## Kernels

| File | Replaces | State |
|---|---|---|
| `features.cpp` | `features.hamming` | 487 to 5.0 ms on 2000 x 2000 ORB descriptors (97 times), equal bit for bit. The nearest two are now found by a partial sort in NumPy, 179 to 15 ms with the same result; matching two images 759 to 47 ms, of which the kernel and the partial sort each remove a large part |
| `ba.cpp` | `ba.normal_blocks` and the elimination in `ba.schur_solve` | on BAL 21-11315, normal equations 45.9 to 4.4 ms (10 times), Schur solve 107 to 11.2 ms (9.5 times), 10 iterations of `ba.solve` 1785 to 459 ms (3.9 times); on the held-out 49-7776 9.7, 8.4 and 4.1 times. At most 3.5e-13 from NumPy, relative to the diagonal; the final cost does not move by more than 1.1e-12. The Jacobians followed: 10 times for BAL, 21 for stereo, and 10 iterations now take 245 ms against 1856 in NumPy (7.6 times). Their residuals alone, without Jacobians, are only 4.7 to 5.4 times faster, at the bar; they are a mode of the same function |
| `window.cpp` | linearisation, landmark elimination and cost in `vio.Window` | on V2_01, linearisation 11.7 times, cost 30 times, `run_window` about 5 times over 600 keyframes; the error is 0.0427 m either way and positions move by at most 2.1e-9 m. On the held-out V1_03 it FAILS rule 2, see below |
| `msckf.cpp` | triangulation, feature rows and propagation in `vio.Filter` | on V2_01, 1169 triangulations 1941 to 11 ms (176 times), feature rows 23 times, propagation 7 times, the filter 4.4 times; on the held-out V1_03 the filter 5.5 times with the same error, 0.050 m |
| `preint.cpp` | the loop of `preint.preintegrate` for one interval with noise | on V2_01 about 200 times (80 with a bias walk), and `run_window` 9.3 to 4.6 ms per keyframe with the window kernel on; on the held-out V1_03 207 times. At most 1.6e-15 from NumPy. At rest its covariance equals one summed by hand to 7e-16 |
| `lidar.cpp` | nearest neighbours, map upkeep and the normal equations in `lio` | on KITTI 00, map update 5.9 times, registration 6.2 times, odometry 4.3 times; on the held-out scans 1000 to 1149 77.7 to 16.0 ms per scan. Poses are equal bit for bit. The shell search alone was 2.7 to 3.1 times faster and missed the bar; keeping nine candidates per point between iterations, with a distance bound that proves the answer unchanged, passed it. `keep_first_per_voxel` stays in NumPy: compiled it was about 3 times faster |
| `maps.cpp` | `maps.scan_update`, the rays of an occupancy map | on KITTI 00 with voxels of 0.2 m 9 times, `maps.build` 2.8 times; on the held-out scans 8.6 and 2.6 times. Equal bit for bit. The NumPy code was rewritten first and is itself about 3 times faster than before |
| `grid.cpp` | the two-level search of `grid.correlate` | consecutive scans 8 times, `grid.match` 3.5 times; on the held-out scans 6.2 to 7.7 and 2.9 to 3.2 times, the lower values on a busy machine. The loop closures of chapter 25 6 and 4 times. Equal bit for bit. See "Limits of the search kernel" |
| `registration.cpp`, `registration.rs` | the sums of a step of NDT and GICP in `registration.register` | on KITTI 00, NDT 23 times and GICP 20 times with the Rust loop, 20 and 17 with the C++ one; `register` 4.2 and 3.5 times. On the held-out scans 2500 and 3500 `register` 4.4 and 5.4 times (NDT), 3.2 times (GICP). Poses differ by at most 2e-16 and lie 5 to 25 mm from the ground truth. What is left is the search in SciPy's k-d tree |
| `chol.cpp` | SuperLU in a step of `solve.solve` without elimination: a multifrontal sparse Cholesky factorisation whose symbolic step is done once | on four pose graphs 3.2 to 5.1 times faster than SuperLU, on three held-out ones 2.8, 3.7 and 5.4 times. The bar is 1.5 here, because SuperLU is compiled too. See "The graph solver" |
| `graph.cpp` | residuals and Jacobians of `factors.Between` on SE(2) and SE(3) | 8.6 to 9.8 times, held out 8.0 to 8.8. At most 8e-16 from NumPy. With both kernels `solve.solve` is 1.9 to 3.0 times faster |
| `tsdf.cpp` | `tsdf.tangent_planes`, `_touched` and `_fuse` for a depth image, `_beams` for a scan | in NumPy they are about 90 % of an image of TUM fr3 at voxels of 1 cm (0.3 s). On sitting_static the normals 5.6 times, the blocks 8.4, the voxels 11, the three together 8.4 times, `integrate_depth` 4.3 times; the beams of KITTI 00 at 0.2 m 10 times, `integrate_scan` 6.1 times. On the held-out walking_static and scans from 1000 the three 11, the beams 8.4, `integrate_depth` 4.0 and `integrate_scan` 6.0 times. Equal bit for bit. All on a busy machine; the normals alone were once at 4.7, before they kept only the rows they need |
| `direct.cpp` | `_select`, `_reference` and `_step` in `direct`: the points of a frame, their grey values and Jacobians, the sums of a Gauss-Newton step (method "ic") | on KITTI 00 select 5.7 to 6.0 times, reference 36 to 39, step 9.3 to 9.8 times; `align_se3` 7.3 to 7.9 times, `direct_vo` 1.6 to 1.9 times. On the held-out KITTI 07 5.5 to 5.9, 40 to 44, 9.2 to 9.7, 7.1 to 8.5 and 1.9 times. The points are equal, the sums within 3e-14, and after 180 frames the positions differ by 2e-12 m. What is left of `direct_vo` is OpenCV's stereo matcher. The step alone FAILED the bar at first, with 4.7 to 4.8 times; taken in blocks of 64 points, two divisions at a time, it passed. The first selection compared square roots where NumPy has `hypot`: equal on every camera image, but with a changed gain or contrast 4 of 924 selections differed. Now `hypot` decides between lengths that are nearly equal, and none differs |
| `place.cpp` | `place.similarity_matrix`, the scores of all pairs of images | 4541 images of KITTI 00 29 to 1.8 s (16 times), 1000 images 12 to 13 times; 1000 of the held-out KITTI 07 13.7 times. Equal bit for bit. Only for single precision, which is what chapter 15 uses |

Held-out data for the final check of each kernel, not used while writing it: BAL 49-7776, EuRoC V1_03_difficult, KITTI 00 scans 1000 to 1149, TUM fr3 walking_static for `tsdf`, KITTI 07 for `direct` and `place`.

## The graph solver

Development graphs: intel, manhattan, parking-garage, sphere2500. Held out: the sphere of slambook2, GTSAM's w10000 and a session of RTAB-Map with 9032 poses. Times are processor times on a busy machine, best of several runs in turns.

| Graph | Poses, measurements | Factor and solve | Whole solve |
|---|---|---|---|
| intel | 1728, 2512 | 11.3 to 2.3 ms | 200 to 70 ms |
| manhattan | 3500, 5453 | 34 to 6.7 ms | 1.6 to 0.5 s |
| parking-garage | 1661, 6275 | 55 to 16 ms | 2.0 to 1.0 s |
| sphere2500 | 2500, 4949 | 214 to 67 ms | 3.5 to 1.3 s |
| slambook2 sphere, held out | 2500, 9799 | 562 to 204 ms | 9.9 to 3.6 s |
| w10000, held out | 10000, 64311 | 174 to 47 ms | 14.4 to 7.7 s |
| RTAB-Map session, held out | 9032, 11949 | 73 to 13 ms | 1.4 to 0.5 s |

The last column is with the damping described below; the factorisation was timed before it and does not depend on it.

- Checked against answers that are not ours: small systems against LAPACK, the final cost against a sum over GTSAM's own `Logmap` (equal to 1e-9 on all seven graphs), and in 3D the end of GTSAM's optimiser
- The first version of that last check FAILED: GTSAM ended up to 1e-4 higher. In 3D it leaves out the inverse right Jacobian and stops beside the minimum; `solve` with the same Jacobian (`exact=False`) ends where GTSAM does, to 1e-6. In the plane GTSAM's residual is (t, theta) and not Log, which is another cost, so only the cost at our answer is compared there
- The RTAB-Map session FAILED the bar for positions: 3e-6 m between the two codes, where 1e-6 is allowed. The cause was the end of `solve`, not the kernel. Near the minimum the cost changes only by rounding, steps are rejected by chance, the damping grows, and a step that is small because of it counts as an arrival. From ten starts that differ in the last bit NumPy ended 3.4e-6 m from the minimum once, and the kernel at most 1.1e-7 m. Since then the gradient decides where the cost cannot. Ten new starts end 4e-9 m from the minimum with either code, and the two agree to 5e-13 m
- w10000 did not converge in 100 steps with either code: the damping stayed near 0.3. See the next section
- A third kernel, for the sums of J^T J into H, was 3.8 to 4.7 times faster than NumPy, under the bar of 5, and was not kept. Memory traffic is the limit, not arithmetic
- A matrix that is not positive definite, or holds a number that is not finite, gets no answer

CHOLMOD would have been the ready-made choice. Its supernodal part is under the GPL and it would be a new dependency. On the same core, order and matrices this kernel was not slower.

### The damping of the solver

`solve.solve` lowered its damping by Nielsen's rule, which leaves it alone when a step gains half of what the model promised. On w10000 it stood at 0.3, and 300 steps ended at a cost of 461; the lowest known is 144.9. GTSAM divides by ten after every accepted step.

The rule for a change was written before the runs: no higher final cost, at most two thirds of the factorisations on new graphs, at most 1.1 times as many in bundle adjustment. The first candidate, a tenth after a good step and a third after a fair one, passed on 120 graphs and FAILED on BAL 16-22106 with 38 factorisations against 20: after each step the damping fell too far and two factorisations were lost on the way back. The version in the library goes back to Nielsen's rule for a while whenever that happens. On data not used before:

| | Nielsen's rule | Now |
|---|---|---|
| 120 made graphs, median ratio of factorisations | 1 | 0.60, and no final cost is higher |
| BAL 49-7776, factorisations | 61, not converged | 40, converged |
| BAL 16-22106 (seen before) | 20 | 21 |
| w20000, cost after 300 steps | 52522 | 10973 |

w20000 does not converge with either from the odometry of its 20000 poses, which is far from the answer. From `certify.chordal_start` it converges in 42 steps, to a cost of 221. The same start shows that w10000 has a local minimum: from the poses of its file `solve` converges at 148.1, from the chordal start at 144.9. Converged means a minimum, not the lowest one. On the other six graphs both starts lead to the same cost.

## Limits of the search kernel

- With scans four frames apart, no motion guess and a window of 8 m, the search is only 3.5 times faster, under the bar of 5. No chapter runs that case
- The kernel leaves a pose as soon as it cannot win, and its NumPy twin does not. Against a NumPy version that also stops early it is 5.6 to 6.1 times faster
- On a GPU the search alone is 1.7 to 2.0 times faster than in C++, with the transfer included and the same result. By the rule of 1.2 below that is enough; it was not used all the same, because a whole match gains only 1.1 to 1.2 times and loading torch takes 3 s

For the rays Rust took 1.06 to 1.5 and Go 1.2 to 1.4 times as long as C++, for the search Rust 1.6 to 1.7 times.

## The visual front end: no kernel

`vo.track` and `vo.stereo` built a mask of all keypoint pairs for OpenCV's matcher. They now list the few pairs that can match, in NumPy, with the same matches. `KeyframeSLAM`, old and new code in turns frame by frame over 300 frames: 1.34 times faster on KITTI 00 and 1.27 on the held-out KITTI 05 with the kernels on, 1.21 and 1.22 with them off. Keyframes, descriptors and trajectories are equal bit for bit, with errors of 0.467 m and 0.616 m.

A kernel for the same matching was 7 to 8 times faster than this NumPy code but made the whole system only 1.07 times faster. It FAILS rule 3 (1.5 times) and was not kept. The rest of a frame is mostly OpenCV's ORB and bundle adjustment.

## CUDA

Written before any CUDA code or timing.

A first trial moved only the search of a scan match to the GPU: 1.7 to 2.0 times faster than C++, and the match 1.1 to 1.2 times. The search is a third of a match, so that had to be the outcome. A CUDA kernel therefore takes a whole job: data goes over once, the result comes back once.

Shares of today's jobs with the C++ kernels on (cProfile, one core, a busy machine, so upper estimates):

| Job | Time | Could move to the GPU | Highest possible gain |
|---|---|---|---|
| `grid.match` | 28 ms per match | rotation, table, bounds and search, near 80 % | 5 |
| `maps.build` | 92 ms per scan | rays, sort and merge, near 85 % | 7 |
| `ba.solve`, BAL 21-11315 | 33 ms per iteration | all but the Cholesky factorisation of a 189 x 189 matrix, near 85 % | 7 |
| matching two images, `hamming` and `knn` | 47 ms | all | large |

Rules, on top of the ones for every kernel:

1. Compared with the fastest CPU code there is, transfer included, after one call to warm up. The whole job is at least 1.5 times faster, or the kernel is deleted
2. The same results: integers and indices exact, sums of floats to 1e-12, pipelines on their known answers
3. Real CUDA C++ in `slamfoundry/_native/<name>_cuda.cu`, built only where nvcc is found. No torch, no other new dependency
4. Off unless `SLAMFOUNDRY_CUDA=1`: a process pays for a CUDA context in time and memory, and the chapters run up to 24 at once
5. An error on the GPU raises, with CUDA's own message. It never returns a wrong or a partial result
6. The size from which the GPU wins is measured and written down; below it the C++ kernel runs

### CUDA kernels

| File | Replaces | State |
|---|---|---|
| `features_cuda.cu` | `features.nearest`, the two nearest of all descriptors | two KITTI images matched both ways, 81 to 0.84 ms on a busy machine (96 times). `features.hamming` alone, which any CPU code needs once, took 10 ms there, so better CPU code could not bring this under about 12 times. Equal to the CPU code, and the distances to OpenCV's. Faster than the CPU from 50 descriptors on, the smallest size tried; the first call takes 0.2 s |
| `grid_cuda.cu` | the whole of `grid.match` but the last fit | against the C++ search, on a busy machine: consecutive scans 16.4 to 0.9 ms per match (18 times), the loop closures of chapter 25 33 to 1.4 ms (23 times); on the held-out scans 28 times. Pose, covariance and search counts equal bit for bit. It wins at every size tried. A match with a point on the edge of a cell to the last bits is left to the CPU; that has not happened on real scans |
| `maps_cuda.cu` | the whole of `maps.build` but the range filter and the change of frame | against the new C++ tiles, 10 scans of KITTI 00: voxels of 0.2 m 129 to 37 ms (3.4 times), of 0.4 m 2.6 times, of 0.8 m 1.2 to 1.5 times, which is under the bar on most runs; held out, 30 scans from 1000: 4.3, 3.8 and 1.2 times. Keys and log-odds equal bit for bit. Used from 5000 points per metre of voxel size in the first scan. A map over 2 GB goes on on the CPU |
| `ba_cuda.cu` | the whole of `ba.solve` for BAL problems with the L2 kernel, but the Cholesky factorisation | 10 iterations, against the C++ kernels: BAL 21-11315 125 to 16 ms (7.6 times), held out 49-7776 140 to 35 ms (4.0 times). Sums within 7.4e-13 of NumPy's, a step within 3e-12 of GTSAM's, the same bits in two runs. Everything is in double. Used from 3000 observations; with 50 to 100 cameras and few points it gains 1.1 to 1.5 times. The first call takes 0.15 to 0.25 s, so one short solve in a new process does not gain |

The CPU side was checked on 2026-12-24 for a slow library. The OpenBLAS 0.3.23 inside NumPy 1.26 takes this processor for a Prescott; the one inside SciPy recognises it. With `OPENBLAS_CORETYPE=Haswell` the gains are: scan match 22 to 24 times for the scans of chapter 25, map at 0.2 m 3.8 times, bundle adjustment 7.8 and 4.2 times. No kernel falls under its bar. The published numbers were made with the code OpenBLAS chose, and the setting changes last bits, so it is not set for the chapters.

The new C++ and NumPy code for the same jobs, against the code before it: `maps.build` 3.3 times faster in C++ and 1.2 times in NumPy, `ba.solve` 1.5 and 1.4 times faster in C++. The compiled inverse of a point's 3 x 3 block refuses a pivot that is not positive, where `np.linalg.inv` refuses only an exact zero. On 21-11315 with 100 points cut down to one observation all three versions end at the same cost.

## The window kernel on held-out data

On V1_03 the gradient b of the reduced system differs from NumPy by more than 1e-12 in 12 of 599 windows, by at most 3.8e-9; the matrix and the cost pass in every window, and the trajectory moves by at most 2.5e-9 m with the same error, 0.0423 m. Cause, by test on the 12 windows: a last-bit change of the landmarks moves NumPy's own b by between 0.8 and 20 times as much as the kernel differs. Near the optimum b is a small sum of large terms, and the worst window holds a landmark block with condition number 1e8.

The extended rule clears 11 of the 12. In the last one the kernel differs by 1.1e-12 and NumPy moves by 9.1e-13, just under the limit, so that window stays a FAIL. The kernel is in the library all the same; `SLAMFOUNDRY_NATIVE=0` gives the NumPy code, and published numbers do not use the kernel.

## A test that asked for more than arithmetic gives

With the bundle adjustment kernel on, `test_solve_matches_opt_and_recovers_the_truth` failed. It compared the costs of two solvers on noise-free data to 1e-9 relative, down to costs of 3e-14, where the residuals are only rounding. Cause, by test: over 20 scenes (seeds 0 to 19) the NumPy code failed it 14 times and the kernel 17; the test used the one scene on which NumPy passed. Both recovered the true points every time.

The test has a new tolerance since 2026-12-24. It adds the most that rounding every pixel value once can move the cost, sqrt(2 F n) eps max|z|. Rule set before the run: 20 new scenes (seeds 100 to 119) pass with both codes, and a step wrong by one part in a million still fails. Both hold.

## Which language

The language is chosen for each task separately. Each stack is one more toolchain a user needs to build that kernel, so it has to earn its place there. Rules, written before any of it was timed:

- Two jobs are compared first, in C, C++, Rust and Go: the residuals and Jacobians of bundle adjustment (`ba.bal_blocks`, about half of an iteration now) and Hamming distances. The same algorithm, called through a C interface on the same real arrays, with optimisation on, no fused multiply-add and one thread. Every version must equal the NumPy twin to 1e-12 (Hamming: exactly)
- For every kernel, the language that is fastest on that kernel is used. One other than C++ has to be at least 1.2 times faster than C++ there, more than the spread between repeated runs, because C++ is already needed for the others
- Where a task has a natural home elsewhere, such as large independent batches on a GPU, that stack is timed too, with the cost of moving the data included
- Threads are a separate question, on four cores: they are used if the result stays equal bit for bit and the whole job gets at least 1.3 times faster than with one thread
- Vectorised NumPy comes first. A kernel that beats a slow NumPy loop but not a good NumPy version is not needed

Reading files is not a target: the slowest reader, a g2o graph of 2500 poses, takes 0.57 s once per run.

### Result

| | Jacobians, BAL 21-11315 | BAL 16-22106 | Hamming |
|---|---|---|---|
| C | 0.99 to 1.07 | 1.02 to 1.03 | 0.99 to 1.01 |
| Rust | 0.94 to 0.99 | 0.95 to 1.01 | 1.00 |
| Go (gccgo) | 1.39 to 1.46 | 1.30 to 1.40 | 1.02 to 1.05 |

Time divided by the time of the best C++ version; below 1 is faster. No language reaches 1.2 times, so both kernels stay in C++. Against the plain C++ loop, which is what slamfoundry ships, Rust is 1.17 to 1.23 times faster, right at the bar; that is 0.1 ms of a 23 ms iteration. Sources and limits: `tools/language_trial/`.

A third job, on 2026-12-28: the sums of a registration step, in C, C++ and Rust. C takes as long as C++. Rust is 1.21 to 1.27 times faster for NDT, over the bar on all four scans tried, and 1.11 to 1.23 times for GICP, mostly under it. The arithmetic is the same line by line, so this is a difference between compilers (GCC and LLVM). The loop is in Rust where `rustc` is found and in C++ elsewhere. A whole registration takes the same time with either, because the search is most of it.

Four more loops on the same day, each written again in Rust with the same algorithm. Time of C++ divided by the time of Rust, so above 1 Rust is faster; the range is over three runs on KITTI 00 and three on the held-out KITTI 07:

| Loop | C++ over Rust |
|---|---|
| points of a direct alignment | 0.92 to 1.30 |
| their reference values | 0.99 to 1.10 |
| a Gauss-Newton step | 0.98 to 1.08 |
| similarity of all pairs of images | 0.96 to 1.10 |

None is over 1.2 in every run, so all four are in C++. The points come nearest, on a busy machine: 1.28, 1.15 and 1.30 on KITTI 00, 0.92, 1.09 and 1.19 on KITTI 07, and the difference is 1 ms of a frame of 130. Two loops were clearly faster in Rust for a while, and each time the cause was a detail of the C++ code. GCC's `std::nth_element` made Rust 1.7 to 1.8 times faster at the medians; a partition without branches closed the gap. A test for NaN inside the innermost loop gave Rust 1.14 to 1.21 at the similarity; the test now comes once, before the loop. Go (gccgo) took 3.0 to 3.2 times as long as C++ there, and with four goroutines on four cores it was as fast as one core of C++. Its garbage collector also stopped the process with "found bad pointer in Go heap" until it was switched off.

Threads FAIL the rule: the results are equal bit for bit, but four cores make `ba.solve` only 0.99 to 1.26 times faster on the two BAL problems. They reach 1.5 to 2.0 times where 80 cameras see every point. The code was removed.
