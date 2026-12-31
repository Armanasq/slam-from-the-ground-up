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
5. A kernel checks shapes and index ranges before it touches memory, reads no array that is not aligned for its type (every argument is one of the types of `arrays.h`, which have such an array copied; an array that the kernel changes in place is refused), releases the interpreter lock, uses no fused multiply-add, and gives the same bits with any number of threads, so a result does not depend on the machine. More than one thread only on request, see "Threads inside a kernel"
6. The stack is chosen for each task on its own, by the rule in "Which language". No new run-time dependency for a user who does not build the kernel

Rule 2 was narrowed on 2026-12-24 after the MSCKF kernel had failed it: 8 of 7857 landmarks on V2_01 differed by up to 8e-9. These are tracks of wrong matches, most of them triangulated tens to hundreds of kilometres away, and the gate rejects all of them. Where a last-bit change of the input moves NumPy's own answer by more than 1e-12, the kernel may differ by at most 10 times that movement. Everywhere else 1e-12 stays, and so does rule 4 (`landmarks_over` in `tools/native_speed.py`). On the same day this was extended to the gradient b of the sliding window. One change of the input is one random draw, which decides nothing near a limit; "The window kernel" has the form with 200 draws. The sliding window's kernel failed both, and is judged instead by which of the two sides is nearer an extended-precision reference.

Rule 4 was widened on 2026-12-28 for exact ties, after GICP on depth images had failed it. Depth is stored in steps, and of 7000 thinned points about 100 have two candidates for their 20th neighbour at the same distance. SciPy takes either, depending on its leaf size: on seven pairs of images its own pose moved by 5e-6 to 2e-4 when only the leaf size changed, and the kernel's lay 1e-5 to 2e-4 from it. Where SciPy moves its own answer by more than 1e-6 this way, the kernel may differ by at most 10 times as much. Everywhere else 1e-6 stays.

Rule 4 has one exception, for the sliding window. Its IMU Jacobian is a central difference today, whose rounding error is near 1e-10, so a kernel cannot match it to 1e-12. There an analytic Jacobian comes first, in NumPy: at most 1e-6 from central differences and at most 1e-9 from GTSAM. The kernel then matches that NumPy code to 1e-12, and the window's positions may move by at most 1 % of the run's error (0.43 mm on V2_01). The window's figures on this page were measured without first estimates; with them, the default since 2026-12-28, NumPy uses the analytic Jacobian too.

The published numbers of the chapters come from the NumPy code. Chapter scripts keep running on it: `chapters/_common.py` switches the kernels off.

A kernel that passed these rules can become slower later. `python tools/native_speed.py --check` times a fixed set of made-up inputs, the kernel and its NumPy twin in turns, and compares the ratio of the two times with the one in `tools/speed_ratios.json`. A case whose ratio is more than 1.14 times the stored one is reported, the middle between no change and a slowdown of 1.3 times. Stored ratios hang on the processor and on NumPy's build: on another machine store them first (`--store`), from a commit that is trusted. They hang on the load too: ratios stored on a busy laptop made a quiet one report six of the 23 cases as slower, up to 1.7 times, and the build they were stored from read the same there. So `--store` asks for a load of at most 4 and writes it down. On a machine with other work on it a ratio also moves by itself, by about as much as the limit in a few cases, and differently from one moment to the next: a case is reported only if it is over the limit in three readings taken at different moments. On a busy laptop, 20 repeats of the 23 cases then reported nothing (0 of 460), and of 23 planted slowdowns of 1.3 times it found 22: the search of the k-d tree read just under the limit once. So a kernel that became 1.3 times slower is seen nearly always, a smaller loss often not.

## Four modes

Every kernel is in one of these, and the reference is the fourth.

- **Reference**: the NumPy code, and SciPy, SuperLU or OpenCV where a kernel replaces their compiled code. `SLAMFOUNDRY_NATIVE=0` runs it. Every kernel is checked against it, and the chapters' published numbers come from it
- **Deterministic**: the same bits as the reference
- **Bounded**: sums of floating point differ from the reference in the last bits, within the bound given. What is decided with them (which step is taken, which measurement passes its gate, which neighbour is used) came out the same in the kernel's checks, except where its row says otherwise. Most checks compare a fixed number of iterations: a solver run until it stops was compared for `ba.cpp` only
- **Experimental**: a check that it has to pass failed, or was not run. Off unless asked for. No kernel is in it today

A kernel of either middle kind gives the same bits from run to run and with any number of threads.

| Kernel | Mode | What differs from the reference |
|---|---|---|
| `features.cpp`, `features_cuda.cu` | deterministic | nothing |
| `place.cpp` | deterministic | nothing |
| `maps.cpp`, `maps_cuda.cu` | deterministic | nothing |
| `grid.cpp`, `grid_cuda.cu` | deterministic | nothing |
| `tsdf.cpp`, `tsdf_cuda.cu` | deterministic | nothing |
| `orb_cuda.cu`, `klt_cuda.cu` | deterministic, against OpenCV | nothing with OpenCV 4.10 on a processor with AVX2 and FMA; elsewhere a `RuntimeWarning` says so |
| `lidar.cpp` | bounded | neighbours, voxel filter and map are the same bits; the normal equations within 1e-12. Poses equal bit for bit on KITTI 00 |
| `registration.cpp`, `registration.rs`, `registration_cuda.cu` | bounded | sums within 1e-12, poses within 1e-15 |
| `tree.cpp` | bounded | distances are the same bits; of equal ones the lower index, where SciPy's choice hangs on its leaf size. Eigenvectors within 1e-15 and possibly of the other sign. With such ties, GICP on depth images ended up to 2e-4 m elsewhere |
| `ba.cpp`, `ba_cuda.cu` | bounded | sums within 1e-12, costs of 10 iterations within 1e-9. `ba.cpp` run until `ba.solve` stops (BAL 21-11315 and 16-22106, L2 and Huber) takes other last steps in three of the four cases, up to 3 factorisations and 1 accepted step, where the gain of a step is lost in rounding. Costs are then up to 2.3e-6 apart, and on 16-22106 with Huber 2 of 83718 observations end on the other side of 1 px. The CUDA module was not compared that way |
| `msckf.cpp` | bounded | 1e-12, but landmarks of wrong matches by up to 10 times what a last-bit change moves NumPy; the gate rejects them |
| `preint.cpp` | bounded | 1.6e-15 |
| `graph.cpp` | bounded | 8e-16 |
| `chol.cpp` | bounded | another factorisation than SuperLU's; a solved pose graph within 1e-6 m |
| `direct.cpp` | bounded | 3e-14 |
| `window.cpp` | bounded | S and the marginalisation's H and g within 1e-12 on every window of five EuRoC flights; b more than 1e-12 apart on 2.5 to 8 % of the windows, where it is a small sum of large terms, and the cost on at most 23 windows of a flight. b, g and the cost are as near an extended-precision reference as NumPy's. Positions of whole flights within 2.4e-8 m ("The window kernel") |

**`ba.cpp` against extended precision.** On the 83 steps of three of those solves (21-11315 L2, 16-22106 L2 and Huber), each on the kernel's state, the normal equations and the step were also computed in `np.longdouble` (2026-12-29). The error of the cost is the same as NumPy's and the errors of the gradient are of the same size. The kernel's step is further from the extended one: 1.33 times NumPy's distance in the median (10 % 0.57, 90 % 3.6), more than twice as far in 20 steps and less than half as far in 7. With equal blocks, the three parts of the solve make no difference (median 1.00): it comes from the blocks, the Jacobians and normal equations of `bal_normal` against NumPy's, and no term of them was found to lose digits. On the two L2 problems, at the step where the two solvers part, the true gain of either side's step is at most 5e-11 in size and takes either sign, against an error of the computed cost of 4e-12 to 4.5e-11: the decision there is made by rounding on both sides.

## Which instructions a processor gets

Nothing is chosen in Python. Where a function exists twice, GCC's `target_clones` makes both copies and the dynamic loader picks one when the module is loaded. All copies give the same bits.

| Code | x86-64 with AVX2 | x86-64 without AVX2 | ARM, or another processor |
|---|---|---|---|
| elimination of a front, `chol.cpp` (GCC only) | AVX2 copy | baseline copy | one copy |
| eigenvectors of 3 x 3 matrices, `eig3.h` under `tree.cpp` (Linux) | AVX2 copy | baseline copy | one copy |
| Hamming distances, `features.cpp` (GCC only) | POPCNT copy | POPCNT copy, or bit counting in software where POPCNT is missing too | one copy |
| every other CPU kernel, the Rust loop included | one copy, the compiler's x86-64 baseline (SSE2) | the same | one copy, the compiler's baseline |
| CUDA kernels | built for the cards of the machine, or for those named in `SLAMFOUNDRY_CUDA_ARCH` | | |

No kernel has NEON code of its own, and none has been built or tested on ARM.

## Fused multiply-add: measured, and left off

A fused multiply-add rounds once where two operations round twice, so allowing it changes last bits and, with `-mfma`, ties a module to processors that have it. Measured on 29 December 2026 on `ba.cpp` (BAL 21-11315 and 16-22106, `ba.solve` to its end, L2 and Huber) and `msckf.cpp` (V2_01, 300 keyframes), in three builds: as shipped, with `-mavx2 -mfma` alone, and with `-ffp-contract=fast` as well. The second makes no fused instruction and gave the bits of the first in every case, so the third against the second is what fusing does. Thread time, sides in turns, load 22 to 27.

| | Speed gained | Largest difference | Decisions that changed |
|---|---|---|---|
| normal equations of `ba` | 1.01 to 1.05 times | 4.9e-13 of sqrt(H_ii H_jj) | |
| `ba.solve`, 21-11315 | 1.10 and 1.13 times | cost 3e-12, cameras and points 2.4e-5 | none |
| `ba.solve`, 16-22106 | 1.14 (L2) and 0.99 (Huber) | cost 2.3e-6, cameras and points 4.4e-3 | L2: 24 factorisations for 27. Huber: 29 accepted steps for 28, and 2 of 83718 observations end on the other side of 1 px |
| triangulation of `msckf` | 1.01 times | landmarks 2.5e-14 | none |
| `run_msckf` | 1.01 times | positions 1.5e-13 m | none: the gate offered and took the same tracks in all 300 images |

The shipped kernel against NumPy moves by as much near the minimum (see its row above), so the changed decisions are what any change of the last bits does there, not a fault of fusing. The gain is at most 1.14 times for a job, under the 1.5 that a kernel has to reach, and `-mfma` ties a module to processors that have the instruction. Rule 5 stays.

## Kernels

| File | Replaces | State |
|---|---|---|
| `features.cpp` | `features.hamming` and `features.nearest` | `hamming`: 487 to 5.0 ms on 2000 x 2000 ORB descriptors (97 times), equal bit for bit. `nearest`, the two nearest of every descriptor, goes through the pairs once and holds one row of distances. Before it, the whole matrix came from `hamming` and a partial sort in NumPy took the two: matching two images both ways is 5.3 times faster now on KITTI 00 and 5.6 times on EuRoC V1_01, one `nearest` on KITTI 00 with 2000 descriptors 4.5 to 6 times faster than the matrix and sort it replaces and 54 to 87 times faster than NumPy; on KITTI 07 and TUM walking_static, not used while writing it, at least 3.3 times the replaced code, 49 times NumPy and 3.2 times for the job. Same indices and distances bit for bit, ties included. See "Matching without the matrix" |
| `ba.cpp` | `ba.normal_blocks` and the elimination in `ba.schur_solve` | on BAL 21-11315, normal equations 45.9 to 4.4 ms (10 times), Schur solve 107 to 11.2 ms (9.5 times), 10 iterations of `ba.solve` 1785 to 459 ms (3.9 times); on the held-out 49-7776 9.7, 8.4 and 4.1 times. At most 3.5e-13 from NumPy, relative to the diagonal; the final cost does not move by more than 1.1e-12. The Jacobians followed: 10 times for BAL, 21 for stereo, and 10 iterations now take 245 ms against 1856 in NumPy (7.6 times). Their residuals alone, without Jacobians, are only 4.7 to 5.4 times faster, at the bar; they are a mode of the same function. `schur_blocks` builds S block-sparse and `Unformed` solves without forming it, see "The reduced camera matrix". For a pinhole and a stereo `BA`, `pinhole_residual` and `pinhole_normal` take the poses, the points and the indices, as `bal_residual` and `bal_normal` do, so that no pose is copied for each observation, and give the bits of the two steps that a subclass still takes. On 500 cameras round one object with 180 000 stereo observations (2026-12-31, by the clock on a busy machine) the residuals take 2.2 ms against 6.8 before and a linearisation 19 against 39 ms on one thread, 0.6 against 7.1 and 17 against 41 ms on 8; `ba.solve` is 1.25 times faster on one thread and 1.8 times on 8 |
| `window.cpp` | linearisation, landmark elimination and cost in `vio.Window` | on V2_01, linearisation 11.7 times, cost 30 times, `run_window` about 5 times over 600 keyframes; the error is 0.0427 m either way and positions move by at most 2.1e-9 m. It failed rule 2 on the held-out V1_03, and is judged against an extended-precision reference ("The window kernel") |
| `msckf.cpp` | triangulation, feature rows and propagation in `vio.Filter` | on V2_01, 1169 triangulations 1941 to 11 ms (176 times), feature rows 23 times, propagation 7 times, the filter 4.4 times; on the held-out V1_03 the filter 5.5 times with the same error, 0.050 m |
| `preint.cpp` | the loop of `preint.preintegrate` for one interval with noise | on V2_01 about 200 times (80 with a bias walk), and `run_window` 9.3 to 4.6 ms per keyframe with the window kernel on (1.75 times on 29 December); on the held-out V1_03 207 times. At most 1.6e-15 from NumPy. At rest its covariance equals one summed by hand to 7e-16 |
| `lidar.cpp` | nearest neighbours, the voxel filter, map upkeep and the normal equations in `lio` | on KITTI 00, map update 5.9 times, registration 6.2 times, odometry 4.3 times; on the held-out scans 1000 to 1149 77.7 to 16.0 ms per scan. Poses are equal bit for bit. The shell search alone was 2.7 to 3.1 times faster and missed the bar; keeping nine candidates per point between iterations, with a distance bound that proves the answer unchanged, passed it. On 2026-12-28 `keep_first_per_voxel` followed for one point per voxel, on scans of KITTI 00 6.5 times faster than NumPy on a fast core and 5.1 on a slow one: an earlier attempt that sorted into columns gave 3 times, a hash table that branches at every point 4.3. The same table gives `registration.voxel_downsample`, 6.5 and 5.1 times at 0.5 m, 7.7 and 5.9 at 1 m, equal bit for bit. The map update now copies the columns of the map before it where it can (2.3 times faster than building them anew as before), and the candidates of a point stay sorted between two steps. `Odometry.step` over the scans 0 to 299: 22.2 to 11.3 ms, 1.91 times in the median of four rounds, every pose, share and map point equal bit for bit |
| `maps.cpp` | `maps.scan_update`, the rays of an occupancy map | on KITTI 00 with voxels of 0.2 m 9 times, `maps.build` 2.8 times; on the held-out scans 8.6 and 2.6 times. Equal bit for bit. The NumPy code was rewritten first and is itself about 3 times faster than before |
| `grid.cpp` | the two-level search of `grid.correlate` | consecutive scans 8 times, `grid.match` 3.5 times; on the held-out scans 6.2 to 7.7 and 2.9 to 3.2 times, the lower values on a busy machine. The loop closures of chapter 25 6 and 4 times. Equal bit for bit. See "Limits of the search kernel" |
| `registration.cpp`, `registration.rs` | the sums of a step of NDT and GICP in `registration.register` | on KITTI 00, NDT 23 times and GICP 20 times with the Rust loop, 20 and 17 with the C++ one; `register` 4.2 and 3.5 times. On the held-out scans 2500 and 3500 `register` 4.4 and 5.4 times (NDT), 3.2 times (GICP). Poses differ by at most 2e-16 and lie 5 to 25 mm from the ground truth. What was left was the search in SciPy's k-d tree, now `tree.cpp`. The terms of a pair are in `core/registration.h`, which the CUDA kernel uses too |
| `tree.cpp`, `core/tree.h` | SciPy's k-d tree under `registration.register`, `registration.Cloud` and `maps.chamfer` | the bar is 1.5 throughout, because SciPy is compiled. On KITTI 00 the searches of a registration 3.2 to 7.7 times, `register` 2.5 to 3.4, the covariances of a cloud 2.8, `Cloud` 2.0 and `chamfer` 2.2 times. Held out, KITTI raw drive 0009 and TUM fr3 walking_halfsphere: 3.9 to 11.9, 2.5 to 5.6, 2.9, 2.0 to 2.2 and 2.3 to 3.2 times. Distances equal bit for bit. Its `pairs` does the search, the gathering and the Jacobian of a point-to-plane step of `register` in one pass: 8.6 times its NumPy twin over the bare search, and `register` on the local maps of `lidar_slam` 1.5 times on KITTI 00 and 1.4 times on KITTI 06, where the clouds are twice as large and the bar of 1.5 is missed (busy machine). Equal bit for bit, the sums stay with BLAS. See "The search of a registration" |
| `chol.cpp` | SuperLU in a step of `solve.solve` without elimination: a multifrontal sparse Cholesky factorisation whose symbolic step is done once | on four pose graphs 3.2 to 5.1 times faster than SuperLU, on three held-out ones 2.8, 3.7 and 5.4 times. The bar is 1.5 here, because SuperLU is compiled too. See "The graph solver" |
| `graph.cpp` | residuals and Jacobians of `factors.Between` on SE(2) and SE(3) | 8.6 to 9.8 times, held out 8.0 to 8.8. At most 8e-16 from NumPy. With both kernels `solve.solve` is 1.9 to 3.0 times faster |
| `tsdf.cpp` | `tsdf.tangent_planes`, `_touched` and `_fuse` for a depth image, `_beams` for a scan, `_surface` for the mesh | in NumPy they are about 90 % of an image of TUM fr3 at voxels of 1 cm (0.3 s). On sitting_static the normals 5.6 times, the blocks 8.4, the voxels 11, the three together 8.4 times, `integrate_depth` 4.3 times; the beams of KITTI 00 at 0.2 m 10 times, `integrate_scan` 6.1 times. On the held-out walking_static and scans from 1000 the three 11, the beams 8.4, `integrate_depth` 4.0 and `integrate_scan` 6.0 times. Equal bit for bit. All on a busy machine; the normals alone were once at 4.7, before they kept only the rows they need. The mesh: 270 to 31 ms for 322 000 triangles (8.6 times), 8.1 to 9.7 times on a second map and with other smallest weights, on the held-out walking_halfsphere 1990 to 207 ms (9.6 times) |
| `direct.cpp` | `_reference` and `_step` in `direct`: the grey values and Jacobians of the points, the sums of a Gauss-Newton step (method "ic") | on KITTI 00 reference 26 to 39 times, step 8.2 to 9.8 times; `align_se3` 7.3 to 7.9 times, `direct_vo` 1.5 to 1.8 times. On the held-out KITTI 07 40 to 44, 9.2 to 9.7 and 7.1 to 8.5 times. The sums agree within 3e-14, and after 180 frames the positions differ by 2e-12 m. What is left of `direct_vo` is OpenCV's stereo matcher and the choice of the points. The step alone FAILED the bar at first, with 4.7 to 4.8 times; taken in blocks of 64 points, two divisions at a time, it passed. See "The points of a direct alignment: no kernel" |
| `place.cpp` | `place.similarity_matrix`, the scores of all pairs of images | 4541 images of KITTI 00 29 to 1.8 s (16 times), 1000 images 12 to 13 times; 1000 of the held-out KITTI 07 13.7 times. Equal bit for bit. Only for single precision, which is what chapter 15 uses |

Held-out data for the final check of each kernel, not used while writing it: BAL 49-7776, EuRoC V1_03_difficult, KITTI 00 scans 1000 to 1149, TUM fr3 walking_static for `tsdf`; for its mesh and its CUDA kernel TUM fr3 walking_halfsphere and KITTI 00 scans 3700 to 3749; KITTI 07 for `direct` and `place`.

## From C++

Fourteen of the fifteen C++ kernels can be used without Python. Their work is in headers under `slamfoundry/_native/core/`, over pointers and sizes, and the `.cpp` file beside each binds it:

| Header | Gives | Bound by |
|---|---|---|
| `core/kdtree.h` | nearest neighbours, the pairs of a point-to-plane step, covariances of neighbourhoods, eigenvectors of 3 x 3 matrices | `tree.cpp` |
| `core/sums.h` | H and g of a step of NDT or GICP | `registration.cpp` |
| `core/features.h` | Hamming distances between binary descriptors, and the two nearest of each; needs GCC or Clang | `features.cpp` |
| `core/window.h` | the linearisation of the sliding window with the landmarks eliminated, and its cost, both without the prior | `window.cpp` |
| `core/ba.h` | residuals and Jacobians of the BAL and pinhole cameras, the normal equations, the elimination of the points and its back-substitution, the unformed S and its conjugate gradients | `ba.cpp`, and `ba_cuda.cu` takes one observation, one point block, and for the unformed S the factorisations of the blocks and the loop |
| `core/preint.h` | the preintegration of one IMU interval, with bias derivatives and covariance | `preint.cpp` |
| `core/place.h` | the scores of all pairs of images from their word weights | `place.cpp` |
| `core/grid.h` | the two-level search of correlative scan matching | `grid.cpp` |
| `core/graph.h` | residuals and Jacobians of measured relative poses on SE(2) and SE(3) | `graph.cpp` |
| `core/direct.h` | reference values, Jacobians and the sums of a step of sparse direct alignment; needs GCC or Clang | `direct.cpp` |
| `core/tsdf.h` | the normals of a depth image, the blocks that it touches, the voxels of the beams of a scan, and the mesh (adding a depth image to the map is in `tsdf.cpp`); needs GCC or Clang | `tsdf.cpp`, and `tsdf_cuda.cu` takes the walk of a segment |
| `core/maps.h` | the voxels that a scan hits and crosses, and the occupancy map built from scans; needs GCC or Clang | `maps.cpp` |
| `core/tiles.h` | the tiles in which that map is kept | through `core/maps.h`, and `maps_cuda.cu` |
| `core/lidar.h` | the voxel filters, and the local map of LiDAR odometry with its nearest neighbours, planes and normal equations | `lidar.cpp` |
| `core/msckf.h` | the MSCKF's triangulation, the residuals and Jacobians of a track, and the propagation of one IMU sample | `msckf.cpp` |
| `core/tree.h` | the search of a built k-d tree, the same lines on the processor and the card | `registration_cuda.cu`, and `core/kdtree.h` |
| `core/eig3.h` | eigenvalues and eigenvectors of symmetric 3 x 3 matrices, several at a time | through `core/kdtree.h` |
| `core/registration.h` | the terms of one pair of a step of NDT or GICP, on the processor and the card | `registration_cuda.cu`, and `core/sums.h` |

Each header keeps its names in a namespace. Add `slamfoundry/_native` to the include path (the headers are in the source package and in the installed one), compile as C++17 with `-ffp-contract=off` and link with the thread library. Where a header checks an argument, a bad one throws `std::invalid_argument`; what has no answer, a matrix without an inverse or eigenvectors that do not converge, is a `false`. Threads come from the `threads::Team` that is passed in (`threads.h`, one folder above `core/`), which reads `SLAMFOUNDRY_THREADS`. These are C++ headers: there is no C interface and no promise that a signature stays. The other kernels are not split this way yet.

`core/lidar.h`, `core/msckf.h`, `core/features.h` and `core/window.h` check none of their sizes and pointers, and `core/ba.h` only the pattern of its blocks: the bindings do that. `chol.cpp` stays whole: with its class moved into a header, its factorisation and solve ran the same instructions, but `again` took 8 % and the symbolic step 3 % longer, and starting both on a 64-byte line did not remove that.

[`examples/cpp`](../examples/cpp) aligns a scan to a cloud and preintegrates an IMU interval, built by CMake alone:

```bash
cmake -S examples/cpp -B build/example && cmake --build build/example
build/example/align_and_integrate target.txt source.txt imu.txt 0.005
```

`tests/test_cpp_example.py` holds every number it prints to the bits of the kernels called from Python. The same held on two scans of KITTI 00 with 200 intervals of EuRoC MH_01. The pose of `registration.register` is not the same bits, as NumPy multiplies and solves with BLAS and LAPACK; on those scans the two differ by 6e-17.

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

## The reduced camera matrix

Bundle adjustment eliminates the points and is left with the reduced matrix S of the cameras, (C c)^2 numbers for C cameras of c = 6 or 9. Two cameras have a block in S only where they see a common point. `ba.solve` keeps S dense or as its non-zero blocks (`ba.schur_blocks`), factorised by `chol.cpp` in a minimum-degree order of the cameras whose symbolic step is done once. `sparse=True` or `False` forces one form. Which jobs have many cameras: none of the library's own (the local adjustment of `KeyframeSLAM` holds at most some 50), a global adjustment of a map does (1450 keyframes on KITTI 00).

The problems: the map of a `KeyframeSLAM` run over KITTI 00 (real); the three files of BAL; a made-up drive on a grid of streets that comes back to streets it has seen (360 observations per camera, tracks calibrated to the KITTI map, which has 2.1 % of its blocks filled at 1450 cameras and no block between cameras far apart in time, because a loop does not merge points; the drive with merged points has twice as many neighbours per camera); and cameras all round one object. One step (build S, factorise, solve), one core, 2026-12-29, on a loaded machine, processor time:

| Problem | Cameras | Blocks of S filled | Numbers in the factor / (C c)^2 | Sparse | Dense | Dense / sparse |
|---|---|---|---|---|---|---|
| BAL 16-22106, 21-11315, 49-7776 | 16 to 49 | 84 to 100 % | about 100 % | 64, 29, 41 ms | 69, 26, 41 ms | 1.1, 0.9, 1.0 |
| drive | 50 | 55 % | 44 % | 13 ms | 20 ms | 1.5 |
| drive | 100 | 29 % | 21 % | 35 ms | 53 ms | 1.5 |
| drive | 300 | 11 % | 7 % | 96 ms | 430 ms | 4.5 |
| drive | 1000 | 3.7 % | 3.2 % | 356 ms | 7.0 s | 20 |
| KITTI 00, first 100 keyframes | 100 | 26 % | 23 % | 21 ms | 35 ms | 1.7 |
| KITTI 00, first 500 | 500 | 6.2 % | 6 % | 121 ms | 2.8 s | 23 |
| KITTI 00, all | 1450 | 2.2 % | 2 % | 403 ms | not run | |
| one object, all cameras see all points | 100 | 100 % | 100 % | 212 ms | 161 ms | 0.76 |
| one object | 500 | 100 % | 100 % | 22.6 s | 13.8 s | 0.61 |

What decides is the size of the factor, not the share of filled blocks: with 3 points per camera pair drawn at random, 400 cameras fill 26 % of the blocks and 94 % of the factor, and sparse is 0.59 times as fast. Made-up covisibility in bands and at random (70 to 400 cameras) gave: at 25 % or less in the factor sparse is 1.07 to 2.3 times faster, from 38 % on it is slower (0.58 to 0.83). The rule (`solve._may_pay`, `solve._pays`):

- sparse from 600 unknowns (100 cameras of 6), where the factor holds at most 25 % of (C c)^2 numbers. The symbolic step tells that before anything is factorised
- where S is assembled by SciPy (without the compiled kernels, and in `solve.solve` where the eliminated variables are not points seen by one type), from 1800 unknowns where at most 10 % of the blocks are filled, and with `chol.cpp` still at most 25 % in the factor. `ba.solve` in NumPy: sparse was 0.74 to 0.80 times as fast at 600 and 900 unknowns, 1.0 at 1800, 2.0 at 3000
- above 12000 unknowns, where the dense form needs 2.3 GB or more, sparse whenever at most half of the blocks are filled and the factorisation fits in the budget
- the budget is 4 GB for one factorisation; `SLAMFOUNDRY_MEMORY` sets another number of GB. A smaller one also lowers the 12000. What the sparse form will take is known before any of it is asked for: first from the minimum-degree order of the cameras, then exactly from the symbolic step (`Cholesky.bytes`: factor, largest front and stack). Where neither form fits, `ba.solve` takes conjugate gradients
- from 600 unknowns, where the sparse form does not pay and S would fit dense, conjugate gradients on trial ("Without forming S" below). The rule never looks at how much memory is free, because the choice changes the last bits of the result. A form that was asked for by name is refused with a `MemoryError` where the machine has not enough left

Below 600 unknowns nothing is counted: every job the library had before runs as it did, bit for bit.

Until 31 December 2026 the rule had no limit of memory above 12000 unknowns, and the symbolic step already took the memory of the factorisation. The dense form held three copies of S on the way and now holds one besides S itself: at 6000 unknowns the peak above S fell from 856 to 329 MB, with the same bits.

A factor belongs to whoever made it. `Cholesky.factor` gives out its number together with the factor, and `again` refuses the number of a factor that has been replaced, also by one that failed. Before, two threads that shared one symbolic step could take each other's solutions without a word: 176 of 6429 answers in a test made for it, and none since.

Until 31 December 2026 `solve.solve` kept the later rule, 1800 unknowns and 10 %, also where the kernels assemble S, so short flights were solved dense. `vio.smooth` on the first keyframes of EuRoC MH_01 (15 unknowns each), CPU time with one thread, medians of five
alternating pairs on a busy machine, the same cost and states to 1e-13:

| Keyframes | Dense | Sparse | Times faster |
|---|---|---|---|
| 40 | 1.2 s | 0.6 s | 2.2 |
| 60 | 3.7 s | 1.5 s | 2.1 |
| 100 | 12.5 s | 3.8 s | 3.1 |
| 150 | 35.9 s | 7.9 s | 4.2 |
| 200 | 52.1 s | 8.5 s | 6.2 |

Cameras round one object are solved dense as before.

`solve.solve` eliminates in the same way (the points of `ba.to_core`, or any variable type named `eliminate`), with blocks of the kept variables of any sizes and the same factorisation. One step on the drive, dense against sparse: 100 cameras 128 against 158 ms, 300 cameras 0.62 against 0.52 s, 500 cameras 2.0 against 1.0 s, 1000 cameras 10.7 against 3.4 s. A third of that sparse step was SciPy's product F F^T. Eight accepted steps at 1000 cameras took 200 s dense and 63 s sparse and reached the same cost to 13 digits.

Where the eliminated variables have 3 coordinates and every factor that touches one of them touches, besides it, variables of one kept type only (`smooth`: the poses; stereo and pinhole bundle adjustment through `ba.to_core`, but not BAL's, whose intrinsics are a type of their own), the sparse S of `solve.solve` comes from the kernel `ba.schur_blocks` and no F is formed. The blocks of the other kept variables are added from H_kk. A step of the dense form, and every case with two such types, is as before; the times of the paragraph above were measured before the kernel was used here. The rule that picks dense or sparse did not change. `smooth` as a whole, in three pairs of runs in turns on a slow core of a busy machine: V2_02 1.77 to 1.91 times faster than with SciPy's product, MH_01 1.44 to 1.66 times, with the same final costs to 9 digits or more on all 21 recorded flights and the same peak memory on MH_01 (3.8 GB).

Whole solves of the drive, one core: 1000 cameras, 114 208 points, 360 000 observations, 37 s and 0.42 GB sparse against 631 s and 1.4 GB dense, the same final cost to 13 digits. 5000 cameras, 545 000 points, 1.8 million observations: 100 iterations (not converged by then) in 530 s with a peak of 1.8 GB; `status`, which looks for directions that nothing measures, 80 s more and a peak of 5.1 GB. Memory of S at 5000 cameras by hand: dense (30 000)^2 x 8 B = 7.2 GB for one copy, and the dense solve holds about four (16 GB a copy with BAL's 9 per camera); sparse 110 007 blocks x 288 B = 32 MB, their places 78 MB, the factor 60 MB.

### Without forming S

Where most cameras see the same points, S is full and neither form fits 5000 of them in 8 GB. `ba.solve` can leave S unformed (`pcg=True`, `ba._Iterative`): conjugate gradients on S, its products taken through the points, preconditioned by the diagonal block of each camera, each step to a tenth of its first residual. A step that ends before that, after 500 products, is still tried, and `report.failures` says how far it came. Whole solves on one core, the direct form against it, 2000 points round one object and 360 of them for each camera:

| Problem | Direct | Conjugate gradients in NumPy | Compiled |
|---|---|---|---|
| one object, 100 cameras | 0.32 s | 0.77 s | 0.32 s |
| one object, 200 cameras | 1.6 s | 1.6 s | 0.58 s |
| one object, 300 cameras | 6.3 s | 2.2 s | 1.1 s |
| one object, 500 cameras | 27 s | 3.4 s | 1.8 s |
| drive, 100 cameras | 0.51 s, sparse | 5.5 s | 2.0 s |
| BAL 16-22106 | 0.95 s | 6.4 s | 2.6 s |

Processor time on a busy machine, 2026-12-31, and the same final cost to 1e-9 in every row. All else in a step is compiled in the three columns. In NumPy one object with 5000 cameras, for which S does not fit (7.2 GB a copy), took 381 s and converged.

`ba::Unformed` in `core/ba.h` is the compiled form: H_cp H_pp^-1/2 of each observation, kept in the order of the cameras and, for several threads, again in the order of the points; the Cholesky factor of each camera's block; and the whole loop of conjugate gradients. It takes as many products as the NumPy code and gives the same bits with any number of threads. Building it is 5 to 8 times faster than in NumPy. One product is only 1.2 to 3.3 times faster on one thread, below the bar of 5, because it waits for memory and SciPy's product is compiled too; the whole solve is 1.9 to 2.7 times faster, above the bar of 1.5.

One object serves all the steps of a solve. It groups the observations once and every `factor` fills the same memory, its loop over the points divided among the threads as well. `factor` gives a number, and `rhs` and `solve` refuse the number of a factor that has been replaced, also by one that failed, so that of two threads neither takes the other's. The table above and the factors of 5 to 8 and of 1.9 to 2.7 were measured with a new object at every step: on the 500 cameras, the factor of a step, with the inverses of the point blocks and the right-hand side, now takes 9.7 ms against 12.4 on one thread and 6.7 against 12.9 on 8.

With `SLAMFOUNDRY_CUDA=1` the sums over observations are taken on the card from 125 000 observations on (`ba_cuda.Unformed`), for every camera and every robust kernel, since only the blocks and W reach it. A product reads all of F, so it waits for memory, of which the card has more. The factorisations of the blocks and the loop of conjugate gradients stay on the processor, in the code that `ba::Unformed` runs. Every sum is added in the processor's order, so the card gives its bits: the right-hand side, every product, and the whole of `ba.solve` on 150, 300 and 500 cameras round one object, on a drive of 100 and on BAL 16-22106. That order is one thread for one sum, where the other sums of the file are chunks and a fold. It matters because near the end of Levenberg-Marquardt the last bit of a step decides whether it is taken: the processor against itself, with only the observations in another order, took 236 to 339 products on the 500 cameras and 255 to 664 on the BAL problem, with the same final cost to 1e-9. What can run side by side runs first: one thread for each observation writes its terms, and one thread for each sum then adds them up, which made a product 1.07 (500 cameras) to 4.5 times (BAL 16) faster than one thread doing both.

Whole `ba.solve(pcg=True)` against the processor in turns after a warm-up, by the clock at load 4 to 7 (2026-12-31, i9-13980HX, laptop RTX 4090), 24 pairs against 8 threads and 3 to 9 against one. The interval is the one of 95 % for the median:

| Cameras round one object | 8 threads / card, median | Interval | Pairs below 1.5 | 1 thread / card |
|---|---|---|---|---|
| 300 (108 000 observations) | 1.50 | 1.47 to 1.53 | 12 of 24 | 2.13 to 2.35 |
| 350 (126 000) | 1.63 | 1.59 to 1.67 | 0 | |
| 400 (144 000) | 1.62 | 1.61 to 1.65 | 0 | |
| 450 (162 000) | 1.62 | 1.60 to 1.63 | 0 | |
| 500 (180 000) | 1.86 | 1.81 to 1.90 | 1 of 24 | 2.75 to 3.22 |

300 cameras were to reach 1.5 as well and FAILED, so the card is used from 125 000 observations. Smaller problems with many products lose by that limit: a drive of 300 cameras, also 108 000 observations but 41 049 products, took 7.7 s on the card and 21 to 25 s on 8 threads, and the number of products is not known beforehand. Against 8 threads the card is 0.8 to 1.3 times as fast at 9 000 to 27 000 observations and 1.0 to 1.5 times at 31 000 to 84 000.

Most of the card's time in a factor is the copy of W, 1.9 of 2.4 ms at 300 cameras, and page-locked memory would copy it hardly faster. The rest of a step, the Jacobians and the back-substitution, runs on the processor in both. The first such solve of a process also starts CUDA, about 0.13 s. On 180 000 observations the arrays take 58 MiB of the card, beside 240 MiB for the context and the module.

Which form is the faster one depends on how many products a solve needs, and nothing tells that beforehand: cameras round one object need 10 to 20, the photo collection BAL 16-22106 some 25, a chain of 240 cameras 45 and a drive of 100 cameras 160. So `ba.solve` tries. Conjugate gradients may take the products that cost half the arithmetic of one dense step (at least 20), and the first solve that needs more hands over to the dense form for the rest of the iterations. The arithmetic is counted and not timed, so the choice is the same on every run and machine. Whole solves by this rule against the dense form, processor time on one thread:

| Problem | Products | Dense / rule |
|---|---|---|
| one object, 100, 150, 200, 300 cameras | 146 to 289 | 1.0, 2.9, 2.4, 4.9 |
| one object, 200 cameras, Huber, 2 % of the observations wrong | 356 | 2.8 |
| one object, 240 cameras, monocular | 283 | 3.1 |
| each point seen by 4 cameras drawn from 200 | 426 | 5.6 |
| two halves of 100 cameras joined by 6 points | 467 | 1.5 |
| a chain, each point seen within a third of it, 150 and 240 cameras | 123, 1529 | 1.1, 1.7 |

With 8 threads for both, by the clock, it was 6.1 times faster at 150 cameras round one object, 7.2 at 300 and 2.0 on the two halves. The final costs agree to 5e-16 and `weakest` to 9e-10. For monocular cameras `weakest` differed by 6e-6, because each solve ends at its own scale of the map (3e-5 apart); at one scale it agrees to 1.2e-9. `status` and `weakest` form S once, when they are asked for. Below 600 unknowns nothing changes, and without the kernels nothing does. BAL problems with `SLAMFOUNDRY_CUDA=1` keep the dense form on the card up to 1800 camera unknowns: there it was 5.7 times faster than conjugate gradients on 8 threads at 630, 1.4 at 1350, equal at 1800, and 0.4 at 2250.

Not shown: a large real photo collection. The three BAL files at hand have fewer than 600 unknowns. Where S does not fit at all there is no form to hand over to: a step that ends early is in `report.failures`, `status` cannot test for directions that nothing measures, and there is no `weakest`. A preconditioner of the blocks of 32 cameras in a row was tried: it needed 3 to 11 times fewer products on the drive and still lost to the factorisation at every size there, so it is not in the library. `solve.solve` has no such form.

The factorisation against SuiteSparse CHOLMOD on the same scaled matrices (a baseline only; its supernodal part is under the GPL), one thread, OpenBLAS told the right processor: factor of the KITTI 00 map 48 against 79 ms, of the drive with 500 cameras 23 against 36 ms, with 1000 38 against 56 ms; the solutions differ by at most 3e-12. CHOLMOD stores 1.4 times fewer numbers and substitutes faster.

The kernel `schur_blocks` on the KITTI 00 map with 100, 500 and 1450 cameras: 11.2 to 11.8 times faster than its NumPy twin, the whole step 9.4 to 10 times, at most 4.4e-15 apart relative to the diagonal. It is the loop of `schur`; its off-diagonal blocks are those of the dense S bit for bit.

The GPU builds a dense S. Ten iterations on the drive with BAL cameras, wall clock, against the sparse form on one core: 30 cameras 0.04 against 0.36 s, 50 cameras 0.25 against 0.66 s, 70 cameras 0.46 against 0.88 s, 100 cameras 1.28 against 1.22 s, 200 cameras 7.6 against 1.9 s, 300 cameras 14.4 against 5.4 s. So the GPU is worth having below about 100 cameras, and where S stays dense. From there on a drive is solved on the processor, also with `SLAMFOUNDRY_CUDA=1`.

## The search of a registration

Before, with the kernel for the sums on, two scans of KITTI 00 of 9800 points each: the search took 80 % of `register` for point-to-plane, 85 % for GICP and 73 % for NDT, so no search could make them more than 5.0, 6.5 and 3.6 times faster. In `Cloud` it took 42 %, at most 1.8 times; together with the covariances behind it, which the kernel therefore sums as well, 74 %. Building the tree is 3 % of a cloud and a quarter of `chamfer`.

| Structure | Thinned scans of KITTI 00 | Other shapes, the least and the most |
|---|---|---|
| SciPy with other settings: leaf size, unbalanced, not compact | 0.76 to 1.09 | |
| the columns of `lidar.cpp` as they are, cells of 2 m | 3.1 to 5.6, for 20 neighbours 1.5 | 0.22 to 4.5 |
| a k-d tree, searched anew each time | 2.1 to 2.5 | |
| a k-d tree that keeps two candidates more than asked for | 3.2 to 6.4 | 1.5 to 6.0 |

Times faster than SciPy as it is called now, tree or grid included. The other shapes are depth images of TUM, a wall, a pole, two clusters 500 m apart, one far outlier, no overlap, a bound of 30 m and scans that were not thinned.

- The columns are the fastest on the scans they were made for, by 1.0 to 1.3 times when written for this job. Everywhere else they hang on the size of a cell and can take 4.5 times as long as SciPy. The k-d tree has no such size and was never slower than SciPy, so it is used
- Between two steps a scan moves by little. From the second call on the tree keeps k + 2 candidates for each point, with the distance bound of `lidar.cpp` that proves the answer unchanged. A single call keeps nothing and pays nothing
- `registration.Tree` is SciPy's `cKDTree` with this search inside. What the kernel does not do, other norms, several k, points that are not in space, SciPy still does
- `lio` gains nothing: its compiled code has the columns already, and its k-d tree is for the NumPy code and for reading

Ties: of points at the same squared distance, computed in doubles, the one with the lower index comes first. SciPy takes the one it meets first, which changes with its leaf size. Thinned LiDAR scans had no tie in any search; depth images have some.

One check FAILS. On two depth images of TUM fr3 sitting_static, thinned to 2 cm, GICP ends 1.3e-4 to 1.5e-4 from its pose with SciPy, where rule 4 allows 1e-6. Cause, by test: six of 21000 points have two nearest neighbours at the same distance, whose covariances differ. SciPy with these six set to the lower index gives the kernel's pose bit for bit, and SciPy with a leaf size of 4, 8 or 32 gives it as well. Both poses are 0.017 m from the truth. The rule was widened for ties afterwards (above); before that this was a FAIL. The other three methods pass there, and all four on the held-out images. NumPy code and chapters use SciPy as before.

A whole scan of KITTI 00, thinned to 0.5 m, made into a cloud and registered, in four versions (scans 100/101 and 2000/2001, median of five runs in turns, poses within 1e-15):

| | GICP | NDT |
|---|---|---|
| SciPy's search | 147 and 136 ms | 338 and 254 ms |
| `tree.cpp` | 98 and 102 ms | 172 and 135 ms |
| `tree.cpp`, and thinning with one number per voxel | 42 and 37 ms | 111 and 73 ms |
| the same with the steps in CUDA | 34 and 34 ms | 47 and 36 ms |

The third row is NumPy: `voxel_downsample` sorted rows of three numbers and took 77 to 85 ms for a scan at 0.25 m. Sorting one number per voxel takes 11 to 14 ms and gives the same bits. It is on for everybody, kernels or not.

## Matching without the matrix

`features.nearest` asks for two numbers per descriptor and used to build N x M for them. The kernel computes one row of distances, takes its two smallest, and goes on. The NumPy code, the fallback, does the same with 128 rows at a time.

Peak memory of one call above what the process held before it, each in its own process, KITTI 00 descriptors:

| | 5000 x 5000 | 20000 x 20000 |
|---|---|---|
| the whole matrix from `hamming`, then `knn` | 477 MiB | 7.5 GiB |
| NumPy code, 128 rows at a time | 103 MiB | not run |
| 128 rows at a time, `hamming` kernel and `knn` | 12 MiB | 49 MiB |
| `nearest`, the kernel | 0.1 MiB | 0.5 MiB |

The third row needs no new kernel, so memory alone would not have justified one. Time does: thread time, medians, sides in turns, load about 40.

| one `nearest` | 500 x 500 | 2000 x 2000 | 5000 x 5000 | 20000 x 20000 |
|---|---|---|---|---|
| `nearest` | 0.93 ms | 12 ms | 80 ms | 1.2 s |
| 128 rows at a time, `hamming` kernel and `knn` | 2.3 | 43 | 314 | 4.9 s |
| the whole matrix, `hamming` kernel and `knn` | 2.7 | 79 | 3.5 s | 54 s |
| OpenCV's `batchDistance` with K = 2 | 3.7 | 57 | 374 | 4.6 s |

The job of two images matched both ways goes through all pairs twice with `nearest`, where the matrix served both directions, and is 3.2 to 5.6 times faster all the same. One pass for both directions could save up to half of it and was not written.

Other places build a whole matrix before they take a minimum. None was changed: `vo.epipolar_mask` (N1 x N2, 20 MB with its distances at 2000 features, the mask that OpenCV's matcher reads in `mono_vo`), `opt.kitti_pose_graph` (keyframes x keyframes x 3, 5 MB on KITTI 00) and the objects x places of `semantic.scene_graph`.

## Threads inside a kernel

`SLAMFOUNDRY_THREADS=4` lets the kernels of the registration (`tree.cpp`, `registration.cpp`), of the local map of LiDAR odometry (`lidar.cpp`), of the maps (`tsdf.cpp`, `maps.cpp`) and of bundle adjustment (`ba.cpp`) use four threads. The default is 1, because many jobs already run one process on each core. The work is cut into chunks of a fixed size, and each chunk either writes to places of its own or has its partial sums added in the order of the chunks, so any number of threads gives the same bits; `tests/test_native_threads.py` holds 1 to 4 and more to that, a hundred times. The threads are those of the standard library and stay between two calls (`threads.h`): starting three takes 0.1 ms, handing work to waiting ones under 1 us. OpenMP would be one more thing to install and was not timed.

Rule, fixed before the measurement: a job keeps its threads if four cores make it at least 1.3 times faster by the clock on the wall. KITTI 00, medians of 12 runs in turns on two fast and two slow cores with other jobs on them (load 35 to 50); the efficiency is the gain divided by the number of threads:

| Job | 2 threads | 3 threads | 4 threads | Efficiency with 4 |
|---|---|---|---|---|
| covariances of the neighbours | 1.92 | 2.60 | 3.19 | 80 % |
| `Cloud`, all of it, when its eigenvectors were LAPACK's | 1.56 | 1.78 | 1.95 | 49 % |
| `register`, point-to-plane, local maps | 1.36 | 1.49 | 1.54 | 39 % |
| `register`, GICP | 1.22 | 1.67 | 1.70 | 43 % |
| `register`, NDT | 1.08 | 1.38 | 1.29 | 32 % |

NDT was measured again because it lies at the limit: 1.48, 1.30, 1.54 and 1.62 times in four rounds of 25, so it stays. With threads in the search only and not in the sums it gained 1.03 to 1.29.

- Adding partial sums changed the last bits of NDT and GICP once, with one thread too: over 50 pairs of scans of KITTI 00 the poses moved by at most 4e-15, with the same number of iterations and pairs. Point-to-plane is equal bit for bit
- `LidarSLAM` on KITTI 06 takes 122 and 116 ms per scan besides the odometry with one thread, 77 and 106 with two, 69 and 91 with three, 63 and 89 with four (wall clock, two rounds, load 24 to 35 in the first and 27 to 48 in the second). Loops, poses and covariances are the same bits in all eight runs. The bar of 100 ms is met with three and four threads, with two only on the quieter machine, and not with one
- The eigenvectors of the covariances were LAPACK's until 2026-12-29: 15 of the 40 ms of a `Cloud` of 9700 points with one thread, where small_gicp needs 20 to 26 for its tree and covariances. See "Eigenvectors of 3 x 3 matrices". Thinning is the other way round, 1.6 ms against 7 to 9
- NDT sums on separate arrays with explicit vectors, a trial: with four numbers per vector (AVX2) 1.38 to 1.41 times faster than the Rust loop on a fast core and 1.53 on a slow one, with two numbers per vector, which every x86-64 has, 0.86 to 1.11. The bar was 1.5, so it was not kept

### Maps and bundle adjustment

The same rule, 2026-12-28, on four of the slower cores of the machine, medians of 12 runs in turns. A run counts only if each of the four cores was less than 30 % busy just before and just after it; this condition was added after runs on busy cores gave anything from 0.66 to 1.47. The load of the 32 threads of the machine in the counted runs was 6 to 25. Each cell gives two counted runs. The jobs: `tsdf.build` from 10 scans of KITTI 00 with 0.2 m voxels, 4 depth images of TUM `sitting_static` into 1 cm voxels, `maps.build` from 10 scans with 0.2 m voxels, `ba.solve` on the problem 21-11315 of BAL, 10 iterations:

| Job | 2 threads | 3 threads | 4 threads | Efficiency with 4 |
|---|---|---|---|---|
| `tsdf.build`, distance map of scans | 1.20, 1.16 | 1.37, 1.34 | 1.47, 1.39 | 35 to 37 % |
| distance map of depth images | 1.36, 1.45 | 1.54, 1.71 | 1.64, 1.81 | 41 to 45 % |
| `maps.build`, occupancy map | 1.19, 1.16 | 1.27, 1.26 | 1.30, 1.33 | 33 % |
| `ba.solve` | 1.04, 1.10 | 1.32, 1.28 | 1.50, 1.40 | 35 to 38 % |

`maps.build` is just at the bar, and on busier cores it was often under it.

One thread against the code before, whole job, medians of 30 runs in turns: 1.01 times the time for the depth images, 1.00 for `tsdf.build`, 1.01 for `maps.build` and 1.02 for `ba.solve`, where 1.03 was allowed. Shorter runs of `ba.solve` gave 1.01 to 1.04.

- The bits are those of the code before (the course's commit d6dc9f8), with one thread and with any number. No sum is added in another order: each camera, point, voxel or range of voxel keys is added up by one thread, in the order that one thread takes
- Divided are: the normals, blocks, voxels and beams of `tsdf.cpp`; the rays and the tiles of `maps.cpp`; the residuals, normal equations and Schur complement of `ba.cpp`
- The four cores should be free. With other jobs on them `maps.build` once gained nothing (0.91) and `ba.solve`, which has many short parallel stretches, was slower with four threads than with one (0.66 times at the worst)
- With several threads `ba.solve` allocates scratch arrays at every step. Telling glibc to keep freed memory did not change its gain (1.41 and 1.42)
- On one core the functions for several threads take longer than those for one, before any thread is started: on BAL 21-11315, 13.3 ms against 8.7 for the residuals and normal equations and 20.5 against 16.3 for the Schur complement (2026-12-29, load 40 to 60). Scratch arrays kept between steps end most of the page faults and leave the time as it was. The cause is not known. The wait at the end of a stretch is small beside it, 0.5 ms on average for the longest ones, of 9 ms
- One thread and several threads have separate functions. In one large function GCC stopped inlining, and one thread was up to 11 % slower
- Not divided: the back-substitution (6 % of `ba.solve`), the inverses of the point blocks and the mesh of a distance map. The residuals and normal equations of pinhole and stereo bundle adjustment have been divided since 2026-12-31, for a `BA` itself and not for a subclass; the measurements above are of a BAL problem
- ThreadSanitizer reports nothing on the four jobs, the tests of these kernels and their malformed input, and it does report a race planted in the rays of `maps.cpp`. Two malformed calls of `tsdf.touched` take more than 60 s of processor time under a sanitizer; under AddressSanitizer they are run to their end, see "Sanitizers"

`grid.match` got no threads. The search is 31 % of the job, and the parts of it that could run side by side, the bound tables and the two coarse passes, are 22 %: at most 1.2 times on four cores, under the bar of 1.3. The blocks of the search are opened one after the other, because each may rule out the next. For loop closures, with a window of 8 m, those parts are 41 % of the job and the ceiling is 1.45 times. That was not tried.

### The local map of LiDAR odometry

2026-12-31. `lidar.cpp` takes the queries of a search in chunks of 128. What a search keeps, the candidates and the plane of each point, belongs to one query, so threads never write to the same place. The normal equations are still added up by the calling thread, point by point in the order of the scan, so no bit changes. A second caller on a map that is being searched does not wait: it searches without the kept candidates, which gives the same. A search never changes the points of a map, adding points makes a new one, so both may happen at once.

- Bits: the 1022 and 1196 searches that `lio.Odometry` makes on 60 scans of KITTI 00 and 07 give the bytes of the kernel before (commit d4dab10) with 1, 2, 4 and 8 threads, and from two Python threads on one map; the trajectories are equal too
- One thread against the kernel before, all searches, the two in turns call by call, 31 pairs, load 9 to 12: 0.98 times the time on KITTI 00 and 0.99 on 07, where the kernel before against a second build of itself read 0.99 and 0.99. In turns by map instead, at a load of 16 to 23, the readings were 1.00 to 1.02

Four threads against one on four fast cores, 200 scans of KITTI, two odometries in step with the order turned at every scan. A run counts if each of the four cores was less than 30 % busy just before and just after it; load of the 32 threads 6 to 11. Three counted runs each:

| Job | KITTI 00 | KITTI 07 |
|---|---|---|
| the searches alone, recorded and run again | 1.9 to 2.1 | 1.9 to 2.0 |
| the registration (`scan_to_map`) | 1.51 to 1.62 | 1.52 to 1.53 |
| the whole odometry (`step`) | 1.19 to 1.25 | 1.24 to 1.25 |

- The registration keeps its threads by the rule above, the whole odometry is under it: most of `step` is not the search
- One call of the normal equations on KITTI 00 took 150 us with one thread, 137 for the search and the planes and 13 for the sum, and 62 us with four, 48 and 14. Outside these calls `scan_to_map` spends about 0.2 of its 0.8 s in NumPy: moving the points, solving, updating the pose. Sums added per chunk would divide the 13 us too, but change the last bits, and were not tried
- With other jobs on the four cores the gain can be lost: the registration read 1.06 to 1.14, and two runs of the searches alone took 1.05 and 1.12 times as long with four threads as with one. A call is so short that one thread that is set aside holds up the rest
- Chunks of 32, 64 and 256 queries were within 2 % of 128
- `LidarSLAM(background=True)` on KITTI 07 with 4 threads runs odometry and loop search on the same cores. The job takes as long as before and gives the same bits. At 10 scans a second, the kernel before and this one at the same moment on two like groups of four efficient cores, four pairs with the sides changed: the 99th percentile of `step` was 59 against 98 ms, 86 against 60, 185 against 209 and 203 against 201, the last two at a load of 36, and the median of `step` was shorter in all four (18 to 38 ms against 20 to 39). With the scans fed as fast as they are taken, which no sensor does, the 99th percentile was higher in five of six pairs, 79 to 106 ms against 47 to 76. The table under "The loop search of `LidarSLAM`" was measured before this kernel had threads and was not measured again

### The loop search of `LidarSLAM`

On KITTI 00 the loop search takes most of the time of `LidarSLAM`. In a profile with one thread, with the odometry taken from a file (load 17), it was 289 s of the 297 s of CPU time of `step()` and `solve()`: registration 203 s, the clouds of the local maps 68 s. 1857 of the 1996 candidates were refused; the 1671 refused after the coarse registration took 74 % of the search. With the same bits the search itself can gain about 1.23 times at most, so `LidarSLAM(background=True)` moves it to a thread of its own instead.

Whole job on the clock, from reading the first scan to the trajectory, with `lio.Odometry`, on seven hardware threads of four fast cores (load 2 to 4), two or three runs of each form in turns (median times, the longest step and the largest peak of the runs). 4 threads means `SLAMFOUNDRY_THREADS=4`; the card is an RTX 4090 of a laptop:

| Form | Whole job | Gain | `step()` median, 99 %, longest (ms) | Peak memory (MB) |
|---|---|---|---|---|
| one thread, before `background` | 141 s | 1 | 8, 233, 339 | 550 |
| 4 threads, before `background` | 103 s | 1.37 | 9, 132, 196 | 563 |
| `background=True` | 102 s | 1.39 | 8, 171, 293 | 605 |
| `background=True`, 4 threads | 61 s | 2.34 | 9, 71, 151 | 627 |
| card (`SLAMFOUNDRY_CUDA=1`) | 99 s | 1.43 | 9, 117, 258 | 621 |
| `background=True`, card, 4 threads | 45 s | 3.14 | 8, 24, 109 | 664 |
| `lio.Odometry` alone | 38 s | | 7, 14, 26 | 147 |

- Loops, transforms, covariances, weights and trajectory are the same bits in every form without the card, also with random delays put into the two threads. With the card they are the same with and without `background`, the same loops as without the card, and poses within 3e-12 m
- At 10 scans a second the 99 % of `step()` was 29 ms with `background=True` and 28 ms for `lio.Odometry` alone, the queue never held more than 2 keyframes, and the job used 160 s of CPU time in 454 s
- Faster than that, the queue of 32 keyframes fills and `step()` waits: the thread does not make a search cheaper
- Registering the candidates of one search side by side was tried: 135 s with and without it on four cores with 4 threads (load 12 to 14), so it is not there
- A first test of each candidate with a quarter of the points would have saved more than half of the time of the candidates, but the threshold chosen on the first half of the drive lost 3 loops of the second half, so there is none

## Sanitizers

`python tools/sanitize.py` (Linux, GCC) builds every C++ kernel with AddressSanitizer and UndefinedBehaviorSanitizer, and again with ThreadSanitizer, into a scratch copy of the library, and runs the tests that call kernels against each build, the second with `SLAMFOUNDRY_THREADS=4`. A clean line counts only after each sanitizer has reported a planted fault, the race one in every kernel with threads. Every function of every kernel is called with bad input under the first build and from two Python threads at once under the second. The build here leaves out `-fwrapv`, which `setup.py` gets from CPython's compiler flags, so a signed overflow is reported as C++ has it, undefined, although the kernels as built by `setup.py` wrap. The first run, on 2026-12-29, reported three signed overflows on malformed input, two in `tsdf.cpp` and one in `msckf.cpp` inside pybind11; after their repair neither sanitizer reports anything in the 15 kernels. On a machine that had other work it took 754 s on 5 cores and 1209 s on 4.

`python tools/sanitize.py --cuda` (nvcc, a card and NVIDIA's compute-sanitizer; `COMPUTE_SANITIZER=<path>` names another one than that on the PATH) builds one copy with `setup.py` and line numbers, and runs the CUDA tests in it under memcheck, initcheck and racecheck, each after it has reported a planted fault. Then every function of every CUDA kernel is called with good and bad input under the leak check, once and twice: the kernels keep arrays between calls, so the check is that what is left allocated does not grow. In the copy an array of `cuda.h` is exactly as long as the last call asked for, or a read past it would stay inside a longer allocation of an earlier call. The first run, on 2026-12-30 with compute-sanitizer 2023.2 and driver 580 (the 2021.3 one of the system's package does not run there), gave no report of memcheck or racecheck and no growth. initcheck reported the tracker's `flow`, which read back the unwritten padding of its records; nothing used those bytes, and the records have no padding now. It took 734 s on 4 cores of a machine that had other work.

The Rust loop of `registration.rs`, which `setup.py` takes where rustc is found, is not built by this tool. It was checked once, on 2026-12-30 with rustc 1.95, which has neither `-Zsanitizer` nor Miri on the stable channel: built with `-C debug-assertions=on -C overflow-checks=on`, it passes the 482 tests of the files that call it; it gives the bits of the C++ loop on two scans of KITTI 00 and on 3268 made inputs, except that the sign or payload of a NaN may differ; and it reads no byte outside its arrays where each array ends, or begins, at a page that cannot be read.

Not covered:

- in the CUDA kernels, an overrun from one array into the next of one allocation (`Bal`, `Match`, the images of the tracker, the chunks of the two maps), and a read of bytes that hold what an earlier use or a `memset` left there
- races in the card's global memory: racecheck looks at shared memory. synccheck was not run
- CUDA on another card, driver or toolkit than the ones above
- in the Rust loop, anything that only a tool inside it would see, a data race for one. That no other thread writes into the arrays during a call is assumed, not checked, here as in the C++ kernels
- most races with code that ThreadSanitizer did not compile (NumPy, OpenCV, BLAS, the interpreter): of such code it sees the calls into libc, `memcpy` for one, not its own loads and stores. No kernel uses OpenMP, which GCC's ThreadSanitizer would not follow
- a race between two chunks that did not run at the same time in any test
- the AVX2 and POPCNT versions of functions that have them, under ThreadSanitizer: GCC 11 cannot load them there
- the code as `setup.py` compiles it: here it is `-O1` without forced inlining, not `-O3`
- leaks in the C++ kernels
- bad input under ThreadSanitizer: the two threads get good input only
- KISS-ICP under ThreadSanitizer: it reports a race between KISS-ICP's own threads with only NumPy loaded beside it. It cannot see how the TBB inside that binary orders them, so the report is neither confirmed nor refuted, and `test_kiss_icp_on_the_walk` is left out of that pass
- the tests left out for time or because they build their own code: `test_covariance`, `test_first_estimates`, `test_lidar_slam`, `test_solve`, `test_system`, `test_system_history`, `test_stereo_inertial`, `test_ros_live_nodes`, `test_cpp_example`

## A second copy of a loop for the processor at hand

The elimination of a front (`chol.cpp`), the rotations of `core/eig3.h` and the Hamming distances (`features.cpp`) are compiled twice, with and without AVX2 or POPCNT, and the loader picks. Such a function is `inline` and never `static`: GNU ld 2.38 with `-s`, which `LDFLAGS` may hold, leaves the pointer of a `static` one unfilled, and its first call crashes. `tests/test_packaging.py` holds that.

Tried on 2026-12-29 and not in the library. Each is the whole job on one thread of a fast core, the time against the build without the change, in turns with a second copy of that build as the control:

- Normal equations of the planes (`lidar.cpp`, job `lio.Odometry`): 0.996 with a clone, control 0.993
- NDT sums: the C++ loop built wholly with `-mavx2` was no faster than without it
- Rows of the Schur complement (`ba.cpp`, job `ba.solve`): a clone alone gave 0.975. With explicit vectors of four as well 0.847, or 1.18 times faster (control 1.012, load 57), the same bits, and the copy without AVX2 no slower. The rule asks 1.15 times on the slower cores too, and they were not measured

## Eigenvectors of 3 x 3 matrices

`core/eig3.h` diagonalises the covariances of a cloud by cyclic Jacobi rotations (Golub and Van Loan, 8.5), four matrices at a time in GCC vector types, with a clone for AVX2 that the processor chooses when the library is loaded, and no fused multiply-add. It cannot give LAPACK's bits, so the bar of "same output" was replaced before the first run by these, all measured on 2026-12-29:

- On 1 079 902 neighbourhoods of KITTI 00 and 60 000 built matrices (rank 1, rank 2, two or three equal eigenvalues, each also times 1e-300 and 1e300), the largest residual |C v - l v| / |C| is 9.1e-16 on the real ones and 1.0e-15 on the built ones, LAPACK's 2.3e-15 and 2.1e-15; the largest |V^T V - I| 2.0e-15 and 1.6e-15, LAPACK's 2.4e-15 and 1.8e-15
- Built matrices give back the eigenvalues they were built from within 2.7e-15 of their largest entry
- The same bits with 1 to 7 threads, with and without the AVX2 clone
- `register` over 200 pairs of scans of KITTI 00 ends within 2.5e-15 m and 6e-17 rad of where it ends with LAPACK's eigenvectors, point-to-plane and GICP
- On one core the kernel is 8.6 to 8.7 times faster than `numpy.linalg.eigh`, and a `Cloud` 1.68 times faster at 25 000 points and 1.74 at half as many: medians of 60 paired runs on a busy machine (load 46), where a second copy of the old build read 1.00

A vector may have the other sign, and in a plane of equal eigenvalues other vectors are chosen: neither a normal of a point-to-plane residual nor a covariance of GICP changes by it.

## The points of a direct alignment: no kernel

`direct.select_points` takes the pixel with the strongest gradient in every cell, if it is above the median of its block. NumPy did it one block at a time. Taken over all blocks at once it is 2.1 times faster, with the same bits, and that version is the one in use.

A C++ kernel for the rest FAILS the bar of 5. On the slower cores of the machine it was 5.5 to 6.0 times faster than the new NumPy code, on the faster ones 4.4 to 5.4 times, and on the first images of KITTI 00 4.0 to 4.8 times, there also when built for AVX2. The medians take the time, and they do not gain from wide registers. `direct_vo` loses about 20 ms of a frame of 100 without it. The kernel had also shown how easily such a choice goes wrong: its first version compared square roots where NumPy has `hypot`, which was equal on every camera image, and with a changed gain or contrast 4 of 924 selections differed.

## The five-point solver: no kernel

A C++ version of `minimal.five_point` was 5.2 to 6.2 times faster on samples of real matches (43 to 8 us per sample) and right to rule 2. The job around it, `minimal.ransac_five_point`, gained 3.3 to 3.6 times on pairs that have nothing to do with each other, where RANSAC draws all its 2000 samples, but only 1.0 to 1.2 times on good matches: there it draws 32, and the time goes into the least squares afterwards. It FAILS rule 3 on that input and was not kept. A program that tests many wrong loop candidates would gain from it.

## Limits of the search kernel

- With scans four frames apart, no motion guess and a window of 8 m, the search is only 3.5 times faster, under the bar of 5. No chapter runs that case
- The kernel leaves a pose as soon as it cannot win, and its NumPy twin does not. Against a NumPy version that also stops early it is 5.6 to 6.1 times faster
- On a GPU the search alone is 1.7 to 2.0 times faster than in C++, with the transfer included and the same result. By the rule of 1.2 below that is enough; it was not used all the same, because a whole match gains only 1.1 to 1.2 times and loading torch takes 3 s

For the rays Rust took 1.06 to 1.5 and Go 1.2 to 1.4 times as long as C++, for the search Rust 1.6 to 1.7 times.

## The visual front end: no kernel

`vo.track` and `vo.stereo` built a mask of all keypoint pairs for OpenCV's matcher. They now list the few pairs that can match, in NumPy, with the same matches. `KeyframeSLAM`, old and new code in turns frame by frame over 300 frames: 1.34 times faster on KITTI 00 and 1.27 on the held-out KITTI 05 with the kernels on, 1.21 and 1.22 with them off. Keyframes, descriptors and trajectories are equal bit for bit, with errors of 0.467 m and 0.616 m.

A kernel for the same matching was 7 to 8 times faster than this NumPy code but made the whole system only 1.07 times faster. It FAILS rule 3 (1.5 times) and was not kept. The rest of a frame is mostly OpenCV's ORB and bundle adjustment. ORB has a CUDA kernel since 2026-12-28.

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
4. Off unless asked for: a process pays for a CUDA context in time and memory, and the chapters run up to 24 at once. `SLAMFOUNDRY_CUDA=1` asks for the card, and a kernel that is not there is an error. `SLAMFOUNDRY_CUDA=auto` takes the card where the kernel is built and a card answers, and the processor elsewhere, without an error; `python -m slamfoundry` says which
5. An error on the GPU raises, with CUDA's own message. It never returns a wrong or a partial result
6. The size from which the GPU wins is measured and written down; below it the C++ kernel runs

### CUDA kernels

| File | Replaces | State |
|---|---|---|
| `features_cuda.cu` | `features.nearest`, the two nearest of all descriptors | against `features.cpp`, two images matched both ways, wall clock, load 25: KITTI 00 with 2000 descriptors 15 to 0.65 ms (24 times), EuRoC V1_01 22 times, 500 descriptors 5 times, 5000 62 times, 20000 230 times. Equal bit for bit. Used from 128 descriptors in the first image and 16384 pairs on: at 50 x 50 the processor is 2.5 times faster, at 128 x 128 the card 1.3 times. The first call takes 0.2 s. No pipeline of the library calls `nearest`, they match with OpenCV |
| `grid_cuda.cu` | the whole of `grid.match` but the last fit | against the C++ search, on a busy machine: consecutive scans 16.4 to 0.9 ms per match (18 times), the loop closures of chapter 25 33 to 1.4 ms (23 times); on the held-out scans 28 times. Pose, covariance and search counts equal bit for bit. It wins at every size tried. A match with a point on the edge of a cell to the last bits is left to the CPU; that has not happened on real scans |
| `maps_cuda.cu` | the whole of `maps.build` but the range filter and the change of frame | against the new C++ tiles, 10 scans of KITTI 00: voxels of 0.2 m 129 to 37 ms (3.4 times), of 0.4 m 2.6 times, of 0.8 m 1.2 to 1.5 times, which is under the bar on most runs; held out, 30 scans from 1000: 4.3, 3.8 and 1.2 times. Keys and log-odds equal bit for bit. Used from 5000 points per metre of voxel size in the first scan. A map over 2 GB goes on on the CPU |
| `ba_cuda.cu` | the whole of `ba.solve` for BAL problems with the L2 kernel, but the Cholesky factorisation; and the sums of conjugate gradients without S, for every problem | 10 iterations, against the C++ kernels: BAL 21-11315 125 to 16 ms (7.6 times), held out 49-7776 140 to 35 ms (4.0 times). Sums within 7.4e-13 of NumPy's, a step within 3e-12 of GTSAM's, the same bits in two runs. Everything is in double. Used from 3000 observations where S stays dense; with 50 to 100 cameras and few points it gains 1.1 to 1.5 times. The first call takes 0.15 to 0.25 s, so one short solve in a new process does not gain. Conjugate gradients without S give the processor's bits and are used from 125 000 observations; see "Without forming S" |
| `tsdf_cuda.cu` | the whole of `integrate_depth` and `integrate_scan`, but the norms and rotations of a scan's points | against the C++ kernels, voxels of 1 cm and one reading of all voxels at the end: 68 images of TUM fr3 3.6 to 0.23 s (15 times), along "z" 2.2 to 0.23 s (9.5 times); 50 scans of KITTI 00 at 0.2 m 2.6 to 0.61 s (4.2 times); held out 8.0, 4.3 and 3.8 times. Equal bit for bit. See "The distance map on the GPU" |
| `orb_cuda.cu` | the whole of `vo.orb_features` but the choice of the best corners, their angles and `grid_select` | against OpenCV on one core of a busy machine, one image at a time: KITTI 00 43 to 4.6 ms (8.8 to 9.4 times), EuRoC MH_01 9.2 to 9.8 times; held out 8.3 and 9.3 times. `KeyframeSLAM.step` 1.9 to 2.2 times, held out 1.7 to 1.8 times. Keypoints, order and descriptors equal bit for bit, and so is the saved map. It wins at every size that can hold a keypoint, 1.2 to 1.3 times at 64 x 64 pixels; an image without a corner is up to 0.1 ms slower below 100 x 100. The first call takes 0.3 s. See "ORB on the GPU" |
| `klt_cuda.cu` | the image work of `vio.StereoTracker` and `vio.StereoInertial`: rectification, pyramid, Lucas-Kanade both ways, Shi-Tomasi corners. An image is sent once and stays | against OpenCV on one core of a busy machine, EuRoC V2_01: `StereoInertial` 3.5 times by wall clock, held out 2.2 times on MH_01 and 3.7 times on V2_02. Pixels, corners, tracks and flags equal bit for bit, and so are all states of the flight. It wins at every size tried, `StereoTracker.step` 1.3 times at 47 x 30 pixels with 20 corners, 7 times at 752 x 480 with 150. The first image takes 0.1 s, a process 310 MB on the card. See "The tracker on the GPU" |
| `registration_cuda.cu` | a step of `registration.register`, search and sums, for point-to-plane, GICP and NDT; the scan and the target go over once | against `tree.cpp` and the Rust sums, two scans of KITTI 00: 13 to 2.1 ms, 9.6 to 2.6 ms and 40 to 5.6 ms (6.2, 3.7 and 7.2 times); held out 3.9 to 7.6 times. The search runs the lines of `core/tree.h`, so the pairs are the same; H within 8e-15, poses within 1e-15, the same bits in two runs. Used from 3500 scan points, where the slowest case, GICP that needs all 60 steps, still gains 1.6 times; with 2500 it gains 1.2 to 1.5 times there, and with 800 points or fewer nothing or less. The first call takes 0.2 s. Point-to-point stays on the processor |

The CPU side was checked on 2026-12-24 for a slow library. The OpenBLAS 0.3.23 inside NumPy 1.26 takes this processor for a Prescott; the one inside SciPy recognises it. With `OPENBLAS_CORETYPE=Haswell` the gains are: scan match 22 to 24 times for the scans of chapter 25, map at 0.2 m 3.8 times, bundle adjustment 7.8 and 4.2 times. No kernel falls under its bar. The published numbers were made with the code OpenBLAS chose, and the setting changes last bits, so it is not set for the chapters.

The new C++ and NumPy code for the same jobs, against the code before it: `maps.build` 3.3 times faster in C++ and 1.2 times in NumPy, `ba.solve` 1.5 and 1.4 times faster in C++. The compiled inverse of a point's 3 x 3 block refuses a pivot that is not positive, where `np.linalg.inv` refuses only an exact zero. On 21-11315 with 100 points cut down to one observation all three versions end at the same cost.

### The distance map on the GPU

One image took 48 to 55 ms with the C++ kernels, 86 % of it in the kernels and most of the rest in array work around them; a scan took 64 ms, half of it in the kernel. So whole measurements moved, not
the kernels one by one: an image now takes 1.7 ms and a scan 18 ms, of which 15 were norms, rotations and copies in NumPy. Those stay, because the order of the sums in a BLAS product is not fixed. Fewer copies there and a
faster `voxels` (2.5 times) help the CPU as well, and the times above are against that code.

- Equal bit for bit was the bar from the start, for blocks, places, distances and weights. A voxel is a fixed chain of double operations, and the beams of a voxel are summed in the order of the points, after a stable sort
- The answer that is not ours is Open3D's `VoxelBlockGrid`, with `SLAMFOUNDRY_CUDA=1 python tools/check_tsdf.py` and its bars. On the held-out walking_halfsphere 99.99 % of 7.0 million voxels agree within 0.01 mm (bar 98 %)
  and the meshes are 0.29 voxels apart (bar 1). The two bars for scans hold on the held-out scans too
- The voxels stay on the device. Which blocks there are, and where, stays in NumPy. `d` and `w` fetch the voxels when somebody reads them, and the next measurement takes them back, so changes by hand count. An array read before a
  measurement does not change with it: read it again. `query`, `voxels` and `mesh` only fetch
- Reading after every image costs: per image 1.7 ms without, 6 ms with `query`, 11 ms with `d`, 35 ms with `mesh`, against 47 to 77 ms in C++, on a map of 5000 blocks (20 MB). It grows with the map: 2 GB take 1.2 s to come back
- From 2000 pixels or points in a measurement on. One image of 1200 pixels, or one scan of 470 to 1900 points, gained 0.8 to 1.5 times at voxels of 4 cm or 0.2 to 0.8 m; one image of 640 x 480, 6 to 11 times. The first call in a process takes 0.19 s
- A map over 2 GB (524 288 blocks), a card without room for more blocks, or a measurement whose box has more than 2^28 blocks goes on on the CPU, with the same result. Any other error raises

The mesh was the larger part once the images ran on the GPU: 0.29 s in NumPy after 0.12 s for all 67 images. In C++ it takes 0.03 s, and the voxels come back in some milliseconds. A CUDA mesh that took no time at all would make
the images and their mesh together 1.27 times faster, under the bar of 1.5, so there is none. For somebody who wants a mesh after every image the sum is another one, 35 ms per image of which 33 are the mesh; that case was not pursued.

### ORB on the GPU

ORB was 62 % of keyframe SLAM on KITTI 00 (78 of 127 ms per frame). The bars were written first: the same bits as OpenCV, `orb_features` at least 5 times faster, `KeyframeSLAM.step` at least 1.5 times. All hold, on KITTI 00 frames 0 to 199
of both cameras and 300 images of EuRoC MH_01, and held out on KITTI 00 frames 3000 to 3199 and 300 images of EuRoC MH_03. The timed runs of the whole system are 120 frames long.

| Part of an image of KITTI 00 (28 000 corners), on a machine with load 126 | Where | Time |
|---|---|---|
| the image and the weights of the pyramid to the card | | 1.0 ms |
| pyramid, FAST, local maxima, Harris, moments | card | 0.6 ms |
| the corners back | | 0.2 ms |
| the best corners of every level, their angles | processor | 2.3 ms |
| blur and descriptors | card | 0.3 ms |
| the descriptors back | | 0.5 ms |
| `grid_select` | processor | 2.9 ms |

- OpenCV keeps equal responses in the order in which `std::nth_element` leaves them, and `grid_select` depends on that order. The kernel therefore makes this choice with the same library function on the processor. It also takes sine and cosine there, in double, from the C library OpenCV uses
- OpenCV blurs the levels with a filter in single precision and fused products, not with the fixed-point filter that `cv2.GaussianBlur` runs on an image. With the latter a fifth of the descriptors differ. Without the fused products about 4 pixels in a million do, so three images in the test were picked because they show it
- This is OpenCV 4.10 on a processor with AVX2 and FMA. Another version, or a processor without FMA, may round differently; `tests/test_cuda_orb.py` compares with the OpenCV that is installed
- An image with colour, with a side of 62 pixels or less, with more than 32 767 rows or columns or with more than 2^26 pixels runs in OpenCV as before
- Both images of a keyframe in one call was not tried: the card and the copies are 2.6 of the 7.8 ms, and the right image is needed at one frame in three

### Another OpenCV

The ORB and tracker kernels promise OpenCV's bytes, and another version of OpenCV may round differently. The first time a process takes one of the two, `_native.cuda` runs a fixed image of 240 x 200 pixels through OpenCV and through the kernel (ORB: points, levels, responses and descriptors; tracker: rectification, corners, optical flow both ways) and raises a `RuntimeWarning` with the kernel's name and OpenCV's version if a byte differs. The kernel is used all the same, under `auto` too.

- It takes 30 to 40 ms for ORB and 16 to 36 ms for the tracker the first time, at a load of 40, and now and then more: 1 of 100 runs of the ORB check took 113 ms. OpenCV runs in a thread of its own with OpenCL off there: its first ORB call otherwise looks for OpenCL devices and takes 0.25 s or more
- The image was chosen so that OpenCV without its AVX2 and FMA code (`OPENCV_CPU_DISABLE=AVX2,FMA3`) differs in ORB and in the corners; `tests/test_cuda_choice.py` runs that. It is one image, so a version that rounds differently only elsewhere passes. No difference of this kind could be made for the optical flow and the rectification; their part is shown only to report a changed bit

### The tracker on the GPU

In `vio.StereoInertial` on EuRoC, OpenCV took 19 of 25 ms per image: optical flow 10.9, corners 4.6, rectification 3.7. The bars were written first: stop if the whole run cannot gain 1.5 times; the same bits as OpenCV, or else an error against known
positions of at most 1.02 times OpenCV's; the run 1.5 times faster by wall clock.

| One call, 752 x 480 pixels, 150 points, medians at load 37 | OpenCV, one core | Card |
|---|---|---|
| an image to the card, rectified, with its pyramid of four levels and their derivatives | 2.5 ms for the rectification alone | 0.16 ms |
| Lucas-Kanade there and back | 5.8 ms | 0.74 ms |
| corners | 5.8 ms | 0.5 ms |

The whole of `StereoInertial` by wall clock, whole flights from images in memory, three rounds by turns on a busy machine:

| Flight | OpenCV, ms per image | Card, ms per image | Gain, median and range |
|---|---|---|---|
| V2_01, one core, load 51 to 79 | 33 to 42 | 7.4 to 12 | 3.5 (3.4 to 4.4) |
| V2_01, OpenCV with four threads on four cores, load 39 to 45 | 27 to 31 | 8.1 to 30 | 2.2 (1.0 to 3.7) |
| the same again, load 22 to 34 | 17 to 25 | 5.3 to 5.8 | 3.2 (3.1 to 4.4) |
| MH_01, held out, one core, load 16 to 30 | 15 to 22 | 4.4 to 13 | 2.2 (1.7 to 3.9) |
| V2_02, held out, one core, load 15 to 28 | 16 to 26 | 4.5 to 6.1 | 3.7 (2.6 to 4.3) |

The calls to the card take 1.3 to 2.1 ms of that; the rest is the filter and Python on the processor.

- Every stage is equal to OpenCV 4.10 bit for bit, so the second bar was not needed. It is a test all the same: on images warped by three known homographies the median error is 0.127 px and the 95th percentile 0.466 px with either, for a shift by whole pixels 0.0004 px.
  The error grows with the angle, 0.07 px at 1 degree and 0.25 px at 4, because the window of Lucas-Kanade moves without turning
- Lucas-Kanade adds up in single precision, where the order counts. OpenCV sums the first 16 of the 21 columns of its window in four SSE lanes and the rest one by one. The card keeps these five sums, a thread for each, and a warp for each point
- Sobel's derivatives have fused products on a processor with AVX2 and FMA. The 3 x 3 sums behind a corner run down the columns in double and carry their rounding along. Made afresh for every pixel they are off in the last bit at a few pixels per image, which changed
  the corners in 1 of 18 images made to show it. Double arithmetic is slow on this card, so the columns are spread over many small blocks: 0.5 instead of 1.3 ms
- Ranking the corners and keeping them apart stays on the processor, and so do the mask, the fundamental matrix and the filter
- `equal_exposure=False`, the pairs that `equal_exposure=None` corrects, and another `StereoTracker.lk` run in OpenCV as before. So does the first pair of a flight, whose row offset is measured on arrays
- A card that others use is slower: with one more busy CUDA process a call took 5.6 instead of 1.1 ms. In one round of the second row the gain was gone: 30 ms per image, and one call in a hundred took over
  445 ms. What else ran on the card then was not recorded. In nine later rounds
  with the calls timed the longest took 52 ms, and a second process that kept the card busy did not bring the stall back, so its cause is not known
- Another version of OpenCV, or a processor without FMA, may round differently; `tests/test_cuda_klt.py` compares with the OpenCV that is installed

## The window kernel

`window.cpp` linearises, eliminates the landmarks, evaluates the cost and builds the marginalisation of `vio.Window`. It is used where it is built, as every C++ kernel is. Before that it failed two rules, kept here with what each could not see.

**The first run, on the held-out V1_03.** The gradient b of the reduced system differed from NumPy by more than 1e-12 in 12 of 599 windows, by at most 3.8e-9; the matrix and the cost passed in every window, and the trajectory moved by at most 2.5e-9 m with the same error, 0.0423 m. A last-bit change of the landmarks moved NumPy's own b by 0.8 to 20 times as much as the kernel differed: near the optimum b is a small sum of large terms. The rule of then cleared 11 of the 12 windows. The last one differed by 1.1e-12 where NumPy moved by 9.1e-13, under the limit, so it stayed a FAIL.

**What that could not resolve.** Both the movement and the verdict came from one random change, one draw. Over 59 windows of V2_01 with 200 draws each, one draw of b lay between 0.64 and 1.5 times its window's median (5 to 95 %), and as far out as 0.16 and 3.5 times; for the cost between 0.11 and 2.5 times. Where the median is near 1e-12, a draw is above it or below it by chance. So 1.1e-12 against 9.1e-13 decided nothing, either way.

**A rule with 200 draws**, written and hashed on 2026-12-29 before its first run. The kernel is given every window that NumPy's `run_window` linearises, evaluates or marginalises, on all of V1_01, V2_01, V2_02, MH_01 and MH_03 (flights the kernels were developed on, not held out). A difference up to 1e-12 passes. Otherwise NumPy runs 200 times on the same window, each time with every coordinate of every landmark one unit in the last place up or down at random; M is the median movement, and the kernel passes if M is over 1e-12 and it differs by at most 10 M. The verdict has to hold at both ends of the 95 % interval of M. And with the kernel no position of a run may move by more than 1 % of NumPy's error. A kernel that fails anywhere is off by default.

**It FAILED**, on all five flights.

| Flight | Keyframes | Windows linearised | b over 1e-12 | cost over 1e-12 | FAILS | Largest difference that failed | Largest move of a position | ATE, with and without |
|---|---|---|---|---|---|---|---|---|
| V1_01 | 1456 | 6046 | 385 | 10 | 9 | 7.8e-12 | 3.1e-9 m | 45.08 mm |
| V2_01 | 1140 | 4699 | 371 | 5 | 9 | 1.9e-12 | 2.1e-9 m | 44.78 mm |
| V2_02 | 1174 | 4822 | 121 | 8 | 15 | 9.0e-12 | 1.6e-9 m | 43.89 mm |
| MH_01 | 1841 | 7467 | 385 | 11 | 22 | 9.7e-12 | 1.9e-8 m | 108.10 mm |
| MH_03 | 1350 | 5479 | 234 | 23 | 33 | 8.9e-8 | 2.4e-8 m | 192.54 mm |

The matrix S and the sums of the marginalisation passed everywhere, and so did every trajectory. Of the 88 FAILS, 31 differ by more than 10 times M, 48 by less but where M is under 1e-12, and 9 pass at M and not at both ends of its interval.

The largest one, on MH_03 (b, 8.9e-8 where M is 5.6e-13), was traced. Without the IMU factors the two agree to 1e-22 on that window, and the landmarks' parts of b agree to 1e-14: the difference is in the IMU factors. There one unit in the last place of the positions of the states alone moves NumPy's own b by 9e-5 of its largest entry, and of the gyroscope biases by 7e-4. The rule moves the landmarks only, so it could not see how far NumPy's own answer is from fixed there. And no distance from NumPy says which of the two is wrong.

**A second rule: which side is nearer the exact answer.** The distance from NumPy does not say which of the two is wrong. So a second rule was written and hashed on 2026-12-29. Its reference is the same formulas in extended precision (`np.longdouble`, whose distance from 60 digits on 20 windows was at most 4.2e-3 of NumPy's). e_K and e_N are the distances of the kernel and of NumPy from it, relative to its largest entry. For every flight and output (S, b and the cost of the reduced system, the cost alone, H and g of a marginalisation) the median, 90 %, 99 % and largest e_K have to be at most twice those of e_N, or at most 1e-13, and the 88 windows that failed above are also judged on their own. Positions may move by at most 1 % as before, and each of one weight, one block of the IMU Jacobian and b wrong by 1e-9 has to fail it. The reference has to pass two checks of its own, both to 1e-12: its S and b against central differences, and its cost against SciPy. It was run on every marginalisation, on 300 windows of each flight drawn with a fixed seed, and on the 88.

**As first written it FAILED, on a check of the reference.** The kernel passed every group of all five flights: above 1e-13 no quantile of e_K is more than 1.13 times that of e_N, and for b the kernel is the nearer side in 770 of 1585 windows and NumPy in 812. Each of the three faults was caught, and every trajectory passed. But on one window of V2_02 SciPy's cost is 1.1e-10 from the reference. SciPy makes a rotation of each matrix given to it, and the stored ones are rotations to 6e-13 only; and the cost of that window is -0.25, what is left of two terms near 202, since the prior's cost has no constant term. With the rotations made orthonormal first the gap is 3.1e-12, which is 4e-15 of the size of the terms. So the check could not tell a wrong formula, which it was there to catch, from the rounding of its inputs and the cancellation in the cost.

**Two checks of the reference were corrected, both after numbers had been seen.** The kernel's criteria and records did not change.

- Central differences: after a trial on one flight had shown 9.2e-11, the check takes rotations made orthonormal first. The closed-form Jacobians are derivatives for rotations, and the stored matrices are rotations to 6e-13 only. It passes at 2.3e-13 (2.1e-6 on the stored ones)
- SciPy: orthonormal rotations for SciPy and the reference alike, and the difference is taken over the sum of the absolute values of the cost's terms, not over the cost, which cancels. The limit stays 1e-12. So that the result does not rest on the window that led to the change, it is made on 305 windows: per flight the window of before and 60 drawn anew from the 300. And it has to see a wrong formula: the Huber threshold, the gravity constant and the linear part of the prior, each wrong by 1e-9 in the reference, each in at least one window of every flight. This was written and hashed before it was run

**With the corrected checks the rule PASSES.** Against SciPy the largest difference is 9.5e-13, not far under the limit; the medians are 2e-15 to 5e-15. The fault in the threshold is seen in 50 to 58 of each flight's 61 windows, the one in gravity in all 61, the one in the prior in 59 or 60. The former quantity, on the same windows, is over 1e-12 in 3 of 305, at most 1.1e-10.

**What it gains.** On 29 December 2026, V2_01, medians of 3 runs in turns, other kernels on, load 26 to 40: `run_window` 16 ms per keyframe against 156 in NumPy (10 times), `StereoInertial` 38 ms of processor time per image against 107 (2.8 times; 38 against 112 ms of wall time, and the camera gives an image every 50 ms). `Window.joint_covariance` takes 2 ms against 30. The ATE is the same to the printed digit, 39.91 mm over 600 keyframes and 34.15 mm over 1200 images. Chapters' numbers come from NumPy.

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

A fourth job, on the same day: the k-d tree of `tree.cpp`, a search with branches and memory traffic instead of arithmetic. Time divided by that of C++ with GCC, two pairs of scans, three runs on a busy machine:

| | Nearest point (GICP) | Nearest three cells (NDT) | 20 nearest of every point |
|---|---|---|---|
| Rust | 0.93 to 0.96 | 0.98 to 1.08 | 0.93 to 0.96 |
| C++ with Clang 22 | 1.05 to 1.09 | 1.37 to 1.49 | 1.03 to 1.05 |
| Go, its own compiler, 1.19 | 1.35 to 1.42 | 1.45 to 1.67 | 1.20 to 1.23 |

For a tree and a single search, tried before, Rust took 0.86 to 0.93. No language reaches 1.2, so it is C++. Rust and Clang share LLVM and still differ, so here it is not the compiler's back end that decides; why Clang is slow on NDT was not looked into. Go is slower with its own compiler too, not only with gccgo.

A fifth, on the same day: the five-point solver, in C++ and Rust, equal bit for bit. Rust takes 1.05 to 1.08 times as long. Neither was kept, see "The five-point solver: no kernel".

Four more loops on the same day, each written again in Rust with the same algorithm. Time of C++ divided by the time of Rust, so above 1 Rust is faster; the range is over three runs on KITTI 00 and three on the held-out KITTI 07:

| Loop | C++ over Rust |
|---|---|
| points of a direct alignment (not kept) | 0.92 to 1.30 |
| their reference values | 0.99 to 1.10 |
| a Gauss-Newton step | 0.98 to 1.08 |
| similarity of all pairs of images | 0.96 to 1.10 |

None is over 1.2 in every run, so none is in Rust. The points come nearest, on a busy machine: 1.28, 1.15 and 1.30 on KITTI 00, 0.92, 1.09 and 1.19 on KITTI 07, and the difference is 1 ms of a frame of 130. Two loops were clearly faster in Rust for a while, and each time the cause was a detail of the C++ code. GCC's `std::nth_element` made Rust 1.7 to 1.8 times faster at the medians; a partition without branches closed the gap. A test for NaN inside the innermost loop gave Rust 1.14 to 1.21 at the similarity; the test now comes once, before the loop. Go (gccgo) took 3.0 to 3.2 times as long as C++ there, and with four goroutines on four cores it was as fast as one core of C++. Its garbage collector also stopped the process with "found bad pointer in Go heap" until it was switched off.

Threads FAIL the rule: the results are equal bit for bit, but four cores make `ba.solve` only 0.99 to 1.26 times faster on the two BAL problems. They reach 1.5 to 2.0 times where 80 cameras see every point. The code was removed.
