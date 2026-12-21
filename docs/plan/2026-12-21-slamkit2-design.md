# slamkit 2: source survey, depth audit and design

Date: 2026-12-21. Status: design only. Nothing in `slamkit/` was changed.

**Inputs**
- `docs/plan/2026-12-21-gap-analysis.md`, §6–7.
- `kb/survey/2026-12-21-lidar-mapping-backend.md`, §2–5 and §10. Its INFERRED items are not used as design premises.
- Three source surveys run for this document (Part A).
- A module-by-module read of `slamkit` and its tests (Part B).
- Measurements taken for this document (§B.0).

**Order of the document**
- **Part A:** what the Python-accessible SLAM software actually implements, checked in code, and which claims in the pasted list are wrong.
- **Part B:** how deep `slamkit` is, module by module, and where it is shallow.
- **Part C:** the slamkit 2 design. It covers the value claims, architecture, C++ policy, migration, and a phased plan with pre-registered acceptance and kill criteria.

---

## B.0 What was run for this document (read first)

**Test suite: FAIL in the default interpreter (`/usr/bin/python3` 3.10, numpy 1.24.3).**
- `pytest tests` stops at collection. `test_fusion.py`, `test_lie.py`, `test_opt.py` and `test_robust.py` import `gtsam` at module level, and gtsam is not installed. `pyproject.toml:9` lists it only under the optional `check` extra.
- With those four files excluded, the result is **256 passed, 3 failed, 3 skipped** (27.5 s).
  - `test_eval.py::test_ate_and_rpe_against_evo` fails because evo is missing.
  - `test_grid.py::test_pose_graph_chain_reproduces_dead_reckoning` fails because gtsam is missing. The library code itself imports gtsam at `grid.py:359`.
  - `test_twoview.py::test_relative_pose_picks_the_true_solution` fails **because the check is mis-specified, not because the library is wrong.**
- The twoview failure, in detail:
  - The test measures the angle with `arccos` (`tests/test_twoview.py:21`). It reports 1.2074182697257333e-06°, which is exactly `degrees(arccos(1 - eps))`: the arccos resolution floor.
  - The same vectors measured with `atan2(|a×b|, a·b)` differ by **1.9e-13°**.
  - Under rule 4 of the check-design memory, the fix is to the instrument (use atan2). The threshold must not be loosened.

**Hot-spot timing.** Script: `tools/slamkit_hotspots.py` (run with `PYTHONPATH=. python tools/slamkit_hotspots.py`).
- Pass criterion, written before running: noise-free problems must reach cost ≈ 0 and recover the truth. That is the known answer.
- All runs met it. Pose graphs reached cost ≤ 1.1e-14 with pose error ≤ 5e-6. BA reached point error ≤ 4.4e-15.

| Hot spot | Measurement | Reading |
|---|---|---|
| `opt.PoseGraph`, a per-factor Python loop (`opt.py:215-236`) | n=2000 poses, 2277 factors: residual + Jacobian 913 ms; 10 LM iterations 9.8 s | 90× slower than `graph.PoseGraph` |
| `graph.PoseGraph`, vectorised (`graph.py:152-175`) | same graph: 10 ms; 0.39 s | NumPy vectorisation, not C++, removes this hot spot |
| `ba.solve`, 80 cameras, 1000 points, 80k observations (stereo) | 0.98 s per LM iteration. cProfile: 65 % in `csr_matmat`, i.e. `Y @ E.T` in `reduced_camera_matrix` (`ba.py:150-151`); 15 % in `np.add.at` (`ba.py:129-132`) | Schur accumulation is the real hot spot |
| `maps.OccupancyMap.integrate`, sorted array plus `np.insert` (`maps.py:89-104`) | 1e5 new keys into maps of 0 to 5e5 keys: 8 → 16 ms | not a hot spot (I expected one; it is not) |
| `features.hamming` against `cv2.BFMatcher` knn | 2000×2000 descriptors: 413 ms vs 23 ms. Nearest neighbours agree 100 % | 18×; a legitimate C++ teaching case |

**Solver behaviour without a gauge.**
- Test: a 50-pose SE(3) chain, no pose fixed, no prior. The Hessian has 6 eigenvalues ≤ 1.4e-15·λ_max.
- `opt.solve(method="gn")` returned `singular=False, converged=True`. Pose 0 had moved 0.224 along the null space.
- So SuperLU (`opt.py:69-75`) factors a rank-6-deficient matrix without raising, and nothing reports the deficiency.
- This is the most direct evidence for the "first-class diagnostics" claim in §C.1: the course *teaches* gauge freedom (ch05, ch12, ch13), and its own solver does not detect it.

---

# Part A. Python-accessible SLAM software, from source

**Clones** are under `/home/arman/project/SLAM/data-extra/src_survey/`, with commit hashes in `COMMITS.txt`. They are new for this study: pyslam 92bfe45, kiss-slam, MapClosures 52736fa, PyICP-SLAM 0f60426, BreezySLAM, PythonRobotics ef64608, DROID-SLAM 2dfd39f, DPVO 0ac95b6, lietorch e7df865, pypose 00c174f, theseus c8583de, kornia (sparse checkout c1b22b4), pytorch3d 47f40e3, symforce f3745bc, Sophus d0b7315, manif, g2o-python, g2opy, minisam, pyceres 2eeeca7, small_gicp a8f2a42 and evo. Clones that already existed were reused: gtsam f29bfa4, Open3D d40a92d, g2o fd65627, ceres 2549e7f, kiss-icp 1ffa7d7 and colmap.

**Method.** The clones were read in three groups, with file:line evidence. The headline claims were spot-checked against the clones only where they bear on design decisions. Precision numbers for the torch Lie groups were reproduced in NumPy from the closed forms in the source, in float32, against Taylor limits and float64.

## A.1 What each library implements, and how deeply

| Library | Python access | Jacobians | Solver / ordering | Incremental | Marginalisation | Robust | Diagnostics | Tests |
|---|---|---|---|---|---|---|---|---|
| **GTSAM** | full wrapper | analytic + Expression autodiff + numeric; a Python `CustomFactor` must supply its own Jacobians (`CustomFactor.h:45`) | multifrontal Cholesky/QR; COLAMD, METIS, constrained CCOLAMD (`Ordering.h:40-125`); LM, Dogleg, GNC | **iSAM2**: fluid relinearisation, wildfire (`ISAM2Params.h:235-260`); fixed-lag smoothers | `marginalizeLeaves` (`ISAM2.h:202`), Marginals | 12 losses (`LossFunctions.h:182-825`) | NIS gate in one unstable filter only (`Gal3GnssEqF.h:82-88`); `IndeterminantLinearSystemException` names the variable; no NEES, observability or gauge API | 312 C++ + 133 Py; Monte-Carlo covariance tests (`testImuFactorCovariance.cpp:46`) |
| **Open3D** | full | hand-coded analytic | pose graph: **dense** (6n)² H, then `sparseView` and SimplicialCholesky (`GlobalOptimization.cpp:194`; `utility/Eigen.cpp:57-61`) | no | no | 4 legacy / 7 tensor kernels + line process | none | 128 C++ / 61 Py |
| **SymForce** | Python front end, C++ optimiser | symbolic → codegen (`opt/factor.py:83,191-202`) | sparse LDLT with METIS (`sparse_cholesky_solver.h:43-59`), Schur, LM, GNC; no dogleg | no | linearised `MarginalizationFactor` (`marginalization.h:40-56`) | GNC | none; explicit ε handling (`geo/rot3.py:82-96`) | 134 |
| **Sophus** | `sophus_pybind`: **SO3 and SE3 only** | analytic Jl/Jl⁻¹ (`so3.hpp:570-594`) | – | – | – | – | none | sampling χ² test |
| **manif** | manifpy: SO2/3, SE2/3, SE_2_3, SGal3, Rn | analytic rjac/ljac (`SO3Tangent_base.h:75-88`) | – | – | – | – | none | Python tests are first-order self-consistency (`test_manif.py:277-296`), not independent known answers |
| **g2o / g2opy** | g2opy binds fixed types and has **no trampolines**: you cannot write an edge in Python | numeric by default, δ=1e-9 (`base_fixed_sized_edge.hpp:161`); optional AD | CSparse, CHOLMOD, Eigen, PCG; Schur (`block_solver.h:139-178`); GN, LM, Dogleg | no | the `marginalized` flag means "Schur-eliminate", not marginalise (`optimizable_graph.h:342`) | 10 kernels | `gaugeFreedom()` is structural and never called by `optimize()` (`sparse_optimizer.cpp:150-172`) | 41 |
| **minisam** | Python factors via trampoline; `NumericalFactor` gives central-difference Jacobians (`factor.cpp:83-95`) | analytic or numeric | LDLT/CHOLMOD/SPQR/CG/CUDA; **AMD only** | no | covariance only | 3 robust losses | none | ~28; **dormant since 2020-12** |
| **pyceres** | cost function, manifold and covariance bindings; a Python cost **must fill analytic Jacobians** (`_pyceres/core/cost_functions.h:13-60`) | analytic from Python; no AD from Python | full Ceres: Schur family, AMD/NESDIS, 4 backends | no | no | 9 | covariance with a *declared* `null_space_rank` (`covariance.h:25-27`); not detected | Ceres 234 / pyceres 0 |
| **small_gicp** | `align`, kd-tree, voxel map | analytic | 6-DoF GN/LM | incremental voxel map | no | Huber, Cauchy | **exposes the 6×6 H, b, error and inliers** (`result.cpp:39-42`), but runs no test on them | 12 C++ + 11 Py |
| **pycolmap** | broad: estimators, BA, mappers, RANSAC, IMU preintegration | Ceres AD / Caspar | Ceres Schur | incremental mapper | BA covariance with a fixed gauge (`covariance.h:97-104`) | Ceres losses, χ² gates | the only real NEES check found, as a **test** (`two_view_rotation_covariance_test.cc:140-268`); DEGENSAC flags | 183 C++ / 72 Py |
| **evo** | native Python | – | – | – | – | – | none (0 hits for covariance or NEES) | mostly smoke |
| **OpenCV** (the cv2 that actually resolves is **4.8.1 headless**, not 4.11) | cv2 | internal | USAC/MAGSAC, PnP family, calib | – | – | – | none | – |
| **PyPose** | LieTensor, GN/LM, EKF/UKF/PF, IMU preintegrator | custom autograd backward; `so3.Jr` has **no Taylor branch** (`lietensor.py:344-352`) | **dense** by default; sparse needs an external `bae` | no | no | 7 kernels + Triggs | none; the IMU integrator has **no bias states or bias Jacobians** and subtracts gravity inside (`imu_preintegrator.py:367-374`) | 108, mostly smoke |
| **Theseus** | GN/LM/Dogleg/DCEM, differentiable | analytic + vmap autodiff | dense, CHOLMOD (symbolic analysis reused, `cholmod_sparse_solver.py:49`), cuSolver LU, BaSpaCho; **no Schur** | no | no | Welsch/Huber/Hinge/GNC | ManifoldGaussian only | 242, numeric-Jacobian checks |
| **lietorch** | SO3/RxSO3/SE3/Sim3, CUDA | analytic backward; one `EPS=1e-6` for every dtype (`common.h:7`) | `extras/se3_solver` | – | – | – | none | ~13 gradchecks, **float64 only** |
| **kornia.geometry** | Lie groups, epipolar, PnP (DLT), RANSAC | autograd; Jl/Jr; series to θ¹⁰ (`so3.py:280-306`) | no NLS optimiser | – | – | MSAC, PROSAC, **DEGENSAC** | DEGENSAC planar degeneracy, PnP degeneracy check | 3540 |
| **PyTorch3D** | so3/se3 exp/log only | autograd; clamps θ² ≥ 1e-4 (`so3.py:164`) | – | – | – | – | none | 21 |
| **DROID-SLAM** | research system, not a library | analytic CUDA, float32 (`droid_kernels.cu:300-330`) | Schur on per-pixel inverse depth, reduced system with Eigen SimplicialLLT; **returns dx=0 silently if the factorisation fails** (`:1216-1219`) | no | none; inactive edges replayed | learned weights, no kernel | none | none |
| **DPVO / DPV-SLAM** | research system | analytic CUDA float32; autograd for the Sim3 PGO | dense Schur + `cholesky_ex`, **info ignored** (`ba_cuda.cu:547`); `except: print("Warning BA failed")` (`dpvo.py:356`); Sim3 PGO is additive in log coordinates with no gauge prior (`optim_utils.py:205-233`) | no | sliding-window drop | none | none | none |
| **pySLAM** | system; `USE_CPP_CORE=True` by default (`config_parameters.py:67`) | delegated to g2o (vendored g2opy) or GTSAM (off) | g2o LM + Eigen linear solver | no | Schur only | Huber | none; one strong test: analytic vs central-difference Jacobians for its direct BA, <1e-5 (`tests_cpp/test_direct_backend_jacobians.cpp:50-72`) | 137 files, mixed |
| **KISS-ICP** | Python glue over C++ | analytic point-to-point (`Registration.cpp:84-86`) | 6×6 LDLT | – | – | Geman–McClure with units mixed (k vs k²) (`:96-98`) | none | **1 test: an import check** |
| **KISS-SLAM** | PyPI `kiss-slam 0.0.2`; builds C++ (g2o, SuiteSparse, Bonxai) at install | g2o's | g2o **Dogleg + CHOLMOD**, `VertexSE3/EdgeSE3` (`pose_graph_optimizer.cpp:24-50`) | full batch after every closure (`slam.py:78-81`) | no | **none in the PGO** | none | **0 tests** |
| **PyICP-SLAM** | 5 scripts, unmaintained since 2023-03 | own NumPy SVD ICP, sklearn NN | GTSAM batch LM (`PoseGraphManager.py:4-5,57-59`) | no | no | none | none | 0 |
| **BreezySLAM** | C core (CoreSLAM), Python extension | none: random-mutation hill climbing (`coreslam.c:599-636`) | – | – | – | – | none | 0 |
| **PythonRobotics** | NumPy scripts, 2-D only | analytic for EKF and graph SLAM | graph SLAM: **dense `inv(H)`** (`graph_based_slam.py:185-187`) | no | no | no | none | SLAM tests run `main()` with no asserts |

## A.2 Claims in the pasted list that are wrong or overstated

| Claim | Verdict | Evidence |
|---|---|---|
| "pySLAM has Gaussian splatting and TSDF" | **Overstated.** Both exist, but neither is pySLAM's own core, and both are **off by default**. | `kDoVolumetricIntegration=False` (`config_parameters.py:326`). Gaussian splatting is vendored MonoGS (`thirdparty/monogs`, CUDA), imported at `volumetric_integrator_gaussian_splatting.py:59`. TSDF wraps Open3D `VoxelBlockGrid` (`pyslam/dense/tsdf_volume.py:22,43`). |
| "KISS-SLAM is pip-installable with loop closure and pose-graph optimisation" | **True but misleading.** | `pip install` compiles g2o, SuiteSparse and Bonxai. Loop detection lives in a separate package, MapClosures (ORB on BEV density maps + RANSAC, `MapClosures.cpp:34-84`). The PGO uses identity information (`slam.py:77,105,129`), no robust kernel and a full batch re-solve. Zero tests. |
| "PythonRobotics has EKF / FastSLAM / graph SLAM / ICP" | **True as file names; overstated as capability.** | All 2-D. FastSLAM reads landmark IDs from the data (`fast_slam1.py:107`), so there is no data association. Graph SLAM is a dense `inv(H)`. ICP is brute-force O(NM) with no kd-tree (`icp_matching.py:90-113`). Tests are smoke-only. |
| "PyICP-SLAM uses miniSAM" (if stated) | **False now.** | miniSAM is commented out; GTSAM is used (`PoseGraphManager.py:4-5`). Unmaintained, no tests. |
| "The Python ecosystem lacks a unified multi-sensor framework with diagnostics" | **Half true. Restate it before using it.** | *Against:* GTSAM's Python wrapper exposes IMU, GPS, pseudorange, carrier-phase, Doppler, barometer, magnetometer and heading factors, plus InvariantEKF/EqF (`gtsam/navigation`, 46 headers). Python multi-sensor *factor* coverage exists. *For:* no library has a sensor/front-end abstraction (COLMAP's static Rig is the nearest), none has a timestamped transform buffer with interpolation outside ROS tf2, and none ships NEES/NIS, observability, gauge or degeneracy diagnostics as an API (A.3). The defensible claim is the narrower one: **no unified sensor/time/frame layer and no estimator-diagnostics layer.** |
| DROID-SLAM, DPVO and Open3D dense SLAM as "Python SLAM" | **Overstated for a library comparison.** | They are research systems with CUDA cores and no unit tests (DROID, DPVO). Their solver failures are silent (A.1). Open3D's dense SLAM (`t/pipelines/slam/Model.h:76,94`) is RGB-D TSDF tracking only: no loop closure, no back end. |
| Sophus as a Python option | **Overstated.** | The Python bindings cover SO3 and SE3 only. Sim3 and SE2 are C++ only. |
| PyPose as an IMU solution | **Overstated.** | No bias states or bias Jacobians in its preintegrator. Its EKF is vector-space with `(I−KC)P`, not Joseph form (`ekf.py:156-172`). |

## A.3 Cross-cutting findings that shape the design

1. **Nobody offers estimator diagnostics as an API.**
   - NEES and NIS appear only as one GTSAM-unstable gate, one COLMAP unit test, and examples.
   - Observability and null-space analysis: absent everywhere.
   - Gauge: fixed, never analysed. g2o's check is structural and never called.
   - LOAM-style degeneracy: absent in Open3D, KISS-ICP and small_gicp. The LiDAR survey §3.3 finds it only in LIO-SAM (an absolute threshold of 100, so not scale-invariant) and RTAB-Map. Neither passes it to the back end.
   - Solver failure is silent in DROID, DPVO, PyPose, and in slamkit itself (B.0).
2. **Precision handling in torch Lie libraries is a known weak spot.**
   - lietorch and PyPose lose the SE(3) Q-block to float32 cancellation: absolute error 0.33–0.79 at θ = 1e-5…1e-4.
   - Theseus/torchlie uses dtype-specific thresholds, but its Cayley near-zero branch costs 8 digits in float64, and it sets (θ−sinθ)/θ³ to 0 instead of 1/6 near zero.
   - slamkit's `lie.py` already does better: series to θ⁸ below 0.2 rad, checked against mpmath (`lie.py:18-21`).
3. **Python-authored factors need analytic Jacobians everywhere except minisam** (dormant) and GTSAM's pure-Python `numerical_derivative`. A teaching library whose factors come with derived, test-verified analytic Jacobians fills a real gap.
4. **Where the mature libraries are strong, slamkit should wrap them, not compete:**
   - GTSAM: iSAM2, Marginals, navigation factors at scale.
   - Ceres/pyceres and SymForce: large BA.
   - Open3D and small_gicp: production ICP and TSDF at scale.
   - OpenCV: USAC, PnP, calibration.
   - evo: trajectory-metric I/O.
   - DROID/DPVO: learned dense VO.

---

# Part B. slamkit depth audit

**Scope.**
- Read in full or in their solver-relevant parts: `lie`, `pose`, `opt`, `graph`, `ba`, `registration`, `lio` (local map, IEKF), `maps`, `vio` (Window, IMU factor), `system` (state, settings) and `camera.project`.
- Judged from definitions, docstrings, targeted greps and their tests, **not full reads**: `features`, `twoview`, `direct`, `place`, `assoc`, `grid`, `spline`, `calib`, `fusion`, `dynamic`, `semantic`, `profile`, `faults`, `filters`, `certify`, `robust`, `consistency`, `preint`, `imu`, `eval`, `datasets`, `exam`, `repro`, `learned`, `exotic`.
- The ranking is therefore least reliable in the middle of the list.

## B.1 Cross-cutting findings

**Conventions are not one convention.**
- `lie.py:4-10` states right perturbation, tangent (ρ, θ) translation-first, and 4×4 matrices. `opt`, `graph` and `ba` follow it.
- `registration.apply_update` (`registration.py:76-79`) applies a **left** update, Exp(ξ)·T. It also builds the transform from `rotvec_to_R` plus a raw translation rather than `exp_se3`.
- `lio.apply_about` (`lio.py:112-123`) applies a left update about the sensor position.
- Same word ("update ξ"), three meanings. A reader who moves a covariance from `registration` into `opt` gets the wrong frame with no error.
- State orderings differ:
  - `preint` residual: (φ, v, p).
  - `vio` perturbation: (φ, p, v, b_g, b_a) (`vio.py:316-325`).
  - `lio`: (R, p, v, bg, ba).
  - GTSAM: (rot, pos, vel), handled by `GTSAM_PERM15` and `GTSAM_PERM9`.
- Pose storage differs: `system` keeps keyframes as T_CW (`system.py:5-7`), the pose graph uses T_WC, and `grid` and `assoc` use (x, y, θ) vectors with their own `compose`/`between`/`wrap`, defined three times (`assoc.py:22-44`, `grid.py:104-114`, `exam.py:143`).

**Duplicated primitives (counted by grep).**
- `hat`: `pose.py:12`, `lie.py:27`, `calib.hat_batch:33`.
- SO(3) exp: `lie.exp_so3`, `pose.rotvec_to_R`, `imu.so3_exp:55`, `vio._exp:279` (own series, below 1e-4), `calib._exp_batch:23`.
- SO(3) log: `lie.log_so3` (not batched), `graph._log_so3_b:82` (batched), `vio._log:291`, `calib.log_batch:41`, `spline.log_so3_batch:48`.
- `project`: `camera.py:44`, `vio.py:119`, `semantic.py:109`, `vo.project_world:152`.
- Voxel keys: `maps.pack:21` and `lio.voxel_keys:53`, both 21 bits per axis, written separately.
- Root cause: `lie.log_so3` is not batched and `lie.exp_so3` is general and slow, so each hot module wrote its own. The fix is a batched, fast `lie`, not more copies.

**More solvers than the gap analysis counts.** It names three (`opt.solve`, `ba.solve`, `vio.Window`). Grep finds at least ten Gauss-Newton or LM loops:
- `opt.solve`; `ba.solve`, step-for-step a copy with Schur (`ba.py:195-269`); `vio.Window.optimize`.
- `registration.register`: plain GN, `np.linalg.solve`, no damping or kernel (`registration.py:53-58,132-167`).
- `lio.scan_to_map` and `lio.iekf_update`.
- `direct.align_affine` and `direct.align_se3`; `twoview.pnp_gauss_newton`; `vo.refine_pose`.
- `spline.fit_so3`, with numeric Jacobians (`spline.py:147-173`); `calib.calibrate_rotation`, with numeric `_jac`.
- `certify.newton`; `camera.calibrate`, through `scipy.optimize.least_squares`.
- Plus GTSAM inside the library, in **two** places (`fusion.py:9` and `grid.py:359`), not one.

**Numeric Jacobians inside library estimators**, not only in tests:
- `vio._imu_jac`: central differences over 24 coordinates at h=1e-6 (`vio.py:316-325`), even though `preint.py` already derives analytic bias Jacobians.
- `spline.fit_so3:173`, `twoview.tdir_sigma:216`, `calib._jac:80`.
- The analytic IMU Jacobian is the textbook result (Forster et al. 2017). Leaving it numeric in the window is shallow.

**Numerical robustness.**
- *Good:*
  - `lie.py` series thresholds are measured against mpmath.
  - `log_so3` reads the axis from the symmetric part near π (`lie.py:98-113`).
  - `ba.schur_solve` rescales the reduced matrix to a unit diagonal before Cholesky (`ba.py:169-170`).
  - `vio._inv3` uses a ridge relative to the trace for rank-2 mono points (`vio.py:344-347`, with a ledger reference).
  - `lio.apply_about` re-orthonormalises (`lio.py:112-123`, ledger D3).
- *Weak:*
  1. `opt._solve` uses SuperLU in symmetric mode, not Cholesky. It does not detect a non-SPD or rank-deficient H (B.0: silent gauge drift of 0.224), and it redoes the symbolic analysis every iteration.
  2. `camera.project` (`camera.py:44-51`) has no cheirality guard. Points with z ≤ 0 project to plausible pixels, and `ba.pinhole_blocks` inherits this.
  3. `registration.point_to_plane_step` uses `np.linalg.solve` on a possibly degenerate 6×6. The degeneracy measure exists (`translation_information`, `registration.py:178-184`) but is not used inside `register`.
  4. `opt.marginal_cov` solves against dense identity columns (`opt.py:174-183`) instead of a sparse inverse subset.
  5. `vio.Window` marginalisation linearises the prior once but evaluates the other factors at the current estimate, with no FEJ (`vio.py:474-478`; `fej` exists only in `Filter`, `vio.py:680-738`). This is the known source of spurious yaw and position information (Huang et al.). The consistency chapter (32) tests FEJ on the MSCKF, not on the window.
  6. The IRLS weights in `opt.solve` are frozen within an LM inner loop, and there is no Triggs correction. That is standard (GTSAM and g2o do the same, per the LiDAR survey §4.4), but it is undocumented.

**Packaging.**
- `pyproject.toml` declares numpy, scipy and matplotlib.
- The library also imports, at module top level: `numba` (`lio.py`), `torch` (`learned.py`), `cv2` (`direct.py`, `dynamic.py`) and `gtsam` (inside functions in `fusion.py` and `grid.py`).
- `labs` pins `opencv-contrib-python-headless==4.10.0.84`, but the installed environment resolves cv2 to 4.8.1 headless.
- The test suite cannot be collected in the default interpreter (B.0).

**Data formats are ad hoc and scattered:**
- KITTI and EuRoC in `datasets.py`.
- TUM in `dynamic.tum_*`.
- TUM trajectory read/write in `exam.read_tum/write_tum`.
- ORB-SLAM3 trajectories in `repro.py`.
- g2o in `graph.read_g2o`; BAL in `ba.read_bal`; SemanticKITTI in `semantic.py`.
- No common `Trajectory` or `Measurement` type. Each returns tuples of arrays.

**Tests.**
- 37 files, about 4,000 lines, 300 tests, against 10,901 library lines and **535 distinct public names used by chapters** (appendix).
- Many tests are genuine known-answer checks: mpmath, GTSAM, OpenCV, Open3D, central differences, closed forms. That is the library's strongest asset. The survey found nothing comparable in manif, evo, PythonRobotics, KISS-ICP or PyPose.
- But depth is uneven. `test_ba.py` has 4 tests (63 lines) for a 518-line module:
  - No test of `local_ba`, `stereo_vo_ba`, `read_bal`, or robust kernels inside BA.
  - No test of a point behind a camera.
  - No test of LM failure paths.
- There is no test that the solver *reports* a rank deficiency, because it does not.

## B.2 Module table, ranked from most shallow to least

"Shallow" means one or more of the following:
- (a) the chapter's subject is delegated to another library;
- (b) the module is a demo path, not a component reusable outside its chapter;
- (c) a mature library's core capability for the same job is missing;
- (d) tests are thin relative to the code.

| Rank | Module (lines) | What it implements | What a mature library has that it lacks | Evidence of shallowness |
|---|---|---|---|---|
| 1 | `vo` (423) | stereo and mono VO, local map, PnP-RANSAC, keyframe rule | own front end: detector, descriptor, matcher, PnP, E-matrix | 17 `cv2` calls: ORB (`:26`), BFMatcher (`:38`), LK (`:80,95`), `solvePnPRansac` (`:143`), `findEssentialMat`/`findHomography`/`recoverPose` (`:283-302`). The course's own `features`/`twoview` are not used by the system it teaches (a). |
| 2 | `maps` (192) | sorted-key voxel occupancy, DDA traversal, IoU/Chamfer, *counting* octree nodes | octree with queries, TSDF, ESDF, meshing, surfels, map deformation | `octree_nodes` only counts nodes for a memory estimate (`maps.py:148-172`); there is no tree to query (c). |
| 3 | `fusion` (193) | wheel and leg odometry, GNSS factors, closed-form drift | its own back end | the pose graph is GTSAM (`fusion.py:9,76-112`) (a). Tests need gtsam. |
| 4 | `grid` (370) | 2-D log-odds grid, correlative scan matching with branch-and-bound bounds, Laplace covariance | its own back end; submaps | `pose_graph` is GTSAM (`grid.py:355-370`) (a). The scan matcher itself is deep. |
| 5 | `registration` (219) | P2P, P2Pl, GICP, NDT, degeneracy measure, deskew | robust kernels, damping, convergence and degeneracy guard *in the loop*, voxel hash, correspondence re-gating | plain GN with a hard `solve` (`:53-58`); kd-tree rebuilt per cloud; left-update convention (`:76-79`); the degeneracy measure is a separate function (c). |
| 6 | `system` (499) | ORB-SLAM-like keyframe SLAM in one loop: covisibility, essential graph, loop correction, culling, relocalisation | timestamps, threads, transform buffer, sensor abstraction, map persistence, state machine, IMU | no time anywhere in `KeyframeSLAM.__init__` (`system.py:122-140`); stereo only; built on `vo` and so on cv2 (b, c). |
| 7 | `profile` (308) | exclusive timing, queue model, **virtual-time** two-thread model | real concurrent tracking and mapping | `TwoThreadModel` decides only which keyframes mapping would refuse (`profile.py:213-256`). The one real thread is a replay producer (`:265-289`) (b). |
| 8 | `learned` (58), `repro` (45), `exotic` (144) | chapter demos | – | each is a chapter-sized utility (b). Acceptable for their chapters, but not library components. |
| 9 | `datasets` (111) | KITTI and EuRoC readers via env vars | a dataset abstraction; TUM, g2o, BAL, rosbag/MCAP | formats scattered across 6 modules (B.1) (c). |
| 10 | `vio` (1027) | simulator, VI initialisation, sliding window with Schur and marginalisation, MSCKF with FEJ, loose coupling, observability matrix and null basis, KLT tracks | analytic IMU Jacobians in the window; FEJ in the window; a shared solver | numeric `_imu_jac` (`:316-325`); a third LM; own `_exp`/`_log`/`project`; tracks via `cv2.goodFeaturesToTrack`/LK (`:989-998`). Deep content, shallow engineering. |
| 11 | `opt` (280) | GN/LM on manifolds, kernels, SE(3) pose graph, Hessian covariance | sparse Cholesky with reusable symbolic analysis and an ordering; rank, gauge and condition reporting; dogleg; vectorised factors | `opt.PoseGraph` is 90× slower than `graph.PoseGraph` (B.0); silent gauge drift (B.0); SuperLU instead of Cholesky (c). |
| 12 | `ba` (518) | pinhole, stereo and BAL residuals, analytic Jacobians, Schur LM, gauge basis and fix, local BA | sparse reduced camera system, Jacobi/Schur-PCG for large BA, cheirality guard, inverse-depth parametrisation | dense reduced matrix S (`ba.py:151`); 65 % of the time in `Y @ E.T` (B.0); thin tests (B.1). |
| 13 | `lio` (427) | CV deskew, voxel local map, numba point-to-plane, LOAM features, FAST-LIO2 IEKF, synthetic IMU | incremental index (ikd-tree or voxel hash with neighbour search); IMU deskew | kd-tree rebuilt after every update (`lio.py:69-82`); left-update convention. The IEKF is a faithful port. |
| 14 | `features` (275) | structure tensor, Harris, Shi–Tomasi, FAST, orientation, Hamming/ratio/mutual matching, own KLT plus a cv2 KLT | rBRIEF/ORB descriptor; fast matcher | no descriptor of its own; `hamming` is 18× slower than cv2 (B.0). |
| 15 | `place` (273) | k-medians vocabulary tree, tf-idf, temporal detector, Scan Context | inverted index, direct index, geometric verification API | middle depth. |
| 16 | `direct` (305) | Baker–Matthews FA and IC, pyramids, sparse direct SE(3) with affine brightness, direct VO | photometric calibration, DSO windowed optimisation | middle depth; cv2 only for `pyrDown`/`warpAffine`. |
| 17 | `twoview` (267) | normalised 8-point, RANSAC, E decomposition, triangulation, H/F model selection, PnP GN | 5-point (Nistér), P3P/EPnP, LO-RANSAC/USAC | one test mis-specified (B.0), library correct. |
| 18 | `calib`, `spline`, `dynamic`, `semantic`, `faults`, `eval`, `exam`, `imu`, `camera`, `filters`, `assoc` | as named in their docstrings | each fit for its chapter. `camera` has Zhang calibration with covariance; `assoc` has JCBB checked against exhaustive search; `filters` has Joseph form and the information filter; `eval` is checked against evo | numeric Jacobians in `calib` and `spline`; no cheirality guard in `camera`. |
| 19 | `graph` (390) | SE(2) and SE(3) vectorised pose graph, g2o I/O, symbolic elimination, min-degree, fill, Schur marginalisation, SE-Sync problem | AMD/COLAMD at scale (bitmask adjacency is O(n²/64) memory) | **deep for teaching**: it states its ceiling with a ponytail note (`graph.py:278`). |
| 20 | `robust` (286) | DCS, switchable constraints, GNC (TLS/GM), PCM with max clique, injection, precision-recall | – | deep, comparable to the literature. |
| 21 | `consistency` (191) | NEES/NIS bands, **minimum detectable inflation** (`mde`), exact expected NEES of a mismatched linear filter, marginals from square-root factors | – | **rare**: no surveyed library has `mde` or `expected_nees`. |
| 22 | `certify` (450) | SE-Sync certificate, Riemannian staircase, chordal init, Newton | – | deep. |
| 23 | `preint` (144) | on-manifold preintegration, covariance (9 or 15), bias Jacobians and correction, midpoint rule | – | deep; better than PyPose (no bias states) on the same job. |
| 24 | `lie` (373) | SO(3)/SE(3)/Sim(3) exp/log/Ad/ad/Jl/Jr/inverses, mpmath-checked series, numdiff tester, covariance propagation | batched log; SE(2)/SE_2(3) in the same module | the deepest module; precision better than lietorch, PyPose and torchlie (A.3-2). |

**Shallowness has a pattern.** The *theory* modules (`lie`, `preint`, `consistency`, `certify`, `robust`, `graph`) are deep. The *system* modules (`vo`, `system`, `profile`, `maps`, `registration`, `fusion`, `grid`) are shallow: they delegate or demo. The owner's concern ("implementations that touch the surface") is accurate for the system layer, and inaccurate for the estimation core.

## B.3 Where I agree or disagree with the gap analysis (§6–7)

**Agree, with evidence:**
- No shared core types (B.1).
- M1–M4 share no front end, map, clock or back end (`system.py`, `vio.py`, `lio.py`, `vo.py`).
- `vo`/`vio` run on OpenCV for what chapters 08–09 teach (B.2, rank 1).
- No timestamps or transform buffer in `system`.
- No C++.

**Corrections:**
1. **GTSAM is inside the library in two modules**: `grid.py:359` as well as `fusion.py:9`. Four test files hard-import gtsam at module level, so the "optional check" dependency is mandatory for the test suite.
2. **"Three solvers" understates it.** There are at least ten GN/LM loops (B.1). "One solver core" (change 6) should not route the 6-DoF loops (ICP, PnP, direct, IEKF) through a sparse factor graph: the overhead dominates at 6 unknowns, and their structure teaches something. They should share the *pieces*: retraction, kernel, damping, stopping and convergence report, and the degeneracy check.
3. **C++ targets (change 5) must follow measurement.** Of the three proposed:
   - *Schur accumulation:* confirmed (65 % of BA time).
   - *Hamming:* confirmed (18× slower than cv2).
   - *Point-to-plane normal equations:* already compiled with numba (`lio._p2pl_normal_equations`, `lio.py:169`). C++ there teaches only "numba vs C++". It earns a place only if a measured gap remains.
   - The largest measured gap, 90× in `opt.PoseGraph`, is fixed by NumPy vectorisation, which `graph.PoseGraph` already demonstrates. That is the better lesson: vectorise before you compile.
4. **Real threads (change 4)** in CPython run concurrently only while NumPy, SciPy or numba release the GIL. Before building, measure the overlap actually obtained. Phase 5 has a kill condition for this.
5. **Dense mapping (change 8):**
   - Agree, with one caution from the LiDAR survey §5.3: Open3D's legacy and tensor TSDFs compute *different* SDFs (ray distance vs z difference). "Compare with Open3D" must name which one.
   - The reference that settles correctness is an analytic SDF (sphere or plane), not Open3D.

---

# Part C. slamkit 2 design

## C.1 Distinct value, as measurable claims

Each claim has a test whose failure is reportable. "Does not hold" is a legitimate result, and it changes the plan as the kill conditions in §C.6 say.

**V1. Independently verified components.**
- **Claim:** at least 90 % of the public functions used by chapters have at least one test against a reference that is *not* slamkit code: a closed form, mpmath, GTSAM, OpenCV, Open3D, evo, central differences, or a published value.
- **Measure:** a test-tagging audit (`@pytest.mark.ref("gtsam")` etc.) and a script that maps tagged tests to the appendix surface.
- **Baseline:** unknown today. Phase 0 measures it.
- **Comparison:** on the same audit, manif's Python tests are self-consistency, evo's are smoke, and PythonRobotics', KISS-ICP's and KISS-SLAM's are smoke or none. That comparison is factual today (A.1).
- **Kill:** if the baseline is already ≥ 90 %, V1 is not a *new* value. Report it as existing, and redirect the effort to V2.

**V2. An estimator-diagnostics layer no surveyed library has (A.3-1).** Each item is a test with a known answer:
- **Gauge and rank:** on a planted set of factor graphs with hand-derived nullity (SE(3) chain with no prior: 6; mono BA: 7; stereo BA: 6; 2-D graph with GNSS position fixes only: 1 if heading is unobserved, from `fusion.nullity`), the solver report gives the nullity exactly in 100 % of cases, with no false positives on gauge-fixed copies.
  - Reference: hand derivation, plus dense SVD for the small cases.
  - Today slamkit reports nothing (B.0).
- **Consistency:** NEES and NIS with the power of the test stated.
  - From `consistency.mde`: with n=50 runs and d=6, the test detects 1.25× overconfidence with power 0.8 (n=20: 1.43×; n=200: 1.12×).
  - Claim: empirical detection rate at λ=1.25 within 0.80 ± 0.06, and false alarms at λ=1 ≤ 0.08, over 200 simulated trials.
  - Reference: the χ² distribution.
- **Degeneracy:** a scale-invariant translation-information test, with the eigenvalue normalised by point count and noise (the LiDAR survey §3.3 shows that LIO-SAM's absolute threshold is not scale-invariant).
  - Claim: on synthetic corridors with a known degenerate axis it flags the right axis in ≥ 95 % of scans.
  - On held-out real data it predicts per-scan registration error > 3σ with AUC ≥ 0.75.
  - **An AUC < 0.7 is reported as "does not predict" and the feature stays a teaching tool only.**
- **Fault detection:** `faults.py`'s signatures, with pre-registered thresholds, on held-out EuRoC V1_03_difficult (`data-extra/euroc`). Detection and false-alarm rates are reported, whatever they are.

**V3. One sensor, time and frame layer with interchangeable estimators.**
- **Claim:** the same recorded measurement stream (camera, IMU, LiDAR, wheel, GNSS) drives the EKF, the sliding window and the batch smoother through one interface. On a simulated scene with exact truth, the three agree with each other within their stated covariances (NEES band) and with GTSAM's batch solution within 1e-6 relative cost.
- **Measure:** adding a new factor type to all three estimators. Count the lines and the files touched, which should be one factor file plus a registration line.
- This claim is the weakest of the three, because "easy to extend" is hard to make objective. If after Phase 5 a new sensor still needs edits in more than 2 files, report V3 as not achieved.

**Where slamkit must NOT compete; wrap or defer instead (with a typed adapter and a cross-check test):**
- **Large or incremental back ends:** GTSAM iSAM2 and Marginals; Ceres or SymForce for BA beyond about 200 cameras.
- **Production front ends:** OpenCV USAC, PnP and calibration. Keep a switch so that chapters can measure what the reader's own front end costs.
- **Production LiDAR odometry and dense mapping at scale:** KISS-ICP, small_gicp, Open3D VoxelBlockGrid, VDBFusion.
- **Learned dense VO:** DROID or DPVO. Run them as external systems scored by `eval`; never port them.
- **Trajectory-metric file I/O:** evo. `eval` stays as the derived version, checked against evo.

## C.2 Architecture

```
slamkit/
  core/      time.py        Stamp = int64 ns; Clock (sim/replay/wall); offsets with the ch21 model
             frames.py      TransformBuffer: static extrinsics + time-indexed poses, SE(3) geodesic interpolation,
                            explicit extrapolation policy (raise / hold / constant-twist), named frames map/odom/base
             lie/           so2, se2, so3, se3, sim3, se23: ONE convention, batched everywhere (..., n, n)
             types.py       Measurement(sensor_id, stamp, data), Trajectory(stamps, T_WB, frame ids)
  sensors/   camera (pinhole, radtan, equidistant), imu (noise model), lidar (per-point time, ring),
             wheel, gnss (position; pseudorange stays a GTSAM wrapper)
  factors/   Factor protocol, NoiseModel (whitener), Kernel (acts on the whitened block norm, units stated),
             library: prior, between, reprojection (pinhole, stereo, BAL), IMU preintegrated, bias walk,
             point-to-plane, GNSS position, wheel odometry, Sim(3) between, marginal prior
  solve/     linear: dense Cholesky, sparse Cholesky (CHOLMOD if present, else SuperLU symmetric with a
             reported fallback), ordering (natural, min-degree (graph.py), COLAMD via SuperLU)
             nonlinear: GN, LM (Marquardt/Levenberg, Nielsen), dogleg; Schur by variable type
             gauge.py: null-space detection, fixing by prior / hold / constrained, reported
             incremental.py: fixed-lag smoother, marginalisation with FEJ option; (Phase 7) incremental Cholesky
             report.py: SolveReport (cost history, steps, rank, nullity, condition estimate, failures)
  front/     features (FAST, Harris, rBRIEF, matcher), twoview (8-pt, 5-pt or stated substitute), pnp (P3P/EPnP),
             klt, direct (LK, sparse SE(3)), registration (p2p, p2pl, GICP, NDT) on a SpatialIndex protocol
             (kd-tree, voxel hash with 27-cell search)
  maps/      keyframe graph (covisibility, essential), voxel hash, occupancy (dense, sparse, octree with queries),
             tsdf (+ marching cubes), esdf (one planning query), surfels (optional), anchoring to keyframes
  loop/      place (BoW, Scan Context), verification (PnP / ICP), acceptance (n-consistent, PCM)
  filters/   KF, information, UKF, PF, error-state EKF on manifolds, IEKF, MSCKF
  system/    pipeline (stages, bounded queues, back-pressure policy), threads, state machine
             (init / tracking / lost / relocalising / new map / merged), config (file + provenance),
             recorder and replay, persistence (save/load map)
  diag/      nees, nis, mde, expected_nees, rank_gauge, observability (vio.obs_matrix generalised),
             degeneracy, faults, health signal per stage
  eval/      ate, rpe, kitti segments, association (unchanged; checked against evo)
  io/        kitti, euroc, tum, g2o, bal, orbslam3, semantickitti, tum-trajectory (one place)
  compat/    the v1 module names as facades (C.4)
  _native/   optional pybind11 kernels, each with a NumPy twin and an equality test
```

**One convention, enforced by tests.**
- Right perturbation X⊕τ = X·Exp(τ).
- SE(3) tangent (ρ, θ). Sim(3) (ρ, θ, σ).
- Poses T_AB map B coordinates to A.
- Hamilton quaternions (w, x, y, z).
- IMU error state (φ, p, v, b_g, b_a).
- Stamps are int64 nanoseconds. Float seconds appear only at I/O.
- Left updates (`registration`, `lio.apply_about`) remain as named functions (`left_update`, `update_about`), with an explicit adjoint conversion to the right tangent and a test that the converted covariance agrees.
- The LiDAR survey §4.6 shows that every library chooses differently (Ceres uses half-angle left updates; g2o's `EdgeSE3` uses θ/2). The `compat` layer carries the permutation and scale constants (`GTSAM_PERM` exists; add the Ceres and g2o factors), each with a test.

**Factor protocol (the core of the depth claim).**
- Every factor type is **vectorised over instances**: `linearize(values, idx) -> r (m, d), J_k (m, d, dim_k)`. The 90× measurement in B.0 makes per-instance Python loops a non-starter.
- Every factor ships a derivation reference (book equation label) and a mandatory test, `check_factor(f)`:
  - analytic Jacobian vs central differences with step h = ε^{1/3}·max(1, |x|);
  - evaluated at random points *and* at singular neighbourhoods: θ < 1e-6, θ near π, points near z = 0, near-degenerate planes;
  - relative error ≤ 1e-6;
  - plus GTSAM's Jacobian where an equivalent factor exists, ≤ 1e-9 after `GTSAM_PERM`.
- Kernels act on the whitened block norm (as GTSAM `Block` and g2o do) and state their threshold units in the name: `huber(k_sigma=…)`.

**Solver.**
- Assemble block-sparse H with symbolic analysis cached across iterations. Re-analyse only when the structure changes.
- Schur-eliminate any variable type flagged `eliminate=True`: landmarks, or inverse depths.
- Reduced system: dense below 300 camera blocks, sparse above.
- Every solve returns a `SolveReport`:
  - rank and nullity, from an LDLᵀ pivot test on a scaled H and confirmed by dense SVD when the problem is below 2000 unknowns;
  - a condition estimate;
  - whether the gauge was fixed and how;
  - kernel weights;
  - stop reason.
- A failure is an object, never `print` and never `dx = 0` (the DROID and DPVO behaviour of A.1).

**Spatial index.** A `SpatialIndex` protocol with `knn`, `radius` and `insert`, and two implementations:
- a scipy kd-tree;
- a voxel hash with a 27-cell search. Its known limit is that the effective gate is min(gate, about one voxel) (LiDAR survey §3.1, INFERRED there; a Phase 6 test settles it).

**System layer.**
- Measurements flow from `Recorder`/`Replay` through per-sensor ring buffers into a `Synchroniser`. The synchroniser applies the time-offset model and a stated policy when a stream goes quiet: timeout and continue, not Cartographer's stall (LiDAR survey §2.3).
- Then come the stages: tracking (front end), mapping (window or local BA) and loop closing.
- Stages run on threads with bounded queues. Policies are drop-oldest, block or skip-keyframe, and each is logged.
- Map ownership: tracking reads a versioned snapshot; mapping writes. Lifecycle covers insert, cull, merge, re-anchor, save and load.
- Determinism mode: a single thread, fixed seeds and ordered reductions. Replay is required to be bit-identical in this mode.

## C.3 Where C++ (pybind11) is justified

**Rule.** C++ is added only for a kernel that meets all three conditions:
- (1) it is ≥ 5× slower than a reference implementation *after* NumPy vectorisation;
- (2) it lies on a path that a chapter's real-time budget needs (ch17: KITTI 100 ms per frame);
- (3) it teaches something NumPy cannot: memory layout, popcount and SIMD, thread-parallel reduction with determinism, or ABI and alignment (the ch35 Eigen crash).

Every kernel keeps a NumPy twin and an equality test.

| Candidate | Measured now | NumPy-first step | C++ only if | What it teaches |
|---|---|---|---|---|
| Schur accumulation in BA | 65 % of 0.98 s/iteration at C=80 (B.0) | replace `Y @ E.T` with a per-point block outer-product accumulation grouped by point (`np.add.at` on pair indices) | it is still > 5× slower than a pybind11/Eigen version of the same algorithm on BAL `problem-49-7776` | cache blocking, Eigen fixed-size blocks, alignment |
| Hamming kNN | 18× slower than cv2 (B.0) | `np.unpackbits` is already the method; little NumPy headroom | the gap after the bit-count rewrite is > 5× (expected) | popcount, SIMD, memory bandwidth |
| Voxel-hash neighbour search | not yet measured (scipy kd-tree rebuild per scan in `lio`) | NumPy sort-based hash with 27-cell lookup | per-scan scan-to-map time > 100 ms on KITTI | hash tables, open addressing, determinism |
| Point-to-plane normal equations | already numba (`lio.py:169`) | – | never, unless numba is dropped | – |
| Pose-graph residuals | 90× in the per-factor loop; fixed by `graph.PoseGraph` vectorisation | done | – | lesson: vectorise first |

## C.4 Migration without breaking the 37 chapters

**Surface.** Chapters use **535 distinct `slamkit` names**. Method: regex over `chapters/**/*.py` and `*.qmd`, alias-resolved, with false positives removed. The full list is in the appendix.
- 13 of them are private: `assoc._predict_all`, `calib._jac`, `datasets._yaml_T`, `faults._gt_at`, `graph._log_so3_b`, `graph._rot2`, `grid._score`, `lie._B/_C/_D/_E`, `opt._cost` and `opt._solve`.
- 37 chapters have a `validate.py`; there are 93 chapter scripts in all.

**Rules.**
1. **Freeze the surface first.** Write `tests/test_surface.py`, generated from the appendix, asserting that every name imports and is callable or of the same type. It runs in CI before any refactor.
2. **v1 modules become facades.** `slamkit/opt.py` re-exports from `slamkit.solve` with v1 signatures and return shapes (dict histories stay dicts). Private names used by chapters are kept as aliases, with a `# used by chapter NN` comment.
3. **Behaviour parity.** Each facade function is run through the chapter's own `validate.py`. A changed number is a failure unless the chapter text is updated in the same change (for example, the switch from SuperLU to Cholesky changes factorisation counts, not results).
4. **Deprecate only on rewrite.** A v1 name disappears only when the chapter that uses it is rewritten to v2 names, never before.
5. **Environment.** Phase 0 makes `pip install -e .[check]` produce a working gtsam and evo. Without that, 4 test files cannot run (B.0).

## C.5 Phases

Each phase is independently useful and ends with the full test suite and every affected `validate.py` passing.

**Phase 0: hygiene and baselines (S).**
- Fix the environment (gtsam, evo, a single cv2) and the twoview arccos check.
- Declare numba, torch and cv2 as extras, with lazy imports.
- Write the surface test.
- Tag tests by reference type and measure V1's baseline.
- Measure seed-to-seed variance for every later "parity with OpenCV" comparison (needed for answerability, C.6).
- Record the KITTI-00 per-frame time of M2, used by Phase 5.

**Phase 1: core types (M).**
- `core/lie`: batched, absorbing `graph._*_b`, `vio._exp/_log`, `calib.*_batch`, `spline.log_so3_batch`, `imu.so3_exp` and `pose.rotvec_to_R` as aliases. Add SE(2) and SE_2(3).
- `core/time`, `core/frames` (TransformBuffer), `types.Measurement` and `Trajectory`, and `io/`.

**Phase 2: one solver core (M–L).** This is gap-analysis change 6.
- Factor protocol, `check_factor`, `SolveReport`, gauge detection, cached symbolic analysis, dogleg.
- Port `opt.PoseGraph` onto the vectorised graph.
- `ba` on the core with Schur by type and the NumPy Schur rewrite.
- `vio.Window` on the core with analytic IMU Jacobians from `preint`, and FEJ as an option.
- `fusion` and `grid` back ends on the core, with GTSAM kept as the cross-check.
- The 6-DoF loops share kernels, retraction and reports, not the sparse core (B.3-2).

**Phase 3: diagnostics layer (M).** This is V2, built from existing parts: `consistency`, `vio.obs_matrix`/`null_basis`, `registration.translation_information`, `faults`, `robust.chi2`, plus the solver report. Every estimator emits a health signal.

**Phase 4: the reader's own front end (M).** This is gap-analysis change 3.
- rBRIEF and a matcher; a five-point solver or a stated substitute (8-point plus refinement, with its cost measured); P3P or EPnP in RANSAC.
- `vo` and `system` run on them, with a `backend="cv2"` switch.

**Phase 5: system layer (L).** This is gap-analysis change 4.
- Measurement stream, synchroniser, TransformBuffer in use, map ownership, real threads, state machine, config, record/replay, persistence.
- M2 is rebuilt on it. M3 gains loop closure through the shared loop module.

**Phase 6: maps (L).** This is gap-analysis change 8.
- Voxel hash index; TSDF and marching cubes; an octree with queries; ESDF for one query; keyframe anchoring so that a loop closure moves the map; surfels optional.

**Phase 7: incremental smoothing (M).** This is gap-analysis change 10. Incremental Cholesky with a relinearisation threshold *per variable type and per dimension*, avoiding GTSAM's one mixed-unit threshold (LiDAR survey §4.1). GTSAM iSAM2 is the check.

**Phase 8: native kernels (L).** This is gap-analysis change 5, gated by §C.3.

**Mapping to the gap analysis.** Its changes 3–8 map to Phases 4, 5, 8, 2, 3 (its failure taxonomy becomes part of the diagnostics layer and is taught in ch34) and 6. Its changes 1–2 and 11–15 are authoring changes outside this design.

## C.6 Pre-registered acceptance criteria, one per component

Conventions for every row:
- "Held-out" means data not used while developing that component, fixed now.
  - EuRoC held-out: `data-extra/euroc/V1_03_difficult` (V1_02_medium is reserved for the chapter 36 exam and must not be used in development).
  - KITTI held-out for LiDAR and VO: sequence **07** (05 and 06 are for development).
  - g2o held-out: `sphere2500` (`intel`, `manhattan` and `parking-garage` are for development).
  - BAL held-out: `problem-49-7776` (16-22106 and 21-11315 are for development).
- The reference's own error floor is stated. A difference smaller than that floor is reported as "indistinguishable", not as a win.
- Budget is authoring time. When the budget or the kill condition is hit, the component is wrapped (for example, a GTSAM adapter) and the outcome is recorded as a result, not hidden.

| # | Component | Metric | Held-out data | Reference (its floor) | Pass | Budget | Kill → action |
|---|---|---|---|---|---|---|---|
| 0.1 | Environment and surface | `pytest tests` collects and passes; `test_surface` passes | – | – | 0 errors; 535/535 names | 1 d | – |
| 0.2 | V1 baseline | share of the surface with an independent-reference test | – | tag audit | number reported | 1 d | ≥ 90 % already → V1 is not new; say so |
| 1.1 | `core/lie` batched | max relative error of exp, log, Jl, Jr and their inverses (SO3, SE3, Sim3, SE2, SE_2(3)) over θ ∈ {1e-12…π−1e-6}, log sweep of 10⁴ samples | new seeds | mpmath at 50 digits (floor ~1e-45) | ≤ 1e-13 relative; batched = scalar bit-for-bit | 4 d | any group > 1e-12 after 2 extra days → ship it with its measured bound in the docstring |
| 1.2 | TransformBuffer | interpolation error at held-out samples | EuRoC V1_03 Vicon: drop every other sample | (a) a synthetic constant-twist trajectory, where geodesic interpolation is exact (floor 1e-15); (b) evo's SLERP sync (same method: consistency only) | (a) ≤ 1e-12; (b) equal to 1e-12; extrapolation raises by default | 3 d | – |
| 1.3 | Time and synchroniser | recovered camera–IMU offset | EuRoC V1_03 with an injected 5 ms shift | the injected value; ch21 `calib` as a second method | |error| ≤ 3σ of the estimate's own reported σ | 3 d | not within 3σ → stop; the ch21 model is wrong in the pipeline; investigate by test |
| 2.1 | Factor library | `check_factor` for every factor at random and singular points | new seeds | central differences (floor ~1e-8 relative at h = ε^{1/3}); GTSAM Jacobians (floor 1e-12) | ≤ 1e-6 vs CD; ≤ 1e-9 vs GTSAM | 1 w | – (a factor that fails is not merged) |
| 2.2 | Sparse NLS (pose graph) | final cost and gauge-aligned pose difference vs GTSAM LM, same initial values and noise | `sphere2500` | GTSAM LM with relativeErrorTol=1e-12 (floor: its own tolerance); certify's SE-Sync certificate as an independent optimality check | \|ΔF\|/F ≤ 1e-6; poses ≤ 1e-6; certificate holds | 1 w | wall time > 30× GTSAM after 1 week of optimisation → keep it for teaching; add `backend="gtsam"` for graphs over 10⁴ poses |
| 2.3 | Gauge and rank report | detected nullity on the planted set; false positives on fixed copies | 20 planted graphs, new seeds | hand-derived nullity (exact); dense SVD | 20/20; 0 false positives | 4 d | pivot test disagrees with SVD → report only from dense SVD, size-limited, with the limit stated |
| 2.4 | BA on the core (Schur) | final cost vs GTSAM GeneralSFMFactor (Cal3Bundler) from the same start; time per iteration | BAL `problem-49-7776` | GTSAM LM tol 1e-12; the existing dense full solve (exact for small cases) | \|ΔF\|/F ≤ 1e-6; NumPy Schur ≥ 3× faster than today's at C=80 | 1 w | < 3× speed-up → C++ candidate (C.3); cost mismatch → stop and find the cause by test |
| 2.5 | IMU factor, analytic | Jacobian vs CD and vs GTSAM CombinedImuFactor; window solve time | EuRoC V1_03 segment | CD; GTSAM (`GTSAM_PERM15`) | ≤ 1e-6 / ≤ 1e-9; ≥ 5× faster than `_imu_jac` | 4 d | – |
| 2.6 | Window with FEJ option | NEES of the window state over 100 Monte-Carlo runs, FEJ on and off; yaw information along the null direction | `vio.simulate`, new seeds | χ² band (`consistency.band`); MDE at n=100, d=15 is about 1.06× (from `mde`) | FEJ on: ANEES inside the band. FEJ off: either outside, or reported as "no detectable inconsistency at this MDE" | 1 w | FEJ makes no difference above the MDE → report it; do not claim FEJ matters for this window |
| 3.1 | NEES/NIS power | empirical detection at λ ∈ {1, 1.25, 1.5} | 200 simulated trials per λ, n=50 runs, d=6 | analytic power from `mde` (1.25× at 0.8) | detection at 1.25 = 0.80 ± 0.06; false alarm ≤ 0.08 | 3 d | mismatch → the test or `mde` is wrong; stop until a test finds which |
| 3.2 | Degeneracy detector | (a) axis accuracy on synthetic corridors; (b) AUC for predicting per-scan error > 3σ | (a) new synthetic seeds; (b) KITTI 07 | (a) the known axis; (b) KITTI GT relative poses (floor: GT relative error, measure it from the GT drift over 1 frame, reported) | (a) ≥ 95 %; (b) AUC ≥ 0.75 | 1 w | AUC < 0.7 → "does not predict on KITTI"; keep it as a teaching tool and drop it from V2 |
| 3.3 | Fault detector | detection and false-alarm rates per fault class | EuRoC V1_03, injected faults at magnitudes fixed now from ch34 | injected labels | detection ≥ 0.9 at the ch34 magnitudes; false alarms ≤ 0.05 | 1 w | false alarms > 0.05 at any useful threshold → report the ROC; no claim |
| 4.1 | Own front end (rBRIEF, matcher, PnP, 5-pt or substitute) | KITTI segment translation error (%) and time per frame vs the `cv2` switch, 5 seeds each | KITTI 07 | the cv2 pipeline in the same code (floor: seed std, measured in Phase 0) | parity: \|Δerror\| < 2 × seed std, or a reported difference with its sign; time ≤ 3× | 2 w | > 3× slower → Hamming goes to C.3; worse accuracy beyond 2σ → report it, keep cv2 as the system default, and keep the reader's front end as the taught path |
| 5.1 | Deterministic replay | bitwise equality of trajectories from two replays | KITTI 07 recording | itself (exact) | identical in determinism mode | 1 w | – |
| 5.2 | Real threads | share of KITTI frames that meet 100 ms; measured overlap of tracking and mapping | KITTI 07 | the ch17 queue model's prediction | measured within the model's band, or the deviation explained by a test | 2 w | overlap < 1.2× (GIL-bound) → use multiprocessing or a C++ back-end thread, or teach the GIL limit as the result |
| 5.3 | System M2 on the new core | KITTI ATE and segment error vs today's M2 | KITTI 07 | today's M2 (floor: seed std) | not worse beyond 2σ | 2 w | worse → bisect by component; no release |
| 6.1 | Voxel-hash index | exact kNN/radius results; scan-to-map time | KITTI 07 | brute force (exact); scipy kd-tree | exact on the 27-cell domain; the miss rate beyond one voxel measured and reported (settles the LiDAR survey's INFERRED item) | 1 w | slower than the kd-tree rebuild → C++ candidate |
| 6.2 | TSDF + marching cubes | SDF RMS at voxel centres; mesh Chamfer | (a) analytic sphere and plane, synthetic depth; (b) TUM fr3 static | (a) analytic SDF (floor: discretisation v/2 plus truncation, stated); (b) Open3D **tensor** VoxelBlockGrid, named, with its z-difference SDF | (a) RMS ≤ v/4 in the band; (b) Chamfer ≤ 1 voxel | 2 w | one TUM frame at 1 cm takes > 2 s in NumPy → `backend="open3d"` for scale; keep NumPy for teaching |
| 6.3 | Octree with queries | occupancy agreement and node counts | KITTI 07 scans | OctoMap's rules (one update per cell per scan, occupied wins; clamping) as in `maps.scan_update`; `octree_nodes` counts | 100 % agreement with the dense map; counts equal | 1 w | – |
| 6.4 | Anchoring and loop deformation | map point error after a loop closure | KITTI 07 with a loop | GT-posed map (floor: GT error) | error after re-anchoring ≤ error before closure | 1 w | – |
| 7.1 | Incremental smoother | per-step difference from batch; update cost vs graph size | `manhattan` streamed (development), `sphere2500` streamed (held out) | batch solution (exact at the end); GTSAM iSAM2 | ≤ 1e-6 after relinearisation; update cost sub-linear | 3 w | not within 1e-6 or not sub-linear after 3 weeks → wrap iSAM2 and teach the Bayes tree from GTSAM's output |
| 8.x | Each native kernel | equality with its NumPy twin; speed-up | same as the parent component | NumPy twin (exact, or 1e-12 for float reductions) | equal; ≥ 5× | 1 w each | < 5× → delete the kernel |

**Answerability, checked before building (the rule of 11 December):**
- **Rows 2.6 and 3.1:** answerable with the data in hand. The minimum detectable inflation is computed from `consistency.mde`, and the simulator gives unlimited exact-truth runs.
- **Row 3.2(b):** answerable only if KITTI's ground-truth relative error is well below the registration errors being classified. Measure the GT floor in Phase 0. If GT error ≥ 3σ_reg, the question cannot be answered on KITTI; change data (KITTI-360 or synthetic), not method.
- **Rows 4.1 and 5.3:** the seed-to-seed std is not known today. Phase 0 must measure it before any "parity" verdict. With 5 seeds the detectable difference is about 2σ_seed, and smaller differences are reported as "indistinguishable".
- **Row 6.2(b):** Open3D's tensor and legacy SDFs differ by definition, so only the tensor version is the reference, and only for Chamfer, not SDF values.

## C.7 Weaknesses of this study and this design

1. **Part B is uneven.** About half the modules were read fully. The others were judged from definitions, docstrings, greps and their tests, so the middle of the ranking (ranks 14–18) could move by a few places on a full read.
2. **Part A depends on a single reading.** I spot-checked the claims that drive decisions: the KISS-SLAM backend, PythonRobotics' graph SLAM, pySLAM's defaults, the Open3D dense pose graph and g2o's gauge check. I did not re-read every row. The float32 Lie precision numbers were reproduced from the formulas, not by running lietorch or PyPose.
3. **Timings are single runs on one machine,** without repeats or CPU pinning. They are good enough to rank hot spots (ratios of 5–90×), not to quote absolute numbers.
4. **V3 (the unified framework) is the least testable claim.** Its success metric, files touched to add a sensor, is a proxy. If the owner wants one headline, V2 (diagnostics) is the defensible one: the survey found no library with it, and slamkit already holds most of its parts (`consistency`, `vio.obs_matrix`, `registration.translation_information`, `faults`, `robust`).
5. **The design is large.** Phases 5 and 6 are each more than a week, and real Python threads may not pay off (row 5.2's kill). The most likely honest outcome is that Phases 0–4 give a deep, coherent library, while Phases 5–8 become partly wrapped: iSAM2, Open3D TSDF at scale, cv2 in production mode. That outcome is acceptable and reportable.
6. **Two premises are not my own measurements:**
   - KITTI scans being pre-deskewed (LiDAR survey §2.2, UNVERIFIED). Row 3.2 does not rely on it.
   - KISS-ICP's 27-cell miss behaviour (INFERRED there). Row 6.1 measures it.

---

## Appendix: the slamkit surface used by chapters

There are 535 names, shown as `module.name[chapters]`. They were generated by `python tools/slamkit_surface.py chapters` (alias-resolved regex over `chapters/`), with the false positives py, json, seg, traj and ev removed.

- `assoc` (19): LandmarkGraph[06], _predict_all[06], between[06], compose[06], decorrelate[06], distinct_ancestors[06], ekf_augment[06], ekf_predict[06], ekf_update[06], gate[06], inverse_observe[06], jcbb[06], make_world[06], nearest_neighbour[06], observe[06], run_ekf[06], run_fastslam[06], simulate[06], wrap[06]
- `ba` (18): BA[12], FullProblem[12], State[12], cost[12], free_mask[12], full_hessian[12], gauge_basis[12], gauge_fix[12], local_ba[12], local_problem[12], normal_blocks[12], pinhole_blocks[12], read_bal[12], reduced_camera_matrix[12], schur_solve[12], solve[12], stereo_vo_ba[12,16], synthetic_scene[12]
- `calib` (13): _jac[21], calibrate_rotation[21], coarse_offset[21], feature_velocity[21], init_from_vision[21], marginal_info[21], perturb[21], project_td[21], rot_residuals[21], run_vio[21], shift_tracks[21], simulate_rotation[21], transfer_residual[21]
- `camera` (17): Calibration[07], calibrate[07], covariance[07], depth_from_disparity[07], depth_sigma[07], distort[07], euroc_camera[07,08,09], homography[07], pixel_to_normalised[07,08,09], project[07,08,09,12], project_jacobian[07,12], sgbm_disparity[07], stereo_from_P[07,08,09,10,11,12,16,17], undistort[07,08,09], undistort_map[07], unproject[07], zhang_closed_form[07]
- `certify` (19): LiftedSync[33], certificate_matrix[33], certify[33], chordal_rotations[33], cost[33], cube[33], data_matrix[33], dense_reduced[33], from_rotations[33], langevin[33], measurement_matrix[33], min_eigenvalue[33], multipliers[33], newton[33], optimal_translations[33], round_solution[33], staircase[33], sync_edges[33], unstack[33]
- `consistency` (8): band[32], cov_from_factor[32], expected_nees[32], marginals[32], mde[32], nees[32], run_msckf_cov[32], sqrt_factor[32]
- `datasets` (12): _yaml_T[31], euroc_dir[07,10,11,12,15,16,18,22,27,31,35], euroc_groundtruth[01,02,04,18,19,20,21,22,31,32,34,35,36], euroc_imu[01,04,18,19,20,21,22,27,32,34], euroc_vicon[02,20,21,22,35,36], kitti_calib[01,07,08,09,10,11,12,15,16,17,24,25,26,27,28,30], kitti_dir[08,09,10,11,12,15,16,17,28], kitti_image[01,07,28,30], kitti_poses[00,01,02,03,05,08,09,10,11,12,13,14,15,16,17,23,24,25,26,27,28,30,31,32], kitti_times[00,02,10,16,17,23,24,26,27,31], kitti_velodyne[01,07,09,10,15,24,25,26,27,28,30], yaml_T[10,11,12,16,35]
- `direct` (13): affine_matrix[11], affine_params[11], align_affine[11], align_se3[11], brightness_terms[11], corner_rms[11], direct_vo[11], ic_step[11], ic_update[11], select_points[11], ssd_surface[11], stereo_depth[11], warp[11]
- `dynamic` (19): DEPTH_C[29], K_FR3[29], at[29], chi2_threshold[29], depth_at[29], depth_cloud[29], difference[29], epipolar_test[29], grow[29], match_frames[29], mc_residual[29], mc_test[29], person_masks[29], rgbd_vo[29], session_map[29], tum_frame[29], tum_list[29], tum_poses[29], tum_sequence[29]
- `eval` (8): align[02,10,12,16,17,25,26,28,29,31,35], associate[02,04,10,16,20,21,22,29,31,35], ate[02,10,12,16,17,25,26,28,29,31,35], kitti_score[25,28,31], kitti_segment_errors[02,10,11,12,16,17,26], path_length[00,02,10,11,25,26,28,31], rpe[02,10,11,25,26,28,29], umeyama[02,12,22,24,31,35]
- `exam` (16): gauge_align[36], grade_task1[36], grade_task2[36], grade_task3[36], grade_task4[36], open_key[36], passed[36], read_edges[36], read_tum[36], spec_cost[36], spec_residual[36], table[36], task1_reference[36], task2_reference[36], wrap[36], write_tum[36]
- `exotic` (10): LAMBDA[27], RADAR[27], body_rates[27], doppler_cov[27], doppler_ls[27], doppler_ransac[27], events_from_frames[27], lin_log[27], radar_scan[27], unit_rays[27]
- `faults` (17): FAULTS[34], LoggedWindow[34], _gt_at[34], apply[34], diagnose[34], features[34], fit_thresholds[34], frontend[34], hp[34], inject[34], loop_stage[34], loop_test[34], odo_sigma[34], offset_estimate[34], run[34], segment[34], signature[34]
- `features` (19): OPENCV_SCALE[08], bilinear[08], epipolar_distance[08,09,15], euroc_camera_poses[08,09,10,11,12,16,20,21,32], fast_mask[08], fundamental[08], grid_select[08], hamming[08,15], harris[08], ic_angle[08], klt[08], knn[08,15], min_eig[08,11], mutual[08], ratio_test[08,15], scharr[08,11], shi_tomasi[08], structure_tensor[08], track[08]
- `filters` (15): att_update[04], attitude_error[04], batch_chain[04], ess[04], flight_noise[04], info_predict[04], info_update[04], kf_predict[04], kf_update[04,06], linear_chain[04], nees[04,06], run_attitude[04], sigma_points[04], systematic_resample[04], ukf_update[04]
- `fusion` (15): build_graph[23], dead_reckon[23], diff_drive[23], drift_variance[23], gnss_factor[23], gnss_fixes[23], lateral_steady[23], noisy_odometry[23], nullity[23], odo_sigmas[23], outage_variance[23], rw_fix[23], smoother_gap[23], solve[23], tight_factor[23]
- `graph` (18): PoseGraph[13,14,15,16,36], SE2[13,33,36], SyncProblem[13,33], _log_so3_b[33], _rot2[33], adjacency[13], between[13], cholesky_factor[13], eliminate[13], exp_se2[13], inv_se2[13], jr_se2[13], marginalize[13], min_degree_order[13], odometry_chain[13,14,33,36], read_g2o[13,14,33,36], scalar_perm[13], sync_weights[13,33]
- `grid` (21): Grid[25], Table[25], _score[25], angle_step[25], between[25], bound_table[25], compose[25], correlate[25], match[25], pose_graph[25], prob[25], ring_elevations[25], ring_index[25], scan_2d[25], se2[25], se2_params[25], thin[25], to_2d[25], to_4x4[25], transform[25], wrap[25]
- `imu` (10): GRAVITY[18,19,26], OMEGA_EARTH[18], adev_rel_error[18], allan_deviation[18], drift_prediction[18], so3_exp[18,19], strapdown[18,19], strapdown_step[18,19], walk_discrete[18], white_discrete[18,19]
- `learned` (4): fd_grad[31], gn_solve[31], implicit_grad[31], range_res[31]
- `lie` (35): Ad_se3[03,05,13], GTSAM_PERM[03,05,13,14,32], SE3[03,13,14,15,16,33,34], SERIES_BELOW[03], SO3[03], Sim3[03], _B[03], _C[03], _D[03], _E[03], act[03], ad_se3[03], exp_se3[03,05,10,15], exp_so3[03,09,19,20,21,22,32], hat[03,12,19], hat_se3[03], hat_sim3[03], jac_act[03], jac_compose[03], jac_inverse[03], jl_inv_so3[03], jr_inv_se3[03], jr_inv_so3[19], jr_se3[03], jr_so3[03,19], log_se3[03,05,12], log_so3[03,05,13,19,20,21,26,32], minus[03], minus_left[03], numdiff[03,19], plus[03], plus_left[03], propagate_cov[03,13], sample_end_poses[03], vee[03]
- `lio` (13): LIO[26], LocalMap[26], Odometry[26], apply_about[26], deskew_cv[26], keep_first_per_voxel[26], kitti_vertical_correction[26], loam_curvature[26], loam_planar[26], plane_fit[26], scan_to_map_step[26], skew[26], synthetic_imu[26]
- `maps` (17): L_FREE[25,29], L_MAX[25], L_MIN[25], L_OCC[25], OccupancyMap[28], build[28], centres[28,29], chamfer[25,28], iou[25,28], octree_nodes[28], pack[28], perturb_heading[28], scan_update[28], sensor_poses[25,28,30], traverse[28], unpack[28,29,30], voxel_keys[28,30]
- `opt` (13): Kernel[14], L2[05,06,12,13,14], PoseGraph[05,15,17,32], VectorProblem[05], _cost[13], _solve[05,12,17], cauchy[05,06,12,14], geman_mcclure[05,14], hessian[05,06,13,32], huber[05,12,14], kitti_pose_graph[05,13,14,15,17,32], marginal_cov[05,06,32,33], solve[05,06,12,13,14,15,16,32,33,36]
- `place` (16): Vocabulary[15,16,17], anchor_from_loop[15], best_match[15], bow[15], l1_score[15], pr_curve[15], recall_at_full_precision[15], revisit_labels[15,16], ring_key[15], sc_distance[15], sc_distance_loop[15], sc_query[15], scan_context[15], shift_to_yaw[15], similarity_matrix[15], temporal_detector[15]
- `pose` (10): R_to_quat[29], R_to_rotvec[03,07,18,22,24,28], euler_zyx_to_R[24], inv_T[00,01,02,03,05,08,09,10,11,12,13,15,16,17,20,21,22,26,28,29,32,34,35], make_T[02,08,09,10,15,16,24,26,28,34], project_to_SO3[21,22], quat_to_R[01,31,33,35], rotation_angle[02,09,10,11,12,15,16,22,28,29,35], rotvec_to_R[00,02,04,07,16,26,28,34], transform[01,07,08,09,24,26,30]
- `preint` (7): GTSAM_PERM15[19], GTSAM_PERM9[19], Preint[19], correct[19], predict[19], preintegrate[19,20,34], residual[19,20]
- `profile` (12): KeyframeQueue[17], Profiler[17], STAGES[17], TwoThreadModel[17], busy[17], clock_step[17], fit_power[17], instrument[17], run_realtime[17], seq_gaps[17], simulate_queue[17], timer_overhead[17]
- `registration` (16): Cloud[15,24,25], METHODS[24], NDTMap[24], apply_update[24], associate[24], deskew[24,26], kitti_velo_relative[24,25,26], ndt_score[24], point_to_plane_hessian[24], point_to_plane_step[24], pose_error[15,24,26], register[15,24,25], rotvec_to_R[26], sweep_fraction[24,26], translation_information[24], voxel_downsample[15,24,25]
- `repro` (3): read_orbslam3_euroc[10,16,20,31,35,36], score[10,16,20,21,31,32,35,36], verdict[31,35]
- `robust` (12): Switchable[14], chi2[14,15], dcs[14], dcs_scale[14], gnc[14,15], gnc_weights[14], inject[14], max_clique[14], odometry_prefix[14], on_loops[14], pcm[14,15], precision_recall[14]
- `semantic` (18): CLASSES[30], K[30], SK_IDS[30], SK_TO_COURSE[30], Segmenter[30], class_accuracy[30], class_iou[30], components[30], confusion[30], fetch_semantickitti[30], fuse_counts[30], fuse_logprob[30], project[30], read_labels[30], scene_graph[30], symmetric_posterior[30], view_rank[30], voxel_oracle[30]
- `spline` (10): GRAVITY[22], blending_matrix[22], cumulative_matrix[22], fit[22], fit_so3[22], lambdas[22], log_so3_batch[22], predict_imu[22], r3_eval[22], so3_eval[22]
- `system` (9): KeyframeSLAM[17], Settings[16,17], Sim3Graph[16], correct_loop[16], covisibility[16], cull_points[16], pose_graph[16], redundant_keyframe[16], run[16]
- `twoview` (16): depth_sigma[09], derotated_parallax[09], design_matrix[09], eight_point[09], hartley_T[09], kappa[09], orb_scores[09], pnp_gauss_newton[09,15], ransac_essential[09,15], ransac_iterations[09], relative_pose[09], rh_pure_rotation[09], sampson[09], tdir_sigma[09], triangulate_linear[09], triangulate_midpoint[09]
- `vio` (22): Cam[20,21,32], GW[20], Noise[20,21,32,34], State[20,21,32], Window[34], align[20,32,34], default_cam[21], exercise_feature[20], exercise_pims[20], gravity_rotation[20,32], gyro_bias[20,32], imu_between[20,32], klt_tracks[20,21,32], null_basis[20], nullspace_project[20], obs_matrix[20], run_loose[20], run_msckf[20], run_window[20,21,32], sim_state[20,32], simulate[20,32,34], truth_records[20]
- `vo` (15): PnP[10], backproject[10,11,29], euroc_rectify[10,11,12,16,20,21,32], match[10,11,29], mono_vo[10], need_keyframe[10], orb_features[10,11,29], pnp_ransac[10,11,29], refine_pose[10,11], stereo[10,11], stereo_row_offset[10,11,20,21,32], stereo_vo[10,11], track[17], triangulate_pair[10], two_view_init[34]
