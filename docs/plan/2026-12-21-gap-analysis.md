# Gap analysis against the owner's direction of 2026-12-21

Scope: `course/` as it stands on 2026-12-21 (37 chapters, `slamkit` 36 modules, per-chapter `validate.py`,
`exercise.py`, `ledger.md`, `LEDGER.md`, `AUTHORING.md`, `../TOC.md`). Read-only audit; this file is the only output.

## 0. Method, and how far to trust the numbers

Sources read: `../TOC.md` (lines 1-182, 731-800), `AUTHORING.md` (all), `_quarto.yml` chapter list, every chapter's
heading list, the opening callout, exercises section and lab section of every chapter, sampled body prose in 10, 12,
14, 16, 17, 20, 22, 28, 30, 31, 34, 36, every `exercise.py` stub, `slamkit` module list, classes, imports and
external calls, and `LEDGER.md` headings plus about 20 full entries.

Shares are computed by scripts (kept outside the repository) and are rough:

- **V%**: share of non-blank, non-code lines of `index.qmd` that sit in sections whose heading is about checks, the
  lab, "When your numbers disagree", answerability, post hoc results, exercises or reference-library comparisons.
- **chk%**: share of prose lines that name a check, a ledger, a threshold, a pass/fail, a ruling or `results.json`
  (a stricter, line-level count; it ignores whole sections that discuss a check without the words).
- **B%**: share in sections that show `slamkit` code (first-principles build). **P%**: share in sections that
  are about running an external system (ORB-SLAM3, DPVO, KISS-ICP, ROS 2, Kalibr, [P]).
- **Exercise mix**: each numbered exercise classified by keywords as predict/reproduce, parameter change, build
  (write new code), diagnose, design.

Smoke check of the counting (known answers by hand): the exercise counter gives 6 items for ch16, 5 for ch20 and 5
for ch34, matching a hand count; ch16's mix (1 predict, 5 parameter) matches a hand reading of
`16-keyframe-slam/index.qmd:695-712`; ch20's hand reading has one diagnosis item (#5, "is the gap the coupling or the
front end?") that the script files as parameter change, so diagnosis is undercounted by about one item in some
chapters. The opening-callout lengths were checked by reading ch12 (`index.qmd:8-24`) and ch14 (`8-20`). V% treats
"Predict before you run" sections as teaching even when they hold mostly result tables, so it understates the
results-reporting share. Treat every percentage as ±5 points.

## 1. Headline findings

1. The course teaches estimation science well and honestly. Gauge, consistency, observability, linearisation,
   data association, degeneracy, calibration/time and generalisation all have measured, first-principles treatment
   (section 2). This is the course's strength and should be kept.
2. It does not teach a reader to build a SLAM *system*. The integrated systems (M1 VO, M2 keyframe SLAM, the VIO
   front end) run on OpenCV for the very components chapters 08-09 teach from first principles (`slamkit/vo.py:26`
   `cv2.ORB_create`, `:38` `BFMatcher`, `:80,95` `calcOpticalFlowPyrLK`, `:143` `solvePnPRansac`, `:283`
   `findEssentialMat`; `slamkit/vio.py:970-998` `goodFeaturesToTrack`, LK, `findFundamentalMat`). Every subsystem is
   a separate silo with its own state type and its own solver. No sensor interface, no timestamps in the M2 system
   (`slamkit/system.py:202` `step(self, imL, imR, k=None)`), no transform tree, no map lifecycle beyond culling, no
   persistence, no real concurrency (cut, `17-real-time/index.qmd:485-492`), no C++ at all.
3. The validation apparatus is the loudest voice in the book. 36 of 37 chapters open with a check-status callout of
   7-24 lines before the learning goals; 14-35 % of prose sits in validation-facing sections; `validate.py` totals
   23,708 lines against 10,901 lines of `slamkit` and 2,730 of `exercise.py`. `AUTHORING.md` spends 66 lines on the
   lab (`134-200`) and 21 on teaching (`93-114`), and defines a chapter's success as the reader's code giving "the
   numbers the book gives" (`AUTHORING.md:9`).
4. Exercises are mostly reproduction. Of 213 numbered exercises, about 105 (49 %) are predict-then-run or reproduce,
   80 (38 %) change a parameter and rerun, 19 (9 %) ask for new code, 6 (3 %) ask for a diagnosis, 3 (1 %) for an
   experiment design. Every `exercise.py` asks the reader to fill 1-4 functions from a named equation with a hint and
   compares their numbers with `results.json` (`chapters/_common.py:81-93`). That is reproduction by construction.
5. The ledgers hold the best engineering teaching in the course (SO(3) drift doubling per frame, a cost that rewards
   pushing points behind the camera, zero-order-hold half-sample delay masquerading as time offset, re-association
   inflating ICP covariance, ground truth for the wrong body point). Most of these already appear in the text, but as
   the story of a named check failing (`K5`, `P6`, `C1`), not as general lessons with the check stripped away.
6. Mapping stops at occupancy. TSDF, surfels, meshing, ESDF and large-scale submapping are absent; the octree is
   costed with Hornung's formulas, not built (`28-maps-for-purpose/index.qmd:88-95`), and dense surfaces are deferred
   to a companion course (`28:596-600`).

## 2. Per-chapter table

Columns: what a reader can build after the chapter (from scratch, in their own code); first-principles vs package
(what is built in `slamkit`, what is only run or used as a reference); V% / chk% (section 0); exercises as
n: predict-reproduce / parameter / build / diagnose / design, and the number of `exercise.py` stubs; missing depth.

| Ch | Reader can build | First principles vs package | V% / chk% | Exercises (stubs) | Missing depth (evidence) |
|---|---|---|---|---|---|
| 00 | dead-reckoned path and its drift law | all own | 27 / 4 | 7: 3/4/0/0/0 (2) | no formulation exercise: state, measurements as constraints, unknowns; "The parts of a system" is a 13-line table of chapters (`00:208-221`), not an architecture |
| 01 | SE(3) algebra, KITTI/EuRoC readers, frame chains | all own | 14 / 7 | 7: 6/0/1/0/0 (3) | frames chained by hand (`01:168-251`); no transform-tree object, no time-indexed lookup/interpolation. `01:399-485` "Four mistakes, made on purpose" is the best debugging exercise in the book; `01:391-398` is check-meta in the same section |
| 02 | ATE/RPE, Umeyama, time pairing, KITTI metric | own; devkit C++ as reference | 20 / 7 | 7: 3/4/0/0/0 (2) | adequate; exercises never ask to design a scoring protocol for a new sensor setup |
| 03 | SO(3)/SE(3)/Sim(3) exp/log, Jacobians, tangent Gaussians | own; GTSAM as reference | 20 / 13 | 6: 3/1/1/0/1 (3) | no exercise to derive and test the Jacobian of a new factor; 13 % check-term lines, "The reference that was wrong" (`03:400`) frames a GTSAM fact as a check story |
| 04 | KF, EKF, UKF, PF, ESKF attitude filter, NEES/NIS | own | 15 / 8 | 6: 5/1/0/0/0 (3) | mis-specified noise only as two tunings (`04:421-447`); no exercise where the reader must find which noise is wrong |
| 05 | GN/LM on manifolds, gauge, covariance, robust kernels | own; GTSAM second opinion (`05:545-575`) | 26 / 7 | 6: 3/3/0/0/0 (1) | stub is only `huber_weight`; the solver is never written by the reader in `exercise.py`. 55 lines of GTSAM-disagreement narrative (`05:545-575`, `678-725`) |
| 06 | EKF-SLAM, FastSLAM, NN/JCBB association | own | 19 / 10 | 6: 3/1/2/0/0 (2) | strongest science chapter. Missing: landmark initialisation/deletion policy as a design choice; map management is where X2's duplicates came from (`06:656-693`) |
| 07 | pinhole, radtan, equidistant, Zhang calibration, stereo depth | own; OpenCV reference | 16 / 5 | 6: 2/3/1/0/0 (4) | RGB-D is 20 lines (`07:610-629`); no depth-sensor noise model built |
| 08 | Harris/Shi-Tomasi, FAST, orientation, KLT, ratio test | own, but rBRIEF is "explained" (`08:22`, `242-256`) and computed by OpenCV in the system | 27 / 9 | 6: 4/2/0/0/0 (1) | descriptor not implemented; stub is only `ratio_test` |
| 09 | 8-point, RANSAC, E decomposition, triangulation, H, PnP | own; five-point "through OpenCV" (`09:231-262`) | 28 / 11 | 6: 2/3/0/0/1 (1) | five-point not built; the reader's RANSAC is not what the VO uses (`vo.py:283`) |
| 10 | stereo/mono VO with local map and keyframes | system runs on OpenCV ORB, BF matcher, LK, `findEssentialMat`, `solvePnPRansac` (`vo.py:26-143,283`); ORB-SLAM3 run as reference | **35** / 9 | 6: 3/3/0/0/0 (2) | the chapter-08/09 components are never integrated; data structures (frame, map point, keyframe) not discussed as design; lab section 150 lines (`10:510-660`), check table `10:614-642` |
| 11 | IC/FA Lucas-Kanade as GN, pyramids, SE(3) direct alignment | own | 25 / 7 | 6: 3/3/0/0/0 (2) | the SVO implementation diverged, cause not found, and was cut (`11:17-18`, `LEDGER.md:822-842`): the best open debugging case in the course is invisible to the reader |
| 12 | BA residuals/Jacobians, Schur, gauge, local BA in VO | own; GTSAM on BAL | 22 / 10 | 5: 3/1/1/0/0 (2) | opening callout 17 lines on K2-K5 retirements (`12:8-24`); no block-sparse storage or memory layout, the natural place for C++ |
| 13 | pose graphs, g2o I/O, elimination order, fill-in, marginalisation | own up to elimination; iSAM2 and fixed-lag only via GTSAM (`13/validate.py:556,685`) | 18 / 7 | 6: 3/2/1/0/0 (2) | incremental smoothing is explained (`13:484-530`) and run, never built |
| 14 | M-estimators, SC, DCS, GNC, PCM | own | **32** / 7 | 6: 4/2/0/0/0 (2) | two near-identical break-point tables, one post hoc (`14:430-556`); callout 13 lines of check rulings (`14:8-20`); no design of where rejection sits in a pipeline |
| 15 | BoW vocabulary, temporal consistency, Scan Context, verification, relocalisation, pose-level session merge | own (NetVLAD [P]) | 24 / **16** | 6: 3/3/0/0/0 (3) | multi-session is on synthetic pose odometry only (`15:521-530`), no map save/load/merge of real map data; highest check-term share in the book |
| 16 | keyframe SLAM M2: covisibility, culling, loop correction, Sim(3) | own back end on OpenCV front end; ORB-SLAM3 reference | 20 / 8 | 6: 1/5/0/0/0 (2) | three loops "run one after the other" (`16:52-103`); no state ownership, no threads, no recovery state machine; 5 of 6 exercises are parameter changes |
| 17 | profiler, queue model, virtual-time two-thread model, nnz budget | own; ROS 2 text only (`17:577-624`) | 16 / 6 | 6: 1/4/1/0/0 (2) | real threads were built and cut (`17:485-492`, `LEDGER.md:1403`); no C++, no memory/lock design. The chapter titled real time contains no concurrent program |
| 18 | noise densities, Allan deviation, static biases, strapdown | own; GTSAM reference | 22 / 10 | 5: 5/0/0/0/0 (1) | all exercises predict/reproduce |
| 19 | preintegration, covariance, bias correction, IMU residual | own; GTSAM reference | 25 / 6 | 6: 2/2/2/0/0 (2) | good; sign error in the paper (`19:528`) is real teaching |
| 20 | VI init, sliding window with marginalisation, MSCKF, FEJ, observability | own (`vio.py`, 1,027 lines, own solver) | 24 / 13 | 5: 2/3/0/0/0 (1) | window and MSCKF are not built on the BA/graph core of 12-13; dev defects D1-D4 (`LEDGER.md:1510-1532`) are in "disagree" (`20:557-565`) but not as a design lesson on marginalisation policy |
| 21 | time offset as a state, extrinsic observability | own; Kalibr [P] | 19 / 10 | 5: 3/1/1/0/0 (1) | good; the zero-order-hold finding should lead the chapter, not sit in a callout |
| 22 | SO(3)×R³ B-splines, derivatives, spline fit to IMU | own | **32** / 8 | 6: 4/1/0/1/0 (2) | three failed checks on Vicon colouring dominate (`22:8-17`, `548-598`); GP trajectories 30 lines (`22:468-498`) |
| 23 | diff-drive and leg odometry, GNSS factors, gauge removal | GNSS graph solved by GTSAM inside the library (`slamkit/fusion.py:9`, `:82-110`) | 26 / 5 | 7: 2/3/2/0/0 (1) | GNSS fusion is not on the reader's own graph code; no real wheel or leg data |
| 24 | P2P/P2Pl/NDT ICP, basin, degeneracy, de-skew | own; scipy KD-tree | 21 / 6 | 7: 5/1/1/0/0 (2) | good degeneracy treatment (`24:392-471`) |
| 25 | 2D occupancy grid, correlative matching, pose graph | own; Open3D reference | 15 / 8 | 6: 3/3/0/0/0 (2) | fine as is |
| 26 | de-skew, scan-to-map, LOAM features, LIO with IEKF | own (numba hot loop); KISS-ICP reference | 20 / 9 | 6: 2/2/1/1/0 (2) | numba is the only acceleration in the library; the map is a voxel list in a KD-tree rebuilt per scan, no incremental map structure (ikd-tree, hashed voxels) |
| 27 | Doppler ego-velocity, event representations | own on synthetic | 25 / 7 | 6: 3/3/0/0/0 (1) | reading tier with a lab; little a later chapter uses |
| 28 | voxel occupancy from beams, map from trajectory, IoU/chamfer | own; octree costed by formula (`28:88-95`) | 18 / 6 | 5: 3/1/0/1/0 (2) | no TSDF, surfels, mesh, ESDF; map is not deformed on loop closure (`28:589-593`); dense surfaces deferred (`28:596-600`) |
| 29 | motion-consistency test, masks, change detection between visits | own; ORB-SLAM3 with masks | 25 / 9 | 6: 2/4/0/0/0 (1) | lifelong map management (versioning, forgetting) is one section (`29:396-456`) |
| 30 | semantic voxel fusion of network labels | network from torchvision; fusion own | 16 / 4 | 5: 3/2/0/0/0 (2) | reading chapter; the build is label counting |
| 31 | backprop through GN (implicit gradient) | DPVO run (`31:323-520`), stack porting (`31:338-422`) | 18 / 9, P 25 | 6: 2/2/0/1/1 (1) | ~180 lines on getting DPVO to run on torch 2.12; differentiable GN is the only built piece |
| 32 | NEES power analysis, marginal recovery, inflate/tune/fix | own; GTSAM reference | 20 / 7 | 6: 2/1/2/1/0 (2) | good; mis-specified noise treated (`32:271-348`) |
| 33 | chordal init, SDP relaxation, certificate, staircase | own | 20 / 8 | 6: 3/3/0/0/0 (1) | good; deep and first-principles |
| 34 | fault injection and signature-based diagnosis | own | 17 / 11 | 5: 2/1/1/1/0 (1) | faults are injected into inputs (`34:62-80`), never into code; no implementation-defect class |
| 35 | reproduction protocol, scoring as the paper did | ORB-SLAM3 build and runs | 26 / 9, P 22 | 5: 2/2/1/0/0 (—) | the Eigen alignment ABI crash (`35:110-125`) is the course's only production-C++ lesson and is presented as an obstacle |
| 36 | exam | task 2 builds a solver; task 3 allows course code (`36:111`) | 19 / 9 | — | task 3 measures running, not building; no integration or debugging-of-code task |

Reading across the table:

- First-principles share is high in estimation and geometry (03-09, 11-14, 18-22, 24-26, 32-33) and low exactly at
  integration (10, 16, 20 front end, 23 fusion, 13 incremental).
- No chapter's exercise list has more than two build items; 18 chapters have none.

## 3. Coverage against the owner's topic list

Status: **covered** (built and measured), **thin** (a section or less, or built on toy data), **library-only**
(run through GTSAM/OpenCV/etc., not built), **absent**.

### Problem formulation and modelling

| Topic | Status | Where |
|---|---|---|
| formulate a SLAM problem | thin | 00 dead reckoning, 05 MAP to least squares (`05:46-74`), 13 factor-graph picture (`13:45-79`); never an exercise "here is a robot and sensors, formulate it" |
| physical observation to constraint | covered per sensor | 07, 09, 19, 21, 23, 24, 27; no generic "design a new factor" workflow (residual, Jacobian, noise, observability check) taught once and reused |
| state representation choices | thin | SE(3) vs Sim(3) (`16:327-364`), discrete vs spline (22), error state (`04:347`). **Absent**: landmark parametrisation (XYZ vs inverse depth vs anchored); "inverse depth" appears only in 31 |
| estimator choice | covered | filter vs smoother vs MSCKF (04, 06, 13, 20) |

### Software architecture

| Topic | Status | Where |
|---|---|---|
| sensor interfaces | absent | `slamkit/datasets.py` has per-dataset readers; no sensor/measurement abstraction |
| timestamps in the system | thin | data-level in 02, 21, 22; M2 is frame-indexed (`system.py:202`); ROS header text only (`17:584-590`) |
| transform trees | thin | by hand (01), REP 105 text (`17:599`) |
| state ownership | absent | `system.KeyframeSLAM` owns everything in one object |
| map lifecycle (create, cull, merge, persist, rebuild) | thin | culling (`16:152-191`), pose-level merge (`15:521`); no persistence, no rebuild after loop closure (`28:589`) |
| async processing, threading | modelled only | virtual-time model (`17:416-492`); real threads cut |
| memory | thin | nnz formula (`17:543-576`), octree formula (28) |
| optimisation scheduling | thin / library-only | local BA window (12, 16), iSAM2 via GTSAM (13) |
| configuration | thin | `system.Settings` NamedTuple (`system.py:20-42`) is a good pattern, used once |
| failure recovery | thin | relocalisation (`15:472-520`, `16:566-605`); no recovery state machine |
| reproducibility | over-covered for the course's process, under-taught as system design (deterministic replay, logging for post-mortem) |
| C++ / production efficiency | absent | no C++ in the repository except `tools/kitti_devkit/driver.cpp` and a compat shim (`chapters/31-learned-slam/compat/dispatch_compat.h`); `TOC.md:774` restricts C++ to reading others' source |

### Deeper science

| Topic | Status | Where |
|---|---|---|
| observability | covered | `20:357-425`, `21:269-292`, rank test `fusion.nullity` |
| gauge | covered | `05:476`, `12:385-510`, `13:208`, `23:317-369` |
| degeneracy | covered | `24:392-471`, `26` |
| consistency | covered | `04:474-614`, `06:354-444`, 32 |
| mis-specified noise | covered | `32:271-348`, `24` re-association |
| linearisation | covered | `04:533`, FEJ (20), `33` |
| data association | covered | 06, 15, 24 |
| dynamics | covered | 29 |
| calibration and time | covered | 07, 21 |
| long-term maps | thin | `29:396-456`, 15 sessions on poses |
| generalisation | thin | `31:522-572` (one sequence) |
| distinguishing defect / maths limit / invalid assumption / dataset limit / genuine failure | implicit | the distinction is made, entry by entry, in the ledgers and owner rulings (`AUTHORING.md:144-158`); never taught as a taxonomy with a decision procedure |

### Mapping and recovery

| Topic | Status | Where |
|---|---|---|
| occupancy | covered | 25 (2D), 28 (3D voxels) |
| octrees | thin | node counting and formula (`slamkit/maps.py:148`, `28:88-95`), no octree structure or query |
| voxels, hashing | thin | packed-key sparse map (`maps.py:21-37`); no hashed blocks |
| TSDF | absent | named, costed (`28:97-100`), deferred |
| surfels | absent | one table row (`28:49`) |
| meshing | absent | |
| ESDF / planning maps | absent | |
| large-scale (submaps, map deformation on loop closure) | absent | named as the first breaking assumption (`28:589-593`) |
| relocalisation | covered | 15, 16 |
| recovery after loss, map merge | thin | ch16 A4 joins a second map via the essential graph (`LEDGER.md:1317-1334`), not a designed merge |

## 4. Ledger findings that should become teaching material

Each is general: it would recur in any reader's own system. Most appear in the text already, but framed as "check X
failed because"; the proposal is to state the lesson first, in the body where the method is taught, with the check
IDs moved to the lab record (section 5).

| Ch | Finding (ledger) | General lesson | Where it should live |
|---|---|---|---|
| 26 | rotation left SO(3); with `inv_T` as transpose the deviation grows 2.41 times every frame under constant-velocity prediction (`LEDGER.md:1997-2050`; text `26:275-318`) | manifold invariants decay silently; any chained composition must re-project; a "tiny numeric difference" that decides runs is an exponential | 03 (exp/log and projection to SO(3)), as a worked counterexample with the recurrence $e_k \approx 2e_{k-1} + e_{k-2}$ |
| 20 | a residual zeroed for points behind the camera let the optimiser lower the cost by pushing points behind (`LEDGER.md:1517-1520`, `20:241-242`) | a cost that rewards discarding data is a defect class; gates must penalise, not zero | 05 robust kernels / 12 BA |
| 20 | FEJ MSCKF diverged at 19 s: covariance asymmetry grew from 1e-16 (`LEDGER.md:1512-1515`) | symmetrise covariances; monitor invariants (symmetry, PSD) as health signals | 04 Joseph form section (`04:199-240`) |
| 20 | marginalisation policies that dropped the gauge prior or starved the window (`LEDGER.md:1522-1529`) | marginalisation policy is a design decision with failure modes, not an implementation detail | 13 marginalisation (`13:433-483`) and 20 |
| 21 | zero-order-hold integration delays rotation by half a sample, and the estimator reports it as a 2.5 ms time offset (`LEDGER.md:1599-1610`) | discretisation conventions masquerade as physical parameters; an estimated parameter absorbs unmodelled effects | 18 strapdown and 21, opening the chapter |
| 21 | 10 ms offset damaged the window 2x more than the lag predicted (`LEDGER.md:1612-1625`) | inconsistent factors fight inside a smoother; first-order "lag only" predictions miss it | 21 |
| 24 | ICP covariance predicted from the GN Hessian is 2x too small; fixed associations give 0.98, re-association 2.13 (`LEDGER.md:1810-1837`) | association is part of the estimator; Hessian covariances ignore it | 24 and 32 (causes of inconsistency) |
| 24 | NDT's minimum is displaced from the truth on exact data (`LEDGER.md:1813-1817`) | a cost surrogate has its own bias; check the gradient at the truth | 24 |
| 18 | "static" windows were turning up to 0.83 deg (`LEDGER.md:1455-1475`) | check the premise on the data; "stationary" is a measurement, not an assumption | 18 bias section |
| 31 | DPVO's ground truth is the camera's, EuRoC's is the IMU body's; the 66 mm lever arm was the whole disagreement (`LEDGER.md:2339-2359`) | which body point a trajectory follows is part of the metric | 02 (scoring), with the 31 case as example |
| 05/13 | GTSAM 4.2's `BetweenFactorPose3` omits $J_r^{-1}(r)$; it stalls where the exact gradient is not zero (`LEDGER.md:253-265`) | reference libraries approximate; know which Jacobian you linearise with and what it costs at large residuals | 05, as a design choice (exact vs approximate Jacobian), not as a check story |
| 06 | NN and JCBB in the loop leave 14 duplicate landmarks per run; the metric missed them (`LEDGER.md:445-457`, `06:656-693`) | association errors corrupt maps by duplication more than by wrong merges; map-level metrics must count them | 06 and 15 |
| 16 | essential-graph result differs by 30 m between thetas because the 20-iteration cap stops a sparse graph before a 120 m correction propagates (`LEDGER.md:1317-1334`) | iteration caps interact with graph sparsity and initialisation; propagation of a correction is a scheduling problem | 16 and 13 |
| 17 | dropped frames break the constant-velocity prediction and trigger relocalisation (`LEDGER.md:1413-1428`) | real-time drops are not bookkeeping; they change the estimator's inputs | 17, as the motivating failure for a real concurrent build |
| 17 | 271 ms vs 102 ms per frame from BLAS threading under load (`LEDGER.md:1429-1436`) | thread oversubscription; measure on an idle machine or count operations | 17 profiling |
| 11 | SVO three-step tracker diverged from frame 1034; four tests did not find the cause; cut (`LEDGER.md:822-842`) | an honest open failure; ideal as a guided investigation exercise | 11, restored as a debugging case with the reader's task |
| 10 | `F` built as $K^{-1}EK^{-\top}$ made $R_H = 1$ on every pair (`10:488-493`) | a score pinned at its bound means an upstream defect | 09, as a planted-bug exercise |
| 35 | ORB-SLAM3 compiled as C++14 against a C++17 Pangolin aborts with "double free" through Eigen's aligned allocation (`35:110-125`) | ABI and alignment in C++ SLAM stacks | the proposed C++ chapter (change 4) |
| 14 | switchable constraints have a flat, many-minimum cost on M3500 even with no false closures (`LEDGER.md:1163-1181`) | robust formulations change the optimum, not only the outlier handling | 14 body |

The other large class of ledger entries, about 90 of the 118 failed checks by `AUTHORING.md:161-162`'s own triage,
records checks that could not have passed as written. Those teach experiment design (answerability, comparing like
with like, measuring the reference's error first) and belong in one place, chapter 02 or 34, as a method, not
repeated in every chapter's opening callout.

## 5. Where validation crowds out teaching, and how to move it

Examples:

- Opening callouts before the learning goals in 36 of 37 chapters, 7-24 lines: `12:8-24` (K2-K5 retirements),
  `14:8-20` (P1/P1b/P2/P3 rulings), `15:8-23`, `13:8-18`, `29:8-24`, `22:8-17`. The first thing a reader learns
  about bundle adjustment is that four checks were retired by the owner on 20 December 2026.
- Check tables and lab sections: `10:510-660` (150 lines, table `614-642`), `09:736-832`, `26:698-800`,
  `14:606-680`.
- Post hoc duplicate results: `14:448-555` "Distance from the method's own answer (post hoc)" repeats the previous
  table against a second reference.
- "When your numbers disagree" sections mix reader-relevant diagnosis with course-process meta: `10:468-476` "A
  check fails in the smoke run and passes in the full run", `01:391-398` "Close, but outside the bound, from very few
  samples", `10:452-466` the devkit's `%f` rounding. These teach how the course's harness behaves, not SLAM.
- Text sentences that narrate rulings: "On 20 December 2026 the course owner retired..." appears in callouts of 12,
  13, 14, 22 and others.
- Scale of the apparatus: `validate.py` 23,708 lines (2.2× `slamkit`), `ledger.md` 3,896 lines, plus 10 `*_cause.py`
  / `diag_*.py` scripts inside chapter folders.

Proposal (keeps every number reproducible, removes it from the reading path):

1. **Lab record appendix.** One generated page per chapter, `appendix/lab-NN.qmd`, built by
   `tools/collect_results.py` from `results.json`, `decisions.json` and `ledger.md`: the check table, outcomes,
   rulings, ledger entries. The chapter keeps one line at the end: "Lab: N checks, M open; record in @sec-lab-NN".
2. **Delete the opening status callouts.** The `chNN.status` variable moves into the appendix and the site's chapter
   badge (a Coursebook UI issue, per the "UI lives in Coursebook" rule; not a course edit).
3. **Rewrite "When your numbers disagree" as "Debugging this component".** Keep symptom → separating test → cause →
   fix, drop check IDs, dates, rulings and harness-meta items; add the general lessons of section 4.
4. **Keep `validate.py` as is**, but move the `*_cause.py`/`diag_*.py` scripts to `chapters/NN/lab/`. CI
   (`tools/check_all.sh`) still runs everything.
5. **Change `AUTHORING.md:6-22`**: success is "the reader can build, extend and diagnose X", with the lab's agreement
   as the instructor's evidence, not the reader's goal.

Size: tooling about one day; per chapter about 1-2 h of mechanical edits plus the rewrite of the debugging section.

## 6. Architecture: is `slamkit` a system a reader could extend?

**No, it is a well-tested collection of chapter modules.** Evidence:

- 36 modules, 10,901 lines, 37 test files (4,015 lines) checked against independent answers. The modules are small,
  documented with equation tags and readable. That part is good.
- No shared core types. Each subsystem defines its own state: `ba.State` (`ba.py:24`), `vio.State` (`vio.py:43`),
  `lio` state vectors with its own boxplus (`lio.py:319`), `system.KeyframeSLAM` owning keyframes, points and
  descriptors in parallel arrays.
- Duplicated primitives: two `PoseGraph` classes (`opt.py:199`, `graph.py:138`), two `LocalMap` (`vo.py:204`,
  `lio.py:69`), `hat` in `pose.py:12` and `lie.py:27`, three `project` functions (`camera.py:44`, `vio.py:119`,
  `semantic.py:109`).
- Three solvers: `opt.solve` (`opt.py:82`), `ba.solve` (`ba.py:195`, "step for step" a copy with Schur), and
  `vio.Window`'s own Gauss-Newton with marginalisation (`vio.py:350`); plus GTSAM inside the library for GNSS fusion
  (`fusion.py:9`). There is an implicit `residual/jacobian/retract` protocol shared by `opt`, `graph`, `robust`,
  `certify` (`graph.py:138-141` docstring), which is the seed of a real core but is not stated or used by 12, 20, 23.
- Systems that exist (M1 `vo`, M2 `system`, M3 `vio`, M4 `lio`) do not share a front end, a map, a clock or a
  back end; M2 cannot take an IMU and M3 cannot close a loop.
- No timestamps in M2 (`system.py:202`), no transform buffer, no sensor abstraction, no persistence (only cache
  pickles in `faults.py:46-58`), one thread in the library (`profile.py:289`, a replay producer).
- **C++: none.** Acceleration is numba in one module (`lio.py`). `TOC.md:774` decided Python only.

What a reader needs to build a real-time system, and does not get:

1. A measurement type with sensor id and timestamp, ring buffers per sensor, and a synchroniser (camera-IMU,
   LiDAR-IMU) with the time-offset model of ch21 inside it.
2. A transform buffer: static extrinsics plus time-indexed poses with interpolation (REP 105 `map/odom/base_link`,
   `17:603-612`, as code).
3. A map with explicit ownership: who writes (mapping), who reads (tracking), how reads see a consistent snapshot
   (copy-on-write keyframe set, or versioned map with a reader lock), and lifecycle operations: insert, cull, merge,
   re-anchor after loop closure, save, load.
4. A front-end/back-end split with real threads, bounded queues and back-pressure (17 has the model; it needs the
   code), and a scheduler for local BA, loop closing and global optimisation.
5. Compiled hot paths with measured memory layout: Hamming matching, point-to-plane normal equations, Schur
   complement accumulation, voxel hashing. That is where C++ teaches efficiency, memory, concurrency without a GIL,
   and real-time determinism.
6. A tracking state machine (initialising, tracking, lost, relocalising, new map, merged) with logging that a
   post-mortem can read (34's signatures are a good start).
7. Configuration loaded from files with the provenance `system.Settings` already documents, and deterministic
   replay from a recorded log for debugging races.

## 7. Prioritised changes

Ordered by value to the owner's goal per unit of work. Sizes: S < 1 day, M 2-5 days, L > 1 week of authoring and
lab work.

1. **Move validation out of the reading path** (section 5). Evidence: callouts in 36/37 chapters, V% 14-35,
   `AUTHORING.md:9`. All chapters. Size M (tooling S, edits M). Do first: it frees room for everything below.
2. **Rewrite exercises toward build / diagnose / design.** Per chapter, replace at least three of the 5-7
   predict/parameter items with: one planted-bug diagnosis drawn from a real ledger defect (section 4; generalise
   the ch01 pattern at `01:399-485`), one modification that needs new code, one experiment the reader designs with
   an answerability calculation. Replace `exercise.py`'s "fill the equation, match the book" with "your component
   plugged into the system; here is a broken variant, find the defect". Evidence: 49 % reproduce, 38 % parameter,
   3 % diagnose, 1 % design; `_common.py:81-93`. Size L across the book; start with 05, 09, 12, 13, 16, 20, 24, 26.
3. **Integrate the reader's own front end** (deepen 08-10, 16). Implement rBRIEF (08), five-point or a stated
   substitute (09), and make `vo`/`system` run on `features` + `twoview` with an OpenCV switch; measure what the
   library parts buy in accuracy and time. Evidence: `vo.py:26-143,283`, `vio.py:970-998`, `08:22`, `09:231`.
   Size M.
4. **SLAM software architecture, built** (restructure 16-17; prefer deepening 17 over a new chapter). Build a small
   core: measurement/clock/TF buffer, map with ownership and lifecycle, tracking state machine, config file, record
   and replay; refactor M2 onto it; replace the virtual-time model with real tracking and mapping threads and test
   them with deterministic replay plus a race-detection exercise. Keep the queue model as the prediction the real
   threads are checked against. Evidence: section 6; `17:485-492`. Size L.
5. **C++ where it teaches production** (new chapter after 17, or a C++ track inside 12, 17, 26). Port three hot
   paths (Hamming matcher, point-to-plane normal equations, Schur accumulation) to C++ with Eigen and pybind11;
   measure cache behaviour, allocation, alignment (with the ORB-SLAM3 Eigen ABI crash of `35:110-125` as the
   motivating failure), real concurrency, and whether M2 meets KITTI's 100 ms period. Evidence: no C++;
   `TOC.md:774`; ch17's own budget analysis (`17:45-73`). Size L.
6. **One solver core** (deepen 05, 12, 13, 20, 23). State the `residual/jacobian/retract` protocol, merge the two
   `PoseGraph`s, make BA's Schur and the VIO window's marginalisation operate on the same factor-graph core, and solve
   ch23's GNSS graph with it instead of GTSAM (GTSAM stays as a check). Teaches architecture through the reader's own
   code. Evidence: section 6. Size M.
7. **Debugging and failure taxonomy** (restructure 34). Add implementation defects to 34's input faults: a
   catalogue built from section 4, organised by the five classes the owner named (implementation defect, maths
   limit, invalid experimental assumption, dataset limit, genuine algorithmic failure), each with a real case, the
   separating test and a decision procedure. Restore ch11's SVO divergence as an open investigation for the reader.
   Evidence: `34:62-80` injects only input faults; `LEDGER.md:822-842`. Size M.
8. **Dense mapping and reconstruction** (deepen 28; split into 28a/28b if it exceeds one chapter). Build TSDF
   integration and marching cubes, a real octree with coarse queries, hashed voxel blocks, surfels as an option, and
   an ESDF for one planning query; re-anchor map blocks to keyframes so a loop closure deforms the map (the
   assumption `28:589-593` says breaks first). Evidence: section 3, mapping. Size L.
9. **Large-scale and long-term maps** (deepen 15, 29). Map save/load, real multi-session merge on keyframe maps (not
   synthetic poses, `15:521-530`), submaps, memory bounds, forgetting. Size M.
10. **Incremental smoothing built, not run** (deepen 13). Write a minimal incremental solver (incremental Cholesky or
    QR with a relinearisation threshold, or a Bayes tree on chain-plus-loops) and keep GTSAM's iSAM2 as the check.
    Evidence: `13/validate.py:556,685`. Size M.
11. **Formulation and representation as a skill** (deepen 00, 05, 12). A worked "formulate this robot" problem in 00;
    a reusable "design a new factor" procedure (residual, Jacobian by perturbation, noise, observability by rank
    test) in 05, exercised in 19, 21, 23, 24; landmark parametrisation (XYZ vs inverse depth vs anchored) in 12 with
    a measured comparison on low-parallax points. Evidence: section 3; inverse depth absent. Size M.
12. **Turn the ledger findings into body text** (section 4). Each lesson leads its section, with the measured
    example; check IDs go to the appendix. Size S per finding, about 18 findings.
13. **Rebalance `AUTHORING.md`**: success criterion (`:9`), a "Building" section as long as the lab section,
    exercise rules (build/diagnose/design quotas), C++ allowed where it teaches production. Size S.
14. **Exam**: task 3 accepts course code (`36:111`); add a task that requires integrating a new sensor or factor into
    the reader's system, and one that requires finding a planted implementation defect from logs and code. Size M.
15. **Cut or shrink**: 31's stack-porting narrative (`31:338-422`) to one paragraph plus the reproduction verdict;
    35's ORB-SLAM3 build saga to the Eigen ABI lesson (moved to change 5); 14's post hoc duplicate table
    (`14:448-555`) to the appendix; demote 27 and 30 to short reading chapters without labs unless a later chapter
    uses them (`TOC.md:36-37` rule: "a chapter nothing later uses is cut"). Size S.

## 8. Weaknesses of this audit

- Shares are keyword- and heading-based (section 0); they rank chapters reliably but the absolute values are ±5
  points, and a section that teaches through a check's result is counted as validation.
- I did not run any chapter, `validate.py`, test or render. Claims about what code does rest on reading signatures,
  imports and docstrings.
- Body prose was sampled in 12 chapters; "missing depth" for the others rests on headings, callouts, exercises and
  the `slamkit` module.
- I did not read the companion 3D-reconstruction course; change 8 may duplicate it. Whether dense mapping belongs
  here or there is the owner's call.
- The effort sizes are guesses, not measured from past chapter costs.
