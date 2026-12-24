# Project record

The one place that says what the project is for, where it stands and what is left. Update it in the commit that changes
the state. Evidence lives in `LEDGER.md`, the chapter ledgers and `results.json`; this file only points to it.

## Objective

A reader with graduate mathematics and an empty directory ends able to build, test and debug a SLAM system on real
data. Success is what the reader can do alone, not the number of chapters, checks or citations.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-12-20 | A failed check keeps its FAIL; a replacement is registered before it runs | `AUTHORING.md`, "Before writing a check" |
| 2026-12-21 | `slamkit` 2 is built in phases on one factor protocol and one solver | `2026-12-21-slamkit2-design.md` |
| 2026-12-21 | No GPU backend (replaced on 2026-12-24) | profiling: the hot spots are Python overhead on 3x3 to 6x6 blocks |
| 2026-12-24 | CUDA kernels for whole jobs, off by default, and a chapter on them (37) | owner's instruction; the bar and the measurements are in `2026-12-24-native-kernels.md` |
| 2026-12-22 | A citation is accepted when `tools/check_citations.py` finds its quote on the page it names | "the passage was read" was a rule nobody could test |
| 2026-12-22 | Phase 2 rows 2.2 and 2.4 are findings about GTSAM; their FAILs stay on record | owner's ruling; cause tests in `2026-12-22-phase2-log.md` |
| 2026-12-23 | No new estimators, sensors or map types in slamkit until the deciding experiment; the count of replayable faults is done: at most 7 fit the visual-inertial budget, 30 are needed, so the experiment cannot run as planned; `plan.md` proposes a new aim, which the owner told to go on with on 2026-12-24 (its outside review is still to come) | owner's decision; `2026-12-23-slamkit-vision.md`, `2026-12-23-replayable-faults.md`, `plan.md` |
| 2026-12-24 | The inner loops move to C++ with Python as the layer above; NumPy stays the reference, the fallback and the source of every published number | owner's instruction; rules and measurements in `2026-12-24-native-kernels.md` |
| 2026-12-22 | UI changes are issues in Armanasq/coursebook, not edits here | owner's rule |

## State

| Work | State | Evidence or plan |
|---|---|---|
| 38 chapters | written; pushed on 2026-12-24 up to `2ebcb82` | `git log origin/main..` |
| `slamkit` phases 0 and 1 | done | design doc C.5, C.6 rows 0.1 to 1.3 |
| `slamkit` phase 2 (factors, solver, gauge report) | merged: 2.1 and 2.3 pass; 2.2 and 2.4 fail as registered and are findings about GTSAM (owner's ruling, 2026-12-22); 2.5 and 2.6 not started; v1 solvers stay the default | `2026-12-22-phase2-log.md` |
| ch16 and ch17 full runs after the descriptor change | done 2026-12-22; ch17 timings to repeat on an idle machine | `chapters/16-keyframe-slam/ledger.md` |
| Citations and review, all chapters | done 2026-12-22, defects below | `review/` |
| Restructuring for teaching | after the reviews | `2026-12-21-gap-analysis.md` and `review/` |

## Known defects

- Descriptor overwrite during tracking, fixed in `system.py`, still in `vo.py`, `ba.py` and `dynamic.py`
- Chapter 25, C6r: NEES is 18.8 in frames 2300 to 3499 and 1.97 outside; cause unknown
- Timings to repeat on an idle machine: `m2_baseline` only; ch05, 06, 12, 13, 17, 19 and 34 were repeated on 2026-12-23 at load 2
- Chapters 15 and 29 lack independent data: TUM was unreachable
- Chapter 35: MI ORB-SLAM3 serial runs, R-st_v202r and R-mi_v201r not run
- Chapter 19: the way it feeds GTSAM leaves out the gyro noise of the half cell before each stamp, 2.1e-3 of the covariance at rest. slamkit is right there (equal to a hand sum); the check's bound, 10 max|w| dt, hides the gap in flight and would fail at rest
- Chapter 25's timings (`csm_ms`, `brute_s`, `two_level_s`, `runtime_s`) were measured before the NumPy code of `grid` became faster; every result is unchanged, but these four are now too high. Measure them again on an idle machine
- Chapter 25's C4 prints a difference from Open3D near 1e-14 m that changes from run to run: Open3D adds in several threads. With one thread it is the same every time
- `ba.pinhole_blocks`, stereo: when the right pixel is valid but the point is degenerate (NaN projection), the residual is 0 without Jacobians and NaN with them, so cost and step can disagree. The compiled kernel copies this
- NumPy 1.26's OpenBLAS (0.3.23) does not recognise the i9-13980HX and runs its Prescott code, about 20 instead of 45 to 55 billion operations a second in a matrix product. Every published time with dense NumPy products includes this. `OPENBLAS_CORETYPE=Haswell` corrects it and changes last bits, so it needs a rerun of what it touches; SciPy's own copy (0.3.28) is not affected. `python -m slamkit` reports it. The OpenBLAS in NumPy 2.5 knows the processor
- Chapter 14: three seeds cannot rank the robust methods; PCM gets the exact covariance (`review/14.md`)
- Chapter 15: the image verifier accepts duplicated matches and points behind the camera (`review/15.md`)
- Chapter 17: the budget condition that decides the sweep is about four times too strict (`review/17.md`)
- Chapter 16: the theta table is printed at a closure with nothing to correct (`review/16.md`)
- Chapter 28: the last 12 % of hit voxels read free without a known cause; nothing tests whether the map is good enough to plan with
- Chapter 29, R3 FAIL: masking people who sit still costs 2.5 mm per frame pair; no gain shown on walking_static (-1.7 mm, interval -4.3 to 0.7)
- Chapter 30: 73 % of voxels labelled car are cars; fused confidence is badly overconfident
- Chapter 25, C6r: its pass pools two regimes, the same split as the NEES defect above
- Chapter 26, M4: rests on the one sequence it was developed on; a third of the frames stop at the iteration cap
- Chapter 20: the explanation of the kilometre divergence does not follow; window covariance untested, no FEJ in the window
- Chapter 23: correlated GNSS noise is never tested (review run: same reported covariance, 1.33 m against 0.31 m)
- Chapter 19: real-data NEES above 1000 leads the reader to no procedure for the covariance
- Chapter 22: L7's remainder is slow, and a fixed 0.54 degree tilt removes about half its variance; not "no cause"
- `faults.loop_stage` gates on the residual after the solve, which is not chi-square with 6 degrees of freedom. To do:
  test before the solve against the loop and odometry covariance together, with a new check registered first
- Chapter 35: the verdict rule rejects a true reproduction about 30 % of the time; stereo V2_02 is unexplained
- Chapters 20 and 32, MSCKF: cause found (accelerometer white-noise density of the sheet too small in flight). Not decided: whether the course's
  default noise should change; it would move results in chapters 20, 21, 31, 32, 34 and 36. V1_03 has been opened once for this
- Chapter 36: page split, own-module and design parts added (2026-12-22). To do before the next push: draw tasks 1 and 4 again
  after the loop gate of `slamkit.faults` is merged. Unknown: how far the pilot's 0.93 on task 3 moves between runs
- Front page: "checks written before the code first ran" and "two public datasets" are not true
- The sources of the go2 projects cited in chapters 32 and 34 are not on this machine
- Chapter 02: the interactive figure's RPE text is wrong for Sim(3) alignment
- Chapter 05: a common bias of 5 % of the odometry variance takes 95 % coverage to 0.80; no check covers it
- Chapter 06: every filter gets the true noise
- EuRoC V2_01 to V2_03 do not match their published stereo calibration: rows 1.8 px apart, controls fit. One rotation
  repairs the rows of all three. The cause is open (H2, H2r fail), and so is the effect on odometry (H4 fails with its control). Stopped, with a
  penalty entry in chapter 10's ledger.
  `tools/stereo_calib_check.py`, `tools/stereo_calib_odometry.py`. Chapters 10, 11, 12, 16, 20, 21 and 32 use the pair
- Chapter 07: rectification is used and never derived; the cause of stereo errors below 5 m is unknown
- Chapter 09: the homography is never estimated, so a reader cannot compute R_H
- Chapter 11: X2r's low-contrast loss is mostly the zero-motion start; no semi-direct odometry works

## Defects closed

- 2026-12-24 A new reader's first command, `tools/smoke_install.py`, stopped without KITTI, and the tests could not start because two packages were not declared. Found by following the README in an empty environment; `.github/workflows/test.yml` now does that on every push
- 2026-12-24 `SLAMKIT_CUDA=1` without built CUDA kernels ran on the processor without a word. It is an error now
- 2026-12-24 In the PDF 286 words, nearly all in code listings, lay past the edge of the paper on 147 pages. Long lines are broken now; `tools/check_pdf.py` counts what is lost
- 2026-12-24 `slamkit.fusion` could not be imported without GTSAM, which the base installation does not have. GTSAM is loaded at its first use now; `tests/test_doctor.py` imports every module with only NumPy, SciPy and Matplotlib present
- 2026-12-22 `eval.associate` keeps the nearest estimate. No camera-rate pair changes on six EuRoC sequences, so no result moved
- 2026-12-22 `certify.langevin` samples the exact 3D density; chapter 33's cube is rerun with check K0 (cost per degree of freedom 1)
- 2026-12-22 `graph.read_g2o(rot_info="quaternion")` reads g2o's own units; chapter 13 reports how far both 3D optima move
- 2026-12-22 The text checkers read every page of a chapter, not only `index.qmd`
- 2026-12-23 Chapter 14 rerun after the convergence flag changed: 547 of 575 values identical, the other 28 are timings; old file kept
- 2026-12-23 Chapter 06, X2r2 on fresh seeds: the gate alone makes 13 of 15 median duplicates; misplaced landmarks come with wrong pairings
- 2026-12-23 Chapter 28: H1 retired, H1r passes on unused frames (obstacle hits 75.8 %, crossed 95.4 %); the reference's own floor stands beside the ranking
- 2026-12-23 Library: `vio.imu_between` and the filters lost up to one IMU sample period per interval when image stamps fall between samples (V2_01: 45.5 -> 272 mm
  for a shift of 1 us). Fixed and tested against an analytic trajectory; on-grid results bit-identical. Chapter 34's six held-out time-offset runs were off the grid and changed (185 -> 102 mm, B1 20 -> 21 of 48). Taught in chapter 21
- 2026-12-23 Library: `faults` returned a NaN offset feature when an image is stamped before the first IMU sample. Fixed with a test
- 2026-12-23 Chapter 36: tasks 1 and 4 drawn again; task 4 is four runs, three to name, with a measured pass rate (T4: pilot 92.8 %, best guess 5.1 %)
- 2026-12-23 Back-end defects merged: chapter 34's loop gate, chapter 15's image verifier, claims in chapters 10, 12, 14, 16, 17, 35
- 2026-12-23 Chapter 14: Phi = 1 caused DCS's rejections; PCM needs an odometry covariance that is not understated; of four planned comparisons one separates (DCS over PCM, intel, grouped)
- 2026-12-23 Idle timings: chapter 12's T1 passes; chapter 6's Q1a fails and is retired as the owner ruled; chapter 17's D3 fails and is open: at 3x speed the ATE is 1 to 19 m depending on which frames drop
