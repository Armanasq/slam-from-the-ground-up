# SLAM from the Ground Up

[![Publish](https://github.com/Armanasq/slam-from-the-ground-up/actions/workflows/publish.yml/badge.svg)](https://github.com/Armanasq/slam-from-the-ground-up/actions/workflows/publish.yml)

A course in simultaneous localization and mapping that you follow by building the system. In 38 chapters it goes from
coordinate frames to visual-inertial and LiDAR odometry, maps, and the question of when to believe an estimate. Most
chapters add a module to one Python library, SLAMFoundry (`import slamfoundry`), run it on recorded data, and compare
the result with an answer that `slamfoundry` did not produce.

**[Read the book online](https://armanasq.github.io/slam-from-the-ground-up/)** ·
[PDF](https://armanasq.github.io/slam-from-the-ground-up/SLAM-from-the-Ground-Up.pdf) ·
[Road map](https://armanasq.github.io/slam-from-the-ground-up/roadmap.html) ·
[Ledger of failures](LEDGER.md) ·
[How to cite](#how-to-cite)

![Ground truth of KITTI sequence 00, and the trajectory rebuilt from its relative poses after adding noise](chapters/00-slam-problem/figures/drift-topview.png)

*KITTI 00 as driven, and the same drive rebuilt from relative poses with 2 cm and 0.057° of noise per frame (chapter 0).
The course is about closing that gap, and about knowing how much of it is left.*

## Who it is for

You program in Python and know linear algebra and basic probability. No robotics is assumed: rotations, Lie groups,
filtering and least squares are taught where they are first needed. If you already work on SLAM, the parts you are least
likely to find elsewhere are the measured failures, the comparisons with GTSAM, ORB-SLAM3 and DPVO, and chapters 32 to 35.

By the end you should be able to

- write a stereo SLAM system, a visual-inertial estimator and a LiDAR odometry, and say what each assumes
- derive the residuals and Jacobians they use, and test them before trusting them
- score a trajectory without fooling yourself, and tell a wrong estimate from a wrong covariance
- find the cause of a failure with the smallest experiment that separates the candidates
- read a SLAM paper, reproduce its number, and say what would count as a match before running it

## What the course covers

| Part | Chapters | What you build |
|---|---|---|
| Foundations | 00–06 | frames, trajectory scoring, Lie groups, Kalman filtering, least squares on manifolds, 2D SLAM in a simulator |
| Visual front end | 07–11 | camera models, features and matching, two-view geometry, stereo visual odometry, direct alignment |
| Back end and full SLAM | 12–17 | bundle adjustment, factor graphs, robust loop closing, place recognition, a keyframe SLAM system, real-time operation |
| Inertial and proprioceptive sensors | 18–23 | IMU models, preintegration, visual-inertial estimation, time and extrinsic calibration, splines, wheels, legs and GNSS |
| Range sensors | 24–27 | ICP, GICP and NDT, 2D LiDAR SLAM, 3D LiDAR-inertial odometry, radar and event cameras |
| Maps and the world in them | 28–31 | occupancy and semantic maps, dynamic scenes, learned front ends |
| Trust and independence | 32–36 | consistency tests, certified optimality, a failure atlas, a reproduced paper, a final exam with graders |
| Speed | 37 | programming a GPU in CUDA: when it pays, honest timing, sums that repeat |
| Workshop | 7 sessions | a complete stereo SLAM system in under 900 lines, from an empty folder and without `slamfoundry` |

Every chapter from 00 to 35, and 37, has a section "Write it yourself": you write its method from an empty file with NumPy, SciPy and
OpenCV, test it against an answer you know, watch it fail, and repair it. The result is a `scratch.py` of 140 to 350 lines
that never imports `slamfoundry`. In the
[workshop](https://armanasq.github.io/slam-from-the-ground-up/workshop/) you write the whole system yourself: each function with
its test first, then the reasons for the code, then ten planted bugs to learn debugging on.

Each chapter starts with the tasks you can do after it and the sections it builds on. It ends with a lab, exercises, a
section on what to do when your numbers disagree, and the point where the method stops working.

## Quick start

You need Python 3.10 and [uv](https://docs.astral.sh/uv/) (or any other way to make a virtual environment).

```bash
git clone --depth 1 https://github.com/Armanasq/slam-from-the-ground-up.git     # leave out --depth 1 for the history
cd slam-from-the-ground-up
uv venv --python 3.10 .venv && source .venv/bin/activate
uv pip install -e ".[check,labs]"
python -m slamfoundry                # what is installed and built, and what would make it slow
python tools/smoke_install.py        # GTSAM and evo against answers worked out by hand
```

The installation compiles the kernels, which takes a few minutes without printing anything. To use `slamfoundry` in a project of
your own, without the course: `uv pip install "slamfoundry @ git+https://github.com/Armanasq/slam-from-the-ground-up.git"`, or `slamfoundry[bags]` in the same
place to read ROS bags as well. It is not on PyPI.

This example needs no dataset. A robot drives one lap and its odometry drifts; one loop closure pulls the path back.

```python
import numpy as np
from slamfoundry import eval as ev, lie, opt
from slamfoundry.factors import Noise
from slamfoundry.graph import PoseGraph, odometry_chain
from slamfoundry.pose import inv_T

rng = np.random.default_rng(0)
n = 100                                                        # one lap of a circle, 100 poses
step = lie.exp_se3([1.0, 0, 0, 0, 0, 2 * np.pi / n])           # 1 m forward and 3.6 degrees left
truth = np.array([np.linalg.matrix_power(step, k) for k in range(n)])
sigma = np.array([0.02] * 3 + [0.01] * 3)                      # 2 cm and 0.01 rad of noise per step
noise = Noise.sigmas(sigma)                                    # in the order (translation, rotation)

def measure(i, j):
    return inv_T(truth[i]) @ truth[j] @ lie.exp_se3(sigma * rng.normal(size=6))

odometry = [(k, k + 1, measure(k, k + 1), noise) for k in range(n - 1)]
loop = [(n - 1, 0, measure(n - 1, 0), noise)]                  # the last pose sees the first again

start = odometry_chain(lie.SE3, n, odometry)
graph = PoseGraph(lie.SE3, n, odometry + loop, fixed=[0])
solved, history = opt.solve(graph, start)

for name, T in [("odometry", start), ("with loop closure", solved)]:
    print(f"{name:18s} ATE {ev.ate(truth, ev.align(truth, T)[0])[1]:.3f} m")
print("at a minimum:", history["converged"])
print(f"chi2 {2 * history['cost'][-1]:.1f}, expected about {history['dof']}")
```

```text
odometry           ATE 0.754 m
with loop closure  ATE 0.271 m
at a minimum: True
chi2 6.2, expected about 6
```

The last line is the one to read. If the loop had joined the last pose to the wrong place, half a lap away, the solver
would also stop at a minimum, with an ATE of 6 m; only its chi2 of 1673 tells that a measurement does not fit.

Chapter 13 builds this solver, and chapter 14 shows what one false loop closure does to it.

### Optional dependencies

| Extra | Adds | Needed for |
|---|---|---|
| `check` | GTSAM 4.2, evo 1.38.0, pytest and a few smaller ones; NumPy below 2, which GTSAM 4.2 needs | the tests and labs; used to check `slamfoundry`, and by the few chapters that solve a graph in GTSAM |
| `labs` | Matplotlib, OpenCV, Open3D | the figures of all chapters; the other two from chapter 07 on |
| `fast` | Numba | compiled LiDAR kernels (chapter 26) |
| `learned` | PyTorch | chapter 31 |
| `bags` | rosbags | reading ROS 1 and ROS 2 bags of your own, without ROS (`slamfoundry.io.bag`) |

`slamfoundry` by itself needs only NumPy, SciPy and Pillow. It is tested with NumPy 1.26 on Python 3.10, which the published
numbers use, and with NumPy 2 on Python 3.12.

Chapters 10, 16, 20, 29, 31 and 35 also compare with ORB-SLAM3 or DPVO, which you build yourself.

[Which function do I call?](docs/where-to-look.md) goes from a task to the function that does it and the chapter that explains it.

### Compiled kernels

`slamfoundry` is written in NumPy, so that you can read it. The slowest loops also exist in C++, and eight whole jobs in CUDA:
ORB features, tracking points through images, matching descriptors, matching 2D scans, registering 3D scans, building an occupancy map, building a distance map from depth images or scans, and bundle adjustment. The C++ kernels are built during
the installation if there is a compiler (the loop of NDT and GICP is taken from Rust if there is a `rustc`), the CUDA ones if there is also an `nvcc` that knows your card (a Linux distribution's
often does not). `python -m slamfoundry` lists what was built. To build them again and see what the compilers say:

```bash
python setup.py build_ext --inplace
```

The C++ kernels are used when they are there; `SLAMFOUNDRY_NATIVE=0` turns them off, and the labs run without them. The sliding window's kernel is experimental and runs only with `SLAMFOUNDRY_WINDOW_KERNEL=1`. The CUDA
kernels run only with `SLAMFOUNDRY_CUDA=1`, and it is an error to ask for one that was not built; `SLAMFOUNDRY_CUDA=auto` takes the card where there is one and the processor elsewhere. Tests hold each kernel to the NumPy code, either bit for bit or within a stated rounding
error. [The kernel notes](docs/native-kernels.md) give the measured gains, held-out data included, and the
kernels that were dropped because they did not pay.

## Data

KITTI odometry 00 and the EuRoC Vicon room 2 flights carry most chapters. The
[data table](https://armanasq.github.io/slam-from-the-ground-up/#tbl-front-data) says what each chapter reads and where to get
it, and `python tools/fetch_data.py --list` shows what a script can download for you. The repository contains no dataset.

Datasets are read from where you keep them. Put the paths in `.env.local`, which git ignores:

```bash
export SLAM_KITTI=/path/to/kitti/odometry/sequences     # holds 00/poses.txt, 00/times.txt, 00/calib.txt, ...
export SLAM_EUROC=/path/to/euroc                        # holds V2_01_easy/mav0/...
export SLAM_EXTRA=/path/to/extra                        # g2o/, bal/, tum/, semantickitti/, kitti/05, caches
export KITTI_DEVKIT=/path/to/devkit/cpp                 # the KITTI odometry devkit, for the chapter 2 check
```

## Running a lab

```bash
source .env.local
python chapters/00-slam-problem/validate.py --smoke     # same code and data, fewer frames
python chapters/00-slam-problem/validate.py             # the full run; writes results.json and the figures
python chapters/00-slam-problem/exercise.py             # your functions against the reference
```

`validate.py` prints each check with its threshold, the measured value and the outcome. Timings depend on your machine;
other values should agree with the book, and the chapter says how closely.

## How the results are checked

A lab compares `slamfoundry` with something independent of it: a second library, a hand calculation, a number printed in a
paper, or another sensor. A threshold is written down before the run it judges, and a check added after a result was seen
is marked "post hoc".

Checks that fail stay in the book. On 23 December 2026 the labs held 644 checks:

| Outcome | Checks | Meaning |
|---|---|---|
| open failure | 45 | failed and not resolved; the chapter names it at the top |
| finding | 25 | failed because of a fact about the outside reference, shown by a separate test |
| retired | 63 | could not answer its question as written; a replacement was fixed before it ran |
| withdrawn | 1 | removed, with the reason |
| pass | the rest | |

The [preface](https://armanasq.github.io/slam-from-the-ground-up/) carries the current numbers, and [LEDGER.md](LEDGER.md)
leads to each failure and the test that found its cause, where one has been found. [Known issues](docs/known-issues.md) lists what is
wrong, untested or limited beyond that.

## The library

`slamfoundry` depends on NumPy, SciPy and Pillow; the heavier packages are imported only by the functions that use
them. It is written to be read beside the chapters. It is not a production SLAM system, and names can still change
between versions.

| Area | Modules |
|---|---|
| Geometry and estimation | `pose`, `lie`, `opt`, `filters`, `factors`, `solve`, `spline` |
| Cameras and visual odometry | `camera`, `features`, `twoview`, `minimal`, `vo`, `direct`, `ba` |
| Graphs, loops and full systems | `graph`, `robust`, `place`, `certify`, `system`, `lidar_slam`, `odometry`, `profile`, `assoc` |
| Inertial sensors, GNSS and fusion | `imu`, `preint`, `gnss`, `vio`, `calib`, `fusion` |
| Range sensors | `registration`, `grid`, `lio`, `exotic` |
| Maps and learned parts | `maps`, `semantic`, `dynamic`, `learned` |
| Evaluation and diagnosis | `eval`, `score`, `compare`, `reference`, `consistency`, `faults`, `repro`, `exam` |
| Readers | `datasets`, `io` (KITTI, EuRoC, TUM, ROS bags, Kalibr's calibration files) |

The files sit in layers, each of which uses only the ones below it: `slamfoundry.vio` is `slamfoundry/estimation/vio.py`. [The architecture](docs/architecture.md) lists
them and says how to add a module, a factor, a sensor or a kernel.

$T_{AB}$ maps coordinates in frame B to frame A, quaternions are Hamilton and scalar first, and SE(3) tangent vectors
are ordered translation first, with perturbations on the right.

### Is system A better than system B?

A ROS bag becomes a trajectory without writing code, from a LiDAR, or from two cameras and an IMU with Kalibr's two files (`slamfoundry odometry --help`). It needs the extra `bags`:

```
$ slamfoundry odometry run1.mcap -o run1.txt
```

For one estimate, `slamfoundry score ref.csv est.txt` gives the ATE and RPE of evo's `-a --all_pairs --pairs_from_reference`, the KITTI score, how much
of the reference the estimate covers and what the reference check finds. It reads TUM, EuRoC and KITTI files, draws a figure with `--plot` and writes a table with `--table`.

A table of medians always names a winner. `slamfoundry compare` also says when the runs do not. It reads trajectory files laid out as `runs/<system>/<sequence>/<run>`, and here it compares ORB-SLAM3 with one camera and an IMU (`mi`) and with two cameras and an IMU (`si`), on the runs of chapter 35:

```text
$ slamfoundry compare runs/ --ref ref/
mi against si, 3 sequences
compared    ATE translation, m: positions after the alignment, attitudes are not in it
  V2_01_easy           mi 0.05107 (5 of 5 runs)        si 0.03744 (10 of 10 runs)
  V2_02_medium         mi 0.02013 (4 of 5 runs)        si 0.0139 (10 of 10 runs)
  V2_03_difficult      mi 0.03236 (5 of 5 runs)        si 0.03713 (10 of 10 runs)
note        mi, V2_02_medium, run 5 counts as failed: covers 89.7 % of the reference, 90 % are asked for
note        every other run covers at least 96 % of its reference
note        positions of the reference not checked
difference  si has 17 % less error than mi, p = 0.0069
verdict     si is better on these data
```

- p comes from an exact test: the labels of the runs are shuffled within each sequence. It equals SciPy's exact tests where those apply
- Runs that fail, stop early or cannot be read rank last and are named. None is dropped in silence
- The verdict is about one error, named under the title: the ATE of positions unless `--error` asks for another. Runs whose attitudes are far off, or that are
  scored on unequal numbers of poses, are said so next to the verdict
- If the runs of both systems say that the clock of the reference is off, the report gives the offset, and a verdict that does not survive the right clock is withdrawn
- If the answer is CANNOT TELL, the report says which difference these runs would have shown and about how many runs would show the one found
- On 6000 random splits of one system's runs into two halves it named a winner in 3 %, where 5 % are allowed. Those runs come from one system on three sequences, so this is no proof for others

## Repository layout

```text
chapters/NN-slug/   index.qmd (text), scratch.py (the method from an empty file), validate.py (lab),
                    exercise.py, results.json, figures/, ledger.md
workshop/           seven sessions, the system they build (myslam/) and its tests
slamfoundry/        the library, one folder per layer
tests/              slamfoundry against SciPy, GTSAM, evo, hand values and finite differences
tools/              data download, result collection, citation, snippet and prose checks
docs/               the architecture of slamfoundry, known issues, the rules and gains of the compiled kernels, a diagnosis log
CONTRIBUTING.md     how a change is tested, and how a check is written
LEDGER.md           index of every failure and what was learned from it
```

## Building the book

[Quarto](https://quarto.org) 1.11 or later builds the site; the PDF also needs a LaTeX installation.

```bash
python -m pytest                      # some tests need the datasets
python tools/collect_results.py       # results.json -> _variables.yml, which the text reads
python tools/build.py html            # HTML in _book/; pdf writes to _pdf/
```

`tools/check_all.sh` runs every lab and then builds the book. A push to `main` publishes the site and the PDF. The
layout and theme come from [Coursebook](https://github.com/Armanasq/coursebook).

## Questions and corrections

[Open an issue](https://github.com/Armanasq/slam-from-the-ground-up/issues). For a number that does not match, include the
chapter, the check's name, the line `validate.py` printed and your package versions. For an error in the text, name the
section and, if you have one, the source and page. [CONTRIBUTING.md](CONTRIBUTING.md) describes how a change is tested and how a check is written.

## How to cite

GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff). In BibTeX:

```bibtex
@book{asgharpoor2026slam,
  author = {Asgharpoor Golroudbari, Arman},
  title  = {{SLAM} from the Ground Up: Localization and Mapping, Built and Checked One Piece at a Time},
  year   = {2026},
  url    = {https://armanasq.github.io/slam-from-the-ground-up/},
  note   = {Online book and the slamfoundry Python library}
}
```

If you use a number from a chapter, please add the commit you read, because results are updated when an error is found.

### Related work by the author

The course cites these where they bear on a chapter.

- A. Asgharpoor Golroudbari and M. H. Sabour, "Generalizable end-to-end deep learning frameworks for real-time attitude
  estimation using 6DoF inertial measurement units", *Measurement* 217, 113105, 2023.
  [doi:10.1016/j.measurement.2023.113105](https://doi.org/10.1016/j.measurement.2023.113105),
  [arXiv:2302.06037](https://arxiv.org/abs/2302.06037) (chapter 31)
- A. Asgharpoor Golroudbari and M. H. Sabour, "Recent Advancements in Deep Learning Applications and Methods for Autonomous
  Navigation: A Comprehensive Review", 2023. [arXiv:2302.11089](https://arxiv.org/abs/2302.11089) (chapter 31)
- A. Asgharpoor Golroudbari, "TE-PINN: Quaternion-Based Orientation Estimation using Transformer-Enhanced Physics-Informed
  Neural Networks", 2024. [arXiv:2409.16214](https://arxiv.org/abs/2409.16214) (chapter 31)
- [Learned VO uncertainty](https://github.com/Armanasq/learned-vo-uncertainty) and
  [learned attitude uncertainty](https://github.com/Armanasq/learned-attitude-uncertainty), two studies of whether a
  network's covariance matches its error (chapter 31)
- [Covariance consistency of visual-inertial filters](https://github.com/Armanasq/vi-filter-consistency) (chapter 32)
- [Auditing map-registered LiDAR ground truth](https://github.com/Armanasq/lidar-ground-truth-audit) (chapter 02)
- [3D Map Reconstruction from Real Sensor Data](https://armanasq.github.io/map-reconstruction/), a companion course on
  building maps (chapters 26 and 28)
- [go2-nav-sim](https://github.com/Armanasq/go2-nav-sim) and
  [go2-estimator-policy](https://armanasq.github.io/go2-estimator-policy/), state estimation for a simulated legged robot
  (chapters 23, 32 and 34)

## Licences

**Code and text.** The code is under the [MIT licence](LICENSE) and the course text under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Material made from a dataset keeps that dataset's terms, as below;
[LICENSE-docs.md](LICENSE-docs.md) lists every case.

**KITTI.** Figures and videos derived from KITTI are adaptations of the KITTI Vision Benchmark Suite by Geiger, Lenz and
Urtasun, published under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). They are shared under the
same licence, for non-commercial use only.

**EuRoC MAV.** The data (Burri et al., 2016; [doi:10.3929/ethz-b-000690084](https://doi.org/10.3929/ethz-b-000690084)) is
registered as [In Copyright, Non-Commercial Use Permitted](http://rightsstatements.org/page/InC-NC/1.0/). Two figures
reproduce images from it, for non-commercial use only: a frame of V2_01 in chapter 07, raw and undistorted, and a cropped
frame of V2_01 in chapter 27. The other EuRoC figures plot numbers computed from the data.
