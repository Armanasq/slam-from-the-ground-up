# How SLAMFoundry is put together

For someone who wants to change or extend the library. [Which function do I call?](where-to-look.md) is for using it, and [the reference](api.md)
lists every public name. What a function computes
is explained in its chapter, how it is tested in [CONTRIBUTING.md](../CONTRIBUTING.md). Commits before 25 December 2026 have the library under its
former name, in `slamkit/`.

## The layers

Every module lives in one layer and imports only from its own layer or the ones above it in this table. The last column narrows that further. There are no
exceptions: `tests/test_layers.py` reads this table and every import, those inside functions too.

| Layer | Modules | What it may assume | Uses |
|---|---|---|---|
| `core` | `pose`, `lie`, `lie_single`, `types`, `time`, `frames`, `spline` | arrays; one convention for poses, tangents and stamps | nothing |
| `io` | `bag`, `datasets`, `euroc`, `kalibr`, `kitti`, `tum` | files on disk, at the paths in the environment | `core` |
| `sensors` | `camera`, `imu`, `preint`, `gnss`, `exotic` | one sensor and its noise; no map, no trajectory estimate | `core`, `io` |
| `optim` | `factors`, `solve`, `opt`, `graph`, `robust`, `certify`, `learned` | residuals and Jacobians; it does not know which sensor they come from | `core` |
| `frontend` | `features`, `twoview`, `minimal`, `direct`, `registration`, `place`, `vo` | images or scans; it gives matches, relative poses and tracks | up to `optim` |
| `estimation` | `filters`, `assoc`, `ba`, `vio`, `_vio_sim`, `_vio_imu`, `_vio_start`, `_vio_window`, `_vio_filter`, `_vio_tracker`, `_vio_live`, `lio`, `fusion`, `calib` | tracks and inertial data; it gives a state and its covariance | up to `frontend` |
| `mapping` | `maps`, `tsdf`, `grid`, `semantic`, `dynamic` | poses are given | `core`, `frontend` |
| `pipeline` | `system`, `lidar_slam`, `odometry`, `profile` | all of the above | up to `estimation` |
| `evaluation` | `eval`, `score`, `compare`, `reference`, `repro`, `exam`, `stress` | a finished trajectory and a reference; it never feeds a result back | `core` |
| `diagnostics` | `consistency`, `faults` | whole runs, with or without a reference | up to `evaluation` |

`_native` holds the compiled kernels. Any layer may call it, and it imports nothing from slamfoundry.

Some places are less obvious:

- `ba` holds the solver of bundle adjustment and also chapter 12's odometry, which is `vo` with an adjustment after each keyframe. That
  puts the whole module above `frontend`
- `vio` is one public module written in several files. `vio.py` takes every name from the parts beside it, and replacing a name in `vio` replaces
  it in the parts that hold it. No part imports `vio`. Upwards: `_vio_sim` (types and simulator), `_vio_imu` (preintegration and the IMU factor),
  `_vio_window`, `_vio_start` (which runs the window), and `_vio_live` (`StereoInertial`), which uses the window, the start and `_vio_tracker`.
  `_vio_filter` needs `_vio_sim` and `_vio_imu` only
- `umeyama` lives in `core.pose`, because scoring a trajectory and registering point clouds both need it. `eval.umeyama` is the same function
- `lie_single` is `slamfoundry.lie`, the functions the chapters use. Most take one element at a time. `core.lie` takes stacks and rounds its
  logarithm differently, so the two are not interchangeable

## Names

The public name of a module is flat: `slamfoundry.vio` is `slamfoundry.estimation.vio`, one object under two names. Replacing a function in
one replaces it in the other, and a pickle that names `slamfoundry.vio.State` still loads. Chapters, tools and tests use the flat names. Code inside the library
imports the real place, `from ..frontend import vo`, so that the layers can be read and checked.

The table of flat names, `_LAYERS`, and the few lines that resolve them are in `slamfoundry/__init__.py`. `import slamfoundry` loads no module. SciPy comes
with the first module that needs it, and OpenCV, PyTorch, GTSAM and Numba with the first function that needs them (`core/_lazy.py`), and rosbags when a bag is opened.

An editor or a type checker does not run the code that resolves a flat name. It reads the stubs instead: `slamfoundry/__init__.pyi` and one
`slamfoundry/<name>.pyi` per flat name, written from `_LAYERS` by `python tools/make_api.py` and shipped with `py.typed`. Python never imports a `.pyi`.
jedi, mypy and pyright follow them.

## BLAS threads

`import slamfoundry` gives the BLAS of NumPy and SciPy one thread each, for the whole process: the arrays of this process that have nothing to do with
slamfoundry are computed on one thread as well, so are those of other libraries that use the same BLAS, and `OPENBLAS_NUM_THREADS=1` and
`MKL_NUM_THREADS=1` are put into the environment, which child processes and libraries loaded later read. It does not touch OpenMP. Where NumPy was
loaded first, the cap needs the package threadpoolctl.

- `SLAMFOUNDRY_BLAS_THREADS=0`, set before the import, leaves threads and environment as they were
- where the caller has set `OPENBLAS_NUM_THREADS` or `MKL_NUM_THREADS`, slamfoundry changes nothing either

The cap stays the default because slamfoundry's matrices are small and the threads of OpenBLAS wait for each other when the cores are busy. Measured
on 28 December 2026 with `tools/slamfoundry_pipelines.py camera window msckf`, on 4 cores of a machine with 32 threads and other work on it, one run
each, at a load of 12 to 15 with one thread and 18 to 38 with four:

| Job | 1 thread | 4 threads |
|---|---|---|
| calibration of chapter 07, one call | 419 ms | 1912 ms |
| `vio.run_window`, per keyframe | 9.1 ms | 20.8 ms |
| `vio.run_msckf`, per keyframe | 12.0 ms | 131 ms |

`run_window` was measured with its compiled kernel on, which was the default then and is off now (`docs/native-kernels.md`, "The window kernel").
The known answers of the three jobs agreed to the printed digits; the last digits of a result change with the number of threads. Two other measurements
of the same day, at loads up to 75, gave 4 threads 1.0 to 1.1 times the time of one for the calibration, 1.0 to 4.5 times for the window and 7 to 19
times for the MSCKF. The spread is wide, and an idle machine was not measured: there the threads may cost less.

## Adding something

A module:

1. Choose the lowest layer that has everything it needs. If it needs something from a higher one, move that small function down, or the module up
2. Add its name to `_LAYERS` in `slamfoundry/__init__.py`
3. Write `tests/test_<name>.py` with an answer that does not come from slamfoundry
4. Add its row to the table of [evidence](maturity.md) and run `python tools/make_api.py`, which also has to be run after a change of a public name,
   signature or docstring (`tests/test_api.py` fails until then)

A factor:

1. Subclass `Factor` from `optim/factors.py` and write `error`, which returns the raw residuals and one Jacobian per variable for all measurements at
   once. Noise and robust kernel are arguments and stay out of `error`
2. If it only concerns poses, it belongs in `optim/factors.py`; if it needs the geometry of an estimator, beside that estimator, as `Reprojection` in `estimation/ba.py`
3. Test it with `check_factor`, which compares with central differences, near the special cases as well: no rotation, a rotation near pi, a small depth. Then compare
   with GTSAM if it has the same factor (`tests/test_factors.py` does both)

A sensor:

1. The reader goes to `io` and returns `Measurement` or `Trajectory` from `core/types.py`, with integer nanoseconds and the name of the frame
2. The model goes to `sensors`: the prediction, its Jacobian and the noise, with units in the docstring
3. What joins it with other sensors goes to `estimation`

A kernel: write the NumPy function first. It stays, as the reference and as the fallback. Then `_native/<name>.cpp`, its name in `CPU` in `_native/__init__.py`, and a call through
`_native.load` inside the NumPy function. [The rules](native-kernels.md) say how equal and how much faster it has to be; under the bar it is deleted.
For the k-d tree, the sums of a registration and preintegration the work is in headers without Python, `_native/core/`, and the `.cpp` file only checks shapes,
makes the arrays and releases the interpreter lock ([From C++](native-kernels.md#from-c)).

## Classical and learned parts

They meet in plain NumPy arrays, never in tensors of a network:

- `semantic.Segmenter` turns an image into class probabilities, and `semantic` fuses these in the voxels of the map. The fusion does not know the network
- `dynamic.person_masks` gives one mask per image, and `dynamic.rgbd_vo` takes any mask
- `learned` goes the other way: it differentiates a Gauss-Newton solution with respect to its weights and measurements, which is how a network learns through a solver. It is PyTorch
  from end to end, made for one small problem, and calls no solver of `optim`

To use another network, return the same arrays from it. No module trains a network. DPVO in chapter 31 runs outside slamfoundry.

## What has been checked, and what has not

slamfoundry has no label such as "stable" or "experimental" on a module. [The evidence table](maturity.md) says for every module what it was
compared with, on which real data, and what was held back; it also holds the rules for versions. The evidence itself is in four places:

- the test of the module names its independent answer in the first lines: SciPy, GTSAM, OpenCV, evo, a value worked out by hand or a finite difference
- the chapter says how it does on real data, with failed checks named at the top
- [known issues](known-issues.md) lists what is wrong, untested or limited
- [the kernel notes](native-kernels.md) give the state of each kernel

A setting that is not confirmed is off by default. Two examples are `equal_exposure=False` in `vio.klt_tracks`, and accelerometer noise found from the innovations of
the MSCKF. The CUDA kernels are off as well, because starting CUDA costs time and memory.

`tsdf`, `factors`, `solve`, `types`, `core.time`, `core.frames` and the readers `io.bag`, `io.euroc`, `io.kalibr`, `io.kitti` and `io.tum` have tests, but no chapter or pipeline runs on them yet: `graph.PoseGraph`
accepts a `factors.Noise`, and `ba`, `vio` and `system` still use their own solvers or `opt`.
