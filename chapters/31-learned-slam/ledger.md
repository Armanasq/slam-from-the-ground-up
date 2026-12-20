# Chapter 31 ledger

One entry per failed check, false premise or warning, newest last. Only the owner closes an open entry.

## 1. 2026-12-19 the plan's premise: "DPVO is already set up" (open, for the owner)

- `$SLAM_EXTRA/dpvo/venv` exists but holds no packages: `venv/bin/python -c "import torch"` raises
  `ModuleNotFoundError`. No `.so` of DPVO's three CUDA extensions exists anywhere on the machine
  (`find / -name "cuda_corr*.so"` is empty), and `DPVO/thirdparty/eigen-3.4.0`, which `setup.py` includes, is missing.
  The weights (`weights/dpvo.pth`, 14.2 MB, the file inside the authors' `models.zip`) and the source tree
  (commit 0ac95b6, clean `git status`) are as expected.
- The fix is not one pinned package, so nothing was installed. The course venv has torch 2.8 for CUDA 12.8, but the
  only CUDA 12 toolkit on the machine has no `nvcc`, so the extensions cannot be built against it. `~/.venv` (Python
  3.10, torch 2.12.1 for CUDA 13.0, with einops, yacs, numba, scipy) matches the installed `nvcc` 13.3.
- Test that found what the build needed: the authors' `setup.py`, run unchanged with `--build-lib` outside the tree,
  stopped with 4 errors in `correlation_kernel.cu`: `AT_DISPATCH_FLOATING_TYPES(x.type(), ...)` no longer compiles,
  because torch 2.12 removed the overload taking `DeprecatedTypeProperties`. A forced-include header
  (`compat/dispatch_compat.h`, three lines) restores it; with it and the system Eigen the build finishes in 2.5 min.
  DPVO's own `lietorch/run_tests.py` then passes every group and gradient test.
- Two modules DPVO imports are absent from `~/.venv`: `torch_scatter` (two functions used) and `pypose` (imported for
  loop closure, which these runs do not use). `compat/torch_scatter.py` supplies the two functions from torch's
  `index_add_` and `scatter_reduce`, checked against loops (S1); `compat/pypose` raises if touched.
- What the owner may decide: whether runs on torch 2.12, CUDA 13 and the stand-in module count as runs of the
  authors' system. The paper's own number and the authors' logged runs are the check that they do (R).
- Cost: about 25 minutes. Detectable before any work: yes, with one `import torch`.

## 2. 2026-12-19 check G3(a) failed in the first execution of validate.py (closed by a post hoc check; G3 stays failed)

- Criterion (written before the run): on noise-free ranges, the implicit gradient with the Gauss-Newton Hessian agrees
  with finite differences to 1e-8, relative to the largest finite-difference entry.
- Result: relative error 1.0.
- Test that found the cause: on noise-free ranges the solution is the true position to 2e-16, so the upper loss
  $U = \tfrac12\lVert x^* - x_{\text{true}}\rVert^2$ has an exactly zero gradient there; the largest finite-difference
  entry is 1.2e-26, rounding noise, and the "relative" error is noise over noise. The check was badly designed, not
  the method. With the linear upper loss $U_2 = c^\top x$, $c = (1, 2)$, the same comparison gives 6.5e-10.
- Not done: G3's threshold and loss were not changed. Post hoc check P-G3 records the $U_2$ comparison.
- Cost: 5 minutes. Detectable before the run: yes, by asking what $dU/dx$ is at the truth.

## 3. 2026-12-19 warnings in every DPVO run (investigated, no change)

- `FutureWarning: torch.cuda.amp.autocast(args...) is deprecated` (DPVO's `net.py` and `dpvo.py`) and a `pynvml`
  deprecation printed by torch on import.
- Test: inside the deprecated `torch.cuda.amp.autocast(enabled=True)` of torch 2.12 a CUDA matmul returns
  `float16`, so DPVO's mixed precision is still on as the authors configured it. The pynvml message comes from
  torch's import and touches no computation.

## 4. 2026-12-19 run_dpvo.py truncated EuRoC in the first smoke attempt (closed, before any scoring)

- The first smoke attempt cut V2_01 to 400 images, while the smoke criteria in `validate.py` ask for the whole flight
  so that the paper's number is a known answer. Found by reading the runner's output (200 frames per run) against the
  criteria, before `validate.py` saw any of it. The truncation now applies to KITTI only; the five runs it made were
  deleted.

## 5. 2026-12-19 smoke checks GT1, E1 and R (V2_01) FAIL: DPVO's ground truth is the camera's, not the IMU body's (open)

- Criteria (written before the run): GT1, DPVO's ground-truth files are rows of `state_groundtruth_estimate0`; E1,
  evo on the authors' file and slamkit on EuRoC's ground truth agree to 1e-6 m; R, the paper's 0.057 m inside our
  range with our median within 1.5 times it.
- Results: GT1 672 of 2240 V2_01 rows unmatched, positions off by up to 66 mm; E1 differences up to 27 mm with the
  same pairs; R our median 73 mm, range 67 to 79 mm.
- Test that found the cause: positions of every row of the authors' files equal EuRoC's body poses moved to the left
  camera, $T_{WB} T_{BC}$ with $T_{BC}$ from `cam0/sensor.yaml`, to 2e-7 m (V2_01), 4e-7 m (V2_02) and 2e-5 m
  (V2_03), and differ from the body positions by 66 to 69 mm, the lever arm. The unmatched rows: every unmatched
  stamp is 256 ns from a EuRoC stamp (all match within 256 ns). [Corrected 2026-12-20: this entry first blamed the
  test for reading the stamps as float64. `gt1_stamp_cause.py` reads both files' stamps as text into int64 and finds
  the same 672, 693 and 579 unmatched rows (V2_01, V2_02, V2_03) as the float64 path: every stamp in both files lies
  on the float64 grid (256 ns at 1.4e18 ns, 2^8 by hand), so float64 reads them exactly. The 256 ns are in the
  authors' file text, one float64 step from EuRoC's value, most likely written through a float conversion on their
  side. No code change; GT1 stays failed on both counts, stamps and the lever arm.] So the authors scored DPVO's camera trajectory against the camera's
  ground truth, and slamkit, given the body's ground truth, scored the same trajectory against a reference that
  moves the lever arm with every rotation. evo and slamkit were never comparing the same thing (E1), and R measured
  the protocol difference, not DPVO.
- Not done: GT1, E1 and R were not changed and stay failed. Post hoc checks P-GT1 (positions against $T_{WB}T_{BC}$,
  1e-6 m), P-E1 (slamkit on the camera's ground truth against evo, 1e-6 m) and P-R (the same rule on the camera's
  ground truth) record what the test found.
- Cost: 15 minutes. Detectable before the run: yes, by comparing one row of the authors' file with EuRoC's csv; the
  chapter text had listed "which point of the body the ground truth follows" as an open item of the protocol.

## 6. 2026-12-19 full run: post hoc check P-GT1 FAIL on V2_03 by one row (cause found; check stays failed)

- Criterion (written with the check, after entry 5, before the full run): every position of the authors' ground-truth
  files equals EuRoC's $T_{WB} T_{BC}$ to 1e-6 m.
- Result: largest difference 1.7e-5 m, on V2_03; V2_01 2.0e-7 m, V2_02 4.2e-7 m.
- Test that found the cause (`pgt1_cause.py`): on V2_03 exactly one row of 1890 exceeds 1e-6 m (16.7 µm, row 943);
  the next largest is 5.7e-7 m. Row 943 is the one row at which EuRoC's body quaternion has $|w| = 4.6\times10^{-5}$,
  a rotation within 0.005° of 180°; the next smallest $|w|$ among the file's rows is 1e-3. A conversion near the
  rotation-by-$\pi$ singularity on the authors' side is the likely cause; their conversion code is not in the
  repository, so this is not confirmed. Rejected on the way: the file's 10 decimals (5e-11 m) and an unnormalised
  quaternion (makes V2_01 and V2_02 worse, 4.8e-6 and 1.2e-5 m).
- Effect on the ATE: one row of 1890 off by 16.7 µm moves an RMS error by less than 1e-6 m. Not acted on.
- Also found: the file's quaternions, read w first, are the inverse of $q_{WB} q_{BC}$, the rotation $R_{CW}$ next to
  the position of the camera in the world (median angle 6e-9°, largest 0.018°). The ATE uses positions only, so the
  scores are unaffected; anyone reading the authors' file as full poses would have to invert the rotation.
- Cost: 10 minutes. Detectable earlier: yes, P-GT1 was written after the smoke run, which had V2_01 only.

## 7. 2026-12-19 full run: K1 FAIL, DPV-SLAM's 113.21 m above our 3-run range (cause found; check stays failed)

- Criterion (pre-registered): the paper's 113.21 m inside the range of our 3 KITTI 00 runs, median within 1.5 times.
- Result: runs 111.8, 111.6, 112.6 m; median ratio 0.99, but 113.21 m lies 0.6 m above the largest run.
- Test that found the cause (`k1_cause.py`): three more seeds (3 to 5) run with the same command into
  `runs/ch31/kitti_00_cause`, so that K1 still reads only its 3 runs. They scored 113.4, 112.7 and 112.0 m. The six
  runs span 111.6 to 113.4 m and contain 113.21 m. The failure is the rule applied with 3 runs to a value inside
  DPVO's own seed-to-seed spread; for one draw from the same distribution, the chance of falling outside the range of
  3 others is 2 in 4. `evaluate_kitti.py` defaults to one trial, and DPV-SLAM does not say how many runs its
  number is (pdf p. 12).
- Not done: K1 not rerun with 6 runs, threshold unchanged.
- Cost: 8 minutes of GPU. Detectable before the run: yes, by the same answerability count as A1. No per-run KITTI
  values exist from the authors, and A1 was not extended to KITTI.
