# Chapter 31 ledger

One entry per failed check, false premise or warning, newest last.

## 1. 2026-12-19 the plan's premise: "DPVO is already set up" (open)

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
- Open question: whether runs on torch 2.12, CUDA 13 and the stand-in module count as runs of the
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
  evo on the authors' file and slamfoundry on EuRoC's ground truth agree to 1e-6 m; R, the paper's 0.057 m inside our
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
  ground truth, and slamfoundry, given the body's ground truth, scored the same trajectory against a reference that
  moves the lever arm with every rotation. evo and slamfoundry were never comparing the same thing (E1), and R measured
  the protocol difference, not DPVO.
- Not done: GT1, E1 and R were not changed and stay failed. Post hoc checks P-GT1 (positions against $T_{WB}T_{BC}$,
  1e-6 m), P-E1 (slamfoundry on the camera's ground truth against evo, 1e-6 m) and P-R (the same rule on the camera's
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

## 8. 2026-12-20 GT1, one targeted test of the frame hypothesis (open, no ruling)

- GT1's cause is unknown (entry 5's correction ruled out float64 stamps). One test
  of the lever-arm/frame hypothesis. `gt1_frame_test.py`, written before it ran: every row of the authors' file is
  EuRoC's ground truth moved to cam0, position of $T_{WB}T_{BC}$ and quaternion (w first) of $R_{CW}$, at the nearest
  EuRoC stamp; predicted at least 99 % of rows within GT1's own 1e-9 on each sequence (the file prints 8 to 10
  decimals); control, the body positions, must match no row.
- Result: hypothesis FAILS as written. Rows within 1e-9: 70.8 % (V2_01), 69.4 % (V2_02), 68.6 % (V2_03); medians
  4.5e-11 m and 4.4e-11, the printing precision; largest 2.0e-7, 4.2e-7 and 1.7e-5 m (V2_03's is entry 6's row 943).
  Control as predicted: no body position within 1e-9 (median 62 mm).
- Reading after the result (post hoc, not a check): on V2_01 all 655 failing rows are among the 672 whose stamp is
  256 ns off EuRoC's, and their median position error, 6.8e-8 m, equals the median distance the camera moves in
  256 ns, 7.9e-8 m. So the authors' file is the camera pose evaluated at the 256 ns-shifted stamp, most likely by
  interpolation in a float pipeline on their side; this is consistent with entry 5, not a proof (their conversion
  code is not in the repository). The frame part of GT1's failure (66 mm, the quaternion as $R_{CW}$) is the lever arm;
  the 1e-9 part is the stamps. GT1 stays open and unchanged.
- Also tested and rejected: float32 arithmetic for $T_{WB}T_{BC}$ (median error 8e-8 m against 4.5e-11 in float64).
- Cost: 15 minutes.

## 9. 2026-12-20 decision: G3, E1, K1, R-V2_01, R-V2_02 retired and replaced; P-GT1 a finding; GT1 open

- Decision (2026-12-20; `decisions.json`): G3 retired (relative error at zero residual is rounding over
  rounding, entry 2); E1 retired (evo on the camera's reference, slamfoundry on the body's, entry 5); K1 retired (three
  runs, entry 7); R-V2_01 and R-V2_02 retired (scored against the body's ground truth, entry 5); P-GT1 a finding
  about the authors' file (one row of 1890, entry 6); GT1 no ruling (entry 8). Each class was checked against the
  code and the earlier entries before acting; no disagreement. `results.json` keeps every check as measured.
- Replacements, written in `validate.py`'s docstring before any of them ran and before the K1r runs existed:
  G3r (U2 = c^T x on held-out draws, seeds 32 to 36; (a) bound 10 x the central-difference rounding floor computed in
  code, full-Hessian known-pass control; (b) J^T W J more than 100 x the full Hessian's error); E1r (both tools given
  the same reference arrays; held out: chapter 35's ORB-SLAM3 SI runs against the body; DPVO against T_WB T_BC;
  1e-6 m and the same pairs; known-fail control with mixed references); K1r (10 new seeds 10 to 19; 113.21 m inside
  the 99 % prediction interval of one run, median within 1.5 x; answerability from the six earlier runs, sd 0.67 m:
  half-width 2.3 m; controls: own median inside, 1.05 x paper outside); R-V2_01r and R-V2_02r (chapter 35's rule on
  the camera's ground truth). R-V2_01r and R-V2_02r rescore the existing runs (only
  K1 was rerun); P-R-V2_01 and P-R-V2_02 had already scored those runs, so they are not held out and confirm
  P-R rather than add evidence. To count as new, they need fresh EuRoC seeds.
- Smoke (V2_01, 400 KITTI images; load 71, 43, 24): G3r, E1r, R-V2_01r PASS; K1r controls PASS on ten 400-image
  runs (3.10 +- 0.51 m). No warning. Old checks failed as before.
- Full run (scoring only; load 50, 51, 48 at the start; the K1r DPVO runs ran under load 26 to 67 at 10 to 16 fps):
  G3r PASS, largest error 8.7e-10 against a bound of 1.3e-8 (ratio 0.07), noisy ratio at least 4e7. E1r PASS, largest
  difference 4e-16 m over 30 ORB-SLAM3 and 22 DPVO runs, same pairs; control 17 mm. R-V2_01r PASS (median 55 mm,
  46 to 66, paper 57); R-V2_02r PASS (median 50 mm, 46 to 79, paper 49). K1r PASS: runs 112.0, 114.8, 110.9, 109.8,
  112.2, 112.2, 113.6, 113.9, 112.9, 115.0 m, mean 112.73 +- 5.69 m; 113.21 m inside, median 112.6 m.
- K1r's spread was 2.5 times the one its answerability used (sd 1.67 m against 0.67 m from six runs), so the
  interval's half-width was 5.7 m, not 2.3 m: K1r could see a gap above about 5 % of 113 m, not 2 %, and its
  must-fail control at 118.9 m fell outside by 0.5 m only. Six runs underestimated the spread; the check was not
  changed.
- Open: GT1 only.

## 10. 2026-12-21 held-out flights MH_01 and MH_03: R-MH smoke FAIL on MH_03's reference (cause found; check stays failed)

- Decision (2026-12-21): R-V2_01r and R-V2_02r rescored existing runs and are labelled rescoring, not held-out
  evaluation. R-MH_01 and R-MH_03 were registered in `validate.py`'s docstring before any run on these flights:
  20 runs each (seeds 20 to 39), camera ground truth, the paper's median of 5 against medians of 5 resampled from our
  runs (99 %), median within 1.5 x, controls. Answerability from the authors' own logged runs: the paper's 5-run median
  alone limits what can be seen to about 30 % of 87 mm (MH_01) and 10 % of 158 mm (MH_03), 75 % and 26 % if the spread
  is 2.5 x larger as K1r's was. More runs of ours cannot lower that floor.
- Smoke (one run per flight, whole flights, seed 90; load 112 at the start, 5 fps): MH_01 PASS (ATE 100 mm, authors'
  median 87; reference against the authors' file 4.2e-7 m). MH_03 FAIL: the camera reference T_WB T_BC differs from the
  authors' MH_03 file by 1.3e-5 m (criterion 1e-6 m at the nearest stamp). ATE 155 mm (authors 159).
- First hypothesis (`mh_ref_cause.py`, written before it ran): near-180 deg body rotations as in entry 6. FAILS: the two
  rows over 1e-6 m have body |q_w| 0.61 and 0.11.
- Second test (same script, post hoc): row 708 (3.2e-6 m) sits 256 ns before a ground-truth row across which EuRoC's
  own track jumps 85 mm in 5 ms; interpolating the camera positions at the image stamp reproduces it to 4.1e-11 m. My
  criterion compared with the nearest row although entry 8 had already found interpolation: mis-specified. Row 0
  (1.3e-5 m, at exactly EuRoC's first stamp): the body position the file implies, (4.631113, -1.786821, 0.577115), is on
  EuRoC's 6-decimal grid but on no point of the distributed track (x is reached between rows 1 and 2, y and z never in
  the first 30 rows). The authors' row 0 came from ground truth that is not this csv; its source is unknown.
- Effect on R-MH: none of ours, which scores against EuRoC's csv. The check stays failed; threshold unchanged.
- The full runs started after this test. The machine rebooted at 11:26 and killed both run series before any run
  finished (no `meta.json`); the two partial `run_00` folders were deleted and the series restarted at 11:37 (load 7).
- Cost: about 30 minutes. Detectable earlier: yes, entry 8 had found interpolation.

## 11. 2026-12-21 GT1: the authors' file rebuilt from EuRoC's; positions explained, 273 quaternions not (open)

- Self-correction of entries 5 and 8. Every row of the authors' files is stamped at a cam0 image time
  (`cam0/data.csv`), and the file holds exactly the images inside the ground truth's span. The 1944 rows "256 ns off"
  are images whose stamp EuRoC itself records 256 ns from the nearest ground-truth stamp. Entry 5's correction ("the
  256 ns are in the authors' file text, most likely a float conversion on their side") was wrong; nothing on the
  authors' side moved a stamp. Detectable on 19 December by comparing the file's stamps with `cam0/data.csv`.
- Test (`gt1_reconstruct.py`, criterion written before it ran; output in `gt1_reconstruct.out`): 66 candidate
  transformations crossed from time (nearest row; linear at the image stamp, weight in int64 ns or float64 s),
  rotation interpolation (slerp; normalised lerp; linear in the absolute rotation vector; linear in absolute Euler
  angles), interpolating body or camera, and three quaternion extractors (scipy; transformations.py eigenvector and
  Shepperd). Pass: every row, all 7 numbers, within half a unit of the last printed digit (+1e-13).
  The rotation-vector and Euler candidates and the transformations.py extractors were added after a first version
  with slerp/nlerp and scipy only reached 4616 rows.
- Result: no candidate passes. Best: body pose linearly interpolated at the image stamp (weight in int64 ns), the
  rotation by linear interpolation of the absolute rotation vectors, moved to cam0 by T_BC, quaternion (w >= 0) of
  R_CW by the eigenvector method: 6166 of 6439 rows. Every position of all 6439 rows is reproduced (largest error
  5.0e-11 m, the printing). This also reproduces V2_03 row 943 (entry 6, P-GT1's finding) to 3.8e-11 m:
  interpolating absolute rotation vectors near 180 deg, where the vector flips, is the mechanism of that row.
- The 1944 stamp-unmatched rows: 1861 reproduced; 82 miss only in the quaternion at a camera |q_w| < 0.1; 1 misses the
  12th significant digit by 1.14 half-units (rounding). Sum 1944. The other 190 misses are stamp-matched rows: 185
  quaternion-only at |q_w| < 0.1, 5 at 1.00 to 1.05 half-units. In all 273 misses the quaternion's w is off by an
  amount that grows as w shrinks (up to 5.7e-7 at |w| = 2e-4), which points to an extraction step on the authors'
  side that takes w from a square root; trace-only and copysign extractors were tried by hand and also fail
  (52 of 122 and 212 of 331 small-w rows). Unexplained remainder: 267 quaternions near w = 0 and 6 last-digit ties.
- Verdict: not established, so not written to `decisions.json`; GT1 stays open with the remainder above. Effect on
  every ATE in this chapter: none, since the ATE uses positions and every position is reproduced.
- The stamp explanation of entries 5 and 8 is corrected by this test.
- Cost: about 90 minutes, a third of it a BLAS thread pool fighting a load of 130 (OMP_NUM_THREADS=1 fixed it).

## 12. 2026-12-21 MH_03 runs: a second GPU worker, one OOM hang; GT1 quaternion remainder tested further (open)

- `run_dpvo_tail.py` (added later): a second worker that runs MH_03's missing run indices from run_19
  downwards with run_dpvo.py's exact per-run command, seed (20 + index) and meta.json (plus `"worker"`), and stops
  once the main loop is within two indices. It ran runs 09 to 19 (exit 0, 26 to 27 fps on an idle GPU); the main
  loop ran 00 to 08. Protocol unchanged; the per-run fps differ with load and are not used by any check.
- Run 05 (seed 25) hit CUDA out of memory at 11:59 when another job filled the GPU, and its worker hung for 1.5 h
  (0 % CPU; a DPVO image-loader child kept run_dpvo.py's stdout pipe open). Found by its log ending in
  `torch.OutOfMemoryError` and no `meta.json`. The worker and its two orphaned multiprocessing children were killed;
  run_dpvo.py recorded exit -15 and went on; run 05 was then rerun by run_dpvo.py itself, which reruns any index
  without exit 0. My first rerun omitted the lab's `DPVO_PYTHON`/`DPVO_PYTHONPATH` exports and failed at once
  (exit 1, `No module named 'numpy'` in the empty default venv); rerun with the exports of the Lab section, as
  every other run. Not a DPVO result; no check reads a failed run.
- GT1 (`gt1_quat_cause.py`, post hoc, output `gt1_quat_cause.out`): 190 of the 273 misses are stamp-matched rows, so
  the remainder lies in EuRoC q_WB -> camera quaternion alone, without interpolation. On those 4495 rows, 2 inputs
  (raw, normalised) x 3 builds (homogeneous or 1 - 2(y^2 + z^2) matrix, quaternion product with q_BC) x 2 inversions
  x 6 extractors: best 4311 of 4495 (baseline 4305). Rounding R_WC or R_CW to 8 to 12 decimals before extraction:
  every variant worse (best 5885 of 6439). On the missed rows the authors' quaternion is a different rotation from
  the rebuilt one, by up to 1.1e-6 rad, growing as 1/|w| (angle x |w| about 2e-11 to 2e-10), while positions agree
  to 5e-11 m; the implied trace error does not follow EuRoC's quaternion norm error (correlation 0.05). Unexplained
  remainder unchanged: 267 quaternions near w = 0 and 6 last-digit ties; of the 1944 stamp-unmatched rows, 1861
  reproduced, 82 quaternion-only near w = 0, 1 tie (sum 1944). GT1 does not meet the standard and is not written to
  `decisions.json`.
- Cost: about 40 minutes.

## 13. 2026-12-22 Text errors found in the review (corrected; no check, code or result changed)

- Truncated unrolling: the text said DPVO's two-step gradient is off by $\rho^2$ times the Gauss-Newton error.
  @eq-learned-trunc with $K = 2$ gives $\rho^1$, and the lab's own errors agree (2.0e-2 at $K = 1$, 4.0e-4 at $K = 2$, $\rho$ = 0.020).
- V2_02 against M3: the text said M3's 50.6 mm lies above four of five DPVO runs and that DPVO is better there. The
  runs (52.2, 50.0, 45.6, 45.6, 79.3 mm) put three below and two above, medians 0.6 mm apart. Now "order nothing".
- MH_03: "a published value a tenth above ours would have failed" is false. Median 146.3 mm, band 123 to 170 mm:
  161 mm is inside. The band excludes a fifth either way.
- KITTI: 111.8 m is 1.2 % below 113.21 m, not "within 1 %"; the ratio is now read from the results.
- KITTI cause: K2 (rotation drift) cannot see flow errors on near points, so "not a new failure of learned matching"
  went further than the test. Reworded.
- DROID-SLAM's first two poses are held at run time too [pdf p. 6]; the table and text had this for training only.
- Handbook page of the fronto-parallel patch was wrong (401, it is 400); DPVO's own page is cited instead.
- Two formulas had lost their backslash commands to control characters (`\varepsilon`, `\text`, `\top`).
- V2_02 against M3, 28 December 2026: chapter 20's window takes its Jacobians at first estimates now, and its V2_02 value went from 50.6 to
  43.9 mm, below all five DPVO runs (45.6 mm is the lowest). Six tracking runs of M3 give 37.2 to 49.1 mm, two of them above 45.6 mm. The text
  still says "order nothing", with the new reason. No DPVO run was repeated.
