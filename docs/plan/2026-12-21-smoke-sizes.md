# Smoke sizes: what still runs at full size, and proposed reductions (2026-12-21)

Status: proposal for the owner. Nothing here is changed in any validate.py.

The owner's rule is "real everything, small amount". Every row below keeps every code path and the real data, and it
shrinks only a count. Seconds saved are estimated from the runs measured today, after the speed fixes (opt.PoseGraph
stacked, the pose/lie hat regression fixed, BLAS capped at one thread), at load 10 to 65 on 32 cores. Under load 100 or
more, multiply them by about 3.

Smoke wall times now (same load):

| chapter | before | now |
|---|---|---|
| 05 | 4561 s | 194 s |
| 07 | 2142 s | 503 s |
| 13 | 1534 s | 441 s (profiled run) |
| 14 | 1623 s | not re-measured |
| 25 | 1686 s | 2022 s, measured at load 75 to 190 before the fixes; the fixes do not touch it |
| 26 | 1535 s | not re-measured |

| # | item | smoke now | proposed | criterion or known answer that reads it (validate.py) | can it still fail? (arithmetic) | est. saved |
|---|---|---|---|---|---|---|
| 07-a | tilt sweep, Monte Carlo per tilt (tilts 1, 5, 20 deg) | 100 calibrations x 3 | 25 x 3 | None. `tilt_mc_*`, `tilt_cap_*` are values only (no `R.check` reads `mc_curve`). | Nothing to fail. The SD of a sample SD at n = 25 is 1/sqrt(48) = 14 %, enough to show the curve's shape. | ~240 s of the 320 s section |
| 07-b | C4 Monte Carlo | 200 calibrations | 100 | "C4 Monte Carlo spread = covariance", `0.8 < mc_ratio < 1.25` | The SE of a sample-SD ratio is 1/sqrt(2(n-1)). At n = 100 that is 0.071, so the band edges sit at -2.8 and +3.5 SE: about 0.3 % false failure. A covariance off by 1.5x (ratio 0.67 or 1.5) still fails with probability >0.96. At n = 200 the edges are at -4.0 and +5.0 SE. | ~45 s |
| 14-a | sweep seeds | `SEEDS = [0, 1, 2]`: 48 jobs per graph (2 policies x 8 ratios x 3 seeds), 9 methods each | seed 0 only: 16 jobs per graph | P2 "GNC-TLS on intel, random, every seed at every ratio up to 40 %: deviation at most 0.1"; P3 "DCS on intel, random and group, every seed at every ratio"; P4 "PCM on KITTI, random, every seed at every ratio: no false loop closure accepted"; M1 "every KITTI consistency graph of the sweep". | Each is an any-draw-breaks check. Its power to catch a method that breaks in a fraction p of draws is 1 - (1-p)^n. P2 (6 ratios): n = 18 gives 0.98 at p = 0.2; n = 6 gives 0.74. P3: n = 48 gives 1.00 at p = 0.1; n = 16 gives 0.81. A deterministic break (p = 1) is caught either way. The docstring already says 3 seeds "cannot resolve a break rate". | Measured jobs (one process): M3500 236 s, KITTI 76 s, intel 54 s. 32 x 366 s = 11,700 CPU-s, about 420 s wall on 28 workers |
| 14-b | P1r held-out seeds | `P1R_SEEDS = [3, 4, 5]` x 5 ratios, SC only, M3500 | seed 3 only | "P1r" (registered 2026-12-20), SC on M3500 | Same any-draw arithmetic: n = 15 to 5. A deterministic break is still caught. | 10 SC solves on M3500, ~60 s wall |
| 14-c | M2b post-hoc draws | 400 KITTI draws | 100 | "M2b (post hoc) M2 over 400 noise draws", band [0.5, 2] % | At 1560 pairs per draw, 100 draws give 156,000 pairs. The binomial SE at 1 % is 0.025 %, or about 0.1 % with pair correlation, well inside the band. The docstring's 30 % covariance error (0.13 % or 4.5 %) still fails. | small: these run beside the sweep in the pool |
| 25-a | C6r/C9r held-out stretch | frames 1700 to 4540 (2840 odometry pairs) | frames 2300 to 3499 (1200 pairs) | C6r "mean NEES within [1.5, 6] ... measured by a three-cornered hat on 100 other steps"; C9r "pose-graph ATE RMSE at most the 95th percentile of 100 Monte Carlo oracle graphs". The code comment says "Smoke and full run compute these two checks identically", so this row changes a registered design and the owner must rule on it. | C6r: N6 = 200 test steps still fit in 1200, so its SE (sqrt(6/100) = 0.25) is unchanged. C9r needs loop closures. By ground truth, all 20 loop candidates of the held-out stretch lie at frames 3260 to 3450 against 2340 to 2470, and all fall inside 2300 to 3499. A shorter graph has a smaller ATE spread, so C9r's 95th percentile is recomputed on the same smaller graph; its 5 % false-failure design is unchanged. | 1640 pairs x ~0.8 s / 8 workers, about 165 s (about 500 s at load 150) |
| 25-b | worker count (not a size) | `NP = min(8, cpu)` | `min(24, cpu)` | none (pmap preserves order; each item is independent) | Results are unchanged. | Up to 3x on pmap stages on an idle machine, nothing at load > 32 |
| 13 | none proposed | KITTI cut to 2500 frames; iSAM2 benchmarks and 20 seeds unchanged | none | n/a | The profile shows SuperLU factorisation 36 %, order_study 15 %, b3b 11 %, min_degree_order 10 %: no single oversized count. | none |
| 26 | none proposed | frames 0 to 1199 (880 m), 10 variants in parallel | none | "every KITTI segment length fits": the 800 m segment needs about 1110 frames | Cutting to 1110 frames saves at most 7 %, and K1 (devkit agreement) loses its 800 m segments below that. | none |

Not smoke-size items, for the record:
- ch05's NMC = 1000 is the same in smoke and full. After the opt fix the whole smoke takes 194 s, so no change is needed.
- ch07's Zhang Z1/Z2/Z2r (300 three-view calibrations) take 24 s now.
