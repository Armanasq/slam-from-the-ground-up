# Contributing

Corrections are welcome as [issues](https://github.com/Armanasq/slam-from-the-ground-up/issues) or pull requests. For an
error in the text, name the section and, if you have one, the source and its page.

## A change to the library

- a test compares with an answer that does not come from `slamfoundry`: a hand calculation, a closed form, SciPy, GTSAM,
  evo, or data with a known truth
- its input is one for which right and wrong differ: $f_x \ne f_y$, a turned camera, a weight that is not 1, a covariance
  that is not diagonal. `python tools/plant_faults.py tests/test_yours.py` shows which of 75 known mistakes a test sees
- the published numbers come from the NumPy code. A change that moves one of them needs a rerun of the chapter
- compiled kernels follow [their own rules](docs/native-kernels.md)
- a module imports only from its own layer or a lower one ([architecture](docs/architecture.md))

```bash
python -m pytest -q
python tools/smoke_install.py
python tools/lint_prose.py
python tools/check_snippets.py       # the code on the page is the code in slamfoundry
```

Run these before a push. GitHub only checks that a clean install works and that the main tests pass, and publishes the web pages. The PDF
takes much longer and is made on request: `gh workflow run publish.yml -f pdf=true`. So are the wheels for Linux, one per Python from 3.10 to 3.14, each
tested against NumPy where it was built: `gh workflow run wheels.yml`. They stay with the run as files; nothing is published.

## A chapter

`chapters/NN-slug/` holds the text (`index.qmd`), the method from an empty file (`scratch.py`), the lab (`validate.py`),
the reader's exercise (`exercise.py`) and the errors met on the way (`ledger.md`).

- a measured number in the text is `{{< var chNN.key >}}`, read from `results.json`, never typed
- a claim from a source carries the citation and the PDF page
- `python validate.py --smoke` runs the same code on fewer frames and comes before the full run
- a check that fails keeps its FAIL in `results.json` and is explained in the chapter. Its threshold does not change after the result is known
- a check that could not have passed as written is retired: `decisions.json` says why, and a replacement with an `r` at the end of its name is
  written before it runs, on data not looked at before

## Before writing a check

Of the 118 checks that failed across the first full course, about 9 were bugs in the course's code and about 90 were
checks that could not have passed as written (counted on 20 December 2026). Each rule below comes from those. Write
the answers in the check's docstring, before the first run.

1. Derive the bound, never guess it: from a hand value (and compute that value in code from its formula, never
   retype it), a measured instrument floor, or a stated tolerance of the reference. A bound with no derivation is not
   a check (02 S1, 15 H2, 32 H1, 08 K2, 36 A1).
2. Measure the reference's own error first and put the bound above it: ground truth (KITTI's revisits, EuRoC's Vicon),
   a tool's output precision (the devkit's `%f`), a library's approximation (GTSAM's BetweenFactor Jacobian and
   near-pi Logmap, OpenCV's unseeded RANSAC and unrefitted E) (05 G1, 10 V3, 25 C6, 28 M1).
3. Compare like with like: the same frame (EuRoC body vs camera ground truth), the same protocol (loop closing on or
   off, inlier metric, vocabulary size, RPE composition order), the same duplicates removed (31 GT1, 20 M3, 15 V1,
   35 E1).
4. Check answerability with numbers: the sample (runs, seeds, pairs, frames) must resolve the effect against the
   run-to-run spread, with paired differences where the design allows. One seed, three runs or twenty pairs rarely
   can; identical seeds are not runs (20 W1, 31 K1, 11 X2, 29 A1b).
5. Check the premise on the data before relying on it: "static" windows that move, a "degenerate" simulation with a
   lever arm, a culling rule that never fires, a tracker that cannot bridge a gap (18 B1, 20 I2, 16 A3, 17 D3).
6. Use first-order predictions only inside their regime: fixed associations, small noise, white noise, no absorption
   by other states; otherwise predict by Monte Carlo (24 R6, 33 H1, 34 P9, 22 L6).
7. Pick a statistic that can see the effect: a median hides an episode, a relative error at zero is 0/0, a per-slot
   metric cannot see duplicates, the last pose is not the worst pose (29 F2, 31 G3, 06 X2, 06 E1b).
8. Make the code do what the check's sentence says, and test the check itself on a case with a known outcome (one that
   must pass, one that must fail) before the real run (32 L4, 29 R1b, 28 M2).
9. Time with care: wall-clock slopes on a shared machine measure the load; count operations, or take the best of N on
   an idle machine and record the load (06 Q1a, 13 I2).
