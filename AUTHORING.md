# Writing a chapter

This is the standard every chapter of the course is written to.
Chapters 01 and 02 are the worked examples: read both, and their `validate.py`, before writing a new one.

## What a chapter is for

A reader finishes a chapter able to do something they could not do before, and has evidence that they can: their own
code, run on real data, gives the numbers the book gives. A chapter earns its place by what a reader cannot get from the
first page of a web search. Each one carries at least two of these, stated in the text where they occur:

- a derivation taken one step further than the usual presentation, ending in a number the lab then measures
- a measured failure on real data, with the test that found its cause
- an implementation checked against an independent answer (a second library, a printed value in a paper, a hand
  calculation, a second sensor), with the size of the disagreement
- a place where two standard sources disagree (sign convention, ordering, a definition), each cited with its page, and
  which one the course follows and why
- an engineering judgement with its evidence: which choice matters on this data and by how much

Generic background that any tutorial covers is cut or kept to one sentence with a citation. The idea behind a method
comes before its equations: what problem it answers, what the author had to give up, what would break without it.

## Files

```
chapters/NN-slug/
  index.qmd        the chapter
  validate.py      the lab: runs the chapter's code on real data, makes the checks, writes results.json and figures
  scratch.py       the chapter's method from an empty file, shown in "Write it yourself" (tools/scratch.py)
  exercise.py      the reader's lab: functions to fill in, then a comparison of their numbers with the book's
  refs.bib         new bibliography entries for this chapter (keys already in ../../references.bib are reused)
  ledger.md        one entry per failed check: what failed, the test that found the cause, status (open)
  figures/         PNGs written by validate.py
  data/            small JSON for interactive figures, written by validate.py through Results.data()
  media/           short MP4s (under 5 MB each) written by validate.py, when motion is the lesson
slamkit/<module>.py   new library code for this chapter (one module, named in the chapter plan)
tests/test_<module>.py  unit tests of that module against independent answers
```

Do not edit `_quarto.yml`, `references.bib`, `LEDGER.md`, `README.md`, `index.qmd`, other chapters, or an existing
`slamkit` module. If an existing module has a bug or lacks a function you need, put the function in your own module,
and name the problem in your report so it can be fixed in one place.

## The chapter text (`index.qmd`)

Front matter and the top of the page, in this order:

```
# Title {#sec-slug}

::: {.callout-warning appearance="simple"}
Checks: {{< var chNN.status >}}. See the lab section and LEDGER.md.
:::
```

(The callout only when a check failed; otherwise a one-line `Checks: {{< var chNN.status >}}` note in the lab section.)

Then a short list of what the reader can do afterwards, as tasks. After that the structure follows the material: a
chapter on a derivation reads differently from a chapter on a sensor or on a system. Use what teaches best:

- equations: numbered (`$$ ... $$ {#eq-name}`), derived from assumptions the reader can check, each step short enough
  to follow; the code that implements an equation names it in a comment (`# eq-exp-so3`)
- code: the real functions from `slamkit`, shown with `filename="slamkit/<module>.py"` so `tools/check_snippets.py`
  can confirm the book shows what the library runs; show the part that carries the idea, not boilerplate
- figures: from `validate.py`, palette and rules in `chapters/_common.py` (`C`, `REF`); every figure has a caption
  that says what to look at, and identity never rests on colour alone (direct labels or line styles)
- interactive figures: an `{ojs}` cell when moving a parameter is the lesson (a gain, a noise level, a threshold,
  an angle near a singularity). Data comes from `data/*.json` through `FileAttachment`. Wrap the cell in
  `::: {.content-visible when-format="html"}` and give the PDF a static figure in
  `::: {.content-visible when-format="pdf"}`. Use Observable Plot (`Plot`) and `Inputs`; no extra libraries
- diagrams: `{mermaid}` for pipelines, data flow, dependency between steps, state machines
- video: `{{< video media/name.mp4 >}}` inside an html-only block, when motion is the point (a filter's particles,
  ICP iterations, a pose graph relaxing); write it with matplotlib's FFMpegWriter in `validate.py`
- tables: numbers from `results.json`, aligned, with units in the header
- `::: {.panel-tabset}` when the same result has two views (plot and table, two datasets, two conventions)
- callouts sparingly: `callout-tip` for "predict before you run", `callout-warning` for a trap with a real cost,
  `callout-note` for a side derivation the reader can skip

Cross-reference labels (`#fig-`, `#eq-`, `#tbl-`, `#sec-`) are unique across the whole book: include a word from the
chapter's topic (`#fig-icp-basin`, not `#fig-basin`). `tools/integrate.py` reports duplicates.

Every measured number in the text is `{{< var chNN.key >}}`. Never type a measured number.

Every claim from a source carries `[@key, p. N]` with the PDF page, and the passage was read for this chapter. Citations
render in the margin. Books and papers on disk: see `../kb/sources.yaml` (the SLAM Handbook, Barfoot 2nd edition, Gao's
14 Lectures, Solà's micro Lie theory and quaternion notes, Sturm, Geiger, Umeyama, Cadena). Read PDF pages with `pdftotext
-f N -l N -layout` or render them to images when the page is scanned. Papers not on disk may be fetched into
`../kb/papers/KEY/` with a `SOURCE.yaml` (url, sha256, date fetched). Do not copy text or figures from books.

The lab section ends the chapter: what `validate.py` runs, its checks in a table (name, what is compared, the
independent answer, the threshold, written before the first run, outcome), the failure shown, then how the reader runs
`exercise.py` and what agreement looks like. Then exercises: most ask the reader to predict a number before measuring it.

## Teaching

The reader may start from zero and should leave able to work alone: to build the method, to tell when it is wrong,
and to find out why. Every chapter carries these, placed where they teach best rather than as a fixed template:

- a prerequisites line under the task list: the sections of earlier chapters it uses, by cross-reference, and one line
  of what to revisit if those are shaky
- one worked example small enough to do by hand (two poses, three points, a 2×2 matrix), done on the page with real
  numbers, before the general code; the code then reproduces the hand result, and the text says so
- at least two "predict before you run" tips (`callout-tip`): the reader commits to a number or a shape, then the
  figure or the lab shows it
- the code a reader needs to use the module, not only its internals: a short call site with real arguments and the
  output it prints, beside the `slamkit` function it calls
- a section titled "When your numbers disagree", built from this chapter's ledger and the failures the work met: each
  entry is a symptom the reader will see, the smallest test that separates the causes, the cause, and the fix. This is
  where the reader learns diagnosis; write it as a method they can reuse on a problem the book never shows
- a closing "Where this stops" paragraph: the assumption that breaks first in practice, the chapter that relaxes it,
  and the closest source actually read for this chapter with one sentence on what this chapter does that the source
  does not

Inline citations carry the page (`[@key, p. N]`) at the claim, not gathered at the end of a paragraph.

## The workshop

`workshop/` teaches the reader to write the system without `slamkit`. Edit the text in `workshop/src/` and the code in
`workshop/myslam/`, then run `python workshop/expand.py`, which copies the code into the pages and fails when a function is shown
nowhere or twice. `workshop/validate.py` rebuilds the system from the pages alone and runs it on KITTI 00.

## Write it yourself (`scratch.py`)

Each chapter has a section "Write it yourself" (`{#sec-<topic>-write}`), placed before "When your numbers disagree", in which the
reader writes the chapter's method from an empty file. `scratch.py` beside `index.qmd` is our version: numpy, scipy and cv2 only,
never `slamkit`, 120 to 250 lines, at most 76 columns, a few seconds to run. Chapter 05 is the model to follow.

- time the file with `OPENBLAS_NUM_THREADS` unset, as a reader runs it. numpy with 32 threads made chapter 00's small matrices take 40 s
  instead of one; the files that suffer set `os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")` before they import numpy
- the section goes in steps. A step says what to write, the shapes that go in and out, and shows the test; our version
  is in a folded `callout-note` titled "Our version", followed by the reasons for its choices
- say what only someone who has written it knows: the usual bug and what it looks like, the order to build things in,
  which test catches what, what to print. Leave out what the workshop or an earlier section already teaches, and link to it
- a test compares with an answer that does not come from this code: a hand calculation, a closed form, scipy, a
  documented value, noise-free data with a known truth, or a numeric derivative. Plant the usual bug and see the test fail
- the last step breaks the method on purpose, with a failure that was run and not guessed, and prints it in `main()`
- after the failure comes its repair, in a closing step "What a mature system does". Name the cause of the failure and the remedy that
  removes it: a better model, a check before the result is used, a different algorithm. When it fits in some thirty lines, write it, run it on
  the same failure and print the row in `main()`. Otherwise point to the chapter or the `slamkit` function that has it. Say what the remedy costs and
  what it still does not solve. A remedy that was tried and did not help is reported as that. Raising a threshold until the demo passes is no remedy.
  What another system does is stated only from a source the chapter already cites
- every claim about what happens (a bug's effect, a failure, a speed) is run before it is written. In chapter 05 two of the first
  draft's claims were false
- write `<<name>>` on its own line for a function or test, `<<header>>`, `<<run>>` and `<<output>>`, then run
  `python tools/scratch.py NN`. It fills them in, refreshes them later, runs the file alone with warnings as errors, and fails
  when a piece of the file is missing from the page. Quote no number in the text that `main()` does not print, unless
  a test or the text says how to get it

## Writing

Before handing back, read the chapter sentence by sentence, as a reviewer
who did not write it: a sentence that could appear unchanged in another book is replaced with the specific fact or
cut; every claim has a number, a condition or a citation; no paragraph opens by announcing its topic or closes by
summarising itself. Avoid the opposite mistake too (choppy fact lists with no "because" or "so" between them).

The voice is a senior navigation engineer explaining to a
capable colleague: plain words, concrete numbers, decisions with their reasons. In particular:

- no em dashes, no full stop at the end of a list item, no bold lead-ins, no exclamation marks
- no stock transitions (moreover, furthermore, additionally), no inflated words (crucial, leverage, delve, robust and
  scalable), no "not only ... but also", no "it is important to note"
- paragraphs differ in length because their content differs; not every section has a list
- claims are as strong as the evidence on the page and no stronger

`python tools/lint_prose.py chapters/NN-slug/index.qmd` must report 0 findings. It catches only what a script can
see; the rules apply to the rest.

## The lab (`validate.py`)

Start from chapter 02's script. The checks are written in the script before the first run, each with an independent
known answer. `--smoke` runs the same code on the same data with fewer frames (never fewer runs of a statistic) and
writes `results.smoke.json`; its figures, data and media go to `smoke/`. Write every output through
`R.fig`, `R.data` or `R.out("media")`, never to a path of your own, so a smoke run cannot overwrite what the book shows. Run the smoke first; a smoke FAIL stops the work until a test finds its cause. A full-run
FAIL is never fixed by changing the check or the threshold: it stays in `results.json`, gets an entry in `ledger.md`,
and the chapter shows it. A check added after seeing results is labelled `(post hoc)` in its name. Warnings during a
run (NaN, overflow, dtype, convergence) are findings: investigate them.

### Owner rulings on failed checks

Only the owner rules on a failed check. A ruling is recorded in `chapters/NN-slug/decisions.json` (format in
`tools/collect_results.py`); `results.json` stays the measured record and is never edited by hand.

- `finding`: the failure is a true fact about an outside reference (ground truth, a tool, a library, a paper). The
  text presents it as a finding with its evidence, not as an open failure
- `retired`: the check could not pass as written. It is replaced by a new check, named after it with an `r`
  (`K3` → `K3r`), that obeys "Before writing a check". The replacement's docstring states its derivation and its
  data, which must be data the replacement's author has not looked at: other seeds, another frame range or another
  sequence, declared before the run. It is labelled `(registered after the owner's ruling of YYYY-MM-DD)`, and its
  result stands whatever it is. A check that already exists as a `(post hoc)` companion may serve as the design, but
  it must be rerun on such data to count
- a failure that is a real limit of the method gets no ruling: it stays open and the text says what it shows

### Before writing a check

Of the 118 checks that failed across the first full course, about 9 were bugs in the course's code and about 90 were
checks that could not have passed as written (triage of 20 December 2026). Each rule below comes from those. Write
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

Data paths come from the environment (`set -a; source .env.local`): `SLAM_KITTI`, `SLAM_EUROC`, `SLAM_EXTRA` (a
folder outside the repository for fetched datasets and caches). A full run should finish within about ten minutes;
use a declared subset of frames when a method is slow in Python, and say so in the text.

## The reader's lab (`exercise.py`)

A file the reader edits. It holds the chapter's key functions with their bodies replaced by
`raise NotImplementedError("eq-name: ...")` and a hint, then runs the same measurement as `validate.py` on the
reader's functions and calls `_common.compare(rows, __file__)` to print their numbers beside the book's. With
`--reference` it uses the `slamkit` functions instead; that run must print "all agree", which is how we know the
harness itself is right. Keep it under about 150 lines and fast (under a minute).

## Before handing a chapter back

```
set -a; source .env.local; set +a; source .venv/bin/activate
python chapters/NN-slug/validate.py --smoke && python chapters/NN-slug/validate.py
python chapters/NN-slug/exercise.py --reference
python -m pytest -q tests/test_<module>.py
python tools/collect_results.py
python tools/lint_prose.py chapters/NN-slug/index.qmd
python tools/check_snippets.py chapters/NN-slug/index.qmd
python tools/build.py html --only chapters/NN-slug/index.qmd --out /tmp/page   # no warnings; then look at the page
```

A chapter not yet listed in `_quarto.yml` renders without the project's variables ("Unknown var"). To look at the
page, copy the project to a scratch folder, add the chapter to the copy's chapter list, and render the copy. Add
`bibliography: [../../references.bib, refs.bib]` to the chapter's front matter for that render; `tools/integrate.py`
removes it when the chapter joins the book. Never edit the real `_quarto.yml`.
