# Writing a chapter

This is the standard every chapter of the course is written to. It sits beside `AGENTS.md`, whose rules still apply.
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
  exercise.py      the reader's lab: functions to fill in, then a comparison of their numbers with the book's
  refs.bib         new bibliography entries for this chapter (keys already in ../../references.bib are reused)
  ledger.md        one entry per failed check: what failed, the test that found the cause, status (open)
  figures/         PNGs written by validate.py
  data/            small JSON for interactive figures, written by validate.py through Results.data()
  media/           short MP4s (under 5 MB each) written by validate.py, when motion is the lesson
slamkit/<module>.py   new library code for this chapter (one module, named in the chapter brief)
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

## Writing

Follow `../writting-rules.md` and `../human_vs_machine.md`. The voice is a senior navigation engineer explaining to a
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
writes `results.smoke.json`. Run the smoke first; a smoke FAIL stops the work until a test finds its cause. A full-run
FAIL is never fixed by changing the check or the threshold: it stays in `results.json`, gets an entry in `ledger.md`,
and the chapter shows it. A check added after seeing results is labelled `(post hoc)` in its name. Warnings during a
run (NaN, overflow, dtype, convergence) are findings: investigate them.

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
quarto render chapters/NN-slug/index.qmd --to html     # no warnings; then look at the page
```

A chapter not yet listed in `_quarto.yml` renders without the project's variables ("Unknown var"). To look at the
page, copy the project to a scratch folder, add the chapter to the copy's chapter list, and render the copy. Add
`bibliography: [../../references.bib, refs.bib]` to the chapter's front matter for that render; `tools/integrate.py`
removes it when the chapter joins the book. Never edit the real `_quarto.yml`.
