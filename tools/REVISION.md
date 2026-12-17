# Revising a published chapter

A brief for revising a chapter that is already in the book, to the "Teaching" and "Writing" sections of
`AUTHORING.md`. The chapter's measurements, checks and ledger stay as they are: this pass changes how the chapter
teaches, not what it found.

## Read first

`AUTHORING.md` (all of it, then "Teaching" and "Writing" again), `AGENTS.md`, `../writting-rules.md`,
`../human_vs_machine.md`, the chapter's `index.qmd`, `validate.py`, `exercise.py`, `ledger.md`, `results.json`, the
`slamkit` module it adds, and the chapters it builds on (the prerequisites line names them).

## What to add, where it teaches best

- the prerequisites line under the task list
- one worked example done by hand on the page with real numbers, before the general code, and a sentence saying the
  code reproduces it (check that it does, with a throwaway script in your scratch folder)
- "predict before you run" tips, at least two in the chapter
- a short call site of the chapter's `slamkit` functions with real arguments and the output it prints (run it; paste
  the real output)
- a section "When your numbers disagree", built from `ledger.md` and the failures the chapter met: symptom, smallest
  separating test, cause, fix, written as a diagnosis method the reader can reuse
- a closing "Where this stops" paragraph: the assumption that breaks first, the chapter that relaxes it, and the
  closest source cited in the chapter with one sentence on what the chapter does that the source does not
- inline `[@key, p. N]` at each claim; check the page of any citation you move or add against the PDF

## What to rewrite

Read the chapter as a reviewer who did not write it, against `../human_vs_machine.md` section 4. Replace sentences
that could appear unchanged in another book with the specific fact, or cut them. Cut paragraph openers that announce a
topic and closers that summarise. Where a paragraph is a string of facts, add the "because" and "so" that connect them.
Keep the voice of a senior engineer at a whiteboard, impersonal (no "I"; "the chapter", "the lab", or "we" for a step the reader
and the book take together). Do not pad: a section gets longer only when it gains content.

## What must not change

- check names, thresholds, outcomes, `ledger.md` entries, `results.json` (do not rerun `validate.py` unless you add
  a figure or a `data/*.json` for a new interactive figure; then rerun the full run and confirm every check outcome is
  unchanged, and say so in your report)
- cross-reference labels that other chapters use (`grep -r "@label" chapters/`); new labels are unique across the book
- every measured number stays a `{{< var chNN.key >}}`; numbers in a hand example are computed in the text and may be
  typed
- `slamkit` modules: if a call site shows a bug, report it, do not fix it

## Before handing back

```
python tools/lint_prose.py chapters/NN-slug/index.qmd       # 0 findings
python tools/check_snippets.py chapters/NN-slug/index.qmd   # 0 not found
python chapters/NN-slug/exercise.py --reference             # all agree
```

Render a scratch copy of the project (never the real one, never `quarto publish`) with
`quarto render --to html`, check for warnings, look at the changed pages with headless Chrome, and fix what you see.
No git commits, no installs. Touch only the named chapters' files.

Report, under 300 words per chapter: what you added (by section), what you cut or rewrote and why (two or three
examples, before and after), anything in the chapter you believe is wrong but did not change, and the checks above.
