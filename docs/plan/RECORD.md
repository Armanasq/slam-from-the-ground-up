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
| 2026-12-21 | No GPU backend | profiling: the hot spots are Python overhead on 3x3 to 6x6 blocks |
| 2026-12-22 | A citation is accepted when `tools/check_citations.py` finds its quote on the page it names | "the passage was read" was a rule nobody could test |
| 2026-12-22 | UI changes are issues in Armanasq/coursebook, not edits here | owner's rule |

## State

| Work | State | Evidence or plan |
|---|---|---|
| 37 chapters | written, not pushed since the 2026-12-21 direction | `git log origin/main..` |
| `slamkit` phases 0 and 1 | done | design doc C.5, C.6 rows 0.1 to 1.3 |
| `slamkit` phase 2 (factors, solver, gauge report) | in progress | design doc rows 2.1 to 2.6 |
| ch16 and ch17 full runs after the descriptor change | in progress | `chapters/16-keyframe-slam/ledger.md` |
| Citations and review, all chapters | in progress | `review/` |
| Restructuring for teaching | after the reviews | `2026-12-21-gap-analysis.md` and `review/` |

## Known defects

- Descriptor overwrite during tracking, fixed in `system.py`, still in `vo.py`, `ba.py` and `dynamic.py`
- Chapter 25, C6r: NEES is 18.8 in frames 2300 to 3499 and 1.97 outside; cause unknown
- Timings to repeat on an idle machine: 12 T1, 06 Q1a, ch19, `m2_baseline`
- Chapters 15 and 29 lack independent data: TUM was unreachable
- Chapter 35: MH ORB-SLAM3 serial runs, R-st_v202r and R-mi_v201r not run
