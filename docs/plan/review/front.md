# Review: front pages `index.qmd` and `roadmap.qmd` (2026-12-22)

Review only; neither page was edited.

## Findings, most serious first

1. `index.qmd:101-104` says the EuRoC figures "show numbers derived from it, not its images", and `README.md:55-56` says "no EuRoC
   images are reproduced". Both are wrong. `chapters/07-cameras/figures/euroc-undistort.png` (committed, shown at
   `07-cameras/index.qmd:325`) is a V2_01 camera frame beside its undistorted copy. Chapter 27 draws event images from two
   V2_01 frames (`27-radar-events/index.qmd:458`). Fix: correct both sentences and settle finding 2 first.
2. `index.qmd:103` says the EuRoC licence "had not been confirmed". It can be: the DataCite record of DOI
   10.3929/ethz-b-000690084 gives "In Copyright - Non-Commercial Use Permitted" (rightsstatements.org, InC-NC 1.0), read today.
   State it, credit the authors beside the chapter 7 figure, and label those figures non-commercial. The owner decides
   whether to keep them or replace them with own photographs.
3. `index.qmd:29` and `:52`, "checks written before the code first ran", and `:81-82`, "each written down before its first run".
   Chapters 34 and 35 label some checks post hoc, and chapters 32 to 36 have replacements written after a failure. The claim is
   the first thing a visitor reads and the ledgers contradict it. Say: "checks, with their thresholds fixed before the
   run they judge; the ones written later are marked".
4. `index.qmd:86-87`, "the text cannot quote a number the code did not produce". It can: chapter 34 printed output from before a
   code change and chapter 35 typed a ratio (both corrected today). Say that quoted results are read from `results.json`, and have
   the build compare printed output blocks with a fresh run.
5. `index.qmd:91`, "two public datasets", KITTI 00 and EuRoC V2_01 to V2_03. The labs also read EuRoC MH_03 (chapter 31), V1_02
   (36), TUM RGB-D and TUM-VI files, and pose graphs (sphere2500, M3500, garage, CSAIL). A reader who downloads the two named
   sets finds labs that do not run. Fix: a table of data by chapter with size, licence and the `tools/fetch_data.py` command.
6. Nothing tells the reader what they will have at the end or how long it takes. The aim is a person who can build, diagnose and
   design a SLAM system alone; the page promises checks. Add three lines: the system assembled by chapter 16, by chapter 20 and by
   chapter 26, with the measured error of each (from `results.json`), and an estimate of hours for each part.
7. `roadmap.qmd` is a list in one order. It has no routes. Prerequisites are named in every chapter but not collected, so a
   reader who wants LiDAR odometry cannot see that chapters 03, 05, 18, 19 and 24 come before 26. Add three routes (visual,
   visual-inertial, LiDAR), each ending in a working system, and a dependency graph.
8. `index.qmd:71-73` promises that no robotics is assumed. Chapter 03 on needs derivatives of matrix functions, and chapter 04
   needs Gaussian conditioning. "Basic probability" is too weak. Name a self-test of five questions with answers.
9. The page has no word on what the course does not teach: no C++, no ROS node beyond chapter 17's reading, no GPU front end,
   dense mapping only in part. The gap analysis lists these; the visitor should see them before starting.
10. `index.qmd:55` types "37" by hand in the classic profile, while the other profile uses `{{< roadmap chapters >}}`.
11. `README.md:12` sends the reader to `../TOC.md`, which is outside the repository. The link is dead for everyone else.
12. `burri2016euroc` is cited for the dataset although its entry says the paper was not read. For a dataset name that is fair. The
   sentence beside it (sensors, Vicon) should then point to the dataset record, which is open.

## The interactive figure

A dependency graph of the 37 chapters: click a goal ("run VIO on my robot") and the needed chapters light up in order, with the
hours and the data each needs. Data: the prerequisites sentence of each chapter and `_quarto.yml`. No new runs.

## Exercise

None on a front page. The self-test of finding 8 takes its place: multiply two transforms, condition a 2D Gaussian,
differentiate $\lVert Ax - b \rVert^2$, read a NumPy broadcast, convert a quaternion order. Four of five means start at 00.

## Sentences that say little

"Every chapter has the same few parts, in this order" is not true of the exam or of chapters that put exercises after "Where this
stops". Drop it and keep the list.

## Verdict

A visitor learns how the course checks itself and which symbols it uses. A visitor cannot tell what system they will have built,
how long it takes, which data to download for which chapter, or which route fits their robot. Findings 1 and 2 are about rights and
should be settled before the next publication.
