# SLAM from the Ground Up

Read the book online at <https://armanasq.github.io/slam-from-the-ground-up/> (PDF: [SLAM-from-the-Ground-Up.pdf](https://armanasq.github.io/slam-from-the-ground-up/SLAM-from-the-Ground-Up.pdf)). Every push to `main` rebuilds the site and the PDF and publishes them through `.github/workflows/publish.yml`; run `tools/check_all.sh` before pushing. New [Coursebook](https://github.com/Armanasq/coursebook) releases matching `.github/coursebook.yml` are committed to `main` by the Update Coursebook workflow and published the same way.

A course that teaches simultaneous localization and mapping by building it. Each chapter adds a piece to the Python
library `slamkit`, runs it on real data, and checks the result against an independent answer. The plan for all
chapters is in `../TOC.md`; failed checks and their causes are in `LEDGER.md`.

## Set up

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -e ".[check]"
```

GTSAM 4.2 and evo 1.38.0 are used only to check `slamkit`, never by it. Quarto (1.11 or later) builds the book; a
LaTeX installation is needed only for the PDF.

## Data

Datasets are read where they are, never copied. Create `.env.local` (it is git-ignored):

```bash
export SLAM_KITTI=/path/to/kitti/odometry/sequences     # holds 00/poses.txt, 00/times.txt, 00/calib.txt, ...
export SLAM_EUROC=/path/to/euroc                        # holds V2_01_easy/mav0/...
export KITTI_DEVKIT=/path/to/devkit/cpp                 # the KITTI odometry devkit, for the chapter 2 check
```

## Run and build

```bash
source .env.local
python tools/smoke_install.py                            # GTSAM and evo against independent answers
python -m pytest                                         # slamkit against scipy, Umeyama's example and evo
python chapters/00-slam-problem/validate.py --smoke      # each chapter: smoke first, then the full run
python chapters/00-slam-problem/validate.py
python tools/collect_results.py                          # results.json -> _variables.yml for the text
quarto render                                            # HTML in _book/; add --to pdf for the PDF
```

## Layout

- `chapters/NN-slug/index.qmd` the text; `validate.py` the lab and its pre-registered checks; `results.json` and
  `figures/` its output
- `slamkit/` the library the chapters build; `tests/` its checks against independent implementations
- `tools/` the install smoke test, the KITTI devkit driver, the results collector
- `references.bib` every entry checked against the source's title page or a publisher record

## Data licences and attribution

- Figures in chapters 00 to 02 that are derived from KITTI (trajectories from its ground-truth poses, and the
  Velodyne scan drawn on a KITTI image) are adaptations of the KITTI Vision Benchmark Suite by Geiger, Lenz and
  Urtasun, published under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Those figures are
  shared under the same licence and for non-commercial use only.
- EuRoC MAV data (Burri et al., 2016; [DOI 10.3929/ethz-b-000690084](https://doi.org/10.3929/ethz-b-000690084)) is
  registered as [In Copyright, Non-Commercial Use Permitted](http://rightsstatements.org/page/InC-NC/1.0/). One figure
  reproduces an image from it: the raw and undistorted frame of V2_01 in chapter 07. That figure is for non-commercial
  use only. The other EuRoC figures plot numbers computed from the data.
- No datasets are redistributed here; the readers load them from your own copies.
- The repository's own code and text carry no licence yet; that choice is the owner's.
