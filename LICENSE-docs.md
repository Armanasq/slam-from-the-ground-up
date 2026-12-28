# Licences of the course material

This repository holds material under several licences.

| Material | Where | Licence |
|---|---|---|
| Code | `slamfoundry/`, `tests/`, `tools/`, the scripts in `chapters/`, the code shown in the text, and the site's scripts and styles | MIT, see [LICENSE](LICENSE) |
| Course text, and figures that use no dataset below | the `.qmd` and `.md` files, `chapters/*/figures/` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Figures, videos and data files made from KITTI | `figures/`, `media/` and `data/` of the chapters that use KITTI | [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/) |
| Figures and data files that show SemanticKITTI labels | chapter 30 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the labels, and KITTI's licence for the images and scans |
| Figures and data files made from TUM RGB-D | chapter 29 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Images from EuRoC MAV | one frame in chapter 07, a cropped frame in chapter 27 | [In Copyright, Non-Commercial Use Permitted](http://rightsstatements.org/page/InC-NC/1.0/) |

Copyright (c) 2026 Arman Asgharpoor, for the code and the course text.

To reuse the text, credit "SLAM from the Ground Up, by Arman Asgharpoor", link to
<https://armanasq.github.io/slam-from-the-ground-up/> and say whether you changed it.

**Dataset sources.** KITTI is by A. Geiger, P. Lenz and R. Urtasun; EuRoC MAV by M. Burri and co-authors
([doi:10.3929/ethz-b-000690084](https://doi.org/10.3929/ethz-b-000690084)); TUM RGB-D by J. Sturm and co-authors;
SemanticKITTI by J. Behley and co-authors. The full references are in `references.bib`. The caption or text of a figure says which
data it uses. No dataset is redistributed here, and none of the licences above changes the terms its authors set.

**Third-party files.** The theme in `_extensions/coursebook/` comes from [Coursebook](https://github.com/Armanasq/coursebook)
(MIT). Its fonts are by Adobe, under the SIL Open Font License 1.1 (`fonts/OFL.txt`), and `numeric.csl` is derived from the
Citation Style Language project, under CC BY-SA 3.0. The table of point pairs in
`slamfoundry/_native/orb_cuda.cu` is OpenCV's, under the Apache License 2.0 ([LICENSE-opencv.txt](LICENSE-opencv.txt)). Papers and other works cited in the course keep their own terms.
