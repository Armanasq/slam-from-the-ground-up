# Chapter 30 ledger

Every check of the lab passed on its first full run, so no failed check has an entry here.

## 2026-12-22 Text corrected after a source review (no code, check or result changed)

- "For the rare classes fusion did not help" held for per-class accuracy only. `results.json` also holds the IoU, which the
  text never showed: two-wheeler 36.4 to 41.4 %, person 26.2 to 28.6 %, car 78.3 to 87.3 % (car accuracy 91.5 to 92.7 %).
  Accuracy ignores false positives, and removing them is most of what fusion did. The IoUs are now in the text.
- "Fusion corrects 71.6 % of these points" read as if it were of the points hidden from the camera. `validate.py`
  (`bg_as_car_fixed_pct`) counts all background points labelled car, of which 26.8 % are hidden by the test. Reworded, and
  the cause of the other three quarters is stated as open.
- The Handbook says a piano is "more than 90 objects" to play, not ninety. Corrected.
- Added: SemanticKITTI was labelled on scans placed by a LiDAR SLAM system, because KITTI's own poses are inconsistent at
  revisits (Behley et al. pp. 3 and 4). This lab fuses with KITTI's poses.

## 2026-12-22 The map scored voxel by voxel (review finding 1 and 2; values added, no check or threshold changed)

- Defect confirmed on the exercise's 200 frames with the library's functions: fused accuracy 98.2 % per point and 94.8 % per
  voxel; 72.7 % of the voxels labelled car are cars (94.5 % of the points); where the summed log-probabilities state 99 to
  99.9 %, 90.4 % of voxels are right, and 65.8 % of those with five or more observations.
- Change: `validate.py` adds the same scores per voxel, one vote each, and the calibration of the fused confidence per point
  and per voxel, for the sum of log-probabilities and for their mean. The true label of a voxel is the majority of its
  scored points (the oracle of F2).
- Predictions before the full run (1000 frames): per-voxel accuracy 94 to 96 %; car precision per voxel 65 to 80 % against
  over 90 % per point; the sum overconfident in every bin above 0.9; the mean within 1 point of its stated confidence
  above 0.99. Every existing check and value unchanged.
- Outcome (1000 frames, 22 min on one core of a busy machine): 95.5 % per voxel (98.0 % per point; all background scores 91.8 %);
  car precision 69.1 % per voxel, 84.8 % with five or more observations, 93.8 % per point. Where the sum states 99 to 99.9 %,
  90.7 % are right (64.3 % with five or more observations); the mean, 99.4 %. Expected calibration error 3.3 points for the sum,
  1.3 for the mean. The predictions held. The nine checks pass as before and no earlier value of `results.json` changed.
- Removed from the draft before the commit: the sentence that most object nodes which are not cars come from such voxels. It
  was not measured.
