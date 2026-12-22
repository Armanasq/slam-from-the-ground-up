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
