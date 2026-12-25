# Chapter 08 ledger

One entry per failed check or self-found error, newest first.

## 2026-12-22 self-found (chapter review): EuRoC's V2 stereo pair does not match its published calibration (data finding)

- The chapter had left open why cam0-cam1 SIFT matches lie 1.7 to 1.9 px from their epipolar lines.
- Test: same code, `sensor.yaml` extrinsics and intrinsics (identical in every sequence), SIFT ratio 0.7, five frames per
  sequence (300, 700, 1100, 1500, 1900). Median distance, px: V1_01 0.13 to 0.19, V1_03 0.19 to 0.32, MH_01 0.15 to
  0.26; V2_01 1.69 to 2.19, V2_02 1.84 to 2.17, V2_03 1.62 to 2.50 (frame 1900 left out, 14 matches). The signed median
  on V2 is +1.6 to +2.3 px in every frame, with a spread of 0.3 to 0.5 px where matches are many.
- So the code is right (V1, MH), and on V2 the relative pose of the two cameras differs from the published one, mostly in
  pitch: 1.9 px / 458 px = 0.24 deg. The horizontal disparity offset was not measured.
- Reaches: `slamfoundry.vo.euroc_rectify`, whose default sequence is V2_01, and every chapter that uses it.

## 2026-12-22 self-found errors in the text (chapter review, fixed)

- "A pose error of fixed size matters more as the baseline grows" is false for the epipolar distance. Test: 20,000 points
  at 12 to 60 m, KITTI's K, forward motion of 0.8, 1.6, 3.2, 6.4 m; 90th percentile of the distance for a 2 cm lateral
  error 0.30, 0.31, 0.33, 0.37 px, for 0.05 deg of yaw 0.42 px at every baseline. The error itself must grow with the gap.
- "ORB does not see a gain": true of the descriptor, false of the detector. Halving the brightness of ten EuRoC frames
  cuts ORB keypoints from a median of 1943 to 1130 at the default FAST threshold of 20, and from 2000 to 1922 at 10.

## 2026-12-20 decision: K2 stays open

- K2 shows a real limit of the method: bilinear
  Lucas-Kanade is biased by about 0.03 px at fractional shifts (tests (3) and (4) of the K2 entry below). It gets no
  entry in `decisions.json` and stays open. The text now says it shows a limit of the tracker, not a badly set bound.
  No check or threshold changed. Smoke and full runs repeated on 2026-12-20 with the same outcome.

## 2026-12-17 K2: FAIL, open

- Check (written before the first run): slamfoundry.klt on KITTI 00 frame 1000 and a copy moved by a Fourier shift of
  (2.3, -1.6) px; error median below 0.02 px and 95th percentile below 0.1 px over 300 corners.
- Result (smoke): median 0.0284 px, 95th percentile 0.0504 px. The median bound fails.
- Tests that found the cause: (1) eps 1e-6 and 300 iterations instead of 0.01 and 30: median 0.0281 px, so the
  tracker has converged and the stopping rule is not the cause; (2) an integer shift (2, -1) is recovered to 4e-8 px,
  so the Gauss-Newton machinery and the pyramid are right; (3) at a half-pixel shift the median error falls to 0.010 px
  and its signed median to 8e-4 px, as a symmetric interpolation error would; (4) the bilinear model of the shifted
  image differs from the band-limited (Fourier) one by 4.7 grey levels RMS, cubic interpolation by 2.4. The tracker
  converges to the minimum of its own cost, and bilinear interpolation moves that minimum by about 0.02 to 0.03 px at
  fractional shifts. K1 shows OpenCV's tracker gives the same answer to 0.002 px, so OpenCV carries the same bias.
  The 0.02 px bound was a guess, not derived from the interpolation error.
- Post hoc check K2b records tests (1) and (2); the value k2_cv_median records OpenCV's error on the same shift.
- Status: open. Cost: 15 minutes. Detectable before the run: yes, by tracking one fractional Fourier shift.

## 2026-12-17 self-found error: the first smoke run deadlocked (fixed before any result)

- validate.py forked its worker pool after OpenCV had started its own thread pool in the parent; the 16 children sat
  at 0 % CPU for ten minutes. Test: process listing (workers idle, parent idle). Fix: the pool uses the "spawn" start
  method. No check was involved and no number was produced by the deadlocked run.

## 2026-12-17 self-found error: a unit test assumed the wrong image (fixed)

- tests/test_features.py first asserted that moving a projected point 3 px across its epipolar line in image 2 gives
  an epipolar_distance of exactly 3 px for at least one point. epipolar_distance returns the larger of the two
  point-to-line distances, and in that forward-motion geometry the image-1 distance was always the larger. The test
  now checks the image-2 distance by an independent formula, the bound e >= 3 px, and symmetry under swapping the
  images. The library was not changed.

## 2026-12-17 self-found error: SIFT repeatability was 83 % on an identical image (fixed, no check involved)

- Found in the first full run: the degradation sweep's level-0 repeatability (image against itself) was 100 % for
  ORB and Shi-Tomasi but 83 % for SIFT on both datasets. A warning, so investigated before use.
- Test: OpenCV's SIFT returns one keypoint per dominant orientation, so 17.4 % (KITTI 1000) and 18.2 % (EuRoC 700) of
  its keypoints share an exact location with another; the mutual-nearest-neighbour pairing keeps only one of each
  group. Removing duplicate locations gives 100 % on both images.
- Fix: repeatability() counts each location once, which is Mikolajczyk et al.'s unit (a region). Earlier SIFT
  repeatability values were low by about a sixth; they were not used in any text. Detectable before the run: yes,
  by scoring an image against itself.

## 2026-12-17 self-found error: an empty match set was scored as a 0 % inlier rate (fixed)

- In the degradation summary a pair with no accepted matches contributed an inlier rate of 0, so Lucas-Kanade at
  gains 0.25 and 4 (where every track is rejected) showed 0 % instead of "no matches". The rate is now the median
  over pairs that have at least one accepted match, and "n/a" when none has; the match count still reports the
  zeros. No check involved.

## 2026-12-24 images of unequal brightness

- New section and figure from `exposure.py`, which has its criterion in the header: with `vio.match_exposure` at least 95 % of the corners matched and 95 % of these within 0.1 px at every factor
  from 1 to 0.5. PASS (96 % matched, 98 to 99 % within 0.1 px).
- Before it, a correction with the mean and spread of the whole image failed the same limit (89 %): it depends on what each camera sees. Trials and the flights: `docs/msckf_diag/brightness.py`.
