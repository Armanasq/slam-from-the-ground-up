# Chapter 15 ledger

One entry per failed check. Status stays open until the course owner closes it. H2, P1, P2, V1 and R1 were found in
the smoke run (frames 0 to 1699, 2026-12-18) and fail again in the full run; M2 fails only in the full run. Full-run
numbers: P1 139 of 152 verified loops true at alpha 0.3, P2 recall 0.874 of 159 queries, V1 1108 of 1240 alike
(89.4 %, all disagreements checked below on the smoke run), R1 1 of 6 near frames, M2 27 of 28. No commits were
made; hours are wall-clock.

## 2026-12-22 review: text corrections (no code, check or result changed)

- P2's band (0.25 to 0.45) came from ORB-SLAM3's summary of DBoW2, "100% precision and 30-40% recall" (PDF page 9). The
  DBoW2 paper itself reports 55.92, 81.20, 79.45, 74.75 and 30.61 % recall at 100 % precision on its five datasets
  (PDF page 7, Table V). The band did not describe its source. P2 was already retired; the text now names the fault.
- The inverse document frequency was given in Gao's form only, beside "follows DBoW2". DBoW2's library counts training
  images, not descriptors (`TemplatedVocabulary.h:943-993`); `place.Vocabulary` counts descriptors. The text now says so.
- "Its library computes all 60 shifts at once" read as the paper's library; it is `place.sc_distance`.
- P1r's zero false loops was printed without the bound a zero count gives (about 3/n at 95 %); added.

## H2: the 3 x 4 Scan Context example by hand

- Found: first smoke run. Shift 3 gave 0.6301 against the hand value 0.6302
- Test that found the cause: the four distances recomputed from exact expressions, 1 - (5 / sqrt(28) + 2 / sqrt(14)) / 4
  = 0.63014 for shift 3 (check H2b, post hoc). The code agrees with the exact values to 1e-12
- Cause: the hand value was rounded twice (cosines to four places, then the mean), 0.63015 rounded up. The check was
  wrong, not the code
- Hours: 0.1. Detectable at: before the first run, by doing the hand sum at full precision
- Fix (2026-12-20): H2's shift-3 value is computed in `validate.py` from its exact form,
  1 - (5 / sqrt(28) + 2 / sqrt(14)) / 4 = 0.6301416, instead of the retyped 0.6302. Tolerance (5e-5) unchanged
- Outcome: H2 PASS in the smoke run (d = 0.556, 0.0732, 0.7327, 0.6301) and in the full run (same values). No other check changed
  outcome (the smoke run fails P1, P2, V1, R1 and M1 as before). Load average at the start: smoke (85.3, 53.2, 26.1),
  full (594.5, 367.1, 194.4); the full run took 57 min
- Status: fixed (owner closes)

## P1 and P2: DBoW2's default working point on KITTI 00

- Found: first smoke run. At alpha = 0.3, k = 3, verified: 14 of 18 accepted loops true (P1 asks for all); recall 0.88
  of 16 queries (P2 asks for 0.25 to 0.45). Without verification, 14 of 317 accepted were true
- Test that found the cause (scratch diag4.py, smoke stretch at 2 Hz): the normalised score eta of pairs more than 50 m
  apart has median 0.68 with the 10^4-word EuRoC vocabulary, and 100 % of them reach 0.3; a 10^5-word vocabulary from
  three times as many descriptors lowers the median to 0.47, and 87 % still reach 0.3. True loops sit at eta near 1.0
  to 1.1. alpha = 0.3 was set for DBoW2's 10^6-word vocabulary; its meaning depends on the score scale, which depends
  on the vocabulary. Second test (data/gv.json): of the four verified false loops, two are views of the same street
  8.8 m and 9.3 m apart with 107 and 21 inliers, correct geometry that the 4 m label rule calls false; two are 26 m and
  128 m apart
- Cause: a threshold that does not transfer between vocabularies, plus a label radius that is tighter than the range at
  which images overlap. P2's recall on the smoke stretch rests on 16 queries in one revisit
- Hours: 0.5. Detectable at: the design stage, by measuring eta on non-revisit pairs before adopting alpha
- Status: open

## V1: verification decisions against OpenCV

- Found: first smoke run. 379 of 437 candidates decided alike (86.7 %, check asks 95 %)
- Test that found the cause: every disagreement listed with its ground-truth distance (data/gv.json). All 58 are pairs
  more than 4 m apart that cv2.findEssentialMat accepts (>= 12 inliers) and the eight-point RANSAC rejects; none goes
  the other way. On the 413 verified pairs more than 30 m apart, OpenCV's inlier count has median 9 and reaches 12 on
  14 %. On uniformly random matches (scratch diag1.py) neither reaches 12, so the consensus comes from structure in real
  matches (road, horizon, far points with no parallax) that a five-point minimal sample can fit and an eight-point
  sample rarely does
- Cause: DBoW2's "12 correspondences" rule was stated for a fundamental matrix (eight points); with a five-point solver
  the same count is reached by chance more often. The two implementations agree on what they compute and disagree on
  what 12 inliers mean
- Hours: 0.3. Detectable at: when the rule was copied from a paper using a different minimal solver
- Status: open

## R1: relocalisation after the induced loss

- Found: first smoke run. 1 of 6 lost frames within 10 m relocalised within 0.5 m and 1 deg; 7 of 30 relocalised at all
- Tests that found the cause (scratch diag1.py to diag3b.py): stereo depths of keyframe 995 agree with the Velodyne
  (median ratio 1.001 on 72 points), so the map is right. PnP against keyframe 995 directly: errors 0.03, 0.09, 0.25 m for
  frames 1000 to 1002, then 1.1 to 1.6 m for 1003 to 1009. For frame 1004 the inliers lie at 74 to 97 m depth (10th to
  90th percentile), where a 0.5 px disparity error is about 7 m of depth; keeping only points nearer than 40 m leaves
  0 to 21 inliers. The bag of words also stops ranking keyframe 995 in the top three after five frames (rank 14 at 1006)
- Cause: after a few metres of forward motion only distant points still match the keyframe behind the camera, and they
  fix rotation, not translation; with a flat score scale the retrieval does not find the nearest keyframe either
- Hours: 0.6. Detectable at: the design, by asking what a keyframe behind the camera shares with the current view
- Status: open

## M1: merged map against ground truth (smoke run only)

- Found: first smoke run. ATE 4.36 m against 3.0 m, with one inter-session loop on the smoke stretch
- Test that found the cause: the same graph with that loop replaced by the ground-truth relative pose reaches 3.05 m, so
  the threshold is out of reach on the smoke stretch with one shared place; the merge itself ends 1.3 m from the oracle
- Full run: passes, 2.24 m against an oracle of 2.23 m (28 inter-session loops)
- Status: open for the smoke run; the bound was set without computing the oracle on the smoke stretch

## M2: inter-session loops are true revisits (full run)

- Found: first full run. 27 of 28 inter-session loops within 4 m
- Test that found the cause: every keyframe loop Scan Context accepts at the session-A threshold (0.196), listed with
  its ground-truth distance (scratch diag5.py). The false inter-session loop joins frames 680 and 3630 at 4.0 m, just
  past the label radius and inside the 2 to 6 m band where the ground truth's own inconsistency can flip a label. The
  same list shows four false intra-session loops 122 to 168 m apart on one straight road (frames 4030 to 4200), a
  group that agrees with itself; GNC-TLS rejects them (results.json, m_false)
- Cause: a boundary case of the label rule, not a wrong place
- Hours: 0.2. Detectable at: the design, since the check counts a 4.0 m loop as false while the label band is known
- Status: open

## Owner's ruling (2026-12-20): P1, P2, V1, R1, M2 retired and replaced

- Ruling (Arman, 2026-12-20): P1, P2, V1, R1 and M2 retired (`decisions.json`), each replaced by a check with an `r`
  written in the docstring before its first run. `results.json` keeps every check as measured. The triage was checked
  against the code before acting: alpha 0.3 against a 10^4-word vocabulary (`voc_eu_W` 10000) and the 4 m label in
  the P1 count; slamkit's `ransac_essential` (eight-point, both epipolar distances <= 1 px) against
  `cv2.findEssentialMat` (five-point, Sampson distance); R1's six near frames and map points accepted down to 1 px
  disparity (`stereo_points`, disp > 1, about 390 m); M2's loop at 4.0 m. No disagreement with the triage.
- Held-out data, declared in the docstring: only KITTI 00 is on disk, so the replacements run on frames of it that no
  earlier check had used: the 2 Hz detector on offsets 1 to 4 (P1r, P2r, V1r), ten new losses (R1r), keyframes 5, 15,
  25, ... (M2r). The detector frames are 0.1 to 0.4 s from the old ones, which is a weaker test than another sequence.
- D_F, the distance beyond which a verified loop counts as false: min(max(6 m, reach), 10 m), reach measured in the
  run. Full run: slamkit's verifier accepts one-street pairs in 0.98 of cases at 2 m, 0.60 at 10 m, 0.52 at 12 m,
  0.45 at 14 m, so reach = 12 m and D_F = 10 m (the cap of the owner's ruling).
- Smoke (frames 0 to 1699, load 28 at the start): P1r PASS (alpha_cal 1.20; 0 of 17 beyond 10 m), P2r PASS (0.270 of
  63 against 0.312 of 16, bound 0.246), V1r PASS (slamkit-only 1, OpenCV-only 0), M2r PASS (1 loop, 1.4 m), R1r FAIL
  (18 of 43 within bound, 21 relocalised). Test of the R1r smoke failure (scratch r1r_probe.py, PnP of each near lost
  frame against the last keyframe directly, no retrieval): at loss 1400 the matches fall from 314 to 20 to 36 by the
  sixth frame and RANSAC finds no consensus; at loss 800 the inliers fall below 30 after five frames; at loss 400
  direct PnP keeps 79 or more inliers, so the failures there are the retrieval. Cause: coverage of the relocaliser,
  the limit R1's ledger entry found, not the bound. The full run went ahead with R1r unchanged.
- Full run (load averages 31 to 52 at start and end, 29.9 min; rerun with V1rb at load 12 to 4, 15.6 min, every other check and value identical):
  - P1r PASS: alpha_cal 1.23 (99th percentile of eta over 706 phase-0 queries with no frame within 10 m; their median
    0.88). On offsets 1 to 4, 0 of 218 verified loops beyond 10 m, largest 3.4 m. Control at alpha 0.3 on the same
    frames: 30 of 611 beyond 10 m, so the check can fail
  - P2r PASS: recall 0.345 of 632 on offsets 1 to 4 against 0.346 of 159 on phase 0, bound 0.083
  - V1r FAIL: of 4332 held-out candidates beyond 10 m, slamkit alone accepts 33, rescored OpenCV alone 0, McNemar
    p = 2.3e-10. Controls behaved as designed (another seed 3/1, p = 0.62; OpenCV's Sampson count 0/588, p = 2e-177)
  - R1r FAIL: 40 of 102 near lost frames within their bound (median bound 0.29 m; sigma_d 1.12 px from 863 points,
    median disparity residual +0.21 px); 65 relocalised at all; 43 within 0.5 m and 1 deg
  - M2r FAIL: 27 of 28 inter-session loops within 6 m, one at 46.8 m. Control on M2's keyframes passes
- V1r cause, found by test (scratch diag15.py lists the 33; v1r_transpose.py): OpenCV's E satisfies x2^T E x1 = 0 and
  slamkit's `epipolar_distance(F, u1, u2)` takes x1^T F x2 = 0. V1r passed E untransposed, so its rescored counts are
  near zero on every pair: on the true consecutive pair 1000/1003, 3 inliers untransposed against 113 transposed; on a
  synthetic pair with a 15 deg rotation, 6 against 200 of 200. The 33 have Sampson counts of 24 to 176 and 15 of them
  lie 10 to 15 m apart, inside the verifier's own reach. V1r's code did not do what its sentence says: a bug in the
  check, mine. Neither control exercised the rescoring path; a self-test of the rescorer on a known pair (rule 8) would
  have caught it before the run. V1r stays open and unchanged. V1rb (post hoc) runs the same test with E transposed and
  a synthetic self-test first; it does not count for the ruling
- R1r cause, found by test (diag15.py, every relocalised near frame outside its bound): 18 of 25 were relocalised
  against a keyframe from an earlier pass (losses 3400 and 3800 lie in the revisit 3276 to 3850; keyframes 2450,
  2455, 885, 400), with 122 to 444 inliers, bounds of 2 to 7 cm and errors of 0.89 to 1.08 m. That error is the
  ground truth's 1 to 2 m inconsistency between passes, which the R1r docstring wrongly took as centimetre-level for
  every keyframe; R1's own design had placed its loss on a single pass for this reason. Correcting the map's disparity
  by the measured +0.21 px bias moves the errors by at most 0.19 m and does not explain them. 37 near frames were not
  relocalised (20 at loss 1400, 8 at 3000, 5 at 1800, 4 at 800), the coverage limit found in the smoke. Even without
  the 18 revisit frames R1r would fail on coverage. Detectable at: the design, by checking each loss against the
  revisit segments the script prints
- M2r: one inter-session Scan Context loop 46.8 m from its query was accepted at session A's threshold. Not examined
  further; GNC-TLS rejection was not part of M2r
- Warnings: 8 RuntimeWarnings in pool workers (`twoview.py:24` divide by zero in `hartley_T`, `twoview.py:45` invalid
  value), 4 pairs. Test (scratch warn15b.py, warnings as errors on the reach pairs): pairs 385/421 and 1122/1132,
  where 43 and 38 matches go to 29 and 28 distinct keypoints of image 2, so a sample of eight can repeat one point,
  its mean distance from the centroid is 0, and that sample's E is NaN; NaN is never an inlier
  (`ransac_essential`'s comment), so the sample is skipped. No effect on a result. The `warnings` value counts only
  the main process and reads 0: it under-reports warnings raised inside `pmap` workers
- Status: P1r, P2r pass; V1r, R1r, M2r open

### V1rb (post hoc): V1r with OpenCV's E transposed

- Added 2026-12-20 after V1r's full run, labelled post hoc; it does not replace V1r and does not count for the ruling.
  Same pairs, same McNemar test, OpenCV's E transposed into slamkit's convention, after a synthetic self-test of the
  rescorer (15 deg rotation, 200 matches: 200 inliers transposed, 6 untransposed)
- Smoke: FAIL, slamkit-only 0, OpenCV-only 17, p = 1.5e-5. Test (scratch diag15b.py, the 17 pairs listed with their
  distance and slamkit's RANSAC rerun with 200000 samples instead of 2000): all 17 lie 12.7 to 280 m apart, so they are
  false by D_F; with a hundred times the samples slamkit reaches 12 inliers on 6 of them (its 2000-sample budget for
  an eight-point sample misses a consensus of 12 in about 35 matches) and stays below 12 on 11 (OpenCV's five-point E
  reaches 12 to 14 under the same metric where no eight-point sample does). Cause: the minimal solver and the sample
  budget, not the inlier metric. The full run went ahead
- Full run (load 12 at start, 4 at end; all other checks identical to the first full run): FAIL. Of 4332 held-out
  candidates beyond 10 m, OpenCV alone accepts 29 and slamkit alone 2, p = 4.6e-7; precision 0.949 (slamkit) against
  0.911 (OpenCV); 99.4 % of all 4949 held-out candidates decided alike. Reading: under one inlier test the two
  verifiers agree on almost every decision and OpenCV's five-point RANSAC accepts more unrelated places; this is a
  property of the reference solver, which the owner may rule on. Open

### V1r convention fix and the cause of OpenCV's 29 unrelated accepts (owner's direction of 2026-12-21)

- Fix (class A, criterion unchanged): V1r now scores OpenCV's E transposed. Before the rerun, `v1_cause.convention_test`
  (run inside validate.py, asserts) builds a pair from a known R, t and computes the distances by hand: [t]x R gives
  7.7e-13 px, slamkit's E and OpenCV's E^T equal it (6e-16, 2e-14) with 200 of 200 inliers, OpenCV's E untransposed
  gives a median of 22 px and 4 inliers, so the wrong convention fails. With t along z, E^T = -E and both read 200:
  forward motion cannot reveal the mistake
- V1r rerun (full, 43.4 min, shared machine): FAIL, and the result stands. Of 4332 held-out candidates beyond 10 m,
  OpenCV alone accepts 29 and slamkit alone 2, McNemar p = 4.6e-7; precision 0.949 against 0.911; 99.4 % of 4949
  decided alike. V1rb (post hoc) now gives the same numbers, since both score E^T
- Correction of my earlier claim: the V1rb entry above and the chapter called the cause "the minimal solver". That
  was before any factor had been isolated. The study below replaces it
- Hypotheses, written in v1_cause.py's docstring before any experiment ran: (a) five-point solver, (b) RANSAC budget,
  confidence and threshold units, (c) correspondence quality, (d) degeneracy (H against E), (e) inlier threshold,
  (f) no cheirality or parallax check. One factor changed at a time, on validate.py's own matches
- Smoke (frames of the smoke run, 77 pairs): PASS, all 77 reproduce validate.py's counts. First full attempt: FAIL,
  271 of 272. Test: pair 2047/1367 has 7 matches, which validate.py scores 0/0 while the study returned no count.
  Bookkeeping in v1_cause.py, fixed; smoke rerun identical; full run 272 of 272, 0 warnings. That run used 27
  processes with unpinned BLAS threads (load 120 on 32 cores, counts unaffected); the script now pins one thread
  per worker and uses 12 workers
- Of the 29 (counts that still reach 12 under slamkit's metric when only the named factor changes):
  - (c) correspondences: 25 to 26 of 29 drop. OpenCV keeps 4 after many-to-one matches are removed (best match per
    image-2 keypoint), 3 on cross-checked matches. The median accepted pair has 40 ratio-test matches and 13 inliers
    of which 8 are distinct image-2 keypoints: several image-1 keypoints go to one image-2 keypoint (on 20 of 29
    pairs they lie within 10 px of each other, one corner detected more than once) and each copy is counted
  - (f) cheirality: 18 drop (11 keep 12 or more inliers in front of both cameras after recoverPose). All 60 sampled
    true loops keep theirs. Parallax of 1 deg drops the same 18 but also 14 of 60 true loops (median true parallax
    0.43 deg, since a revisit sees from nearly the same place), so parallax is no test for a loop. Cross-check and
    cheirality together leave 1 (1638/168, 23 m apart, 17 distinct inliers, likely a shared far view)
  - (a) solver, same matches, loop, metric and 2000 samples: a five-point sample accepts 29, an eight-point one 1
    (2 with 20000 samples). OpenCV's loop with the seven-point F also accepts 29, so this is minimal against
    overdetermined samples, not the five-point algorithm. On matches with many-to-one removed, five-point keeps 7
    and eight-point 0: the solver accounts for about 7 once the matches are clean, 28 before
  - (e) threshold: Sampson 0.5 px drops 9, 0.7 px drops 10
  - (b) RANSAC: threshold units confirmed (pixel threshold equals 1/f in normalised units on every pair). 10000
    samples at p = 0.99999 drop 3 (26 keep); 100 samples drop 16. More search finds more of these consensuses, so
    the budget does not explain them
  - (d) degeneracy: R_H > 0.45 on 0 of 29 (8 of 60 true loops): accounts for none
- Null distribution: real unrelated candidates are the null with the scene's own texture. Beyond 50 m (4229 pairs)
  OpenCV rescored reaches p99 11, p99.9 14, max 27; slamkit p99 0, max 19. The 599 held-out candidates within 4 m all
  have 30 or more inliers under both (p10 143 and 155). A threshold of 30 would accept no pair beyond 50 m under
  either verifier and lose no true one; it is read off this data (post hoc) and is not a check. Permuting the same
  matches (20 per pair) gives a null too low (OpenCV p99 8 to 10 below 80 matches) because it removes the duplicates
- Cause: the 29 are not the five-point solver alone. A minimal solver fits a consensus of 12 from about 8 distinct
  keypoints counted with their duplicates; 12 is inside the null of the matches this pipeline produces. Open; V1r
  unchanged

## 2026-12-22 the image verifier fixed: distinct matches, points in front of both cameras

- Confirmed. The verifier was written twice inside `validate.py` (`verify`, `verify_r`) and shared with nothing:
  `slamkit/system.py` verifies by PnP on the map's stereo points (50 inliers) with `vo.match`, which already uses each
  keypoint once. A minimal sample of P3P puts its points in front, so chapters 16 and 17 are not affected
- Tests, written first (`tests/test_place.py`): nine corners detected three times each counted 27 inliers, 9 expected; 25
  points in front and 15 mirrored behind the cameras counted 40, 25 expected. Both pass with the new shared function
  `place.verify_pair` (`vo.match`, chapter 09's RANSAC, `twoview.relative_pose`)
- The registered checks (P1, P2, P1r, P2r, V1, V1r, V1rb) keep the raw count they were written for. The strict verifier is
  added as values: a third row of the detector table, and every held-out candidate under both counts
- Predictions, before the smoke: all checks and all existing values identical; the strict verifier accepts fewer pairs beyond
  10 m than the raw count, at most 3 of the 29 pairs OpenCV alone accepts, and loses fewer than 1 % of the candidates
  within 4 m. It will not reach zero: pair 1638/168 (23 m, 17 distinct inliers) is likely a far view both images share
- Smoke (83 min on four cores of a machine at load 60 to 130): every check and every old value as in the last smoke. New values: at
  alpha 0.3 the strict verifier accepts 17 loops and the raw count 18, 14 true in both; on held-out candidates beyond 10 m
  both accept 1 of 1677, within 4 m both accept 53 of 53. The largest count beyond 50 m falls from 8 to 0, while the smallest
  within 4 m is 49. None of the 17 pairs that only OpenCV accepts passes. Two known RuntimeWarnings from
  `twoview.hartley_T`, both in the raw verifier (eight matches on one repeated keypoint), which `verify_pair` cannot produce
- Outcome (full run, 47 min at load 5 to 25): all 21 checks and every old value identical. At alpha 0.3 the strict verifier accepts 150
  loops against 152, 139 true in both. Beyond 10 m it accepts 28 of 4332 held-out candidates against 33; within 4 m both
  accept 599 of 599; of the 29 pairs only OpenCV accepts, none. The predictions held (fewer beyond 10 m, at most 3 of
  29, under 1 % lost near), and the gain is small
- Not expected: beyond 50 m the largest count is 20 against 19 for the raw count, and the smallest within 4 m is 19 (raw 46). The
  matching differs (one use per keypoint), so the consensus found differs. With distinct matches the two populations overlap,
  and the "30" read off the raw counts does not carry over to `verify_pair`
