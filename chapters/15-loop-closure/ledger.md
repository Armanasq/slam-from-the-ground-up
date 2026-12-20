# Chapter 15 ledger

One entry per failed check. Status stays open until the course owner closes it. H2, P1, P2, V1 and R1 were found in
the smoke run (frames 0 to 1699, 2026-12-18) and fail again in the full run; M2 fails only in the full run. Full-run
numbers: P1 139 of 152 verified loops true at alpha 0.3, P2 recall 0.874 of 159 queries, V1 1108 of 1240 alike
(89.4 %, all disagreements checked below on the smoke run), R1 1 of 6 near frames, M2 27 of 28. No commits were
made; hours are wall-clock.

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
