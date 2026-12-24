# Plan for slamkit

Status: proposal, 2026-12-23, waiting for the owner's decision. If accepted, it replaces the aim in
`2026-12-23-slamkit-vision.md`. The pause on new estimators, sensors and map types stays in force.

## Summary

slamkit should answer one question that evo and the other common scoring tools leave to the reader: **is SLAM system A really better
than system B on this data, or can the data not tell?**

The first feature is one command, `slamkit compare`. It reads trajectory files, checks the reference, and answers "A is
better", "B is better" or "cannot tell", with the reason and what would settle it.

Three facts lead there:

- We ran one ORB-SLAM3 build ten times on EuRoC V2_03, one run at a time. Split the ten runs into two sets of five, and
  the medians of the two sets typically differ by 38 %. An earlier set of ten on V2_03 gives 15 %, V2_01 gives 8 % and
  V2_02 gives 7 % (`pilots/compare_runs.py`)
- One and the same ORB-SLAM3 estimate scores 37.0 mm against EuRoC's processed ground truth and 84.1 mm against the raw
  Vicon of the same flight (V2_01, chapter 35, check V1). The clocks of these two references differ by 0.215 s
- In our own projects a wrong reference reversed one conclusion, and differences too small to mean anything were
  reported as wins

The idea of the vision document, a verdict on each declared calibration value, already exists in Calibrex. Building it
again would add nothing.

## The pains in our own projects

These come from the course ledgers and from the records of our other estimation projects. The costs are the ones written
down at the time.

| Project | What went wrong | Cost or size |
|---|---|---|
| Attitude estimation | A converter dropped incomplete rows and rebuilt the time axis, so the optical reference was time-warped | In place for about six months. After the repair our model was 0.41 degrees worse than its baseline, the reverse of what we had claimed |
| Attitude estimation | Before that, the converter assumed 30 Hz for a 120 Hz reference | Median error 9.2 degrees, 2.8 after the fix. The first diagnosis blamed the frame and was wrong |
| Attitude estimation | A sensor was mounted 90 to 125 degrees off its segment and the files did not say so | 88 degrees of error, 5 after the fix |
| Attitude estimation | One dataset's accelerometer signal was already fused with a gravity estimate, and recordings were present twice under two names | Scores that looked independent were not |
| Attitude estimation | A gap of 0.021 degrees was called "clearly ahead" | Recorded later as an error |
| Scene reconstruction | A point cloud reader ignored one header field and read 21 of 24 bytes per point | About 38 hours of work on four GPUs. The first test on real data had failed and was explained away |
| Scene reconstruction | The published poses were off by 1.65 cm (median) | Moves precision at 1 cm by 3 to 5 points. The smallest gap between published methods there is 1.4 points |
| Scene reconstruction | The ground truth of one sequence was in another frame, 59 degrees and 32 m away | Recovered as one rigid transform |
| KITTI comparison | Lidar scans are missing in one drive, so pairing by list position is wrong. The reference is about 1 degree off in yaw | Rankings had to use aligned errors |
| Visual-inertial filter | The V1_01 reference is tilted by about 2.75 degrees. In the MH sequences the reference attitude comes from the same IMU | A consistency test failed because of the reference, not the filter |
| Warehouse robot | A bug in the "perfect heading" bound gave 0.31 m where 0.03 m was right | It pointed the work at the wrong error source |
| This course | Raw Vicon is 0.215 s away from the ground truth clock on V2_01 | 72 mm of apparent error, 3.2 mm after the shift |
| This course | The V2 stereo calibration misses by 1.8 pixels between rows | Cause still open |

In the course ledgers, sorted once and mostly from headings, 27 % of the problems were our own checks and 15 % were
the ground truth, a reference or another tool. A missing SLAM feature was not among the causes.

The common thread is the step after the estimator. We had a number and believed it, although the reference, the pairing
or the number of runs could not support it.

## The pains of other users

**All issues, by words.** 13 repositories, 7080 issues: ORB-SLAM3, OpenVINS, VINS-Fusion, LIO-SAM, FAST-LIO, Kimera-VIO,
KISS-ICP, Kalibr, RTAB-Map, GTSAM, GLIM, evo and Cartographer. The shares overlap, and a word is not a cause.

| Word anywhere in the issue | Issues | Share |
|---|---|---|
| build | 1630 | 23 % |
| calibration | 979 | 14 % |
| timestamp | 604 | 9 % |
| scale | 549 | 8 % |
| noise | 520 | 7 % |
| drift | 373 | 5 % |
| covariance | 277 | 4 % |
| ground truth | 259 | 4 % |
| save map | 219 | 3 % |

**Sixty threads, read.** Six drawn at random from each of ten repositories, among threads that contain words such as
"drift" or "wrong" (`pain/issue_sample.tsv`). In 9 of the 60 (15 %, 95 % interval 8 to 26 %) the thread names a cause
that can be seen in the recording or its calibration without running any SLAM. Five of the nine were confirmed in the thread. Seven
of the nine are about time:

- An IMU was recorded at 122 Hz instead of 200 ([GLIM 66](https://github.com/koide3/glim/issues/66))
- Two IMU messages carried the same stamp ([LIO-SAM 303](https://github.com/TixiaoShan/LIO-SAM/issues/303))
- Point times were stored as float and read as double ([KISS-ICP 157](https://github.com/PRBonn/kiss-icp/issues/157))
- KITTI poses are of the camera and the estimate was of the lidar
  ([KISS-ICP 67](https://github.com/PRBonn/kiss-icp/issues/67))

One person sorted these threads, once. The sample is not a sample of all issues.

**What this says.** Most users are stuck before the evaluation: building, calibration, time stamps. Those pains are more
frequent than the one this plan takes up. We leave them to others because tools for them exist and are ahead of us.

## What exists

Descriptions were read on 2026-12-23. We have not run Calibrex, bagx, deepen-bag-check or clockdoctor, so this table
repeats what their authors state.

| Need | Tool | What it already does |
|---|---|---|
| Is my calibration right? | [Calibrex](https://github.com/rsasaki0109/Calibrex) 0.7.0 | Pass, warn, fail or inconclusive per axis, with the error it could have detected. Reads ROS 1 and ROS 2 bags |
| Is my recording usable? | [bagx](https://github.com/rsasaki0109/bagx), [deepen-bag-check](https://pypi.org/project/deepen-bag-check/), [clockdoctor](https://pypi.org/project/clockdoctor/), Cartographer's bag validator | Rates, gaps, order of stamps, overlap, missing topics |
| Calibrate | [Kalibr](https://github.com/ethz-asl/kalibr), [LI-Init](https://github.com/hku-mars/LiDAR_IMU_Init) | Extrinsics, clock offset, noise |
| Lidar odometry that works at once | [KISS-ICP](https://github.com/PRBonn/kiss-icp) | Few parameters, installs with pip |
| Factor graphs | GTSAM, Ceres, SymForce | Faster and wider than slamkit will be |
| Score a trajectory | [evo](https://github.com/MichaelGrupp/evo) | Absolute and relative error, many formats, plots. The de facto standard |
| Score many runs | [rpg_trajectory_evaluation](https://github.com/uzh-rpg/rpg_trajectory_evaluation) | Statistics over repeated trials |
| Run many systems | [VSLAM-LAB](https://arxiv.org/abs/2504.04457) | Runs and scores visual SLAM systems with repeated runs |

## The gap

In the descriptions of evo, rpg_trajectory_evaluation and VSLAM-LAB we found no answer to these questions:

1. Is the difference between A and B larger than the difference of A from itself?
2. Would the order change if the reference were wrong by the amount it can be wrong?
3. Do the sequences and runs at hand have any chance of showing the difference?

The parts are known. Brachmann and others showed that changing the reference algorithm can nearly reverse the ranking of
relocalisation methods ([2109.00524](https://arxiv.org/abs/2109.00524)). A 2026 study of 2D lidar SLAM tests its
differences against five repeated runs ([Sensors 26, 5468](https://www.mdpi.com/1424-8220/26/17/5468)). MoCap2GT builds
a better reference for motion capture
([2507.12920](https://arxiv.org/abs/2507.12920)).

One-sentence difference: these works study the problem or improve one reference, and slamkit would give the verdict for
your files in one command. The search was short, and a tool we missed may exist. It has to be repeated before any claim
of novelty.

### Second search, 2026-12-24: the test itself is not new

We looked again, this time in source code. Nothing we found does the whole job, but each statistical part exists:

| Where | What it already does | What it lacks |
|---|---|---|
| [kornia-slam, `verdict.py`](https://github.com/kornia/kornia-slam/blob/main/scripts/eval/verdict.py) | Medians of repeated runs per sequence, judged "better", "worse" or "inside band", where the band is the measured spread between runs. A failed run fails the comparison | Works on that project's own score files; no test across sequences, no detectable size, no check of the reference |
| [Desc++](https://arxiv.org/abs/2607.11099), Sec. IV-D4 | Five runs, Welch's test per sequence, Wilcoxon's paired test across sequences | A paper, not a tool |
| [OpenSLAM, `statistical_analysis.py`](https://github.com/Armanasq/OpenSLAM/blob/main/core/statistical_analysis.py), our own | Wilcoxon, paired t, Friedman, bootstrap interval, statistics over runs | No verdict, no detectable size, no check of the reference. The first version of this plan forgot it |
| [autorank](https://github.com/sherbold/autorank) | Ranks methods from any table of scores, with "inconclusive" in its Bayesian mode | Knows nothing of trajectories; needs at least 5 rows |

So question 1 above can be answered today with a table of errors and autorank, or with a permutation test of a few lines.
A tool whose only merit is that test should not be built. We found no tool that answers question 2, checks the
reference against another sensor, or states the smallest difference a set of trajectory errors could show. The search
for these was in web pages and code only, and none of the tools was run, so this is weak evidence of absence.

Consequence: the reference check (step 3) is the reason to build anything, so it moves before the difference test
(step 2). Step 1 has not been decided by this: no single tool already does the job, and the 30 tables are not read.

## Goals

1. A user with trajectory files gets a verdict in one command, without ROS and without writing code
2. "Cannot tell" is a normal answer and always comes with a reason and a next step
3. The reference is examined before it is used as truth
4. Failed and short runs count against a system and are never dropped in silence
5. Every number in the report can be recomputed by hand from the course, chapters 02 and 35

Not goals: a new solver method, a new SLAM system, a calibration tool, a bag checker, a replacement for evo.

## The feature

    slamkit compare runs/ --ref ref/ --imu imu/ --ref-frame body

`runs/` holds `<system>/<sequence>/<run>.txt` in TUM format. The numbers below only show the layout:

    A against B, 5 sequences, 5 runs each
    reference    clock 11 ms late against the IMU; rotation agrees within 0.4 deg
                 position not checked: an IMU cannot judge it
    runs         A 25 of 25 finished, B 23 of 25 (2 lost track, ranked last)
    difference   A lower by 12 % (p = 0.21)
    reference    order changes for clock errors above 6 ms
    verdict      CANNOT TELL
    why          the difference is no larger than the spread between runs
    next         about 12 runs per sequence would show a 12 % difference

How it decides:

- **Pairing.** It reports how many poses were paired and how much of the sequence is covered. slamkit keeps time as whole
  nanoseconds, and that code exists
- **Reference check, only with an IMU file.** Turn rates of the reference are compared with the gyroscope. This
  gives the clock offset and a constant rotation. The method worked in the pilot on V1_01, for one sequence. Without an IMU the report says
  "reference not checked"
- **Independence.** The user states whether the reference was built with the same sensor. EuRoC's was
- **Difference test.** Runs are permuted between the two systems within each sequence, and the test is exact where that is
  feasible. Systems without randomness are compared across sequences by flipping signs
- **Reference sensitivity.** The score is repeated with the reference moved inside its stated or measured error. If the
  order changes, the verdict is "cannot tell"
- **Detectable size.** The report states the smallest difference this set of runs would have found

Two consequences are plain arithmetic, and the tool will say them before anyone spends a week on runs. For a two-sided
test at 5 % on one sequence, three runs per system can never be enough (best possible p = 0.10), while four can (0.029).
With one score per sequence, five sequences can never be enough (0.0625), while six can (0.031).

## What others need, what we have, what we add

| Need | slamkit today | Decision |
|---|---|---|
| Honest comparison of systems | Scoring, pairing, alignment, a run reader, a verdict rule for reproductions | Build, first |
| Check of the reference | Clock and rotation fit inside chapter 21's code and the pilot | Build, as part of the first |
| Exact time stamps | Done, whole nanoseconds | Keep |
| Easy install | No command, and `numpy<2` is required | Add the command. Lift the limit once the tests pass on numpy 2 |
| evo compatibility | TUM and KITTI formats | Keep the same formats. Offer the test to evo once it has proved itself |
| Calibration check, bag check | Nothing | Use Calibrex and bagx, and teach them |
| Translation of calibration files between systems | Nothing | Second candidate, below |
| Saving and reusing maps, relocalisation | Teaching code only | Leave to RTAB-Map and ORB-SLAM3 |
| Health of a running system | Fault study in chapter 34 | Leave. The monitor we proposed in an earlier study failed its test |

**Second candidate: calibration files.** Users ask which way a transform points and get stuck on it
([Kimera-VIO 221](https://github.com/MIT-SPARK/Kimera-VIO/issues/221),
[VINS-Fusion 229](https://github.com/HKUST-Aerial-Robotics/VINS-Fusion/issues/229)). A translator that names every
direction and unit would be small. [kalibr2vins](https://github.com/alploskov/kalibr2vins) covers one pair, OpenVINS reads
Kalibr files, and Calibrex exports several formats. It gets its own count of the need, and only after the first feature
is decided.

## Can the need be shown?

Question: how often does a published "A is better than B" fail this test?

- **Material:** 30 papers with a table of errors on at least six sequences, one main comparison from each, because comparisons inside
  one paper are not independent. The rule for choosing papers is fixed before any table is opened
- **Test:** signs flipped across sequences on the logarithm of the ratio. It needs only the printed table. Papers with
  fewer than six sequences cannot pass, so they are left out of the 30 and counted apart
- **Pass:** at least 7 of the 30 comparisons are unsupported. If the true share were 10 %, that would
  happen in 2.6 % of cases
- **Chance of a pass:** 84 % if the true share is 30 %, 65 % if it is 25 %, 39 % if it is 20 %
- **Kill:** fewer than 7. Then `compare` becomes a function in chapters 02 and 35 and is not promoted as a tool

"Unsupported" means that the table cannot show the claim. It does not mean that the claim is false.

## Order of work

| Step | Work | It is done when | It stops when |
|---|---|---|---|
| 0 | Somebody else reviews this plan and the rule for choosing papers | Their objections are answered in writing | No reviewer: no claim about need or novelty is made |
| 1 | Read the 30 tables. Search again for existing tools | The count is published with the list | Fewer than 7 unsupported, or a tool that already does this |
| 3 | Reference check and sensitivity | It finds the known faults: 11 ms on V1_01, 0.215 s on V2_01, camera against lidar poses on KITTI | It names a fault on more than 5 % of untouched data |
| 2, after 3 | Smallest version: pairing, runs, difference test, verdict. Smoke test first | It gives chapter 35's stored medians, and "cannot tell" for identical sets | A failed smoke test, until a test finds the cause |
| 4 | Test on data never used before | At most 5 % false verdicts when a system meets itself, on systems other than ORB-SLAM3 | More than that |
| 5 | Outside use: 20 comparisons from at least five people | At least 2 verdicts that changed what the person would have said | Fewer than 2 |

Step 5 is a weak test and is stated as one. If one comparison in six changes, 20 cases show at least two of them with 88 %
chance. If one in twenty changes, the chance is 26 %.

Steps 2 to 4 need no new dataset. The faults in step 3 are known to us, so finding them shows that the code works, not
that it generalises.

## How we would know it mattered

- People other than us use the verdict in a paper, a review or a choice of system
- evo or a benchmark takes over the test. That counts as success even if slamkit's name disappears
- Stars and downloads are not a goal

## What this drops

- The experiment on naming wrong assumptions. At most 7 past faults fit its budget and it needs 30
- `assume` and `examine` as a library feature. `examine` stays teaching material for chapter 34
- Phases 4 to 7 of the slamkit 2 design, until step 1 is decided

## Weak points

- The need is narrower than the need for easy installation or calibration. It serves people who compare systems, not
  those whose robot does not start
- Our evidence on spread is one system on three sequences of one dataset, and V2_03 is the hardest of them
- People may not want to read "cannot tell" about their own result
- An IMU can check the reference's clock and rotation, not its position. The report has to say so every time
- The statistics are textbook material. The value, if any, is that the check becomes effortless
- Steps 0 and 5 depend on other people

## Decision needed

Accept or reject the change of aim. On acceptance, step 0 starts, and nothing is built before step 1 is decided.

Speed of the existing code is separate work, decided by the owner on 2026-12-24: `2026-12-24-native-kernels.md`. It adds no method and does not change the order of steps above.
