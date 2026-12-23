# What slamkit is for

Status: pause and step 1 agreed by the owner, 2026-12-23; the rest is a proposal. `plan.md` proposes a different aim.

Correction, 2026-12-23: the table "What exists" below missed [Calibrex](https://github.com/rsasaki0109/Calibrex). By its own
description it already gives a verdict per axis on a declared calibration, with an "inconclusive" state and the error the
data could have detected. The one-sentence difference claimed here does not hold for calibration.

It changes the aim of `2026-12-21-slamkit2-design.md` and keeps its phases 0 to 2.

## The aim in one sentence

slamkit takes the assumptions behind an estimate and says which of them the data contradicts, which it leaves
standing, and which it cannot judge.

Existing libraries compute the estimate. We do not need another one that does that with fewer features than GTSAM or
Ceres.

## The pain, counted

**In this project.** The ledgers hold 197 problems whose cause was tested. They were sorted once, without a second opinion, mostly from
the headings, so read the shares as approximate.

| Where the fault was | Share |
|---|---|
| our own check, threshold or experiment design | 27 % |
| ground truth, reference or another tool | 15 % |
| a number went bad without any error (left SO(3), false `converged`, zero covariance) | 14 % |
| convention, definition or time stamp at a boundary | 12 % |
| a real limit of the algorithm | 12 % |
| ordinary coding slip | 8 % |
| noise or sensor model | 8 % |
| environment | 6 % |

A missing feature is not on the list. The time went into finding out which party was wrong: the code, the model, the
calibration, the reference or the check. One mistake, holding an IMU sample for its whole period, was made and
diagnosed in four modules separately, because nothing in the library represents that assumption.

**In other projects.** A random sample of 144 issues from ORB-SLAM3, OpenVINS, VINS-Fusion, LIO-SAM, FAST-LIO,
Kimera-VIO, KISS-ICP and Kalibr, sorted from title and opening lines: 27 % build and crash, 31 % usage and theory,
10 % suspected defects, and 33 % (47) "my result is wrong" or a frame, unit or time question. In more than half of
those 47 the discussion ends without a cause. Where the reporter confirmed one, it was of this kind: the
lidar to IMU transform was wrong (LIO-SAM), the stereo baseline was in centimetres (VINS-Fusion), a JPL quaternion was
read as a Hamilton one (OpenVINS). GTSAM was left out of the shares because its recent issues are mostly automatic.

## The idea

An assumption is an object with a value, an uncertainty and an owner. Examples: "the camera is rotated by R from the
IMU", "stamps mark the middle of the exposure", "a gyro sample is the mean over its period", "the reference is the
IMU body", "the noise density is the one on the sheet".

    problem.assume("vicon.clock", 0.0, unit="s", source="dataset")
    problem.assume("vicon.rotation", R_BV, source="sensor.yaml")
    report = examine(problem)

    vicon.clock     contradicted   the data wants +11.0 ms +- 0.9
    vicon.rotation  contradicted   the data wants 2.0 deg about z +- 0.4
    gyro.scale      not contradicted; an error below 1.4 % would not be seen

The third line matters as much as the first two. "No fault found" is only worth something next to the size of the
fault that would have been found.

A continuous assumption is tested by freeing it. A discrete one (inverse transform, quaternion order, degrees, sample
hold) is tested by trying each alternative on a short list. State invariants (rotation matrices, symmetric covariances,
dropped frames, rank) are watched while the estimator runs.

## What a pilot showed

`pilots/assumption_test.py`: EuRoC V1_01, gyroscope against raw Vicon rotations, three suspects, criteria written
before the first run.

- The smoke test failed first (-0.11 ms where -2.50 was expected). The clock derivative was taken from noisy Vicon
  data, which pulls the estimate to zero. With derivatives from the model it reads -2.55 ms
- Untouched blocks: a suspect was named in 0 of 200 draws
- Faults of twice the minimum detectable size (2.9 deg, 9.9 ms, 2.8 %): the right suspect in 600 of 600 draws. The
  usual chi-square alarm on the residuals fired in 2 %, 0 % and 13.5 % of them
- The dataset itself is contradicted: its raw Vicon is 11.0 +- 0.9 ms off the IMU clock. Comparing the published ground
  truth with the raw Vicon, without the gyro, gives 9 ms. OpenVINS documents wrong orientation in the ground truth of
  this sequence

And what it did not show:

- Freeing all parameters together and looking at which one moved did just as well. The statistics are not a
  contribution. They are the score and Lagrange multiplier test, and geodesy has a similar
  scheme (detection, identification, adaptation). Read and cite those sources before any claim
- One fault at a time, a linear problem, three suspects, and draws that overlap in 72 s of flight. This is the easiest
  case, and passing it only means that the idea may continue

## What exists, and what would be new

| Work | Does | Leaves open |
|---|---|---|
| Kalibr, vicon2gt, online calibration | estimate extrinsics and clocks | no verdict on the declared value, no discrete mistakes, no detectable size |
| wave_geometry (1805.01810) | checks frames at compile time | a wrong number with the right type passes |
| SymForce | removes hand-written Jacobians | says nothing on data, frames in files, or noise |
| VSLAM-LAB (2504.04457) | runs and scores many systems | says that one is worse, not why |
| MVSim-SLAM-Bench (2611.35334) | exact ground truth by simulation | tests the system, not your recording |
| Fault isolation by counterfactuals (2509.18460) | names perception faults on a robot online | sensor faults, not the developer's assumptions |

One-sentence difference: these tools estimate, type-check or score, and slamkit would give a verdict on each declared
assumption, with its detectable size, for a system that somebody else wrote. The search behind this table was short;
absence from it proves nothing.

## The deciding experiment

Question: on real past mistakes, does `examine` name the cause more often than what a developer has today?

- **Faults:** mistakes from the ledgers that can be replayed as a change to data or settings, chosen by a rule written
  before the tool exists. Faults used while building it do not count
- **Baseline:** free all continuous parameters, plus chi-square, NIS and the invariant checks. The pilot says it is strong
- **Measure:** right cause named, paired by fault; and false accusations on untouched data
- **Detectable gain** (one-sided exact paired test at 5 %, the tool losing on one fault in twenty): see the table below. With 30 faults a
  gain of 30 points is found four times in five. So the first task is to count the replayable faults
- **Kill:** fewer than 30 replayable faults, no gain at the 5 % level, or more than 5 % false accusations. Then
  `examine` stays a teaching tool in chapter 34 and the library makes no claim
- **Budget:** the count first, then one estimator (visual-inertial). No second estimator before the verdict

Chance that the experiment detects the gain:

| Faults | gain 20 points | 30 points | 40 points |
|---|---|---|---|
| 20 | 0.32 | 0.59 | 0.80 |
| 30 | 0.53 | 0.81 | 0.95 |
| 40 | 0.68 | 0.93 | 0.99 |
| 60 | 0.88 | 0.99 | 1.00 |

## Order of work

1. Count the replayable faults and have the count and the rule reviewed by someone who did not write them
2. `assume` and `examine` on the existing factor protocol, with the pilot as the first test
3. Discrete alternatives and the invariant monitor. The sample hold becomes one assumption instead of four fixes
4. The deciding experiment
5. Only after a pass: adapters that read the output of ORB-SLAM3, OpenVINS, GTSAM and KISS-ICP

## What stops

No new estimators, sensors or map types in slamkit. The modules the chapters use stay as teaching code. Design phases
4 to 8 wait for the verdict. Speed is not a goal.

## Weak points

- The largest class, our own wrong checks (27 %), is only partly reached: the detectable size helps, a badly posed
  question does not become a good one
- Two faults can produce the same residual. The report must then name both, and a user may find that disappointing
- Adapters see only what a system writes out. Without its Jacobians, each suspect costs a rerun
- 95 of the 197 problems are in classes the tool could reach in principle. How many it reaches in fact is unknown
