# How many past mistakes can be replayed

Status: counted twice on 2026-12-23, not yet reviewed by an outside reader. The rule below was committed before the
count (4255635) and is unchanged. Step 1 of `2026-12-23-slamkit-vision.md`.

## Question

The deciding experiment compares `examine` with what a developer has today, on mistakes that really happened. The plan
stops it when fewer than 30 of them can be replayed. How many can?

## Rule

Source: every entry of `LEDGER.md` (it contains the chapter ledgers) and `2026-12-22-phase2-log.md`, as of commit
628e53e. An entry with several separate causes gives several faults. A fault counts when all of these hold.

1. **Cause tested.** The entry names a cause and the test that found it. A suspected cause does not count
2. **A real mistake.** Somebody believed something false at the time. Faults planted on purpose by an experiment do not
   count, and neither does a known limit of an algorithm
3. **A wrong statement about the problem.** The false belief concerns a frame, transform, unit, time stamp, sensor model,
   noise, calibration, data association setting or reference that enters an estimate. A wrong threshold in one of our
   checks, a wrong sentence in the text, a timing and a build failure do not count
4. **Replayable.** It can be put back by changing data or settings, or by a change of the input that has the same effect
   as the old code, on data we hold, with everything else unchanged
5. **Visible.** It changed an estimate, its residuals or its covariance by an amount the entry states
6. **One right answer.** The wrong statement and its correct value can be written down before the tool runs
7. **Not used for building.** The pilot's three suspects (Vicon clock, Vicon rotation, gyroscope scale) and the sample
   hold, which the plan names as a design case, do not count
8. **Counted once.** The same false belief in several modules or chapters is one fault, because repeats are not
   independent evidence

Each candidate gets yes, no or unclear, with the number of the first condition that fails or is unclear.

**Invariant faults** (a matrix left SO(3), a false `converged`, a zero covariance) fail condition 3. They are listed
separately: the baseline has the same invariant checks, so they can hardly show a gain.

## What the count decides

- Low count: the yes faults. High count: yes, unclear and invariant faults together
- High count below 30: the experiment is stopped, as the plan says
- Low count 30 or more: it may go on, if enough of the faults fit the one estimator in the budget (visual-inertial).
  That number is reported too. If it is below 30, the plan contradicts itself and the owner decides
- Otherwise: undecided until each unclear case is settled

The rule is not changed after the count starts. A flaw found later is written down next to the result.

## Known weakness

The entries had been sorted once by class before this rule was written, so the rule is not blind to them. A second
count, made from the rule and the ledgers without seeing the first, measures how much depends on the reader.

## Result

| | First count | Second count |
|---|---|---|
| yes (low count) | 15 | 13 |
| unclear | 17 | 16 |
| invariant | 6 | 5 |
| high count | 38 | 34 |
| visual-inertial, yes | 1 | 1 |
| visual-inertial, yes, unclear and invariant | 6 | 4 |

The lists are `replayable-faults/count_1.tsv` (candidates only) and `count_2.tsv` (rejected entries too).

- Ten faults are a yes in both counts, and 18 in at least one
- By the letter of the rule the total is undecided: the low count is below 30 and the high count above it
- The budget is not undecided. It allows one estimator, the visual-inertial one. Seven faults at most fit it, taking
  every case that either count called yes, unclear or invariant and that either count placed there. The plan needs 30
- With seven faults the exact test can reach 5 % only if the tool wins at least five and loses none (1/32 = 0.031). In
  the pilot the baseline did as well as the tool

So the deciding experiment cannot be run as planned. Settling the unclear cases cannot change that, and they were left
as they are. Whether to stop is the owner's decision.

## Why so few

Most visual-inertial faults in the ledgers are one mistake, the sample hold, which the plan had already used as a design
case. Most other entries are about our own checks. The 95 "in reach in principle" of the plan came from headings.

## Flaws of the rule, found while counting

- It does not say whether a wrong reference that only scores an estimate counts. Read strictly, the one visual-inertial
  yes goes too
- It does not say how exactly the correct value must be known. That decides seven of the second count's unclear cases
- Settings that belong partly to the algorithm (descriptor policy, correspondence distance) can be read either way
- The high count includes invariant faults, which can hardly show a gain. Without them it is 32 and 29
- No fault was replayed. A yes on condition 4 is a judgement
