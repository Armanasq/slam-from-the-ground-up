# How many past mistakes can be replayed

Status: rule written 2026-12-23, before the count. Step 1 of `2026-12-23-slamkit-vision.md`.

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
