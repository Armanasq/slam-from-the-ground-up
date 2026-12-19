# Chapter 17 ledger

One entry per failed check or finding. Status stays open until the course owner closes it. No commits were made; hours
are wall-clock.

## Smoke finding 1: the batch slows a configuration by 1.66 (design change before the full run)

- Found: first smoke run, 2026-12-19, which passed every check. The sweep ran its seven configurations in parallel
  processes (one BLAS and OpenCV thread each, 32 cores, load average 4.9 when it started and 7.9 at its end); the
  base configuration took 106.6 ms per frame there and 64.4 ms in the profile run alone over the same 200 frames
- Test that separated the causes: none beyond the ratio itself; the second smoke run, with the same batch, gave a
  ratio of 1.02, so the slowdown depends on what else the machine runs at the time
- Change: the budget is judged on times measured alone, one configuration at a time, on frames 0 to 599; the batch
  gives only accuracy. The virtual-time runs moved out of the batch; the replays went from 1000 to 600 frames to keep
  the run near 20 min. No check or threshold changed. Recorded in validate.py's docstring
- Hours: 0.1. Detectable at: writing the sweep, by timing one configuration alone and in a batch first
- Status: open

## Smoke finding 2: the queue model's prediction from the profile missed the replay's drops

- Found: first smoke run. From the profile's service times the model predicted 4 drops at KITTI's rate over frames 0
  to 149; the real replay dropped 13
- Test that found the cause: check D2, the same model fed the replay's own send and service times, reproduced the 13
  dropped frames exactly (0 frames differ). The replay's mean service time was 75.8 ms against 64.4 ms in the profile
- Cause: the service times, not the queue rule. Why they changed (the load average rose from 1.5 to 4.1; the replay
  also reads images in a second thread of the same process) was not separated by a test
- Full run: the direction reversed (prediction 95 drops at speed 1 from the profile at load up to 12, replay 30 at load 6.7); D2 again reproduced the replay's drops exactly from its own times
- Status: open (a finding; the chapter shows it in the replay section)

## Cut: two real threads for tracking and local mapping

- The `ThreadedSLAM` class left by the earlier attempt ran chapter 16's system in two Python threads sharing the map
  under one lock, swapping the tracker's fields in and out around the mapper's work. A scratch probe on KITTI 00 frames
  0 to 59 ran without error (ATE 0.45 m against 0.41 m sequential, 7 keyframes against 18), but no test could
  separate the staleness that threads cause from a race in the field swapping, and its keyframes depended on thread
  timing. It was replaced by `TwoThreadModel`, a deterministic virtual-time model whose schedule has an exact check
  (T1). Hours: 0.2
- Status: open, for review by the course owner

## D3: dropped frames are silent (full run)

- Found: full run, 2026-12-19. At speed 3 (KITTI 00 frames 0 to 599, keep-last depth 1) 197 of 600 frames (32.8 %)
  were dropped. D3 asked the ATE of the poses read one per frame to be at least 5 times the ATE with the poses placed
  at their own frames; it was 37.2 m against 16.94 m (2.2 times). The run of the same frames with nothing dropped had
  0.99 m. FAIL. The smoke run did not evaluate D3 (declared full-run only)
- Test that found the cause (scratch diag_d3.py): the system without threads on fixed frame sets of frames 0 to 599
  that drop one frame in three, in gaps of 1, 3 and 8 frames (keep 2g, drop g): ATE 1.66, 3.82 and 5.37 m; tracking
  lost on 1, 2 and 4 frames; the worst step of the gap-8 run (8.8 m) follows a gap of 8. The replay had gaps of up to 8
- Cause: D3's premise was wrong. The drops do not only misplace poses in the bookkeeping; gaps of several frames break
  the constant-velocity prediction, tracking is lost and relocalised, and the trajectory itself degrades. The check
  and its threshold are not changed
- Hours: 0.3. Detectable at: writing the check, since chapter 16 (ledger F1, section sec-sys-loss) had already shown
  that 15 missing frames lose tracking; a gap-length run before the replay would have measured it
- Status: open

## Finding: chapter 16's 271 ms per frame against this chapter's 102 ms, cause not isolated

- Chapter 16 ran 13 configurations at once without limiting BLAS threads; this chapter ran one process with one
  thread per library. The separating test (scratch blas.py, KITTI 00 frames 0 to 199 alone, twice per setting, load
  average 15 to 19) gave 194 and 82 ms per frame with one BLAS thread and 130 and 89 ms with the default 32. The spread
  between repeats exceeded the difference between settings, so the cause is not isolated on this machine at that load
- Status: open

## Finding: the full run took 31 min against a target of about 20

- The machine's load average rose from 4.7 to 12 during the profile (9 min alone) and reached 18 during the parallel
  accuracy runs, from jobs outside this lab. Every timing in results.json is stored with its load average (`loads`)
- Status: open

## Penalty (answerability): D3's premise was set without measuring the effect of gap length

- The answerability rule asks for the expected effect against the instrument before a check is built. D3 assumed the
  tracker bridges the gaps a keep-last queue makes; chapter 16's ledger already held the evidence that it may not.
  Spent on it: the full run's replays (about 2.5 min of compute) and 0.3 h of diagnosis; no commits. Earliest
  detectable: before the first smoke run
- Status: open, for review by the course owner
