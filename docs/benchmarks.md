# The record of the pipelines

`benchmarks.json` says what `lio.Odometry`, `LidarSLAM`, `KeyframeSLAM` and `vio.StereoInertial` did on recordings of KITTI and EuRoC.
`tools/benchmark.py` writes it:

```
python tools/benchmark.py --smoke          # known answers and 200 frames of each run, do this first
python tools/benchmark.py --jobs 4         # the record: KITTI 00, frames 0 to 999, and five EuRoC flights
```

The data lie under `SLAM_KITTI`, `SLAM_EUROC` and `SLAM_EXTRA`, as for the course. A second call makes the runs that are missing or
failed, or were made with another version of the library or of the tool.

## One entry

| Field | Meaning |
|---|---|
| `status`, `error` | a run that did not end with a result is `failed` and stays in the file |
| `use` | `development` or `held-out`, from `registry.csv` |
| `version`, `machine`, `settings` | what was run, and on what |
| `frames`, `poses`, `frames_lost`, `frames_without_pose` | fed; with a pose that is trusted; with a pose that the pipeline calls lost; with none, such as before a start |
| `coverage_percent` | share of the reference's seconds that hold a trusted pose |
| `losses` | `score.losses`: stretches of more than 1 s without a trusted pose, and the time to recover |
| `ate_m`, `ate_deg`, `rpe_m`, `rpe_deg`, `kitti_percent` | `score.score` after an SE(3) alignment, the relative error over one frame |
| `keyframe_ate_m` | `StereoInertial` only: of the keyframes that left the window, which `slamfoundry odometry` writes |
| `ms_per_frame_median`, `ms_per_frame_p95`, `finish_s` | time in `step` or `images`, and of the work after the last frame |
| `load_max`, `times_usable` | a time taken with a load above 4 is not to be used |
| `base_mb`, `peak_mb` | resident memory before the first frame, and the most up to the last result |
| `reference_check` | what `score` found wrong with the reference, or could not tell |
| `warnings`, `stderr_tail` | what the run said |

## What it can and cannot say

- Every sequence of this record was used while the library was written (`registry.csv` says where), so none of its errors is evidence of how the
  pipelines do on new data
- One run each: a difference between two entries is not a verdict, `slamfoundry compare` asks for repeated runs
- The outputs differ in kind: `lio.Odometry` and `StereoInertial` give each pose when the frame comes, `KeyframeSLAM` and `LidarSLAM` give the
  trajectory after the last frame, with all that was learnt since. Compare `keyframe_ate_m` with `KeyframeSLAM`, not `ate_m`
- The first 1000 frames of KITTI 00 come back to no place, so `LidarSLAM` closes no loop there
- The rotation errors after an alignment of positions mean little where the path is short or straight
- Two of the references have known faults (`known-issues.md`): the ground truth of KITTI 00 is too long in its first frames, and the orientation
  in EuRoC's reference of V1_01 is wrong by over 2 deg, which shows in `ate_deg` there
- `reference_check` compares two trajectories and cannot say which is wrong. A `FAULT` in one entry that the other pipeline's entry on the same
  flight does not show is more likely the estimate's than the reference's
