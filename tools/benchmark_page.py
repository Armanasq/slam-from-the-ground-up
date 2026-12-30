"""docs/benchmarks.md from docs/benchmarks.json: the words are here, the numbers in the record. tools/benchmark.py, tools/compare_others.py and
tools/where_time_goes.py call write() after they change the record.

usage: python tools/benchmark_page.py"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HEAD = """# The record of the pipelines

<!-- written by tools/benchmark_page.py from benchmarks.json, do not edit by hand -->

`benchmarks.json` says what `lio.Odometry`, `LidarSLAM`, `KeyframeSLAM` and `vio.StereoInertial` did on recordings of KITTI and EuRoC.
`tools/benchmark.py` writes it:

```
python tools/benchmark.py --smoke          # known answers and 200 frames of each run, do this first
python tools/benchmark.py --jobs 4         # the record: KITTI 00, frames 0 to 999, and five EuRoC flights
```

The data lie under `SLAM_KITTI`, `SLAM_EUROC` and `SLAM_EXTRA`, as for the course. A second call makes the runs that are missing or
failed, or were made with another version of the library or of the tool.

The sections "Against ..." are written by `tools/compare_others.py`, the ones on time by it and by `tools/where_time_goes.py`:

```
python tools/benchmark.py --jobs 4 --keep runs/                 # keeps the trajectories that the comparisons score
python tools/compare_others.py kiss --traj runs/ --jobs 4       # needs pip install kiss-icp evo
python tools/compare_others.py orbslam3 --traj runs/ --jobs 4   # needs ORB-SLAM3 runs in $SLAM_EXTRA/orbslam3_runs
python tools/compare_others.py graphs                           # needs GTSAM and the g2o files in $SLAM_EXTRA/g2o
taskset -c 2 python tools/compare_others.py times               # times: one core, a load of at most 4
taskset -c 2 python tools/where_time_goes.py
```

## Draws and two trajectories

One run of a sequence is one draw from a spread: on EuRoC V2_02, changes that no sensor would call a change have moved the ATE of
`KeyframeSLAM` by a factor of five. So each entry of the camera pipelines is run five times, draw 0 on the recording as it is, draw d with
-1, 0 or +1 grey level added to every pixel, and the tables give the median and the range. The LiDAR pipelines repeat themselves and
are run once (`--draws` changes this; there, draw d starts at scan d). Draws are small disturbances of one recording, not new data: their
range says how much of a number is luck, not how the pipeline does elsewhere.

`KeyframeSLAM` and `LidarSLAM` correct the past. Their causal trajectory is the poses as they were given out, one at each frame,
which is what a robot would have had; the corrected one is `trajectory()` after the last frame. `lio.Odometry` has only the causal one.
`StereoInertial` also corrects, at keyframes only: with `smooth()`, or, in a record made before it, as the keyframes left its window. Set
causal against causal and corrected against corrected.
"""

TAIL = """## One run in the record

| Field | Meaning |
|---|---|
| `status`, `error` | a run that did not end with a result is `failed` and stays in the file |
| `draw` | 0: the recording as it is, see above |
| `use` | `development` or `held-out`, from `registry.csv` |
| `version`, `machine`, `settings` | what was run, and on what |
| `frames`, `poses`, `frames_lost`, `frames_without_pose` | fed; with a pose that is trusted; with a pose that the pipeline calls lost; with none, such as before a start |
| `coverage_percent` | share of the reference's seconds that hold a trusted pose |
| `losses` | `score.losses`: stretches of more than 1 s without a trusted pose, and the time to recover |
| `ate_m`, `ate_deg`, `rpe_m`, `rpe_deg`, `kitti_percent` | `score.score` after an SE(3) alignment, the relative error over one frame; of the corrected trajectory where there is one |
| `causal_ate_m`, `causal_rpe_m`, `causal_kitti_percent` | the same of the poses as given out, for the systems that correct the past |
| `keyframe_ate_m` | `StereoInertial` only: of the keyframes that left the window, which `slamfoundry odometry` writes |
| `smoothed_ate_m` | `StereoInertial` only: of `smooth()` after the last frame, of the keyframes of the newest piece |
| `ms_per_frame_median`, `ms_per_frame_p95`, `finish_s` | time in `step` or `images`, and of the work after the last frame |
| `load_max`, `times_usable` | a time taken with a load above 4 is not to be used |
| `base_mb`, `peak_mb`, `finish_peak_mb` | resident memory before the first frame, the most up to the last frame, and the most up to the last result |
| `reference_check` | what `score` found wrong with the reference, or could not tell |
| `warnings`, `stderr_tail` | what the run said |

## What it can and cannot say

- Every sequence of this record was used while the library was written (`registry.csv` says where), so none of its errors is evidence of how the
  pipelines do on new data
- A difference between two entries is not a verdict: `slamfoundry compare` says what the runs can tell
- A verdict in the tables of the sections "Against ..." is on one recording. The runs behind it are draws of that recording, not independent
  recordings: "ours better" there says nothing about another one
- The first 1000 frames of KITTI 00 come back to no place, so `LidarSLAM` closes no loop there
- The rotation errors after an alignment of positions mean little where the path is short or straight
- Two of the references have known faults (`known-issues.md`): the ground truth of KITTI 00 is too long in its first frames, and the orientation
  in EuRoC's reference of V1_01 is wrong by over 2 deg, which shows in `ate_deg` there
- `reference_check` compares two trajectories and cannot say which is wrong. A `FAULT` in one entry that the other pipeline's entry on the same
  flight does not show is more likely the estimate's than the reference's
"""


def table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
                      *("| " + " | ".join(str(x) for x in r) + " |" for r in rows)]) + "\n"


def number(v, scale=1.0, digits=1):
    """"median (least to most)" of [median, least, most], or "-". One value once."""
    if v is None:
        return "-"
    m, lo, hi = (f"{scale * x:.{digits}f}" for x in v)
    return m if lo == hi else f"{m} ({lo} to {hi})"


def entries(rows):
    """The table of the entries of the record."""
    header = ["pipeline", "sequence", "runs", "ATE causal, cm", "ATE corrected, cm", "KITTI % causal / corrected", "lost frames",
              "ms per frame", "peak MB"]
    out = []
    for e in rows:
        kitti = "-" if e["causal_kitti_percent"] is None else number(e["causal_kitti_percent"], digits=2)
        if e["corrected_kitti_percent"] is not None:
            kitti += " / " + number(e["corrected_kitti_percent"], digits=2)
        keyframes = " (keyframes)" if e["pipeline"] == "stereo_inertial" and e["corrected_ate_m"] else ""
        out.append([f"`{e['pipeline']}`", e["sequence"], f"{e['ok']} of {e['draws']}", number(e["causal_ate_m"], 100),
                    number(e["corrected_ate_m"], 100) + keyframes, kitti, number(e["frames_lost"], digits=0),
                    number(e["ms_per_frame_median"], digits=0) if e["ms_per_frame_median"] else "load too high",
                    number(e["peak_mb"], digits=0)])
    return table(header, out)


def page(record):
    runs = record["runs"]
    commits = ", ".join(sorted({r["version"]["commit"] + (" with changes" if r["version"]["uncommitted"] else "") for r in runs}))
    out = [HEAD, f"## Results\n\nLibrary at commit {commits}, run on {', '.join(sorted({r['date'] for r in runs}))}. Median of the runs, and "
                 "in brackets the least and the most.\n", entries(record["entries"])]
    for name in sorted(record.get("compared", {})):
        s = record["compared"][name]
        out.append(f"## {s['title']}\n")
        out.append("".join(f"{line}\n" for line in s.get("text", [])))
        for t in s.get("tables", []):                                    # a row is one sequence, and so is its verdict
            out.append(table(["verdict, on this recording" if h == "verdict" else h for h in t["header"]], t["rows"]))
        if s.get("verdicts"):
            out.append("```\n" + "\n\n".join(s["verdicts"]) + "\n```\n")
    out.append(TAIL)
    return "\n".join(out)


def write(record=ROOT / "docs" / "benchmarks.json", md=ROOT / "docs" / "benchmarks.md"):
    Path(md).write_text(page(json.loads(Path(record).read_text())))


if __name__ == "__main__":
    write()
