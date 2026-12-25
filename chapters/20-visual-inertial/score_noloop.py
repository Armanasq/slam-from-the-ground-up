"""Chapter 20, M3r reference: score the ORB-SLAM3 stereo-inertial no-loop runs (run_orbslam3.py --mode si_noloop) the
way validate.py does (slamfoundry.repro.score, SE(3) alignment, pairing within 10 ms) and save one row per run, with its
exit code, the load before and after it, whether it counts (started below the core count) and loops or merges in its
log, to $SLAM_EXTRA/orbslam3_runs/ch20_noloop/[smoke/]ates.json, so the reference can be reused after the slamfoundry IMU
fix without rerunning ORB-SLAM3. The smoke runs cover V2_01's first 600 frames; their ATE is against that stretch.
  python chapters/20-visual-inertial/score_noloop.py [--smoke]
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slamfoundry import datasets, repro

smoke = "--smoke" in sys.argv
root = Path(os.environ["SLAM_EXTRA"]) / "orbslam3_runs" / "ch20_noloop" / ("smoke" if smoke else "")
rows = []
for seq in ("V2_01_easy", "V2_02_medium"):
    tg, Tg, _ = datasets.euroc_groundtruth(seq)
    for d in sorted((root / seq).glob("run_*")):
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        log = (d / "log.txt").read_text(errors="replace")
        row = {"seq": seq, "run": d.name, "exit": meta["exit"], "load_before": meta.get("load_before"),
               "load_after": meta.get("load_after"), "loops": log.count("Loop detected") + log.count("Merge detected")}
        row["valid"] = meta["exit"] == 0 and row["load_before"] is not None and row["load_before"][0] < os.cpu_count()
        if meta["exit"] == 0:
            te, Te = repro.read_orbslam3_euroc(d / "f_traj.txt")
            row["ate_mm"] = round(1000 * repro.score(tg, Tg, te, Te, "se3", 0.01)["ate"], 2)
        rows.append(row)
        print(row)
(root / "ates.json").write_text(json.dumps({"cores": os.cpu_count(), "runs": rows}, indent=1))
print(f"{len(rows)} runs, {sum(r['valid'] for r in rows)} valid -> {root / 'ates.json'}")
