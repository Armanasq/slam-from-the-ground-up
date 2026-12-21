"""Second GPU worker for the registered R-MH runs (2026-12-21): runs the MISSING run indices of one flight from the
highest down, with exactly run_dpvo.py's per-run command, seed and meta.json, so the protocol is unchanged.
Collision guard: an index is skipped if its directory exists, and the worker stops once the main loop (which goes up
from run_00) is within two indices of the next one it would take.

    python chapters/31-learned-slam/run_dpvo_tail.py MH_03_medium 20 20
"""
import json, os, platform, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_dpvo as R

seq, runs, first_seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
extra = Path(os.environ["SLAM_EXTRA"]) / "dpvo"
dpvo_dir = Path(os.environ.get("DPVO_DIR", extra / "DPVO"))
py = os.environ.get("DPVO_PYTHON", str(extra / "venv" / "bin" / "python"))
env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(dpvo_dir), os.environ.get("DPVO_PYTHONPATH", "")]))
sd = extra / "runs" / "ch31" / seq
imgs, stamps, calib = R.frame_list(seq, False)
assert not calib and (sd / "stamps.txt").exists()
commit = subprocess.run(["git", "-C", str(dpvo_dir), "log", "-1", "--format=%H"], capture_output=True, text=True).stdout.strip()
for k in range(runs - 1, -1, -1):
    d = sd / f"run_{k:02d}"
    if d.exists():
        continue
    main_at = max([int(p.name[4:]) for p in sd.glob("run_*") if int(p.name[4:]) < k], default=-1)
    if main_at >= k - 2:
        print("main loop at", main_at, "- stopping before", k, flush=True)
        break
    seed = first_seed + k
    d.mkdir()
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    cmd = [py, R.__file__, "--worker", "--imagedir", str(imgs[0].parent), "--calib", str(dpvo_dir / "calib" / "euroc.txt"),
           "--stamps", str(sd / "stamps.txt"), "--out", str(d), "--dpvo_dir", str(dpvo_dir), "--seed", str(seed)]
    t0 = time.time()
    with open(d / "log.txt", "w") as log:
        p = subprocess.run(cmd, cwd=dpvo_dir, env=env, stdout=subprocess.PIPE, stderr=log, text=True)
    stats = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {}
    meta = {"exit": p.returncode, "seed": seed, "seq": seq, "stride": R.STRIDE, "commit": commit, "gpu_before": gpu,
            "host": platform.node(), "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
            "cmd": cmd, "worker": "run_dpvo_tail.py", **stats}
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    print(seq, d.name, "seed", seed, "exit", p.returncode, stats, flush=True)
