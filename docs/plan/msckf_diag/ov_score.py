"""Step 7b: run ov_run on sequences and score with diag.score. ov_score.py SEQ... (seeds: one run, single thread)."""
import subprocess, sys
from multiprocessing.pool import ThreadPool
from diag import *
OV = Path(os.environ["SLAM_EXTRA"]) / "src_survey/open_vins/config/euroc_mav/estimator_config.yaml"
VAR = {"ov_vio": "0 1 1 1", "ov_slam": "50 1 1 1", "ov_vio_nocal": "0 0 1 1", "ov_vio_10hz": "0 1 2 1", "ov_vio_imu10": "0 1 1 10"}
VAR.update({f"ov_vio_s{k}": f"0 1 1 1 {k}" for k in range(2, 20, 2)})


def go(a):
    seq, tag = a; f = CACHE / f"ov_{seq}_{tag}.txt"
    r = subprocess.run([str(CACHE / "ov_run"), str(OV), str(datasets.euroc_dir(seq)), str(f), *VAR[tag].split()], capture_output=True, text=True)
    if not f.exists() or f.stat().st_size == 0:
        return {"seq": seq, "tag": tag, "error": r.returncode, "tail": (r.stdout + r.stderr)[-400:]}
    d = np.loadtxt(f); I = np.eye(3)
    xs = [vio.State(x[1:10].reshape(3, 3).T, x[10:13], x[13:16], x[16:19], x[19:22]) for x in d]
    P = d[:, 22:].reshape(-1, 15, 15)
    o = {"seq": seq, "tag": tag, "start_s": round(d[0, 0] - float(datasets.euroc_groundtruth(seq)[0][0]), 1), **score(seq, d[:, 0], xs, P)}
    with open(CACHE / "results.jsonl", "a") as fh:
        fh.write(json.dumps(o) + "\n")
    return o


if __name__ == "__main__":
    tags = sys.argv[1].split(",")
    with ThreadPool(int(os.environ.get("NP", 2))) as P:
        for o in P.imap_unordered(go, [(s, t) for t in tags for s in sys.argv[2:]]):
            print(json.dumps(o), flush=True)
