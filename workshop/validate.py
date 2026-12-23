"""Workshop: does the system on the pages work, on its own, on real data? Limits fixed on 2026-12-23 before myslam was written:
W1  the pages contain every function once, myslam has at most 900 lines and imports nothing but numpy, scipy and cv2
W2  the reader's tests pass with warnings as errors, in a folder that holds only what the pages show
W3  no lost frame on KITTI 00 (4541 frames) in the full system
W4  ATE without loops at most 15 m (chapter 10's odometry: 12.85 m)
W5  ATE with loops at most 3.5 m (3 times ORB-SLAM3's median, the M2 bound of chapter 16)
Usage: python workshop/validate.py [--smoke] [--logs DIR]. --smoke: 300 frames, W4 only, prints and writes nothing. --logs reads
the logs full.log, noloops.log and vo.log of finished runs whose myslam/ beside them is identical to this one."""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = {"full": [], "noloops": ["--no-loops"], "vo": ["--no-loops", "--no-ba"]}


def tangle(out):
    """Rebuild myslam/ and tests/ from the code blocks of the pages, in page order."""
    files = {}
    for page in sorted(HERE.glob("[0-9]-*.qmd")):
        for name, code in re.findall(r'^```\{\.python filename="workshop/([^"]+)"\}\n(.*?)^```$', page.read_text(), re.M | re.S):
            files.setdefault(name, []).append(code)
    for name, blocks in files.items():
        blocks.sort(key=lambda b: not b.startswith('"""'))              # a file's header comes first
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        (out / name).write_text("\n\n".join(blocks) + ('\n\nif __name__ == "__main__":\n    main()\n' if name.endswith("slam.py") else ""))
    (out / "myslam/__init__.py").touch()


def modules(path):
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Import):
            yield from (a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and not n.level:
            yield n.module.split(".")[0]


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--smoke", action="store_true")
    a.add_argument("--logs", type=Path)
    a = a.parse_args()
    env = {**os.environ, "PYTHONPATH": ""}
    checks, values = [], {}

    def check(name, ok, detail):
        checks.append(dict(name=name, **{"pass": bool(ok)}, detail=detail))
        print("PASS" if ok else "FAIL", name, "|", detail, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tangle(tmp)
        src = sorted((HERE / "myslam").glob("*.py"))
        body = lambda p: sorted(ast.dump(n) for n in ast.parse(p.read_text()).body)      # the pages may use another order
        same = all(body(tmp / "myslam" / p.name) == body(p) for p in src)
        lines = sum(len(p.read_text().splitlines()) for p in src)
        used = {m for p in src for m in modules(p)} - set(sys.stdlib_module_names)
        check("W1 pages hold the system", same and lines <= 900 and used <= {"numpy", "scipy", "cv2"}, f"{lines} lines, imports {sorted(used)}")
        t = subprocess.run([sys.executable, "-W", "error", "-m", "pytest", "-q", "-W", "error", "-p", "no:cacheprovider", "-c", os.devnull,
                            "--rootdir", ".", "tests"], cwd=tmp, env={**env, "PYTHONPATH": "."}, capture_output=True, text=True)
        check("W2 the reader's tests", t.returncode == 0, t.stdout.strip().splitlines()[-1])
        if a.logs:
            for p in src:
                assert (a.logs / "myslam" / p.name).read_text() == p.read_text(), f"{p.name} differs from the one that ran"
            out = {k: (a.logs / f"{k}.log").read_text() for k in RUNS}
        else:
            seq = os.environ["SLAM_KITTI"] + "/00"
            runs = {"noloops": RUNS["noloops"] + ["--frames", "300"]} if a.smoke else RUNS
            ps = {k: subprocess.Popen([sys.executable, "-W", "error", "-m", "myslam.slam", seq, *v], cwd=tmp, env=env,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for k, v in runs.items()}
            out = {k: p.communicate()[0] for k, p in ps.items()}
    for k, text in out.items():
        m = re.search(r"(\d+) frames, (\d+) lost, (\d+) loops, (\d+) ms per frame\nATE ([\d.]+) m", text)
        assert m, f"{k} did not finish:\n{text[-800:]}"
        values.update({f"{k}_{n}": v for n, v in zip(("frames", "lost", "loops", "ms", "ate"), m.groups())})
    print(values)
    if not a.smoke:
        check("W3 no lost frame", values["full_lost"] == "0" and values["full_frames"] == "4541", f"{values['full_lost']} of {values['full_frames']}")
    check("W4 ATE without loops", float(values["noloops_ate"]) <= 15, f"{values['noloops_ate']} m, limit 15")
    if not a.smoke:
        check("W5 ATE with loops", float(values["full_ate"]) <= 3.5, f"{values['full_ate']} m, limit 3.5")
        values["n_lines"] = str(lines)
        ok = all(c["pass"] for c in checks)
        (HERE / "results.json").write_text(json.dumps({"smoke": False, "pass": ok, "checks": checks, "values": values}, indent=1) + "\n")
    sys.exit(not all(c["pass"] for c in checks))
