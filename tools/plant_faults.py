"""Would the tests notice? Puts one wrong line at a time into a copy of slamfoundry and runs tests on the copy.
Usage: python tools/plant_faults.py [--only ID ...] [--jobs N] [test files or pytest options; default: tests/test_answers_*.py]
The faults are in planted_faults.json: what is wrong, which text replaces which, and whether the tests of 24 December 2026
caught it ("first"). The NumPy code is tested, without the compiled kernels. Exit 1 when a fault that has an effect passes."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAULTS = json.loads((ROOT / "tools/planted_faults.json").read_text())


def plant(fault, package):
    for name, right, wrong in fault["edits"]:
        f = package / name
        text = f.read_text()
        if text.count(right) != 1:
            raise SystemExit(f"{fault['id']}: slamfoundry/{name} holds {text.count(right)} times: {right}\nThe line has changed. Bring planted_faults.json up to date.")
        f.write_text(text.replace(right, wrong))


def run(fault, tests):
    """The tests that fail with this fault (None: the unchanged code), and pytest's last line."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for part in ("slamfoundry", "tests"):
            shutil.copytree(ROOT / part, d / part, ignore=shutil.ignore_patterns("*.so", "__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", d)
        if fault:
            plant(fault, d / "slamfoundry")
        env = dict(os.environ, PYTHONPATH=str(d), SLAMFOUNDRY_NATIVE="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        used = subprocess.run([sys.executable, "-c", "import slamfoundry; print(slamfoundry.__file__)"], cwd=d, env=env, capture_output=True, text=True).stdout
        assert used.startswith(str(d)), f"the tests would run on {used}"
        out = subprocess.run([sys.executable, "-m", "pytest", "-q", "--tb=no", "-p", "no:cacheprovider", *tests], cwd=d, env=env,
                             capture_output=True, text=True).stdout
    return re.findall(r"^(?:FAILED|ERROR) (\S+)", out, re.M), (out.strip() or "no output").splitlines()[-1]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="+", default=[], metavar="ID")
    a.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 3))
    a, tests = a.parse_known_args()
    tests = tests or sorted(str(p.relative_to(ROOT)) for p in ROOT.glob("tests/test_answers_*.py"))
    faults = [f for f in FAULTS if not a.only or f["id"] in a.only]
    if len(faults) < len(set(a.only)):
        raise SystemExit(f"unknown: {set(a.only) - {f['id'] for f in faults}}")
    failed, last = run(None, tests)
    if failed or " passed" not in last:
        raise SystemExit(f"the unchanged code has to pass first: {last} {failed}")
    print(f"unchanged: {last}")
    missed = 0
    with ThreadPoolExecutor(a.jobs) as pool:
        for f, (failed, last) in zip(faults, pool.map(lambda f: run(f, tests), faults)):
            missed += not failed and f["first"] != "no effect"
            print(f"{'caught' if failed else 'PASSES':<8}{f['id']:<26}{failed[0].split('::')[-1] if failed else f['what'][:110]}", flush=True)
    effect = sum(f["first"] != "no effect" for f in faults)
    print(f"{effect - missed} of {effect} faults with an effect are caught, {missed} pass")
    return missed > 0


if __name__ == "__main__":
    sys.exit(main())
