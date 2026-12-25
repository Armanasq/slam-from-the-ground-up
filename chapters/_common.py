"""Shared by the chapter validate scripts: figure style, result writing, the smoke flag.

Palette: slots 1-4 of a categorical palette checked for colour-vision deficiency (blue, orange, aqua, yellow);
reference data (ground truth) is always near-black. Colour never carries identity alone: every figure also uses
direct labels or line styles, because slots 2-4 have less than 3:1 contrast on white.
"""
import json
import os
import sys
from pathlib import Path
import matplotlib
from cycler import cycler

os.environ.setdefault("SLAMFOUNDRY_NATIVE", "0")      # published numbers come from the NumPy code, not the compiled kernels
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REF = "#191919"
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
GRID = "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": REF, "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "legend.frameon": False,
    "axes.prop_cycle": cycler(color=C),
})

SMOKE = "--smoke" in sys.argv


def _plain(x):
    """JSON fallback for numpy scalars and arrays, so a check can record np.int64 or np.float64 as they come."""
    import numpy as np
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


class Results:
    """Collects numbers and pass/fail checks; writes results.json next to the calling script."""

    def __init__(self, script):
        self.dir = Path(script).resolve().parent
        self.values, self.checks = {}, []

    def out(self, sub):
        """Folder for figures, data or media. A smoke run writes to smoke/<sub>, so it never overwrites what the full run
        made and the book shows (chapter 35's page showed smoke figures until this existed)."""
        d = self.dir / ("smoke" if SMOKE else ".") / sub
        d.mkdir(parents=True, exist_ok=True)
        return d

    def __setitem__(self, k, v):
        self.values[k] = v

    def check(self, name, ok, detail):
        self.checks.append({"name": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def add_diagnostic(self, name):
        """Take over the values that the diagnostic script <name>.py measured last (see diagnostic below)."""
        self.values.update(json.loads((self.dir / f"{name}.json").read_text()))

    def data(self, name, obj):
        """Small JSON for an interactive (OJS) figure: chapters/NN-*/data/<name>.json, loaded with FileAttachment."""
        (self.out("data") / f"{name}.json").write_text(json.dumps(obj, separators=(",", ":")))

    def fig(self, f, name):
        f.savefig(self.out("figures") / f"{name}.png")
        plt.close(f)

    def write(self):
        ok = all(c["pass"] for c in self.checks)
        out = {"smoke": SMOKE, "pass": ok, "checks": self.checks, "values": self.values}
        name = "results.smoke.json" if SMOKE else "results.json"
        (self.dir / name).write_text(json.dumps(out, indent=1, default=_plain) + "\n")
        print(("SMOKE " if SMOKE else "") + ("PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 1)


def diagnostic(script, values):
    """For a diagnostic script beside validate.py: writes its values to <script>.json and into the chapter's results.json, so
    the text can quote them without a full run. validate.py reads the same file (Results.add_diagnostic), so a later
    full run keeps them. Values only: a diagnostic never touches a check."""
    p = Path(script).resolve()
    p.with_suffix(".json").write_text(json.dumps(values, indent=1, default=_plain) + "\n")
    f = p.parent / "results.json"
    r = json.loads(f.read_text())
    r["values"].update(values)
    f.write_text(json.dumps(r, indent=1, default=_plain) + "\n")


def compare(rows, script):
    """For a chapter's exercise.py: print the reader's numbers beside the book's and say which agree.
    rows: list of (key in results.json values, the reader's value, relative tolerance, absolute tolerance).
    Returns True when every row agrees. The book's numbers come from the chapter's results.json."""
    book = json.loads((Path(script).resolve().parent / "results.json").read_text())["values"]
    ok_all = True
    print(f"{'quantity':<34}{'yours':>16}{'book':>16}  agree")
    for key, yours, rtol, atol in rows:
        ref = book[key]
        try:
            ok = abs(float(yours) - float(ref)) <= atol + rtol * abs(float(ref))
        except (TypeError, ValueError):
            ok = str(yours) == str(ref)
        ok_all &= ok
        print(f"{key:<34}{str(yours):>16}{str(ref):>16}  {'yes' if ok else 'NO'}")
    print("all agree" if ok_all else "some differ: read the chapter section named by the key, then your code")
    return ok_all
