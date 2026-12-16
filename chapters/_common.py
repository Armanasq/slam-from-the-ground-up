"""Shared by the chapter validate scripts: figure style, result writing, the smoke flag.

Palette: slots 1-4 of a categorical palette checked for colour-vision deficiency (blue, orange, aqua, yellow);
reference data (ground truth) is always near-black. Colour never carries identity alone: every figure also uses
direct labels or line styles, because slots 2-4 have less than 3:1 contrast on white.
"""
import json
import sys
from pathlib import Path
import matplotlib
from cycler import cycler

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


class Results:
    """Collects numbers and pass/fail checks; writes results.json next to the calling script."""

    def __init__(self, script):
        self.dir = Path(script).resolve().parent
        (self.dir / "figures").mkdir(exist_ok=True)
        self.values, self.checks = {}, []

    def __setitem__(self, k, v):
        self.values[k] = v

    def check(self, name, ok, detail):
        self.checks.append({"name": name, "pass": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    def fig(self, f, name):
        f.savefig(self.dir / "figures" / f"{name}.png")
        plt.close(f)

    def write(self):
        ok = all(c["pass"] for c in self.checks)
        out = {"smoke": SMOKE, "pass": ok, "checks": self.checks, "values": self.values}
        name = "results.smoke.json" if SMOKE else "results.json"
        (self.dir / name).write_text(json.dumps(out, indent=1) + "\n")
        print(("SMOKE " if SMOKE else "") + ("PASS" if ok else "FAIL"))
        sys.exit(0 if ok else 1)
