"""Row 2.4 failed on BAL 49-7776: GTSAM stops 4.2e-5 above the core. Which of the two is not at a minimum? Tests, on
the same graph: (1) the convergence test (opt.at_minimum's scaled gradient and undamped predicted decrease) at both
answers; (2) the core started from GTSAM's answer; (3) GTSAM restarted from its own answer, again and again, and from
the core's answer. A minimum stays where it is under both solvers."""
import os, runpy, sys
import numpy as np
from slamkit import ba, solve
sys.argv = sys.argv[:1]
tool = runpy.run_path(os.path.join(os.path.dirname(__file__), "phase2_ba.py"))
gt = tool["gtsam_solve"]
p, s, _ = tool["visible"](*ba.read_bal(f"{os.environ['SLAM_EXTRA']}/bal/problem-49-7776-pre.txt.bz2"))
fixed = ba.gauge_fix(p, s)


def look(name, st):
    prob, v = ba.to_core(p, st, fixed=fixed)
    S = prob.structure(v)
    H = S.assemble(prob, v)
    g, D = S.gradient_and_scale(H)
    F = prob.cost(v)
    d = np.zeros(len(st.X)); np.maximum.at(d, p.pj, -tool["depth"](p, st))
    print(f"{name}: F = {F:.10g}, scaled gradient {np.abs(g / np.sqrt(D)).max():.1e}, undamped decrease / F "
          f"{-0.5 * g @ S.step(H, 1e-12, D) / F:.1e}, farthest points {np.sort(d)[-3:]}", flush=True)


def core(st, **k):
    prob, v = ba.to_core(p, st, fixed=fixed)
    x, rep = solve.solve(prob, v, max_iter=2000, f_tol=1e-12, rank=False, **k)
    return ba.State(x["T"], x["X"], x["c"]), rep


c, rep = core(s)
look("core's answer", c)
g1, *_ = gt(p, s)
look("GTSAM's answer", g1)
c2, rep = core(g1)
look(f"core from GTSAM's answer, {rep.accepted}+{rep.rejected} steps, stop {rep.stop}", c2)
g = g1
for k in range(4):
    g, _, F, it, _ = gt(p, g)
    look(f"GTSAM restarted ({k + 1}), {it} iterations", g)
g3, F0, F, it, _ = gt(p, c)
look(f"GTSAM from the core's answer, {it} iterations, its own cost {F0:.10g} -> {F:.10g}", g3)
