"""Why does BAL 49-7776 report 11 directions beyond the gauge at its answer? Hypothesis:
points that BA pushed towards infinity, whose depth nobody sees. Tests: (1) the smallest eigenvalue of each point's own
3x3 block, unit diagonal, counts them; (2) those points are the far ones; (3) without them the nullity is 0 / 7."""
import os, runpy, sys
import numpy as np
from slamkit import ba, solve
sys.argv = sys.argv[:1]
tool = runpy.run_path(os.path.join(os.path.dirname(__file__), "phase2_ba.py"))
p, s, _ = tool["visible"](*ba.read_bal(f"{os.environ['SLAM_EXTRA']}/bal/problem-49-7776-pre.txt.bz2"))
fixed = ba.gauge_fix(p, s)
prob, v = ba.to_core(p, s, fixed=fixed)
print("start: nullity", solve.nullity(prob, v), "held")
x, rep = solve.solve(prob, v, max_iter=2000, f_tol=1e-12)
print("answer: nullity", rep.nullity, "held; F", rep.cost[-1])
sc = ba.State(x["T"], x["X"], x["c"])
for name, st in (("start", s), ("answer", sc)):
    V = ba.normal_blocks(p, st)[1]
    q = 1 / np.sqrt(np.einsum("pii->pi", V))
    lam = np.linalg.eigvalsh(V * q[:, :, None] * q[:, None, :])[:, 0]
    d = np.zeros(len(st.X)); np.maximum.at(d, p.pj, -tool["depth"](p, st))
    n = np.bincount(p.pj)
    o = np.argsort(lam)[:14]
    print(name, "smallest point eigenvalues", " ".join(f"{a:.0e}" for a in lam[o]), "\n   their depth", " ".join(f"{a:.0e}" for a in d[o]),
          "\n   observations", n[o], f"; median depth {np.median(d):.1f}")
    if name == "answer":
        far = lam < 1e-12
keep = ~far[p.pj]
u, pj = np.unique(p.pj[keep], return_inverse=True)
p2, s2 = ba.BA(p.ci[keep], pj, p.z[keep]), ba.State(sc.T, sc.X[u], sc.c)
print(f"without those {far.sum()} points: nullity", solve.nullity(*ba.to_core(p2, s2, fixed=fixed)), "held,", solve.nullity(*ba.to_core(p2, s2)), "free")
