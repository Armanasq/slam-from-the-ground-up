"""Chapter 31, the reader's lab. Fill in implicit_grad_range below, then run

    python chapters/31-learned-slam/exercise.py               # your function
    python chapters/31-learned-slam/exercise.py --reference   # the book's; must print "all agree"

The problem is the chapter's: a 2D position x from six noisy ranges z_i to known beacons, weights w_i, solved by
Gauss-Newton. Your function returns dU/dz and dU/dw at the solution x* from the implicit function theorem
(eq-learned-ift), written out by hand with no autograd. The script prints your gradient beside central finite
differences of the solve itself, and then beside the book's numbers from results.json.
"""
import sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import compare
from slamfoundry import learned

torch.set_default_dtype(torch.float64)
REF_RUN = "--reference" in sys.argv


def implicit_grad_range(x, b, z, w, dU_dx):
    """x (2,) the solution x*, b (6, 2) beacons, z (6,) ranges, w (6,) weights, dU_dx (2,). numpy arrays.
    Returns (dU/dz, dU/dw), each (6,)."""
    raise NotImplementedError(
        "eq-learned-ift: d_i = |x - b_i|, u_i = (x - b_i)/d_i, r_i = d_i - z_i. Gradient of E: g = sum w_i r_i u_i. "
        "H = dg/dx = sum w_i (u_i u_i^T + r_i (I - u_i u_i^T)/d_i). dg/dz_i = -w_i u_i, dg/dw_i = r_i u_i. "
        "Solve H^T q = dU_dx; then dU/dz_i = -q . dg/dz_i and dU/dw_i = -q . dg/dw_i")


if REF_RUN:
    def implicit_grad_range(x, b, z, w, dU_dx):
        gz, gw = learned.implicit_grad(learned.range_res(torch.tensor(b)), torch.tensor(x), torch.tensor(z),
                                       torch.tensor(w), torch.tensor(dU_dx), "exact")
        return gz.numpy(), gw.numpy()


# the problem of validate.py, built the same way
B = torch.tensor([[0.0, 0.0], [6.0, 0.0], [0.0, 5.0], [6.0, 5.0], [3.0, -2.0], [-2.0, 3.0]])
X_TRUE = torch.tensor([2.0, 1.5])
gen = torch.Generator().manual_seed(31)
Z = torch.linalg.norm(X_TRUE - B, dim=1) + 0.3 * torch.randn(6, generator=gen)
W = 0.5 + torch.rand(6, generator=gen)
res = learned.range_res(B)
U = lambda x: 0.5 * ((x - X_TRUE) ** 2).sum()
solve = lambda z, w: learned.gn_solve(res, torch.tensor([4.0, 3.0]), z, w, 30)

xs = solve(Z, W).detach()
gz, gw = implicit_grad_range(xs.numpy(), B.numpy(), Z.numpy(), W.numpy(), (xs - X_TRUE).numpy())
fz = learned.fd_grad(lambda zz: U(solve(zz, W)), Z).numpy()
fw = learned.fd_grad(lambda ww: U(solve(Z, ww)), W).numpy()
print("finite differences of the solve, the independent answer:")
print(f"{'':6}{'yours':>14}{'finite diff':>14}")
for i in range(6):
    print(f"dz{i:<4}{gz[i]:14.8f}{fz[i]:14.8f}")
for i in range(6):
    print(f"dw{i:<4}{gw[i]:14.8f}{fw[i]:14.8f}")
print()
rows = [(f"ex_dz{i}", f"{gz[i]:.8f}", 1e-6, 1e-9) for i in range(6)]
rows += [(f"ex_dw{i}", f"{gw[i]:.8f}", 1e-6, 1e-9) for i in range(6)]
ok = compare(rows, __file__)
sys.exit(0 if ok else 1)
