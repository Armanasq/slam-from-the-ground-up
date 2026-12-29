"""Chapter 31: differentiating through a Gauss-Newton solve, by unrolling and by the implicit function theorem.

The lower problem is weighted least squares, E(x) = 1/2 sum_i w_i r_i(x, z_i)^2, solved by Gauss-Newton. The weights w
and measurements z play the part of a network's outputs (DPVO's confidence and flow revision). An upper loss U(x*)
needs dU/dw and dU/dz through the solution x*(w, z). Three routes, each checked against the others in validate.py:
unrolled autograd through the iterations, the implicit function theorem at x*, and central finite differences.
All functions are float64 torch and work on one small problem; r(x, z) returns the residual vector.
"""
from ..core._lazy import module as _lazy_module
from ..core.types import one_of
torch = _lazy_module("torch")         # optional dependency: imported at first use


def gn_solve(res, x0, z, w, iters):
    """`iters` Gauss-Newton steps from x0, every operation recorded by autograd (eq-learned-gn-step), so the result
    can be differentiated with respect to z and w by unrolling. J comes from torch.func.jacrev of the residual."""
    x = x0
    for _ in range(iters):
        r = res(x, z)
        J = torch.func.jacrev(res)(x, z)                        # (m, n)
        H = J.T @ (w[:, None] * J)                              # Gauss-Newton Hessian J^T W J
        g = J.T @ (w * r)                                       # gradient of E
        x = x - torch.linalg.solve(H, g)
    return x


def implicit_grad(res, x_star, z, w, dU_dx, hessian="exact"):
    """dU/dz and dU/dw at a converged x* from the implicit function theorem (eq-learned-ift).
    The stationarity condition g(x*, z, w) = 0 with g = J^T W r gives dx*/dtheta = -H^-1 dg/dtheta, so
    dU/dtheta = -q^T dg/dtheta with H^T q = dU/dx. hessian='exact' uses H = dg/dx (autograd), which includes the
    term sum_i w_i r_i d2r_i/dx2; hessian='gn' uses J^T W J, which drops it and is exact only at zero residual."""
    one_of("hessian", hessian, ("exact", "gn"))
    x = x_star.detach().clone().requires_grad_(True)
    z = z.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    r = res(x, z)
    E = 0.5 * (w * r ** 2).sum()
    g = torch.autograd.grad(E, x, create_graph=True)[0]        # g = J^T W r, still a function of x, z, w
    if hessian == "exact":
        H = torch.stack([torch.autograd.grad(g[k], x, retain_graph=True)[0] for k in range(len(x))])
    else:
        J = torch.func.jacrev(res)(x.detach(), z.detach())
        H = J.T @ (w.detach()[:, None] * J)
    q = torch.linalg.solve(H.T.detach(), dU_dx)
    gz, gw = torch.autograd.grad(g, (z, w), grad_outputs=-q)   # -q^T dg/dz, -q^T dg/dw
    return gz, gw


def fd_grad(fun, theta, h=1e-6):
    """Central finite differences of a scalar fun(theta), one coordinate at a time: the independent answer."""
    out = torch.zeros_like(theta)
    for k in range(len(theta)):
        e = torch.zeros_like(theta)
        e[k] = h
        out[k] = (fun(theta + e) - fun(theta - e)) / (2 * h)
    return out


def range_res(beacons):
    """Residuals of range measurements to known 2D beacons: r_i = |x - b_i| - z_i."""
    return lambda x, z: torch.linalg.norm(x[None, :] - beacons, dim=1) - z
