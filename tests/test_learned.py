"""slamfoundry.learned against independent answers: a closed form by hand and central finite differences."""
import pytest

torch = pytest.importorskip("torch", reason="the extra `learned` is not installed")
from slamfoundry import learned

torch.set_default_dtype(torch.float64)
B = torch.tensor([[0.0, 0.0], [6.0, 0.0], [0.0, 5.0], [6.0, 5.0], [3.0, -2.0], [-2.0, 3.0]])
XT = torch.tensor([2.0, 1.5])


def test_weighted_mean_by_hand():
    # x* = sum w y / sum w = 2.5; dx/dw_i = (y_i - x*) / sum w; dx/dy_i = w_i / sum w
    res = lambda x, y: x[0] - y
    y, w = torch.tensor([1.0, 3.0]), torch.tensor([1.0, 3.0])
    x = learned.gn_solve(res, torch.zeros(1), y, w, 1)
    gy, gw = learned.implicit_grad(res, x, y, w, torch.ones(1))
    assert abs(x.item() - 2.5) < 1e-14
    assert torch.allclose(gw, torch.tensor([-0.375, 0.125]), atol=1e-14)
    assert torch.allclose(gy, torch.tensor([0.25, 0.75]), atol=1e-14)


def _problem(sigma):
    g = torch.Generator().manual_seed(5)
    z = torch.linalg.norm(XT - B, dim=1) + sigma * torch.randn(6, generator=g)
    w = 0.5 + torch.rand(6, generator=g)
    return learned.range_res(B), z, w


def test_implicit_and_unrolled_match_finite_differences():
    res, z, w = _problem(0.3)
    c = torch.tensor([1.0, -2.0])
    U = lambda x: (c * x).sum()
    solve = lambda zz, ww: learned.gn_solve(res, torch.tensor([4.0, 3.0]), zz, ww, 30)
    xs = solve(z, w).detach()
    fd = torch.cat([learned.fd_grad(lambda zz: U(solve(zz, w)), z), learned.fd_grad(lambda ww: U(solve(z, ww)), w)])
    ift = torch.cat(learned.implicit_grad(res, xs, z, w, c, "exact"))
    zq, wq = z.clone().requires_grad_(True), w.clone().requires_grad_(True)
    U(solve(zq, wq)).backward()
    unr = torch.cat([zq.grad, wq.grad])
    assert (ift - fd).abs().max() < 1e-7 * fd.abs().max()
    assert (unr - fd).abs().max() < 1e-7 * fd.abs().max()
    gn = torch.cat(learned.implicit_grad(res, xs, z, w, c, "gn"))
    assert (gn - fd).abs().max() > 1e-4 * fd.abs().max()          # the dropped second-order term is visible


def test_gauss_newton_hessian_is_exact_at_zero_residual():
    res, z, w = _problem(0.0)
    c = torch.tensor([1.0, 2.0])
    xs = learned.gn_solve(res, torch.tensor([4.0, 3.0]), z, w, 30).detach()
    a = torch.cat(learned.implicit_grad(res, xs, z, w, c, "exact"))
    b = torch.cat(learned.implicit_grad(res, xs, z, w, c, "gn"))
    assert (a - b).abs().max() < 1e-12
