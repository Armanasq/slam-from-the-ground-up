"""Chapter 31 from scratch: automatic differentiation, and range weights
learned through a Gauss-Newton solve. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

SIGMA = np.array([0.05, 0.3] * 3)[:, None]  # noise of the six beacons, m
ANGLE = np.arange(6) * np.pi / 3
BEACONS = 4 * np.c_[np.cos(ANGLE), np.sin(ANGLE)]


def fit_shape(g, shape):
    """Undo broadcasting: sum g over the axes numpy had stretched."""
    g = g.sum(tuple(range(g.ndim - len(shape))))
    axes = tuple(k for k, n in enumerate(shape) if n == 1)
    return g.sum(axes, keepdims=True)


class Var:
    """An array that remembers which arrays it was computed from. back
    holds one function per parent: gradient here -> gradient there."""

    __array_ufunc__ = None  # let array - Var reach Var.__rsub__

    def __init__(self, value, parents=(), back=()):
        self.value = np.asarray(value, float)
        self.parents, self.back = parents, back

    def __add__(a, b):
        b = as_var(b)
        return Var(a.value + b.value, (a, b), (lambda g: g, lambda g: g))

    def __mul__(a, b):
        b = as_var(b)
        back = (lambda g: g * b.value, lambda g: g * a.value)
        return Var(a.value * b.value, (a, b), back)

    def __pow__(a, n):
        back = (lambda g: g * n * a.value ** (n - 1),)
        return Var(a.value**n, (a,), back)

    def __matmul__(a, b):
        b = as_var(b)
        back = (lambda g: g @ mT(b.value), lambda g: mT(a.value) @ g)
        return Var(a.value @ b.value, (a, b), back)

    def __sub__(a, b):
        return a + as_var(b) * -1.0

    def __rsub__(a, b):
        return as_var(b) - a

    def __truediv__(a, b):
        return a * as_var(b) ** -1.0

    def sum(a, axis=None):
        s = a.value.sum(axis, keepdims=True)
        return Var(s, (a,), (lambda g: g * np.ones_like(a.value),))


def as_var(x):
    return x if isinstance(x, Var) else Var(x)


def mT(a):
    """Transpose the last two axes of an array or a Var."""
    if isinstance(a, Var):
        return Var(mT(a.value), (a,), (mT,))
    return a.swapaxes(-1, -2)


def exp(a):
    e = np.exp(a.value)
    return Var(e, (a,), (lambda g: g * e,))


def solve(A, b):
    """x = A^-1 b for (..., n, n) and (..., n, 1)."""
    x, B = np.linalg.solve(A.value, b.value), np.linalg.inv(mT(A.value))
    return Var(x, (A, b), (lambda g: -B @ g @ mT(x), lambda g: B @ g))


def backward(out, seed=1.0):
    """Put d(sum(seed * out)) / dv into v.grad for every v behind out."""
    order, seen = [], set()

    def visit(v):
        if id(v) not in seen:
            seen.add(id(v))
            for p in v.parents:
                visit(p)
            order.append(v)

    visit(out)
    for v in order:
        v.grad = np.zeros_like(v.value)
    out.grad = out.grad + seed
    for v in reversed(order):
        for p, back in zip(v.parents, v.back):
            p.grad = p.grad + fit_shape(back(v.grad), p.value.shape)


def gradient(x, z, w):
    """g = J' W r and J' W J of the ranges, for positions x (T, 1, 2),
    ranges z (T, 6, 1) and weights w (6, 1)."""
    e = x - BEACONS
    d = (e**2).sum(-1) ** 0.5
    J = e / d
    return mT(J) @ (w * (d - z)), mT(J) @ (w * J)


def positions(z, w, steps):
    """Gauss-Newton from the centre, for all T positions at once."""
    x = Var(np.zeros((len(z.value), 1, 2)))
    for _ in range(steps):
        g, H = gradient(x, z, w)
        x = x - mT(solve(H, g))
    return x


def implicit(x_star, z, w, dU_dx, drop=False):
    """dU/dw at a solution, from one linearisation and no history. drop
    uses J' W J for the Hessian, without the second derivatives."""
    x, w = Var(x_star), Var(w)
    g, H_gn = gradient(x, Var(z), w)
    rows = []
    for k in range(2):  # the full H is the derivative of g
        backward(g, np.eye(2)[k][:, None])
        rows.append(x.grad[:, 0])
    H = H_gn.value if drop else np.stack(rows, 1)
    backward(g, -np.linalg.solve(mT(H), mT(dU_dx)))
    return w.grad


def upper(z, w, truth, steps=8):
    """The solution, and U, its mean squared distance from the truth."""
    x = positions(as_var(z), as_var(w), steps)
    return x, ((x - truth) ** 2).sum() * (1 / len(truth))


def loss(s, z, truth, steps=8):
    """U with weights exp(s), and dU/ds."""
    s = Var(np.reshape(s, (6, 1)))
    U = upper(z, exp(s), truth, steps)[1]
    backward(U)
    return U.value.item(), s.grad.ravel()


def flight(n, seed):
    """n true positions near the centre and their noisy ranges."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, (n, 1, 2))
    z = np.linalg.norm(x - BEACONS, axis=-1, keepdims=True)
    return x, z + SIGMA * rng.normal(size=z.shape)


def learn(x, z, steps=8, kinds=np.eye(6)):
    """Log weights that minimise U, and the root of that U. kinds (6, k):
    s = kinds @ a, so that beacons can share one of k numbers."""

    def shared(a):
        U, g = loss(kinds @ a, z, x, steps)
        return U, kinds.T @ g

    start = np.zeros(kinds.shape[1])
    out = minimize(shared, start, method="BFGS", jac=True)
    return kinds @ out.x, out.fun**0.5


def slope(f, x, h=1e-5):
    """Central differences of f in every entry of x. f returns a Var."""
    steps = h * np.eye(x.size).reshape(-1, *x.shape)
    rise = [(f(x + d) - f(x - d)).value.item() for d in steps]
    return np.reshape(rise, x.shape) / (2 * h)


def test_used_twice():
    x = Var([[3.0]])  # y = x / 2 + x x, so dy/dx = 1 / 2 + 2 x
    backward(x / 2 + x * x)
    assert x.grad == 6.5


def test_every_operation():
    rng = np.random.default_rng(0)
    A, b, c = rng.normal(size=(5, 2, 2)), rng.random((2, 1)), rng.random(2)

    def f(*args):
        A, b, c = map(as_var, args)
        y = solve(mT(A) + 4 * np.eye(2), b * c - A) @ b
        return (exp(y) / (np.ones(2) - b) ** 2 * c).sum()

    v = Var(A), Var(b), Var(c)
    backward(f(*v))
    for k in range(3):
        num = slope(lambda x: f(*v[:k], x, *v[k + 1 :]), v[k].value)
        np.testing.assert_allclose(v[k].grad, num, rtol=1e-6, atol=1e-7)


def test_weighted_mean_by_hand():
    y, w = Var([[1.0], [3.0]]), Var([[1.0], [3.0]])
    x = solve(w.sum(0), (w * y).sum(0))
    backward(x)
    np.testing.assert_allclose(x.value, [[2.5]])
    np.testing.assert_allclose(w.grad, [[-0.375], [0.125]])
    np.testing.assert_allclose(y.grad, [[0.25], [0.75]])


def ways(steps):
    """dU/dw after K steps for one position: differences, unrolled,
    implicit, implicit with J' W J. Also the distance still to go."""
    truth, z = flight(1, 3)
    w = Var(np.linspace(0.5, 1.5, 6)[:, None])
    x, U = upper(z, w, truth, steps)
    backward(U)
    num = slope(lambda w: upper(z, w, truth, steps)[1], w.value)
    args = x.value, z, w.value, 2 * (x.value - truth)
    grads = [w.grad, implicit(*args), implicit(*args, drop=True)]
    left = positions(Var(z), w, 20).value - x.value
    return num, grads, w.value, np.linalg.norm(left)


def test_two_ways_agree_with_differences():
    num, (unrolled, ift, _), w, _ = ways(12)
    top = np.abs(num).max()
    np.testing.assert_allclose(unrolled / top, num / top, atol=1e-7)
    np.testing.assert_allclose(ift, unrolled, rtol=1e-9)
    # twice every weight is the same problem, so along w nothing changes
    assert abs((w * ift).sum()) < 1e-12 * top


def main():
    print("steps  distance left  unrolled  implicit  with J'WJ")
    for K in [1, 2, 3, 4, 6, 8]:
        num, grads, _, left = ways(K)
        err = [np.abs(g - num).max() / np.abs(num).max() for g in grads]
        print(f"{K:5d}  {left:11.0e} m", *(f"{e:9.0e}" for e in err))
    truth, z = flight(4000, 100)

    def report(name, s, own="   -   "):
        ratio = np.exp(s[::2].mean() - s[1::2].mean())
        new = loss(s, z, truth)[0] ** 0.5
        print(f"{name:21s} {ratio:9.0f}   {own}  {new:.3f} m")

    print("weights             good : bad  training  4000 new positions")
    report("all equal", np.zeros(6))
    report("1 / sigma^2", -2 * np.log(SIGMA.ravel()))
    for n, steps in [(5, 8), (20, 8), (100, 8), (500, 8), (500, 1)]:
        s, own = learn(*flight(n, 0), steps)
        report(f"{n} positions, K = {steps}", s, f"{own:.3f} m")
    s, own = learn(*flight(5, 0), kinds=np.tile(np.eye(2), (3, 1)))
    report("5, one per kind", s, f"{own:.3f} m")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
