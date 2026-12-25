"""Chapter 32 checks of slamfoundry.consistency. Known answers: the hand example of the chapter (NEES 3.375 of
e = (0.3, -0.15) against P = [[0.04, 0.02], [0.02, 0.09]]), the closed-form chi-square CDF for an even number of degrees
of freedom, the dense inverse for the covariance recovery, and Monte Carlo for the expected NEES and the power."""
import numpy as np
import scipy.sparse as sp
from math import exp, factorial
from scipy.stats import chi2
from slamfoundry import consistency as cs

rng = np.random.default_rng(32)


def test_hand_example():
    e, P = np.array([0.3, -0.15]), np.array([[0.04, 0.02], [0.02, 0.09]])
    assert abs(cs.nees(e, P) - 3.375) < 1e-12
    assert abs(cs.nees(e, np.diag(np.diag(P))) - 2.5) < 1e-12


def test_band_against_closed_form_cdf():
    # chi2 with 2N dof: F(x) = 1 - exp(-x/2) sum_{j<N} (x/2)^j / j!
    for N in (1, 3, 10):
        lo, hi = cs.band(N, 2)
        F = lambda x: 1 - exp(-x / 2) * sum((x / 2) ** j / factorial(j) for j in range(N))
        assert abs(F(lo * N) - 0.025) < 1e-9 and abs(F(hi * N) - 0.975) < 1e-9


def test_mde_has_the_stated_power():
    n, d = 32, 3
    up, dn = cs.mde(n, d)
    lo, hi = cs.band(n, d)
    M = 20000
    for lam, side in ((up, "hi"), (dn, "lo")):
        m = lam * chi2.rvs(n * d, size=M, random_state=rng) / n
        frac = np.mean(m > hi) if side == "hi" else np.mean(m < lo)
        assert abs(frac - 0.8) < 0.015


def test_cov_from_factor_equals_dense_inverse():
    # a block-sparse information matrix, as a graph of 20 three-dimensional variables gives (dense diagonal blocks)
    A = sp.random(20, 20, density=0.1, random_state=3) + sp.eye(20) * 3
    G = rng.normal(size=(3, 3))
    H = (sp.kron(A.T @ A, G @ G.T + np.eye(3)) + sp.eye(60)).tocsc()
    Hinv = np.linalg.inv(H.toarray())
    Rf, order = cs.sqrt_factor(H)
    assert np.allclose((Rf.T @ Rf).toarray(), H[order][:, order].toarray(), atol=1e-10)
    Sg = cs.cov_from_factor(Rf)
    ok = np.isfinite(Sg)
    assert np.allclose(Sg[ok], Hinv[np.ix_(order, order)][ok], rtol=1e-9, atol=1e-12)
    assert np.isfinite(np.diag(Sg)).all()
    blocks, _, _ = cs.marginals(H, [0, 7], 3)
    for b, B in zip([0, 7], blocks):
        assert np.allclose(B, Hinv[3 * b:3 * b + 3, 3 * b:3 * b + 3], rtol=1e-9)


def test_expected_nees_matches_monte_carlo():
    dt, q, r = 0.1, 0.5, 0.25
    F = np.array([[1, dt], [0, 1]])
    Qt = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    H = np.array([[1.0, 0.0]])
    meas = [k % 5 == 0 for k in range(40)]
    P0 = np.diag([1.0, 0.25])
    out = cs.expected_nees(F, H, Qt / 4, np.array([[r]]), P0, F, H, Qt, np.array([[r]]), np.eye(2), P0, np.zeros(2),
                           np.zeros(2), meas)
    M = 20000
    y = rng.multivariate_normal(np.zeros(2), P0, M)
    x = np.zeros((M, 2))
    P = P0.copy()
    L = np.linalg.cholesky(Qt)
    ne = []
    for k, mk in enumerate(meas):
        if k > 0:
            y = y @ F.T + rng.standard_normal((M, 2)) @ L.T
            x, P = x @ F.T, F @ P @ F.T + Qt / 4
        if mk:
            z = y[:, 0] + np.sqrt(r) * rng.standard_normal(M)
            S = P[0, 0] + r
            K = P[:, 0] / S
            x = x + (z - x[:, 0])[:, None] * K
            IKH = np.eye(2) - np.outer(K, H)
            P = IKH @ P @ IKH.T + r * np.outer(K, K)
        ne.append(cs.nees(x - y, P).mean())
    assert np.allclose(ne, out["nees"], rtol=0.04)


def test_marginals_with_exact_zeros_in_a_block():
    # a variable whose block of H has exact zeros (as the last pose of a chain seen by one factor with a diagonal noise
    # model): its marginal needs entries off the factor's pattern (chapter 32 ledger, smoke run 1)
    H = np.kron(np.array([[2.0, -1, 0], [-1, 2, -1], [0, -1, 1]]), np.diag([1.0, 2, 3])) + np.eye(9)
    H[6, 7] = H[7, 6] = 0.0
    H[3, 7] = H[7, 3] = 0.3
    Hinv = np.linalg.inv(H)
    blocks, _, n_off = cs.marginals(sp.csc_matrix(H), [0, 1, 2], 3)
    for b in range(3):
        assert np.allclose(blocks[b], Hinv[3 * b:3 * b + 3, 3 * b:3 * b + 3], rtol=1e-12, atol=1e-14)
