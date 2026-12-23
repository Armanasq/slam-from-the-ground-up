"""Chapter 00 from scratch: the smallest SLAM. A robot on a line, two
landmarks, one linear least-squares problem. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

# standard deviations in metres: first pose, one step, one sighting
PRIOR, STEP, SIGHT = 0.01, 0.1, 0.1


def rows(edges, n):
    """One row per measurement (i, j, z, sigma), which says that unknown j
    lies z metres ahead of unknown i. Returns A (m, n) and b (m,)."""
    A, b = np.zeros((len(edges), n)), np.zeros(len(edges))
    for k, (i, j, z, sigma) in enumerate(edges):
        # i is None when j is measured from the origin of the line
        if i is not None:
            A[k, i] = -1 / sigma
        A[k, j] = 1 / sigma
        b[k] = z / sigma
    return A, b


def solve(edges, n):
    """The x that minimises |A x - b|^2, and the information matrix H."""
    A, b = rows(edges, n)
    H = A.T @ A
    return np.linalg.solve(H, A.T @ b), H


def world(n, landmarks, rng=None):
    """A robot makes n - 1 steps of 1 m and sees every landmark from every
    pose. Unknowns: n poses, then the landmarks. No rng: no noise."""
    truth = np.r_[np.arange(n) * 1.0, landmarks]

    def edge(i, j, sigma):
        noise = 0 if rng is None else rng.normal(0, sigma)
        return i, j, truth[j] - truth[i] + noise, sigma

    prior = [(None, 0, 0.0, PRIOR)]
    steps = [edge(k, k + 1, STEP) for k in range(n - 1)]
    sights = [
        edge(k, n + m, SIGHT)
        for k in range(n)
        for m in range(len(landmarks))
    ]
    return truth, prior, steps, sights


def rms(e, axis=None):
    return np.sqrt(np.mean(np.square(e), axis=axis))


def surprise(edges, n):
    """How many standard deviations each measurement lies from what all
    the others say. nan where the others say nothing about it."""
    A, b = rows(edges, n)
    H = A.T @ A
    if np.linalg.eigvalsh(H)[0] < 1e-6:
        raise ValueError("nothing fixes the map: is there a prior?")
    x = np.linalg.solve(H, A.T @ b)
    # the part of each measurement that the others can check, 0 to 1
    free = 1 - np.sum(A * np.linalg.solve(H, A.T).T, axis=1)
    free[free < 1e-9] = np.nan
    return x, np.abs(A @ x - b) / np.sqrt(free)


def careful_solve(edges, n, limit=4):
    """Solve, take out the most surprising measurement, and repeat until
    none is above the limit. Returns x and the measurements removed."""
    edges, removed = list(edges), []
    while True:
        x, s = surprise(edges, n)
        worst = np.nanargmax(s)
        if s[worst] < limit:
            return x, removed
        removed.append(edges.pop(worst))


def test_triangle_by_hand():
    # one step and one landmark seen twice: 1.00 + 1.06 is not 2.00
    edges = [(None, 0, 0, 0.1), (0, 1, 1, 0.2)]
    edges += [(0, 2, 2, 0.1), (1, 2, 1.06, 0.1)]
    x, H = solve(edges, 3)
    np.testing.assert_allclose(x, [0, 0.96, 2.01], atol=1e-12)
    by_hand = [[225, -25, -100], [-25, 125, -100], [-100, -100, 200]]
    np.testing.assert_allclose(H, by_hand)
    np.testing.assert_allclose(np.linalg.inv(H)[1, 1], 0.07 / 3)


def test_perfect_measurements_give_the_truth():
    truth, prior, steps, sights = world(20, [5, 30])
    x, _ = solve(prior + steps + sights, 22)
    np.testing.assert_allclose(x, truth, atol=1e-9)


def test_steps_alone_grow_with_the_square_root():
    _, prior, steps, _ = world(50, [])
    _, H = solve(prior + steps, 50)
    variance = PRIOR**2 + np.arange(50) * STEP**2
    np.testing.assert_allclose(np.diag(np.linalg.inv(H)), variance)


def test_without_prior_one_direction_is_free():
    _, _, steps, sights = world(20, [5, 30])
    A, _ = rows(steps + sights, 22)
    assert np.linalg.matrix_rank(A) == 21
    # moving everything by the same amount changes no measurement
    np.testing.assert_allclose(A @ np.ones(22), 0, atol=1e-12)


def test_surprise_by_hand():
    # the triangle misses by 0.06 m, and its three sides together have a
    # variance of 0.04 + 0.01 + 0.01. All three are equally suspect.
    edges = [(None, 0, 0, 0.1), (0, 1, 1, 0.2)]
    edges += [(0, 2, 2, 0.1), (1, 2, 1.06, 0.1)]
    _, s = surprise(edges, 3)
    np.testing.assert_allclose(s, [np.nan, *[0.06 / 0.06**0.5] * 3])


def test_one_lie_is_found():
    truth, prior, steps, sights = world(20, [5, 30])
    lie = 7, 20, 23.0, SIGHT  # landmark 1 taken for landmark 0
    sights[2 * 7 + 1] = lie
    x, removed = careful_solve(prior + steps + sights, 22)
    assert removed == [lie]
    np.testing.assert_allclose(x, truth, atol=1e-9)


def test_no_prior_is_refused():
    _, _, steps, sights = world(101, [30, 70])
    try:
        surprise(steps + sights, 103)
    except ValueError:
        return
    raise AssertionError("a map without a place was accepted")


def main():
    _, prior, steps, sights = world(4, [2, 9])
    A, _ = rows(prior + steps + sights, 6)
    print("information matrix, 4 poses then 2 landmarks")
    print((A.T @ A).round().astype(int))

    n, marks, rng = 101, [30, 70], np.random.default_rng(0)
    alone, joint = [], []
    for _ in range(200):
        truth, prior, steps, sights = world(n, marks, rng)
        alone.append(np.cumsum([0] + [z for _, _, z, _ in steps]))
        x, H = solve(prior + steps + sights, n + 2)
        joint.append(x)
    alone = rms(np.array(alone) - truth[:n], axis=0)
    joint = rms(np.array(joint) - truth, axis=0)
    sigma = np.sqrt(np.diag(np.linalg.inv(H)))
    print("pose   steps alone  sqrt(k) rule   solved  from H")
    for k in (1, 4, 25, 100):
        print(f"{k:4d} {alone[k]:11.3f} m {STEP * k**0.5:11.3f} m", end="")
        print(f" {joint[k]:6.3f} m {sigma[k]:5.3f} m")

    print("eigenvalues of H below 1e-6:")
    for name, edges in (("with", prior), ("without", [])):
        A, _ = rows(edges + steps + sights, n + 2)
        small = (np.linalg.eigvalsh(A.T @ A) < 1e-6).sum()
        print(f"  {name} the first pose: {small}")

    # one lie: from pose 50, landmark 0 is taken for landmark 1
    bad = list(sights)
    i, _, z, sigma = sights[2 * 50]
    bad[2 * 50] = i, n + 1, z, sigma
    for name, s in (("all matches right", sights), ("one wrong", bad)):
        edges = prior + steps + s
        x, _ = solve(edges, n + 2)
        A, b = rows(edges, n + 2)
        r = A @ x - b
        worst = np.abs(r).argmax()
        print(f"{name}: poses {rms((x - truth)[:n]):.3f} m,", end=" ")
        print(f"pose 50 {abs(x[50] - 50):.2f} m,", end=" ")
        print(f"cost {r @ r:.0f} for {len(r) - n - 2} spare rows")
    print(f"largest residual: row {worst}, {abs(r[worst]):.0f} sigma")
    print(f"the wrong match:  row {n + 2 * 50}")

    def repair(name, s):
        x, removed = careful_solve(prior + steps + s, n + 2)
        print(f"{name}: poses {rms((x - truth)[:n]):.3f} m,", end=" ")
        print(f"{len(removed)} removed")

    print("with surprising measurements taken out")
    repair("all matches right", sights)
    repair("one wrong", bad)
    # from pose 50 on, both landmarks are taken for one another
    swap = [(i, 2 * n + 1 - j, z, s) for i, j, z, s in sights[2 * 50 :]]
    repair("matches swapped", sights[: 2 * 50] + swap)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
