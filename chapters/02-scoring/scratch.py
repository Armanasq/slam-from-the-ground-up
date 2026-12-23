"""Chapter 02 from scratch: a scorer for trajectories. Poses are stacks
(n, 4, 4) of body-to-world matrices, times are in seconds.
Run it: python scratch.py"""

import numpy as np


def associate(t_ref, t_est, max_dt):
    """Pairs of rows (i_ref, i_est) whose times differ by max_dt at most.
    The closest pairs are taken first, and no row is used twice."""
    j = np.searchsorted(t_ref, t_est).clip(1, len(t_ref) - 1)
    j -= t_est - t_ref[j - 1] <= t_ref[j] - t_est
    gap = np.abs(t_ref[j] - t_est)
    taken, pairs = set(), []
    for k in np.argsort(gap, kind="stable"):
        if gap[k] <= max_dt and j[k] not in taken:
            taken.add(j[k])
            pairs.append((j[k], k))
    return np.array(sorted(pairs), int).reshape(-1, 2).T


def umeyama(X, Y, with_scale):
    """c, R, t that minimise the mean of |c R x + t - y|^2 over the rows
    x of X and y of Y, both (n, dim)."""
    mx, my = X.mean(0), Y.mean(0)
    U, D, Vt = np.linalg.svd((Y - my).T @ (X - mx) / len(X))
    S = np.ones(len(D))
    # the best orthogonal matrix is a mirror: turn the weakest axis back
    if np.linalg.det(U @ Vt) < 0:
        S[-1] = -1
    R = U * S @ Vt
    c = D @ S / ((X - mx) ** 2).sum(1).mean() if with_scale else 1.0
    return c, R, my - c * R @ mx


def ate(T_ref, T_est, with_scale=False):
    """RMS position error after alignment, and the scale that was used."""
    X, Y = T_est[:, :3, 3], T_ref[:, :3, 3]
    c, R, t = umeyama(X, Y, with_scale)
    e = c * X @ R.T + t - Y
    return np.sqrt((e**2).sum(1).mean()), c


def inv(T):
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    out = np.zeros_like(T)
    out[..., :3, :3], out[..., 3, 3] = Rt, 1
    out[..., :3, 3] = -(Rt @ T[..., :3, 3, None])[..., 0]
    return out


def angle(R):
    """The angle in radians of each rotation in a stack (n, 3, 3)."""
    s = np.linalg.norm(R - np.swapaxes(R, 1, 2), axis=(1, 2)) / 8**0.5
    return np.arctan2(s, (np.trace(R, axis1=1, axis2=2) - 1) / 2)


def driven(T):
    """Metres driven up to each pose."""
    step = np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1)
    return np.r_[0, np.cumsum(step)]


def rpe(T_ref, T_est, length):
    """Errors of the relative motion over stretches of a given length in
    metres. Returns, for every stretch, the translation error per metre
    driven and the rotation error in radians."""
    d = driven(T_ref)
    j = np.searchsorted(d, d + length - 1e-6)
    i = np.nonzero(j < len(d))[0]
    j = j[i]
    Q, P = inv(T_ref[i]) @ T_ref[j], inv(T_est[i]) @ T_est[j]
    E = inv(Q) @ P
    shift = np.linalg.norm(E[:, :3, 3], axis=1)
    return shift / (d[j] - d[i]), angle(E[:, :3, :3])


def chain(steps, turns):
    """Poses that move steps[k] metres ahead, then turn by turns[k]."""
    T = [np.eye(4)]
    for s, a in zip(steps, turns):
        M = np.eye(4)
        M[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
        M[0, 3] = s
        T.append(T[-1] @ M)
    return np.array(T)


def turn_rate(T, t):
    """Times half way between the poses, and rad per second there."""
    turn = angle((inv(T[:-1]) @ T[1:])[:, :3, :3])
    return (t[1:] + t[:-1]) / 2, turn / np.diff(t)


def clock_offset(T_ref, t_ref, T_est, t_est, span=1.0, step=0.001):
    """Seconds to add to t_est so that both turn at the same times. The
    turn rate needs no alignment, no scale and no common world."""
    a, ref = turn_rate(T_ref, t_ref)
    b, est = turn_rate(T_est, t_est)
    ok = (b > a[0] + span) & (b < a[-1] - span)
    b, est = b[ok], est[ok]
    shifts = np.arange(-span, span, step)
    miss = [np.mean((np.interp(b + s, a, ref) - est) ** 2) for s in shifts]
    # no shift is clearly better than the others (or all are perfect)
    if min(miss) + 1e-12 > 0.5 * np.median(miss):
        raise ValueError("the turns do not tell the time")
    return shifts[np.argmin(miss)]


def segment_scale(T_ref, T_est, length):
    """How long the estimate makes stretches of `length` metres, against
    the reference: the mean ratio and its standard error."""
    d = driven(T_ref)
    k = np.searchsorted(d, np.arange(0, d[-1] + 1e-6, length) - 1e-6)
    est, ref = (
        np.linalg.norm(np.diff(T[k, :3, 3], axis=0), axis=1)
        for T in (T_est, T_ref)
    )
    ratio = est / ref
    return ratio.mean(), ratio.std(ddof=1) / len(ratio) ** 0.5


def test_pairs_by_hand():
    # 0.96 and 1.01 both want 1.0, and 1.01 is closer; 3.2 is too far
    ref, est = np.array([0.0, 1, 2, 3]), np.array([0.96, 1.01, 2.02, 3.2])
    i, j = associate(ref, est, 0.05)
    assert list(i) == [1, 2] and list(j) == [1, 2]


def test_square_by_hand():
    # the chapter's four points: half size, turned -90 degrees, moved
    Y = np.array([[1.0, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
    X = np.array([[3, 0.5, 0], [3.5, 1, 0], [3, 1.5, 0], [2.5, 1, 0]])
    c, R, t = umeyama(X, Y, True)
    np.testing.assert_allclose(c, 2)
    left = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    np.testing.assert_allclose(R, left, atol=1e-15)
    np.testing.assert_allclose(t, [2, -6, 0], atol=1e-14)
    T_ref, T_est = np.tile(np.eye(4), (2, 4, 1, 1))
    T_ref[:, :3, 3], T_est[:, :3, 3] = Y, X
    np.testing.assert_allclose(ate(T_ref, T_est), (0.5, 1))


def test_umeyama_printed_example():
    # Y is the mirror image of X; the paper prints three decimals
    X = np.array([[0.0, 0], [1, 0], [0, 2]])
    Y = np.array([[0.0, 0], [-1, 0], [0, 2]])
    c, R, t = umeyama(X, Y, True)
    e = c * X @ R.T + t - Y
    out = [R[0, 0], c, (e**2).sum(1).mean()]
    np.testing.assert_allclose(out, [0.832, 0.721, 0.533], atol=5e-4)
    np.testing.assert_allclose(np.linalg.det(R), 1)


def test_heading_drift_by_hand():
    # 1 m steps, 0.1 rad too much after each: over two steps the error
    # is the chord 2 sin(0.05) of the second one, over 2 m
    T = chain(np.ones(9), np.zeros(9))
    E = chain(np.ones(9), np.full(9, 0.1))
    shift, turn = rpe(T, E, 2)
    np.testing.assert_allclose(shift, np.sin(0.05))
    np.testing.assert_allclose(turn, 0.2)
    shift, turn = rpe(T, E, 1)
    np.testing.assert_allclose(shift, 0, atol=1e-12)
    np.testing.assert_allclose(turn, 0.1)


def test_another_world_is_not_an_error():
    # the same drive, written in a world that is turned and moved
    T = chain(np.ones(40), np.tile([0.0, 0, 0.3, -0.1], 10))
    shift, turn = rpe(T, chain([7], [2.0])[1] @ T, 5)
    np.testing.assert_allclose(shift, 0, atol=1e-12)
    np.testing.assert_allclose(turn, 0, atol=1e-12)


def test_clock_offset_of_a_known_turn():
    # heading 0.8 sin(0.7 t), read at 20 Hz and at 9 Hz by two clocks
    def poses(t):
        T, a = np.tile(np.eye(4), (len(t), 1, 1)), 0.8 * np.sin(0.7 * t)
        T[:, 0, 0] = T[:, 1, 1] = np.cos(a)
        T[:, 1, 0], T[:, 0, 1] = np.sin(a), -np.sin(a)
        return T

    a, b = np.arange(0, 60, 0.05), np.arange(0, 60, 0.11)
    found = clock_offset(poses(a), a, poses(b), b - 0.137)
    np.testing.assert_allclose(found, 0.137, atol=1.1e-3)
    # someone who never turns gives no answer
    still = np.tile(np.eye(4), (len(a), 1, 1))
    try:
        clock_offset(still, a, still, a)
    except ValueError:
        return
    raise AssertionError("an offset out of nothing")


def test_segment_scale_by_hand():
    # the first stretch has the right length, the second is twice as long
    T = chain(np.ones(20), np.zeros(20))
    E = chain(np.repeat([1.0, 2], 10), np.zeros(20))
    np.testing.assert_allclose(segment_scale(T, E, 10), (1.5, 0.5))


def main():
    rng = np.random.default_rng(0)
    # 400 m around a block to the left, then 400 m around one to the
    # right: 1 m per frame, 10 frames per second
    side = np.r_[np.zeros(80), np.full(20, np.pi / 40)]
    turns = np.r_[np.tile(side, 4), np.tile(-side, 4)]
    T, t = chain(np.ones(800), turns), np.arange(801) / 10
    # an odometer with white noise that also loses every tenth frame
    E = chain(rng.normal(1, 0.02, 800), turns + rng.normal(0, 1e-3, 800))
    keep = np.arange(801) % 10 != 5
    E, t_est = E[keep], t[keep] + rng.normal(0, 0.002, keep.sum())

    def score(name, T_ref, T_est, i, j):
        A, B = T_ref[i], T_est[j]
        rigid, (sim, c) = ate(A, B)[0], ate(A, B, True)
        shift, turn = rpe(A, B, 100)
        print(f"{name:18}{len(i):5d} {rigid:7.2f} m {sim:6.2f} m", end="")
        print(f" {c:6.3f} {100 * shift.mean():6.2f} %", end="")
        print(f" {np.degrees(turn.mean()):5.2f} deg")

    print(f"{'':18}pairs     SE(3)   Sim(3)  scale   RPE over 100 m")
    i, j = associate(t, t_est, 0.02)
    score("odometer", T, E, i, j)
    big = E.copy()
    big[:, :3, 3] *= 1.05
    score("5 % too long", T, big, i, j)
    n = np.arange(len(E))
    score("paired by row", T, E, n, n)
    # a perfect estimate whose clock is one frame late
    i, j = associate(t, t + 0.1, 0.02)
    score("perfect", T, T, np.arange(801), np.arange(801))
    score("one frame late", T, T, i, j)
    first = i <= 400
    score("first loop of it", T, T, i[first], j[first])

    print("repaired")
    late = clock_offset(T, t, T, t + 0.1)
    i, j = associate(t, t + 0.1 + late, 0.02)
    score("one frame late", T, T, i, j)
    late = clock_offset(T, t, E, t_est + 0.137)
    print(f"odometer, clock 0.137 s late: offset {late:.3f} s")
    i, j = associate(t, t_est, 0.02)
    for name, X in (("odometer", E), ("5 % too long", big)):
        c, sd = segment_scale(T[i], X[j], 50)
        print(f"{name}: scale {c:.4f}, standard error {sd:.4f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
