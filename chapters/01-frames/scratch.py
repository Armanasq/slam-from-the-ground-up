"""Chapter 01 from scratch: quaternions, poses that know their frames,
and a trajectory moved from the body to a camera. T_ab maps points from
b to a. Quaternions are Hamilton, stored w, x, y, z.
Run it: python scratch.py"""

import numpy as np

# body: x forward, y left, z up. Camera: x right, y down, z forward.
# The camera sits 1 m ahead of the body's origin and 0.5 m above it.
R_BC = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])
T_BC = np.block([[R_BC, np.array([[1.0], [0], [0.5]])], [0, 0, 0, 1]])


def hat(v):
    """(..., 3) to the (..., 3, 3) matrices with hat(v) @ p = v x p."""
    x, y, z = np.moveaxis(np.asarray(v, float), -1, 0)
    o = np.zeros_like(x)
    rows = [o, -z, y, z, o, -x, -y, x, o]
    return np.stack(rows, -1).reshape(*x.shape, 3, 3)


def quat_to_R(q):
    """(..., 4) quaternions w, x, y, z of any length to (..., 3, 3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    V = hat(q[..., 1:])
    return np.eye(3) + 2 * q[..., :1, None] * V + 2 * V @ V


def R_to_quat(R):
    """(3, 3) to w, x, y, z with w >= 0. Divides by the largest of the
    four numbers, which is never below 1/2."""
    (a, b, c), (d, e, f), (g, h, i) = R
    # 4 w^2, 4 x^2, 4 y^2, 4 z^2, read off the diagonal
    s = [1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i]
    k = int(np.argmax(s))
    if k == 0:
        q = [s[0], h - f, c - g, d - b]
    elif k == 1:
        q = [h - f, s[1], b + d, c + g]
    elif k == 2:
        q = [c - g, b + d, s[2], f + h]
    else:
        q = [d - b, c + g, f + h, s[3]]
    q = np.array(q) / (2 * np.sqrt(s[k]))
    return q if q[0] >= 0 else -q


def quat_mul(p, q):
    """The rotation q first, then p: the order of R(p) @ R(q)."""
    w = p[0] * q[0] - p[1:] @ q[1:]
    v = p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:])
    return np.r_[w, v]


def pose(R, t):
    """(..., 3, 3) and (..., 3) to (..., 4, 4)."""
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3], T[..., :3, 3], T[..., 3, 3] = R, t, 1
    return T


def inv(T):
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    return pose(Rt, -(Rt @ T[..., :3, 3, None])[..., 0])


class Named:
    """A pose, or a stack of them, that knows its frames: "W<-B"."""

    def __init__(self, name, T):
        self.to, self.frm = name.split("<-")
        self.T = T

    def __matmul__(self, other):
        if self.frm != other.to:
            raise ValueError(f"{self} @ {other}: inner frames differ")
        return Named(f"{self.to}<-{other.frm}", self.T @ other.T)

    def inv(self):
        return Named(f"{self.frm}<-{self.to}", inv(self.T))

    def __repr__(self):
        return f"{self.to}<-{self.frm}"


def seen_by_camera(T_WB, T_BC):
    """Body poses in the world to camera poses in the first camera."""
    W_B, B_C = Named("W<-B", T_WB), Named("B<-C", T_BC)
    W_C = W_B @ B_C
    C0_W = Named("W<-C0", W_C.T[0]).inv()
    return (C0_W @ W_C).T


def to_rows(T):
    """Poses to rows x, y, z, qx, qy, qz, qw, the order of a TUM file."""
    q = np.array([R_to_quat(R) for R in T[:, :3, :3]])
    return np.c_[T[:, :3, 3], q[:, 1:], q[:, 0]]


def from_rows(rows, order="xyzw"):
    q = rows[:, 3:]
    if order == "xyzw":
        q = np.roll(q, 1, axis=1)
    return pose(quat_to_R(q), rows[:, :3])


def checked(T, forward, longest):
    """T, if it looks like the path of a vehicle that drives along its own
    axis `forward` and never moves more than `longest` metres a step."""
    d = (inv(T[:-1]) @ T[1:])[:, :3, 3]
    size = np.linalg.norm(d, axis=1)
    far = size.max()
    if far > longest:
        raise ValueError(f"a step of {far:.1f} m: inverse forgotten?")
    moving = size > longest / 10  # the direction of a tiny step is noise
    if not moving.any():
        raise ValueError("it never moves: nothing can be checked")
    axis = np.median(d[moving] / size[moving, None], axis=0)
    if axis[forward] < 0.9:
        k = np.argmax(np.abs(axis))
        found = "+-"[int(axis[k] < 0)] + "xyz"[k]
        raise ValueError(f"drives along {found}, not +{'xyz'[forward]}")
    return T


def drive():
    """Body poses of a car: 40 m, left, 30 m, right, 40 m, 1 m a step."""
    left, right = np.full(10, np.pi / 20), np.full(10, -np.pi / 20)
    turn = np.r_[np.zeros(40), left, np.zeros(30), right, np.zeros(40)]
    T = [np.eye(4)]
    for a in turn:
        q = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
        T.append(T[-1] @ pose(quat_to_R(q), np.array([1.0, 0, 0])))
    return np.array(T)


def test_quarter_turn_by_hand():
    # 90 degrees to the left about z: forward (x) becomes left (y)
    q = np.array([1, 0, 0, 1]) / np.sqrt(2)
    left = quat_to_R(q) @ [1, 0, 0]
    np.testing.assert_allclose(left, [0, 1, 0], atol=1e-15)


def test_quaternions_against_scipy():
    from scipy.spatial.transform import Rotation

    q = np.random.default_rng(0).normal(size=(200, 4))
    q[:4] = np.eye(4) + 1e-9  # no turn, and half turns about x, y, z
    ref = Rotation.from_quat(np.roll(q, -1, axis=1))  # scipy: x, y, z, w
    np.testing.assert_allclose(quat_to_R(q), ref.as_matrix(), atol=1e-12)
    ours = np.array([R_to_quat(R) for R in ref.as_matrix()])
    theirs = np.roll(ref.as_quat(), 1, axis=1)
    same = np.abs((ours * theirs).sum(1))  # q and -q are one rotation
    np.testing.assert_allclose(same, 1, atol=1e-12)
    # every branch was used
    assert set(np.abs(ours).argmax(1)) == {0, 1, 2, 3}
    np.testing.assert_allclose(
        quat_to_R(quat_mul(ours[5], ours[6])),
        (ref[5] * ref[6]).as_matrix(),
        atol=1e-12,
    )


def test_a_row_of_the_file_by_hand():
    # at (1, 2, 3), turned 90 degrees to the left: qz and qw are sqrt(1/2)
    row = np.array([[1, 2, 3, 0, 0, 0.5**0.5, 0.5**0.5]])
    T = from_rows(row)
    by_hand = [[0, -1, 0, 1], [1, 0, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    np.testing.assert_allclose(T[0], by_hand, atol=1e-15)
    np.testing.assert_allclose(to_rows(T), row, atol=1e-15)


def test_inverse_by_hand():
    # the KITTI numbers worked out on paper in the chapter
    R_CV = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    T_VC = inv(pose(R_CV, np.array([-0.012, -0.054, -0.292])))
    p_V = T_VC @ [0, 0, 10, 1]
    np.testing.assert_allclose(p_V, [10.292, -0.012, -0.054, 1])


def test_names_must_cancel():
    a, b = Named("W<-B", np.eye(4)), Named("B<-C", np.eye(4))
    assert repr(a @ b) == "W<-C" and repr((a @ b).inv()) == "C<-W"
    try:
        a @ b.inv()
    except ValueError as e:
        assert str(e) == "W<-B @ C<-B: inner frames differ"
    else:
        raise AssertionError("a wrong product went through")


def test_camera_on_a_turning_body():
    # the body turns 90 degrees to the left on the spot. The camera, 1 m
    # ahead, ends 1 m to its old left and 1 m behind its old place.
    q = np.array([1, 0, 0, 1]) / np.sqrt(2)
    T = np.array([np.eye(4), pose(quat_to_R(q), np.zeros(3))])
    T_CC = seen_by_camera(T, T_BC)[1]
    np.testing.assert_allclose(T_CC[:3, 3], [-1, 0, -1], atol=1e-12)
    # its new viewing direction is its old left
    np.testing.assert_allclose(T_CC[:3, 2], [-1, 0, 0], atol=1e-12)


def test_check_by_hand():
    # facing the world's y and driving along it, 0.5 m a step, one stop
    y = np.array([0, 0.5, 1, 1, 1.5])
    left = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    T = pose(np.tile(left, (5, 1, 1)), np.outer(y, [0, 1, 0]))
    assert checked(T, 0, 1) is T
    back = T.copy()
    back[:, 1, 3] *= -1
    for path, forward, longest, words in (
        (T, 1, 1, "along +x, not +y"),
        (back, 0, 1, "along -x, not +x"),
        (T, 0, 0.4, "a step of 0.5 m"),
        (T[2:4], 0, 1, "never moves"),
    ):
        try:
            checked(path, forward, longest)
        except ValueError as e:
            assert words in str(e), e
        else:
            raise AssertionError(f"accepted, expected: {words}")


def report(name, T, truth, forward):
    """What a trajectory looks like: error, longest step, how much of a
    step points forward, and the mean turn from the world's axes."""
    e = np.linalg.norm((T - truth)[:, :3, 3], axis=1)
    d = (inv(T[:-1]) @ T[1:])[:, :3, 3]
    size = np.linalg.norm(d, axis=1)
    share = np.median(d[:, forward] / size)
    c = (np.trace(T[:, :3, :3], axis1=1, axis2=2) - 1) / 2
    angle = np.degrees(np.arccos(np.clip(c, -1, 1))).mean()
    print(f"{name:21} {e.max():6.1f} m {size.max():7.1f} m", end="")
    print(f" {share:8.2f} {angle:9.0f} deg")


def main():
    T = drive()
    rows = to_rows(T)
    print("body, forward is x     error  max step  forward  mean angle")
    report("read as written", from_rows(rows), T, 0)
    report("xyzw read as wxyz", from_rows(rows, "wxyz"), T, 0)
    report("inverse forgotten", inv(T), T, 0)
    cam = seen_by_camera(T, T_BC)
    print("camera, forward is z")
    report("right", cam, cam, 2)
    report("T_CB given for T_BC", seen_by_camera(T, inv(T_BC)), cam, 2)
    report("no frame change", inv(T[0]) @ T, cam, 2)
    both = seen_by_camera(from_rows(rows, "wxyz"), T_BC)
    report("xyzw read as wxyz", both, cam, 2)

    print("checked when it is read")
    roll = np.diag([-1.0, -1, 1, 1])  # the camera hangs upside down
    for name, path, forward in (
        ("read as written", from_rows(rows), 0),
        ("xyzw read as wxyz", from_rows(rows, "wxyz"), 0),
        ("inverse forgotten", inv(T), 0),
        ("camera, right", cam, 2),
        ("T_CB given for T_BC", seen_by_camera(T, inv(T_BC)), 2),
        ("no frame change", inv(T[0]) @ T, 2),
        ("camera upside down", seen_by_camera(T, T_BC @ roll), 2),
    ):
        try:
            checked(path, forward, longest=2)
            print(f"{name:21} accepted")
        except ValueError as e:
            print(f"{name:21} refused, {e}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
