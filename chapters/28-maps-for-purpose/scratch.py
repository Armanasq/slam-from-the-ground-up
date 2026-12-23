"""Chapter 28 from scratch: a surface map (TSDF) from depth images, and a
distance map for a planner, in the plane. Run it: python scratch.py"""

import os

# small matrices: many threads cost more than they save
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

VOXEL = 0.05  # metres
STEP = 0.005  # between the pixels of the camera, as y / x
SLOPE = STEP * np.arange(-120, 121)


def disc(P):
    """Signed distance of points (..., 2) to a disc of radius 1 m."""
    return np.linalg.norm(P, axis=-1) - 1


def wall(P, width=0.1):
    """Signed distance to a wall along y, centred on x = 0."""
    return np.abs(P[..., 0]) - width / 2


def camera(x, y, heading):
    """The camera's position and its axes: forward, left."""
    c, s = np.cos(heading), np.sin(heading)
    return np.array([x, y]), np.array([[c, s], [-s, c]])


def depth_image(shape, cam, far=6.0):
    """Depth along the optical axis for every pixel, nan where nothing is
    hit. Each ray advances by its distance to the shape."""
    o, A = cam
    D = np.c_[np.ones_like(SLOPE), SLOPE] @ A
    z = np.zeros(len(SLOPE))
    for _ in range(300):
        z += shape(o + z[:, None] * D) / np.linalg.norm(D, axis=1)
    return np.where(z < far, z, np.nan)


def grid(half=1.6):
    """Voxel centres (n, n, 2), first index x."""
    x = np.arange(-half + VOXEL / 2, half, VOXEL)
    return np.stack(np.meshgrid(x, x, indexing="ij"), -1)


def fuse(F, W, P, cam, z, trunc, fade=False):
    """Update the TSDF F and its weights W, both (n, n), in place, with
    one depth image z. With fade a measurement counts less and less
    behind the surface, and nothing at the depth trunc."""
    o, A = cam
    x, y = np.moveaxis((P - o) @ A.T, -1, 0)
    front = np.where(x > 0, x, np.nan)
    pixel = np.nan_to_num(y / front / STEP, nan=1e6).round().astype(int)
    pixel += len(SLOPE) // 2
    inside = (pixel >= 0) & (pixel < len(SLOPE))
    s = np.where(inside, z[pixel * inside], np.nan) - x
    # nan compares as false: a voxel without a depth keeps its value
    ok = s > -trunc
    w = np.minimum(1, 1 + s[ok] / trunc) if fade else 1
    F[ok] = (W[ok] * F[ok] + w * np.minimum(s[ok], trunc)) / (W[ok] + w)
    W[ok] += w


def surface(F, W, P):
    """Points where F changes sign between two seen neighbours, placed by
    linear interpolation."""
    out = []
    for a, b in [(np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])]:
        cut = (F[a] * F[b] < 0) & (W[a] > 0) & (W[b] > 0)
        t = (F[a][cut] / (F[a][cut] - F[b][cut]))[:, None]
        out.append(P[a][cut] * (1 - t) + P[b][cut] * t)
    return np.concatenate(out)


def distance(blocked):
    """Distance in metres from every cell of (n, n) to the nearest blocked
    one. Squares are used, so x and y can be searched in turn."""
    n = np.arange(len(blocked))
    gap = (n[:, None] - n) ** 2.0
    d = np.where(blocked, 0, 1e9)
    for _ in range(2):  # the second round works on the other axis
        d = (gap[:, :, None] + d).min(1).T
    return VOXEL * np.sqrt(d)


def build(shape, cams, trunc, sigma=0.0, fade=False):
    """Fuse one depth image, with noise sigma, from each camera."""
    rng = np.random.default_rng(0)
    P = grid()
    F, W = np.zeros(P.shape[:2]), np.zeros(P.shape[:2])
    for cam in cams:
        z = depth_image(shape, cam)
        fuse(F, W, P, cam, z + rng.normal(0, sigma, len(z)), trunc, fade)
    return F, W, P


def ring(n=24, r=3.0):
    """Cameras around the origin that look at it."""
    a = np.arange(n) * 2 * np.pi / n
    return [camera(r * np.cos(t), r * np.sin(t), t + np.pi) for t in a]


def test_depth_by_hand():
    cam = camera(3, 0, np.pi)
    z = depth_image(disc, cam)
    np.testing.assert_allclose(z[120], 2)
    # rays steeper than 1 / sqrt(8) pass the disc
    hit = np.abs(SLOPE) < 8**-0.5
    assert np.array_equal(np.isfinite(z), hit)
    np.testing.assert_allclose(depth_image(wall, cam), 2.95)


def test_fuse_by_hand():
    # the camera looks along +y, so its left is -x
    forward = np.array([1, 1.9, 2.1, 2.6, -1, 1, 2.1])
    left = np.array([0, 0, 0, 0, 0, 9, 2.1 * 0.0985])
    F, W = np.zeros(7), np.zeros(7)
    for z in (2.0, 2.2, np.nan):
        # everything from pixel slope 0.1 to the left is 1 m farther
        image = z + (SLOPE > 0.0975)
        fuse(F, W, np.c_[-left, forward], camera(0, 0, np.pi / 2), image,
             0.3)
    np.testing.assert_allclose(F, [0.3, 0.2, 0, 0, 0, 0, 0.3], atol=1e-12)
    np.testing.assert_allclose(W, [2, 2, 2, 0, 0, 0, 2])


def test_surface_of_the_disc():
    S = surface(*build(disc, ring(), 0.2))
    assert np.abs(disc(S)).max() < VOXEL / 2
    a = np.sort(np.arctan2(S[:, 1], S[:, 0]))
    assert np.diff(a).max() < 1.5 * VOXEL  # and it has no hole


def test_distance_against_scipy():
    from scipy.ndimage import distance_transform_edt

    blocked = np.random.default_rng(0).random((60, 60)) < 0.01
    ref = VOXEL * distance_transform_edt(~blocked)
    np.testing.assert_allclose(distance(blocked), ref)


def main():
    sigma = 0.05
    print("disc, noise 0.05 m")
    print("trunc  points  radius error   predicted   with fade")
    e = np.linspace(-0.3, 0.3, 2001)  # the noise and its density
    p = np.exp(-0.5 * (e / sigma) ** 2)
    for trunc in (0.2, 0.1, 0.05, 0.025):
        S = surface(*build(disc, ring(), trunc, sigma))
        # what a voxel at distance d from the surface holds in the mean
        d = np.linspace(-trunc, trunc, 401)
        s = d[:, None] + e
        m = (np.minimum(s, trunc) * p * (s > -trunc)).sum(1)
        guess = f"{d[np.argmax(m > 0)]:8.3f}" if m[0] < 0 else "    none"
        faded = disc(surface(*build(disc, ring(), trunc, sigma, True)))
        print(f"{trunc:5} {len(S):6} {disc(S).mean():10.3f}     {guess}"
              f" {faded.mean():11.3f}")

    left = [camera(-2, y, 0) for y in (-0.5, 0, 0.5)]
    right = [camera(2, y, np.pi) for y in (-0.5, 0, 0.5)]
    print("wall of 0.10 m, distance of its faces from the middle")
    print("trunc  from one side   from both   with fade")
    for trunc in (0.3, 0.15, 0.08):
        x = [np.abs(surface(*build(wall, cams, trunc, 0, fade))[:, 0])
             for cams, fade in ((left, False), (left + right, False),
                                (left + right, True))]
        print(f"{trunc:5} {x[0].mean():12.3f} {x[1].mean():11.3f} "
              f"{x[2].mean():11.3f}")

    F, W, P = build(disc, ring(), 0.2)
    solid = distance((F < 0) | (W == 0))
    print("clearance at        truth   TSDF   distance map")
    for i, j in ((32, 60), (60, 60)):
        print(f"({P[i, j, 0]:.3f}, {P[i, j, 1]:.3f}) {disc(P[i, j]):10.3f} "
              f"{F[i, j]:6.3f} {solid[i, j]:8.3f}")
    F, W, P = build(disc, [camera(3, 0, np.pi)], 0.2)
    print("one camera, behind the disc at x =", P[5, 32, 0].round(3))
    print(f"truth {disc(P[5, 32]):.3f}, unknown taken as free "
          f"{distance(F < 0)[5, 32]:.3f}, as blocked "
          f"{distance((F < 0) | (W == 0))[5, 32]:.3f}")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
    main()
