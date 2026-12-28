"""slamfoundry._native.tsdf against its twins in slamfoundry.tsdf, bit for bit, and on input that it has to refuse. The known answers are in
tests/test_tsdf.py, which runs on the kernel where it is built. Skipped where it was not."""
import numpy as np
import pytest

from slamfoundry import _native, maps, tsdf
from slamfoundry.core.pose import rotvec_to_R

kernel = _native.load("tsdf")
pytestmark = pytest.mark.skipif(kernel is None, reason="slamfoundry._native.tsdf is not built or is switched off")
PINHOLE = 70.0, 63.0, 39.2, 31.7
K = np.array([[70.0, 0, 39.2], [0, 63.0, 31.7], [0, 0, 1]])


def scene(seed, size=(61, 83)):
    """A bumpy wall with steps, holes and numbers that are no depth, and a turned camera at negative coordinates."""
    rng = np.random.default_rng(seed)
    z = 1.5 + 0.3 * np.sin(np.arange(size[1]) / 9) + 0.01 * rng.normal(size=size)
    z[10:30, 20:50] -= 0.5
    z[rng.random(size) < 0.1] = 0
    z[rng.random(size) < 0.02] = np.nan
    z[rng.random(size) < 0.02] = np.inf
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotvec_to_R(rng.normal(size=3)), rng.normal(size=3)
    return z, T, rng.uniform(0, 2, size)


def both(f):
    a = f()
    with _native.off():
        b = f()
    for x, y in zip(a, b, strict=True):
        assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
    return a


def test_planes():
    for size in ((61, 83), (7, 9), (3, 40), (40, 3), (1, 1), (0, 5)):
        z = scene(1, (61, 83))[0][:size[0], :size[1]]
        both(lambda: tsdf.tangent_planes(z, K))
    big = np.repeat(scene(2)[0], 2, 1)
    assert np.array_equal(tsdf.tangent_planes(big[:, ::2], K)[1], tsdf.tangent_planes(big[:, ::2].copy(), K)[1])


@pytest.mark.parametrize("along", ["normal", "z"])
def test_images(along):
    def run():
        m = tsdf.TSDF(0.02, 0.07)
        for seed in range(6):
            z, T, w = scene(seed)
            m.integrate_depth(T, K, z, along, w)
        return m.blocks, *m.voxels()
    assert len(both(run)[1]) > 10000


def test_scans():
    def run():
        m = tsdf.TSDF(0.1, 0.35)
        for seed in range(4):
            rng, T = np.random.default_rng(seed), scene(seed)[1]
            P, n = rng.normal(size=(3000, 3)) * [4, 4, 1], rng.normal(size=(3000, 3))
            m.integrate_scan(T, P, None if seed % 2 else n / np.linalg.norm(n, axis=1)[:, None], rng.uniform(0, 1, 3000))
        m.integrate_scan(np.eye(4), np.array([[2.0, 0, 0], [0, -2.0, 0], [2.0, 2.0, 2.0], [0.0, 0, 0]]))              # through edges and corners
        m.integrate_scan(np.eye(4), np.zeros((0, 3)))
        return m.blocks, *m.voxels()
    assert len(both(run)[1]) > 10000


def test_meshes():
    """Real maps, and noise whose signs give every case of marching cubes, with voxels and blocks that are missing."""
    m, rng = tsdf.TSDF(0.02, 0.07), np.random.default_rng(0)
    for seed in range(3):
        z, T, w = scene(seed)
        m.integrate_depth(T, K, z, weight=w)
    noise = tsdf.TSDF(0.1, 1.0)
    at = noise._places(np.sort(maps.pack(np.argwhere(rng.random((5, 5, 5)) < 0.8) - 2)))
    noise.d[at], noise.w[at] = rng.uniform(-1, 1, (len(at), 8, 8, 8)), rng.random((len(at), 8, 8, 8)) < 0.97
    noise.d[at[0], 0, 0, :3] = 0.0, -0.0, np.nan
    for x, sizes in ((m, (0.0, 0.5, 0.1, np.inf)), (noise, (0.0,)), (tsdf.TSDF(1, 2), (0.0,))):
        for least in sizes:
            V, F = both(lambda: x.mesh(least))
            assert len(V) > 1000 or least == np.inf or not len(x.blocks)


def test_refused_meshes():
    count, table = tsdf._triangles()
    D, at, keys = np.ones((2, 8, 8, 8), np.float32), np.array([0, 1]), np.array([5, 6])

    def mesh(D=D, G=D, at=at, keys=keys, count=count, table=table):
        return kernel.surface(D, G, at, keys, 0.1, 0.0, count, table)
    mesh()
    for bad in (dict(D=D[:1]), dict(D=D[0]), dict(G=D[..., :7]), dict(at=[0, 2]), dict(at=[-1, 0]), dict(at=[0]), dict(keys=[6, 5]), dict(keys=[5, 5]), dict(count=count[:9]),
                dict(count=count + 6), dict(count=count - 1), dict(table=table[:, :4]), dict(table=table + 8), dict(table=table[..., ::-1])):
        with pytest.raises(ValueError):
            mesh(**bad)


def test_refused():
    z, T, w = scene(0)
    z = np.where(np.isfinite(z), z, 0)
    m, cos = kernel.tangent_planes(z, *PINHOLE, 3)
    D, at, ijk = np.zeros((2, 8, 8, 8), np.float32), np.array([0, 1]), np.zeros((2, 3), int)

    def fuse(D=D, G=D.copy(), at=at, ijk=ijk, T=T, z=z, m=m, q=z, w=w):
        kernel.fuse(D, G, at, ijk, 0.02, 0.07, T, *PINHOLE, z, m, q, w)
    fuse()
    for bad in (dict(at=[0, 2]), dict(at=[-1, 0]), dict(at=[0]), dict(ijk=ijk[:, :2]), dict(T=T[:3]), dict(z=z[1:]), dict(m=m[:, :-1]), dict(m=m[..., :2]),
                dict(q=z[:, 1:]), dict(w=w[1:]), dict(D=D[:1]), dict(D=np.zeros((2, 8, 8, 4), np.float32)), dict(D=D[0])):
        with pytest.raises(ValueError):
            fuse(**bad)
    for wrong in (D.astype(float), np.asfortranarray(np.zeros((2, 8, 8, 8), np.float32))):              # a copy would be changed, not the map
        with pytest.raises(TypeError):
            fuse(D=wrong)
    frozen = D.copy()
    frozen.flags.writeable = False
    with pytest.raises(ValueError):
        fuse(D=frozen)
    for f in (lambda: kernel.tangent_planes(z[0], *PINHOLE, 3), lambda: kernel.tangent_planes(z, *PINHOLE, 0),
              lambda: kernel.touched(z, z[1:] > 0, T, *PINHOLE, 0.07, 0.16), lambda: kernel.touched(z, z > 0, T * np.nan, *PINHOLE, 0.07, 0.16),
              lambda: kernel.touched(z, z > 0, T, *PINHOLE, 0.07, 1e-9)):
        with pytest.raises(ValueError):
            f()
    P = np.ones((5, 3))
    for a in ([P, P, P, P, P, np.ones(4)], [P, P[:4], P, P, P, np.ones(5)], [P, P * np.nan, P, P, P, np.ones(5)], [P, P * 1e9, P, P, P, np.ones(5)]):
        with pytest.raises(ValueError):
            kernel.beams(*a, 0.1, 0.3)
