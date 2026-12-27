"""slamfoundry.tsdf on real recordings. python -W error tools/check_tsdf.py [--smoke] [sitting_static | walking_static | kitti]

TUM fr3 (needs open3d): every tenth depth image, ground-truth poses, readings up to 4 m, voxels of 1 cm, trunc 4 cm, meshes from
voxels seen more than 3 times, Open3D's default. The reference is Open3D's tensor VoxelBlockGrid. It averages depth minus z
with weight 1, so along="z" is the fair comparison; its legacy volume measures along the ray and is another map. The
map with along="normal" is compared too, for information. Development on sitting_static, the final number from walking_static.

Written before the first run:
- M1  the mean distance between the two meshes, both ways averaged as in maps.chamfer, is at most 1 voxel. Distances are from 200 000 points
      on one mesh to the triangles of the other, so there is no floor from sampling. The two maps are not the same: Open3D puts a voxel
      at its corner ijk v, slamfoundry at its centre, and Open3D cuts a pixel coordinate off where slamfoundry rounds it
- M2  with the differences taken out (the world moved by half a voxel, the principal point by half a pixel) the voxel values
      themselves agree within 0.01 mm in at least 98 % of the voxels both have seen. Open3D counts in single precision, which moves a pixel
      coordinate by about 6e-5, so about 1 % of the voxels take a neighbouring pixel in one of 70 images. As first written this
      failed on 9 images, at 96.6 %: Open3D looks for the blocks of an image in one pixel of 16 and finds 2507 where slamfoundry finds
      2914. Given the same blocks it is 99.996 %, so Open3D now gets slamfoundry's
- M3  the check can fail: the same mesh moved by 3 voxels along each axis is more than 1 voxel away

KITTI 00: every scan of a stretch at 0.2 m, trunc 0.6 m, beams of 3 to 40 m, but each fifth scan is left out.
- K1  the points of the scans left out lie on the surface: at least half of them within half a voxel, as `query` measures it; a point
      where the map has no answer counts as far. Floor: range noise of 2 cm, poses good to about 5 cm over a few scans
- K2  the check can fail: of the same points moved up by 0.4 m, less than half are that near. As first written this asked for a
      median above half a voxel among the points with an answer, and failed in the smoke run at 0.07 m: a wall moved
      up stays on itself, and 83 % of the ground points then have no answer and dropped out of the median
Development on scans 2300 to 2349, the final number from 1000 to 1149."""
import sys
import time

import numpy as np

from slamfoundry import datasets, dynamic, maps, registration, tsdf

V, TRUNC, FAR, SEEN = 0.01, 0.04, 4.0, 3.0


def verdict(name, ok, text):
    print(f"{name}  {'PASS' if ok else 'FAIL'}  {text}", flush=True)
    return ok


def tum(seq, step, count):
    """Depth images in metres and T_WC at their times."""
    S = dynamic.tum_sequence(seq)
    k = np.arange(0, len(S["t"]), step)[:count]
    i = np.abs(S["t_gt"][:, None] - S["t_depth"][k]).argmin(0)
    near = np.abs(S["t_gt"][i] - S["t_depth"][k]) < 0.02
    print(f"{seq}: {(~near).sum()} of {len(k)} images left out, without ground truth within 20 ms")
    k, i = k[near], i[near]
    D = [dynamic.tum_frame(S, j)[2].astype(np.float32) for j in k]
    return [np.where(d <= FAR, d, 0) for d in D], S["T_gt"][i]


def ours(depth, T, **how):
    m, t, places = tsdf.TSDF(V, TRUNC), time.perf_counter(), tsdf.TSDF._places
    m.touched = []                                             # the blocks of each image
    m._places = lambda blocks: m.touched.append(maps.unpack(blocks).astype(np.int32)) or places(m, blocks)
    for z, P in zip(depth, T):
        m.integrate_depth(P, dynamic.K_FR3, z, **how)
    print(f"    slamfoundry {how}: {(time.perf_counter() - t) / len(depth):.3f} s per image, {len(m.blocks)} blocks", flush=True)
    return m


def theirs(depth, T, K, blocks=None):
    import open3d as o3d
    import open3d.core as c
    g = o3d.t.geometry.VoxelBlockGrid(("tsdf", "weight"), (c.float32, c.float32), ((1,), (1,)), V, tsdf.N, 50000, c.Device("CPU:0"))
    K = c.Tensor(K)
    for i, (z, P) in enumerate(zip(depth, T)):
        im, E = o3d.t.geometry.Image(c.Tensor(z)), c.Tensor(np.linalg.inv(P))
        ijk = c.Tensor(blocks[i]) if blocks else g.compute_unique_block_coordinates(im, K, E, 1.0, FAR + 1, TRUNC / V)
        g.integrate(ijk, im, K, E, 1.0, FAR + 1, TRUNC / V)
    return g


def their_mesh(g):
    m = g.extract_triangle_mesh(SEEN)
    return m.vertex.positions.numpy().astype(float), m.triangle.indices.numpy()


def apart(a, b, n=200000):
    """Mean distance from points spread over mesh a to mesh b and back, in voxels: (average, a to b, b to a)."""
    import open3d as o3d
    import open3d.core as c

    def one(p, q):
        V0, F0 = p
        A, B, C = V0[F0[:, 0]], V0[F0[:, 1]], V0[F0[:, 2]]
        area, rng = np.linalg.norm(np.cross(B - A, C - A), axis=1), np.random.default_rng(0)
        k, r, s = rng.choice(len(F0), n, p=area / area.sum()), np.sqrt(rng.random((n, 1))), rng.random((n, 1))
        X = (1 - r) * A[k] + r * (1 - s) * B[k] + r * s * C[k]
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(c.Tensor(q[0].astype(np.float32)), c.Tensor(q[1].astype(np.uint32)))
        return scene.compute_distance(c.Tensor(X.astype(np.float32))).numpy().mean() / V
    ab, ba = one(a, b), one(b, a)
    return (ab + ba) / 2, ab, ba


def run_tum(seq, smoke):
    depth, T = tum(seq, 10, 10 if smoke else None)
    print(f"{seq}: {len(depth)} depth images, {np.mean([(z > 0).mean() for z in depth]):.0%} of the pixels used")
    K = dynamic.K_FR3
    z, ref = ours(depth, T, along="z"), their_mesh(theirs(depth, T, K))
    mesh = z.mesh(SEEN)
    print(f"    triangles: slamfoundry {len(mesh[1])}, Open3D {len(ref[1])}")
    c = apart(mesh, ref)
    ok = verdict("M1", c[0] <= 1, f"meshes are {c[0]:.3f} voxels apart ({c[1]:.3f} and {c[2]:.3f}); at most 1")
    c = apart((mesh[0] + 3 * V, mesh[1]), ref)
    ok &= verdict("M3", c[0] > 1, f"moved by 3 voxels along each axis: {c[0]:.3f}")

    moved, half = T.copy(), K.copy()
    moved[:, :3, 3] -= V / 2                                   # Open3D's voxel ijk v is then our centre (ijk + 1/2) v
    half[:2, 2] += 0.5
    g = theirs(depth, moved, half, z.touched)
    ijk, i = g.voxel_coordinates_and_flattened_indices(g.hashmap().active_buf_indices())
    i = i.numpy()
    d, w = (g.attribute(a).numpy().reshape(-1)[i] for a in ("tsdf", "weight"))
    ijk = np.rint(ijk.numpy() / V).astype(np.int64)
    keys, mine, count = z.voxels()
    theirs_seen = w > 0
    key = maps.pack(ijk[theirs_seen])
    o = np.argsort(key)
    key, d, w = key[o], d[theirs_seen][o] * TRUNC, w[theirs_seen][o]
    _, a, b = np.intersect1d(keys, key, assume_unique=True, return_indices=True)
    near = np.abs(mine[a] - d[b]) < 1e-5
    ok &= verdict("M2", near.mean() >= 0.98, f"{near.mean():.2%} of {len(a)} common voxels agree within 0.01 mm, {np.mean(count[a] == w[b]):.2%} in the count; "
                  f"slamfoundry has {len(keys)}, Open3D {len(key)}")
    ref2 = their_mesh(g)
    c = apart(mesh, (ref2[0] + V / 2, ref2[1]))
    print(f"    meshes then: {c[0]:.4f} voxels apart")
    c = apart(ours(depth, T).mesh(SEEN / 2), ref)
    print(f'    along="normal" against Open3D: {c[0]:.3f} voxels ({c[1]:.3f} and {c[2]:.3f})')
    tsdf.save_ply(f"/tmp/tsdf_{seq}.ply", *mesh) if "--save" in sys.argv else None
    return ok


def run_kitti(first, n):
    k = np.arange(first, first + n)
    Tr = datasets.kitti_calib("00")["T_cam0_velo"]
    T = maps.sensor_poses(datasets.kitti_poses("00")[k], Tr)
    scans = [datasets.kitti_velodyne(i, "00")[:, :3].astype(float) for i in k]
    scans = [X[(r > 3) & (r < 40)] for X in scans for r in [np.linalg.norm(X, axis=1)]]
    left, ok = np.arange(n) % 5 == 4, True
    held = np.concatenate([maps._in_map(T[i], scans[i], 0, np.inf) for i in np.flatnonzero(left)])
    for how in ("beam", "normals"):
        m, t = tsdf.TSDF(0.2, 0.6), 0.0
        for i in np.flatnonzero(~left):
            normals = registration.Cloud(scans[i]).N if how == "normals" else None
            s = time.perf_counter()
            m.integrate_scan(T[i], scans[i], normals)
            t += time.perf_counter() - s
        (d, g), (up, _) = m.query(held), m.query(held + [0, 0, 0.4])
        known, near, moved = np.isfinite(d), (np.abs(d) <= 0.1).mean(), (np.abs(up) <= 0.1).mean()
        flat = known & (np.abs(g[:, 2]) > 0.9 * np.linalg.norm(g, axis=1))
        ok &= verdict("K1", near >= 0.5, f"{how}: {near:.0%} of {len(held)} points of the scans left out are within 0.1 m; the median is "
                      f"{np.median(np.abs(d[known])):.3f} m of the {known.mean():.0%} with an answer")
        ok &= verdict("K2", moved < 0.5, f"{how}: moved up by 0.4 m: {moved:.0%}")
        print(f"    median length of the gradient, 1 for a distance: {np.median(np.linalg.norm(g[flat], axis=1)):.2f} on level ground")
        Vx, F = m.mesh()
        print(f"    {t / (~left).sum():.3f} s per scan, {len(m.blocks)} blocks, {len(F)} triangles", flush=True)
    return ok


if __name__ == "__main__":
    smoke, names = "--smoke" in sys.argv, [a for a in sys.argv[1:] if a[0] != "-"] or ["sitting_static", "kitti"]
    done = [run_kitti(2300, 10 if smoke else 50) if n == "kitti" else run_kitti(1000, 150) if n == "kitti_final" else run_tum(n, smoke) for n in names]
    sys.exit(not all(done))
