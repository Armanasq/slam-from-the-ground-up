"""Hot-spot timing for the slamkit2 design. Known answers: noise-free graph -> optimum cost 0 and truth recovered;
BA noise-free -> truth; occupancy integrate time vs map size."""
import time, numpy as np
from slamkit import lie, opt, graph, ba, maps, features
rng = np.random.default_rng(0)
def chain(n):
    xi = np.c_[rng.normal(0, 1, (n, 3)), rng.normal(0, 0.3, (n, 3))]
    T = np.zeros((n, 4, 4)); T[0] = np.eye(4)
    for k in range(1, n): T[k] = T[k-1] @ lie.exp_se3(xi[k] * 0.3)
    f = [(k, k+1, np.linalg.inv(T[k]) @ T[k+1], np.eye(6)) for k in range(n-1)]
    f += [(int(i), int(i)+j, np.linalg.inv(T[i]) @ T[i+j], np.eye(6)) for i in range(0, n-60, 7) for j in (50,)]
    X0 = T @ lie.exp_se3(rng.normal(0, 0.02, (n, 6)))
    X0[0] = T[0]
    return T, f, X0
for n in (500, 2000):
    T, f, X0 = chain(n)
    for name, P in (("opt.PoseGraph", opt.PoseGraph(n, f, fixed=[0])), ("graph.PoseGraph", graph.PoseGraph(lie.SE3, n, f, fixed=[0]))):
        t = time.perf_counter(); r = P.residual(X0); J = P.jacobian(X0); tj = time.perf_counter() - t
        t = time.perf_counter(); X, h = opt.solve(P, X0, max_iter=20); ts = time.perf_counter() - t
        err = max(np.abs(lie.log_se3(np.linalg.inv(T[k]) @ X[k])).max() for k in range(n))
        print(f"n={n} m={len(f)} {name}: res+jac {tj*1e3:.0f} ms, solve {ts:.2f} s, iters {len(h['cost'])-1}, final cost {h['cost'][-1]:.2e}, max err {err:.1e}")
# BA reduced camera matrix scaling (dense S)
for C in (20, 80):
    sc = ba.synthetic_scene(n_cams=C, n_pts=1000, stereo=True, sigma=0.0)
    p, s = sc["prob"], sc["init"]
    t = time.perf_counter(); s1, h = ba.solve(p, s, fixed=[0], max_iter=10); dt = time.perf_counter() - t
    print(f"BA C={C} P=1000 obs={len(p.ci)}: {dt:.2f} s for {h['factorisations']} factorisations, X err {np.abs(s1.X - sc['truth'].X).max():.1e}")
# occupancy map insert cost grows with map size (np.insert O(N))
m = maps.OccupancyMap(0.2)
for k in range(6):
    hit = maps.pack(rng.integers(-2000, 2000, (100000, 3)))
    t = time.perf_counter(); m.integrate(np.unique(hit), np.empty(0, np.int64)); dt = time.perf_counter() - t
    print(f"occupancy integrate 1e5 new keys into map of {len(m.keys)-len(np.unique(hit))}: {dt*1e3:.0f} ms")
# Hamming matcher
D1 = rng.integers(0, 256, (2000, 32), dtype=np.uint8); D2 = rng.integers(0, 256, (2000, 32), dtype=np.uint8)
t = time.perf_counter(); H = features.hamming(D1, D2); dt = time.perf_counter() - t
import cv2
t = time.perf_counter(); mm = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(D1, D2, 2); dc = time.perf_counter() - t
print(f"hamming 2000x2000: slamkit {dt*1e3:.0f} ms, cv2 BF knn {dc*1e3:.0f} ms; agree on NN: {np.mean(H.argmin(1) == np.array([m[0].trainIdx for m in mm])):.3f}")
