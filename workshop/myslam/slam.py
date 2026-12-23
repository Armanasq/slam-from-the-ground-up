"""The system. Usage: python -m myslam.slam SEQUENCE_FOLDER [--frames N]
[--no-loops] [--no-ba] [--out poses.txt]"""

import argparse
import time
import numpy as np
from .data import Kitti, ate
from .frontend import make_frame
from .geometry import act, inv, renormalise
from .loop import Places, pose_graph, verify
from .mapping import Map, local_ba
from .tracking import track

# metres and radians between neighbouring keyframes
ODOMETRY = np.array([0.02] * 3 + [0.001] * 3)
LOOP = np.array([0.05] * 3 + [0.002] * 3)


class Slam:
    def __init__(self, K, b, loops=True, ba=True, max_depth=40.0):
        self.map, self.K, self.b = Map(K, b), K, b
        self.loops, self.ba, self.max_depth = loops, ba, max_depth
        self.places, self.rng = Places(), np.random.default_rng(1)
        self.T_cw, self.velocity = np.eye(4), np.eye(4)
        # per frame: (keyframe, pose relative to that keyframe)
        self.track_log = []
        self.odometry, self.closed = [], []
        self.lost, self.n_ref = 0, 0

    def step(self, L, R):
        frame, m = make_frame(L, R), self.map
        if not m.T_cw:
            self.new_keyframe(frame, np.zeros(0, int), np.zeros(0, int))
        else:
            ids = m.local_points()
            # the camera keeps moving as it did
            T_pred = self.velocity @ self.T_cw
            find = lambda T: track(
                m.X[ids], m.desc[ids], frame, T, self.K, self.b, L.shape
            )
            T, i, j = find(T_pred)
            # the prediction was wrong: match the last keyframe without one
            if len(i) < 20:
                Z = verify(m.frames[-1], frame, self.K, self.b, self.rng)
                if Z is not None:
                    T, i, j = find(inv(Z) @ m.T_cw[-1])
            # still too little to believe: coast on the prediction
            if len(i) < 20:
                self.lost += 1
                T, i, j = T_pred, i[:0], j[:0]
            T = renormalise(T)
            self.velocity, self.T_cw = T @ inv(self.T_cw), T
            # the first frame after a keyframe sets the reference
            self.n_ref = self.n_ref or len(i)
            if len(i) < 0.7 * self.n_ref or len(i) < 100:
                self.new_keyframe(frame, ids[i], j)
        k = len(m.T_cw) - 1
        self.track_log.append((k, self.T_cw @ inv(m.T_cw[k])))

    def new_keyframe(self, frame, points, keypoints):
        m = self.map
        k = m.add_keyframe(
            self.T_cw, frame, points, keypoints, self.max_depth
        )
        if self.ba and k > 0:
            local_ba(m)
        if self.loops:
            self.close_loop(k)
        self.T_cw = m.T_cw[k]  # tracking goes on from the adjusted pose
        self.n_ref = 0

    def close_loop(self, k, gap=60, wait=10):
        frames = self.map.frames
        s = self.places.add(frames[k].desc)
        if s is None or k <= gap:
            return
        if self.closed and k - self.closed[-1][0] < wait:
            return
        # how similar do recent, overlapping keyframes look?
        nearby = s[k - gap :].max()
        for old in np.argsort(-s[: k - gap])[:3]:
            if s[old] < 0.4 * nearby:
                return
            Z = verify(frames[old], frames[k], self.K, self.b, self.rng)
            if Z is not None:
                self.closed.append((k, int(old), Z))
                self.correct()
                return

    def correct(self):
        m = self.map
        T_wc = inv(np.array(m.T_cw))
        # measured once, before any loop has bent them
        for i in range(len(self.odometry), len(T_wc) - 1):
            Z = inv(T_wc[i]) @ T_wc[i + 1]
            self.odometry.append((i, i + 1, Z, ODOMETRY))
        loops = [(old, k, Z, LOOP) for k, old, Z in self.closed]
        T_new = pose_graph(T_wc, self.odometry + loops)
        # a point moves with the keyframe that made it
        m.X = act((T_new @ inv(T_wc))[m.home], m.X)
        m.T_cw = list(inv(T_new))

    def trajectory(self):
        """Camera-in-world pose of every frame, from the final keyframes."""
        T_cw = self.map.T_cw
        return inv(np.array([rel @ T_cw[k] for k, rel in self.track_log]))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("--frames", type=int)
    a.add_argument("--no-loops", action="store_true")
    a.add_argument("--no-ba", action="store_true")
    a.add_argument("--out")
    a = a.parse_args()
    data = Kitti(a.folder)
    n = min(len(data), a.frames or len(data))
    slam = Slam(data.K, data.b, loops=not a.no_loops, ba=not a.no_ba)
    t0 = time.perf_counter()
    for i in range(n):
        slam.step(*data[i])
        if i % 200 == 0:
            kf, pt = len(slam.map.T_cw), len(slam.map.X)
            print(f"frame {i}: {kf} keyframes, {pt} points", flush=True)
    ms = (time.perf_counter() - t0) / n * 1e3
    T = slam.trajectory()
    print(
        f"{n} frames, {slam.lost} lost, {len(slam.closed)} loops, ", end=""
    )
    print(f"{ms:.0f} ms per frame")
    if (data.dir / "poses.txt").exists():
        print(f"ATE {ate(data.truth()[:n], T):.2f} m")
    if a.out:
        np.savetxt(a.out, T[:, :3].reshape(n, 12))


if __name__ == "__main__":
    main()
