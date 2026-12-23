"""KITTI odometry reader and trajectory score."""

from pathlib import Path
import cv2
import numpy as np


class Kitti:
    """One sequence folder: calib.txt, image_0/, image_1/ and, for
    sequences 00 to 10, poses.txt."""

    def __init__(self, folder):
        self.dir = Path(folder)
        rows = {}
        for line in (self.dir / "calib.txt").read_text().splitlines():
            if ":" in line:
                name, values = line.split(":", 1)
                rows[name] = np.array(values.split(), float)
        P0, P1 = rows["P0"].reshape(3, 4), rows["P1"].reshape(3, 4)
        self.K = P0[:, :3]
        # P1 = K [I | (-b, 0, 0)], so its corner is -f b
        self.b = -P1[0, 3] / P1[0, 0]
        self.left = sorted((self.dir / "image_0").glob("*.png"))
        self.right = sorted((self.dir / "image_1").glob("*.png"))
        assert len(self.left) == len(self.right) > 0, (
            f"no stereo pairs in {self.dir}"
        )

    def __len__(self):
        return len(self.left)

    def __getitem__(self, i):
        L, R = (
            cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            for p in (self.left[i], self.right[i])
        )
        assert L is not None and R is not None, (
            f"unreadable image {self.left[i]}"
        )
        return L, R

    def truth(self):
        """Camera-in-world poses (n, 4, 4)."""
        rows = np.loadtxt(self.dir / "poses.txt").reshape(-1, 3, 4)
        T = np.tile(np.eye(4), (len(rows), 1, 1))
        T[:, :3] = rows
        return T


def rigid_fit(P, Q):
    """R, t minimising sum |R p_i + t - q_i|^2 (Umeyama without scale)."""
    mp, mq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - mq).T @ (P - mp))
    # without D the best fit can be a mirror image
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mq - R @ mp


def ate(T_true, T_est):
    """RMS position error (m) after the best rigid alignment."""
    P, Q = T_est[:, :3, 3], T_true[:, :3, 3]
    R, t = rigid_fit(P, Q)
    return float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))
