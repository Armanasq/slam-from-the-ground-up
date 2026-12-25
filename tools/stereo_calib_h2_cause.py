"""Cause of the FAIL of H2 in stereo_calib_check.py: the gain H2 should show if the truth were exactly a rotation, or
exactly a row shift, on the same points with the measured residuals permuted. Result 2026-12-22: rotation +0.021 px,
shift -0.035 px (measured: +0.016, interval -0.004 to 0.035). Fitting both at once separates them: 0.20 +- 0.007 deg
against 0.01 +- 0.010 deg. H2 had too little power against zero; its FAIL stays, H2r replaces it."""
import numpy as np
from scipy.optimize import least_squares

from slamfoundry import lie
from stereo_calib_check import DEG, fit, matches, med, rows


def synth(frames, mode, w, c, K, rng):
    """The left points of each frame with right points that a rotation w, or a row shift c, would give, plus the row
    errors measured in that frame in random order."""
    out = []
    for pL, pR in frames:
        noise = rows(w, pL, pR, K)
        q = pR.copy()
        q[:, 1] = pL[:, 1]                                      # perfect rows
        if mode == "rot":
            r = np.c_[(q - K[:2, 2]) / np.diag(K)[:2], np.ones(len(q))] @ lie.SO3.exp(w)
            q = r[:, :2] / r[:, 2:] * np.diag(K)[:2] + K[:2, 2]
        else:
            q[:, 1] += c
        q[:, 1] += rng.permutation(noise)
        out.append((pL, q))
    return out


def gain(fit_frames, test_frames, K):
    """H2's quantity: how much smaller the test rows' error is after the fitted rotation than after the fitted shift."""
    w, c, zero = fit(fit_frames, K), med(fit_frames, K), np.zeros(3)
    return np.mean([np.median(np.abs(rows(zero, a, q, K) - c)) - np.median(np.abs(rows(w, a, q, K))) for a, q in test_frames])


def joint(frames, K):
    """Rotation and shift fitted together: (wx, wy, wz, c)."""
    a, q = (np.concatenate(z) for z in zip(*frames))
    return least_squares(lambda p: rows(p[:3], a, q, K) - p[3], np.zeros(4), loss="soft_l1", f_scale=0.5,
                         x_scale=[1e-3] * 3 + [1]).x


def main():
    rng = np.random.default_rng(1)
    F, K = matches("V2_01_easy", 150)
    T, _ = matches("V2_01_easy", 200)
    w, c = fit(F, K), med(F, K)
    for mode in ("rot", "shift"):
        g = [gain(synth(F, mode, w, c, K, rng), synth(T, mode, w, c, K, rng), K) for _ in range(40)]
        print(f"{mode} expected H2 gain {np.mean(g):.3f} sd {np.std(g):.3f} px")
        X = synth(F, mode, w, c, K, rng)                        # does the joint fit separate the two? bootstrap over frames
        P = np.array([joint([X[i] for i in rng.integers(0, len(X), len(X))], K) for _ in range(100)])
        wx, shift = P[:, 0] / DEG, P[:, 3]
        print(f"   joint wx deg {wx.mean():.3f} +- {wx.std():.3f}, c px {shift.mean():.2f} +- {shift.std():.2f}")
    y2 = np.percentile(np.concatenate([(a[:, 1] - K[1, 2]) / K[1, 1] for a, _ in F]) ** 2, [50, 90, 99])
    print("y^2 percentiles", y2.round(3), "px effect", (y2 * 458 * abs(w[0])).round(2))


if __name__ == "__main__":
    main()
