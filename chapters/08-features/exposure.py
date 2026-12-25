"""Lucas-Kanade between images of unequal brightness, and what vio.match_exposure repairs. Values and figures/exposure.png for chapter 8.
Known answer: the left image of a EuRoC pair shifted by 20.3 px, darkened by a known factor, with noise of 1 grey level.
Written before running, for every factor: with match_exposure at least 95 % of the corners are matched and 95 % of these lie within 0.1 px (B3 of docs/msckf_diag/brightness.py,
there for the script's own version of the function). Then V2_03 as it was recorded: stereo matches as the images are and corrected, every eighth frame.
Usage: python chapters/08-features/exposure.py   (about a minute, 6 processes)"""
import json
import os
import sys
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import C, REF, diagnostic, plt
from slamfoundry import features as ft
from slamfoundry import vio, vo

HERE = Path(__file__).resolve().parent
FLIGHTS = ("V2_01_easy", "V2_02_medium", "V1_01_easy", "MH_01_easy", "MH_03_medium")
GAIN = (1.0, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def pairs(seq, step):
    maps, *_ = vo.euroc_rectify(seq)
    t, files, _, _ = ft.euroc_camera_poses(seq)
    both = [(a, str(p), str(p).replace("cam0", "cam1")) for a, p in zip(t, files)]
    for a, p, q in [x for x in both if os.path.exists(x[2])][::step]:
        yield a - t[0], *(cv2.remap(cv2.imread(f, 0), *m, cv2.INTER_LINEAR) for f, m in zip((p, q), maps))


def whole_image(I, J):
    return np.clip((J.astype(float) - J.mean()) * I.std() / J.std() + I.mean() + 0.5, 0, 255).astype(np.uint8)


def match(L, R, pts, ro):
    q, ok = vio._lk_both_ways(L, R, pts, 1.0, LK)
    d = pts[:, 0, 0] - q[:, 0, 0]
    return np.where(ok & (np.abs(q[:, 0, 1] - pts[:, 0, 1] - ro) < 1.5) & (d > 0.3) & (d < 150), d, np.nan)


def known(seq):
    cv2.setNumThreads(1)
    rng, P, rows = np.random.default_rng(0), list(pairs(seq, 60)), []
    for _, L, _ in P:
        pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25)
        if pts is None:
            continue
        W = cv2.warpAffine(L, np.float32([[1, 0, -20.3], [0, 1, 0]]), L.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        for g in GAIN:
            R = np.clip(np.round(W * g + rng.normal(0, 1, W.shape)), 0, 255).astype(np.uint8)
            for k, img in enumerate((R, whole_image(L, R), vio.match_exposure(L, R, pts))):
                d = match(L, img, pts, 0.0)
                rows.append((g, k, len(d), np.isfinite(d).sum(), np.sum(np.abs(d - 20.3) < 0.1)))
    return rows


def flight(seq):
    cv2.setNumThreads(1)
    rows, ro = [], None
    for t, L, R in pairs(seq, 8):
        ro = vo.stereo_row_offset(L, R) if ro is None else ro
        pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25)
        rows.append((t, R.mean() / L.mean(), *(0 if pts is None else int(np.isfinite(match(L, i, pts, ro)).sum()) for i in (R, None if pts is None else vio.match_exposure(L, R, pts)))))
    return rows


if __name__ == "__main__":
    with get_context("fork").Pool(6) as P:
        f = P.apply_async(flight, ("V2_03_difficult",))
        D = np.array(sum(P.map(known, FLIGHTS, chunksize=1), []), float)
        F = np.array(f.get(), float)
    S = np.array([[D[(D[:, 0] == g) & (D[:, 1] == k)].sum(0) for g in GAIN] for k in range(3)])
    share, close = S[..., 3] / S[..., 2], S[..., 4] / S[..., 3]
    print("PASS" if (share[2] >= 0.95).all() and (close[2] >= 0.95).all() else "FAIL", "match_exposure: matched", share[2].round(3), "within 0.1 px", close[2].round(3))
    print("as is", share[0].round(3), close[0].round(3)); print("whole image", share[1].round(3), close[1].round(3))
    dark = F[:, 1] < 0.6
    v = {"ex_corners": f"{S[0, 0, 2]:.0f}", "ex_close_raw_100": f"{100 * close[0, 0]:.0f}", "ex_whole_100": f"{100 * close[1, 0]:.0f}", "ex_v203_dark": f"{100 * dark.mean():.0f}",
         "ex_v203_raw": f"{np.median(F[dark, 2]):.0f}", "ex_v203_fix": f"{np.median(F[dark, 3]):.0f}", "ex_v203_raw_even": f"{np.median(F[~dark, 2]):.0f}", "ex_v203_fix_even": f"{np.median(F[~dark, 3]):.0f}"}
    for g in (0.98, 0.95, 0.5):
        i = GAIN.index(g)
        v |= {f"ex_match_raw_{100 * g:.0f}": f"{100 * share[0, i]:.0f}", f"ex_close_raw_{100 * g:.0f}": f"{100 * close[0, i]:.0f}",
              f"ex_match_fix_{100 * g:.0f}": f"{100 * share[2, i]:.0f}", f"ex_close_fix_{100 * g:.0f}": f"{100 * close[2, i]:.0f}"}
    diagnostic(__file__, v); print(v)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.7), gridspec_kw=dict(width_ratios=(1, 1.5)))
    for k, (n, c) in enumerate((("as it is", C[0]), ("whole-image mean and spread", C[2]), ("same scene points", C[1]))):
        ax[0].plot(GAIN, 100 * S[k, :, 4] / S[k, :, 2], "o-", color=c, lw=1.8, ms=4, label=n)
    ax[0].invert_xaxis(); ax[0].set_ylim(0, 103); ax[0].set_xlabel("brightness of the right image / the left one"); ax[0].set_ylabel("corners matched within 0.1 px (%)")
    ax[0].legend(loc="center right", bbox_to_anchor=(1.0, 0.6), fontsize=8); ax[0].set_title("known shift of 20.3 px", loc="left")
    ax[1].fill_between(F[:, 0], 0, 172, where=dark, step="mid", color=REF, alpha=0.12, lw=0, label="right below 0.6 of left")
    ax[1].plot(F[:, 0], F[:, 2], color=C[0], lw=1.3, label="as recorded"); ax[1].plot(F[:, 0], F[:, 3], color=C[1], lw=1.3, label="corrected")
    ax[1].set_ylim(0, 172); ax[1].set_xlim(F[0, 0], F[-1, 0]); ax[1].set_xlabel("time in the flight (s)"); ax[1].set_ylabel("stereo matches of 150 corners")
    ax[1].legend(loc="upper right", fontsize=8, ncol=3); ax[1].set_title("EuRoC V2_03", loc="left")
    fig.tight_layout(); fig.savefig(HERE / "figures" / "exposure.png")
