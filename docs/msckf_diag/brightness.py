"""Stereo matching when the right image is darker than the left: where it breaks, how often that happens, and what repairs it.

    python brightness.py synth | exact | same | count | spread | smoke | fly | library | cause | final | retrack

synth: good pairs of the five flights, 20 a flight, with the right image darkened by a known factor g (rounded to 8 bits again). The undarkened pair gives the known
  disparities. Written before the first run (2026-12-24):
  B1 at g = 1 `match_brightness` keeps at least 98 % of the matches, and 95 % of the kept disparities move by less than 0.1 px
  B2 at g = 0.5 it brings back at least 90 % of the matches that g = 1 has, 95 % of them within 0.25 px
  Outcome: 99 % of the matches at every g, but FAIL on precision: at g = 1 only 77 % within 0.1 px, at g = 0.5 only 93 % within 0.25 px.
exact: which side is wrong there, the correction or the undarkened pair, whose brightnesses differ by up to 5 % already? The right image is now the left one shifted by 20.3 px,
  with noise of 1 grey level, so every disparity is known. Written before running. If the reference was at fault: at g = 1 the correction is within 0.1 px of the truth on 95 %
  of the matches, at g = 0.95 the uncorrected match is not, and on real pairs the disagreement at g = 1 grows with |ratio - 1| of the pair (top against bottom third).
  If the correction is at fault: it misses the 95 % on the exact pairs too, or the real disagreement does not depend on the ratio.
  Outcome: both. Exact pairs: a difference of 2 % puts 26 % of the uncorrected matches beyond 0.1 px, and the correction itself only gets 87 % within it, because the mean of
  an image depends on what the camera sees. On real pairs 7, 23 and 38 % disagree in the three thirds. So the correction has to compare the same scene points.
same: gain and offset from the patches around first matches (`same_points`), then matched again. Written before running, exact pairs, every g:
  B3 matched at least 0.95 of the corners, 95 % of these within 0.1 px. Also with a gain that falls by 20 % from the left edge to the right one, reported, not required
  B4 real pairs, no reference needed: rows of rectified pairs differ by a constant. The spread of the row difference (1.48 MAD) at g = 0.5 with the correction is at most 1.1 times
     that of the undarkened pairs whose ratio is within 0.015 of 1; and on the undarkened pairs off by 0.03 to 0.05 it is not larger than without
  Outcome: B3 and B4 PASS. With the uneven gain 61 % within 0.1 px (45 % as is): one gain for the whole image does not cover that. Since 2 % already hurts and
  equal pairs keep their matches, `same_points` is used on every keyframe and the threshold below was dropped before any filter run.
spread: how far the ATE and the NEES of the filter as it is move when every pixel gets another 0.05 px of white noise, 8 seeds a flight, a = 13.237. It says which change of
  the ATE a single run can show.
smoke, then fly: the filter on the six flights with a = 13.237, right images corrected. Written before running, the same conditions as for equalize.py:
  smoke: the first 200 keyframes of V2_01 without correction give the stored tracks bit for bit, and the stored run's ATE and NEES come out again
  F1 V2_03 below 150 mm with a velocity NEES between 1.5 and 6
  F2 on no other flight is the median ATE over the 8 seeds more than 20 % above the one without correction
  V2_03 is no fresh flight; a pass on it is not a confirmation.
  Outcome: F1 and F2 PASS (131 mm, NEES 5.89, close to the limit; the others -2.7 to +3.2 %).
library: smoke and fly again with what went into slamfoundry, klt_tracks(equal_exposure=False), whose first matches are at the tracked points; same conditions.
  Outcome: F2 PASS (-2.7 to +4.0 %), **F1 FAIL**: V2_03 137.5 mm (limit 150), but NEES 6.14 (limit 6). The two versions differ only in the points that set the gain.
cause: why V2_03 stays overconfident, library version. Written before running; its band is 2.08 to 4.08, and only a NEES of at most 4.08 counts as explained.
  C1 the exposure also changes in time: with every tracking step corrected too, forwards and backwards, a = 13.237
  C2 this flight needs a larger density than the mean of the others: the likelihood's maximum is at least 1.2 times 13.237, and the NEES there
  Outcome: C2. Maximum at 24.2, 1.83 times the mean of the others; NEES 2.70 there, inside the band, ATE 115 mm. C1 leaves the NEES at 5.86, so it is not the cause, but it
  halves the ATE at a = 13.237 (137.5 to 66.4 mm). Therefore equal_exposure=False now corrects in time too, and `library` was run again on that
  (`library_stereo` in the cache is the first version). Conditions F1 and F2 as above, unchanged (`final`: the density search repeated on these tracks); F1's NEES can fail again, because its cause is not the brightness.
  Both were to be run as they stand, and together (the maximum searched again on the tracks of C1). If none reaches 4.08 the rest is unexplained.
  Outcome of the second `library`, in time too: F1 PASS (75.3 mm, NEES 5.85), **F2 FAIL** on MH_01 (70.6 to 90.9 mm, +28.8 %; the others -17.8 to +6.5 %).
retrack: why MH_01 loses. `spread` disturbed the pixels after tracking; here the images get noise of 1 grey level and are tracked again, 6 seeds, the same images with no correction,
  stereo only, and in time too. Written before running.
  H1 chance: without correction the ATE varies by at least 10 % (sd) from one tracking run to the next, and the medians of `time` and no correction differ by less than 20 %
  H2 harm: the median with the correction in time is still more than 20 % above. Then correcting in time is not offered under this option.
  Neither: the cause stays open, and the option keeps to stereo.
  Outcome: H1. Without correction 63.5 to 93.9 mm, sd 13.5 %; medians 77.5 and 82.4 mm (+6 %). F2 stays failed; one tracking run cannot judge it. V2_03 the same way: 515 to 2503 mm
  without, 98 to 147 stereo only, 69 to 107 in time too. `final`: the likelihood is highest at the end of the grid, no value found.
  The threshold of the rule (not used): correct a pair only if the ratio of its mean brightnesses is below the largest g at which the uncorrected match loses more
  than 5 % of its matches (or above 1/g). V2_03 is not used for it.
count: how often each flight has such pairs, and the matches with and without correction there. No filter is run.
"""
import sys
from multiprocessing import get_context

from likelihood import *

G = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4)
SEQS = FIVE + ("V2_03_difficult",)


def match_brightness(L, R):
    """The right image with the left one's mean and standard deviation."""
    R = R.astype(np.float32)
    return np.clip((R - R.mean()) * (L.std() / max(R.std(), 1e-3)) + L.mean() + 0.5, 0, 255).astype(np.uint8)


def pairs(seq, every=2):
    """(t, left, right), rectified, at every `every`-th camera time: the keyframes of klt_tracks are the even ones."""
    maps, *_ = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)
    both = [(t, str(p), str(p).replace("cam0", "cam1")) for t, p in zip(t_c, files)]
    for t, p, q in [x for x in both if os.path.exists(x[2])][::every]:
        yield t, *(cv2.remap(cv2.imread(f, 0), *m, cv2.INTER_LINEAR) for f, m in zip((p, q), maps))


def disparity(L, R, ro):
    """Of the corners of L (the same for every R) the disparity to R, NaN where the match fails."""
    z = vio.klt_tracks([(0.0, L, R)], ro)[0][2]
    return z[:, 0] - z[:, 2]


def synth(seq):
    ro, P = frontend(seq)["ro"], list(pairs(seq, 2))
    good = [p for p in P if 0.95 < p[2].mean() / p[1].mean() < 1.05]
    rows = []
    for t, L, R in good[:: max(1, len(good) // 20)][:20]:
        d0 = disparity(L, R, ro)
        n0 = np.isfinite(d0).sum()
        for g in G:
            Rg = np.round(R * g).astype(np.uint8)
            for fix, img in ((0, Rg), (1, match_brightness(L, Rg))):
                d = disparity(L, img, ro)
                both = np.isfinite(d) & np.isfinite(d0)
                rows.append((g, fix, n0, both.sum(), *(np.sum(np.abs(d - d0)[both] < e) for e in (0.1, 0.25))))
    return rows


LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def match(L, R, pts, ro):
    """The stereo match of klt_tracks at given corners, with the row: (n, 2) points in the right image, NaN where it fails."""
    a, sa, _ = cv2.calcOpticalFlowPyrLK(L, R, pts, None, **LK)
    b, sb, _ = cv2.calcOpticalFlowPyrLK(R, L, a, None, **LK)
    d = pts[:, 0] - a[:, 0]
    ok = (sa[:, 0] == 1) & (sb[:, 0] == 1) & (np.linalg.norm((b - pts)[:, 0], axis=1) < 1) & (np.abs(-d[:, 1] - ro) < 1.5) & (d[:, 0] > 0.3) & (d[:, 0] < 150)
    return np.where(ok[:, None], a[:, 0], np.nan)


def same_points(L, R, pts, ro, win=21):
    """The right image with the gain and offset that the patches around first matches ask for; those matches use match_brightness."""
    R0 = match_brightness(L, R)
    q = match(L, R0, pts, ro)
    ok = np.isfinite(q[:, 0])
    if ok.sum() < 8:
        return R0
    box = lambda I, p: [cv2.remap(cv2.blur(J, (win, win)), p.astype(np.float32)[None], None, cv2.INTER_LINEAR)[0] for J in (I, I * I)]
    (ml, sl), (mr, sr) = box(L.astype(np.float32), pts[ok, 0]), box(R.astype(np.float32), q[ok])
    g = np.median(np.sqrt(np.maximum(sl - ml**2, 1e-3) / np.maximum(sr - mr**2, 1e-3)))
    return np.clip(R * g + np.median(ml - g * mr) + 0.5, 0, 255).astype(np.uint8)


def same(seq):
    """Rows (0, g, method, corners, matched, within 0.1 px) on exact pairs, g = -1 the uneven gain; (1, |ratio - 1|, g, spread as is, spread corrected, 0) on real ones."""
    ro, P, rng, rows = frontend(seq)["ro"], list(pairs(seq, 2)), np.random.default_rng(0), []
    good = [p for p in P if 0.95 < p[2].mean() / p[1].mean() < 1.05]
    for t, L, R in good[:: max(1, len(good) // 40)][:40]:
        pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25)
        W = cv2.warpAffine(L, np.float32([[1, 0, -20.3], [0, 1, ro]]), L.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        for g in (1.0, 0.98, 0.95, 0.9, 0.7, 0.5, -1):
            Rg = np.clip(np.round(W * (g if g > 0 else np.linspace(1, 0.8, L.shape[1])) + rng.normal(0, 1, W.shape)), 0, 255).astype(np.uint8)
            for k, img in enumerate((Rg, match_brightness(L, Rg), same_points(L, Rg, pts, ro))):
                d = pts[:, 0, 0] - match(L, img, pts, ro)[:, 0]
                rows.append((0, g, k, len(d), np.isfinite(d).sum(), np.sum(np.abs(d - 20.3) < 0.1)))
        for g in (1.0, 0.5):
            Rg = np.round(R * g).astype(np.uint8)
            y = [match(L, img, pts, ro)[:, 1] - pts[:, 0, 1] for img in (Rg, same_points(L, Rg, pts, ro))]
            rows.append((1, abs(R.mean() / L.mean() - 1), g, *(1.48 * np.nanmedian(np.abs(v - np.nanmedian(v))) if np.isfinite(v).sum() > 10 else np.nan for v in y), 0))
    return rows


def exact(seq):
    """Known shift: rows (0, g, fix, matches, within 0.1 px, corners); real pairs at g = 1: rows (1, |ratio - 1|, 0, matches, disagreeing by 0.1 px, corners)."""
    ro, P, rng, rows = frontend(seq)["ro"], list(pairs(seq, 2)), np.random.default_rng(0), []
    good = [p for p in P if 0.95 < p[2].mean() / p[1].mean() < 1.05]
    for t, L, R in good[:: max(1, len(good) // 20)][:20]:
        W = cv2.warpAffine(L, np.float32([[1, 0, -20.3], [0, 1, ro]]), L.shape[::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        for g in (1.0, 0.98, 0.95, 0.9, 0.5):
            Rg = np.clip(np.round(W * g + rng.normal(0, 1, W.shape)), 0, 255).astype(np.uint8)
            for fix, img in ((0, Rg), (1, match_brightness(L, Rg))):
                d = disparity(L, img, ro)
                rows.append((0, g, fix, np.isfinite(d).sum(), np.sum(np.abs(d - 20.3) < 0.1), len(d)))
        a, b = disparity(L, R, ro), disparity(L, match_brightness(L, R), ro)
        both = np.isfinite(a) & np.isfinite(b)
        rows.append((1, abs(R.mean() / L.mean() - 1), 0, both.sum(), np.sum(np.abs(a - b)[both] > 0.1), len(a)))
    return rows


def count(seq):
    """Rows (t, right/left, matches as is, matches corrected, left/left of the frame before) at every fourth keyframe."""
    ro, rows, prev = frontend(seq)["ro"], [], None
    for n, (t, L, R) in enumerate(pairs(seq, 1)):
        if n % 8 == 0:
            pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25)
            m = [0, 0] if pts is None else [np.isfinite(match(L, img, pts, ro)[:, 0]).sum() for img in (R, same_points(L, R, pts, ro))]
            rows.append((t, R.mean() / L.mean(), *m, L.mean() / prev if prev else 1.0))
        prev = L.mean()
    return rows


def front(seq, fix=True, n_max=None):
    lib = sys.argv[1] == "library"
    f = CACHE / f"fe_{'libtime' if lib else 'same'}_{seq}.pkl"
    if fix and f.exists():
        return pickle.loads(f.read_bytes())
    fe = frontend(seq)

    def frames():
        for n, (t, L, R) in enumerate(pairs(seq, 1)):
            if n_max and n >= n_max:
                return
            pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25) if fix and not lib and n % 2 == 0 else None
            yield t, L, R if pts is None else same_points(L, R, pts, fe["ro"])
    out = fe | {"tracks": vio.klt_tracks(frames(), fe["ro"], equal_exposure=not (fix and lib))}
    if fix:
        f.write_bytes(pickle.dumps(out))
    return out


def front_time(seq):
    """The library's front end with every Lucas-Kanade call, in time and across, on images of equal brightness."""
    f = CACHE / f"fe_time_{seq}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    lk0, box = cv2.calcOpticalFlowPyrLK, lambda I, p: cv2.remap(cv2.blur(I, (21, 21)), p.astype(np.float32)[None], None, cv2.INTER_LINEAR)[0]

    def lk(I, J, pts, guess, **kw):
        J1 = match_brightness(I, J)
        q, ok, _ = lk0(I, J1, pts, None, **kw)
        b, okb, _ = lk0(J1, I, q, None, **kw)
        ok = (ok[:, 0] == 1) & (okb[:, 0] == 1) & (np.linalg.norm((b - pts)[:, 0], axis=1) < 1)
        if ok.sum() >= 8:
            i, j = I.astype(np.float32), J.astype(np.float32)
            mi, mj = box(i, pts[ok, 0]), box(j, q[ok, 0])
            g = np.median(np.sqrt(np.maximum(box(i * i, pts[ok, 0]) - mi**2, 1e-3) / np.maximum(box(j * j, q[ok, 0]) - mj**2, 1e-3)))
            J1 = np.clip(j * g + np.median(mi - g * mj) + 0.5, 0, 255).astype(np.uint8)
        return lk0(I, J1, pts, guess, **kw)
    cv2.calcOpticalFlowPyrLK = lk
    try:
        out = frontend(seq) | {"tracks": vio.klt_tracks(pairs(seq, 1), frontend(seq)["ro"])}
    finally:
        cv2.calcOpticalFlowPyrLK = lk0
    f.write_bytes(pickle.dumps(out))
    return out


def cause_job(q):
    seq, time_too, a = q                                          # time_too: False, True, or "libtime", the final library version
    fe, imu = front_time(seq) if time_too is True else pickle.loads((CACHE / f"fe_{time_too or 'lib'}_{seq}.pkl").read_bytes()), datasets.euroc_imu(seq)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    ts, xs, Ps, f = fly(fe["tracks"], cam, init(fe, imu), np.diag(SIG_EU**2), imu, a)
    r = score(seq, ts, xs, Ps)
    return dict(time_too=time_too, a=float(a), ll=float(f.ll), ate=r["ate_se3"], nees=r["nees_se3"], band=list(np.round(cs.band(r["n_samp"], 3), 2)))


def retrack(q):
    """One tracking run on images with noise of 1 grey level, then the filter. how: none, stereo, time."""
    seq, how, seed = q
    cv2.setNumThreads(1)
    rng, fe, imu = np.random.default_rng(seed), frontend(seq), datasets.euroc_imu(seq)

    def frames():
        for n, (t, *I) in enumerate(pairs(seq, 1)):
            L, R = (np.clip(np.round(i + rng.normal(0, 1, i.shape)), 0, 255).astype(np.uint8) for i in I)
            if how == "stereo" and n % 2 == 0:
                pts = cv2.goodFeaturesToTrack(L, 150, 0.01, 25)
                R = R if pts is None else vio.match_exposure(L, R, pts)
            yield t, L, R
    tr = vio.klt_tracks(frames(), fe["ro"], equal_exposure=how != "time")
    fe, cam = fe | {"tracks": tr}, vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    ts, xs, Ps, _ = fly(tr, cam, init(fe, imu), np.diag(SIG_EU**2), imu, 13.237)
    r = score(seq, ts, xs, Ps)
    life = np.unique(np.concatenate([x[1] for x in tr]), return_counts=True)[1]
    return dict(seq=seq, how=how, seed=seed, ate=r["ate_se3"], nees=r["nees_se3"], life=float(life.mean()), stereo=float(np.median([np.isfinite(x[2][:, 2]).sum() for x in tr])))


def job(q):
    seq, fix, seed = q
    fe, imu, rng = front(seq) if fix else frontend(seq), datasets.euroc_imu(seq), np.random.default_rng(seed)
    if seed:
        fe = fe | {"tracks": [(t, i, z + rng.normal(0, 0.05, z.shape)) for t, i, z in fe["tracks"]]}
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    ts, xs, Ps, _ = fly(fe["tracks"], cam, init(fe, imu), np.diag(SIG_EU**2), imu, 13.237)
    r = score(seq, ts, xs, Ps)
    return dict(seq=seq, fix=fix, seed=seed, ate=r["ate_se3"], nees=r["nees_se3"])


if __name__ == "__main__":
    mode = sys.argv[1]
    cv2.setNumThreads(1)
    with get_context("fork").Pool(6) as P:
        if mode == "synth":
            D = np.array(sum(P.map(synth, FIVE, chunksize=1), []), float)
            for g in G:
                for fix in (0, 1):
                    q = D[(D[:, 0] == g) & (D[:, 1] == fix)].sum(0)
                    print(f"g {g:.2f} {'corrected' if fix else 'as is    '} matches kept {q[3] / q[2]:.3f} of {q[2]:.0f}, within 0.1 px {q[4] / q[3]:.3f}, within 0.25 px {q[5] / q[3]:.3f}")
        if mode == "exact":
            D = np.array(sum(P.map(exact, FIVE, chunksize=1), []), float)
            for g in (1.0, 0.98, 0.95, 0.9, 0.5):
                for fix in (0, 1):
                    q = D[(D[:, 0] == 0) & (D[:, 1] == g) & (D[:, 2] == fix)].sum(0)
                    print(f"exact, g {g:.2f} {'corrected' if fix else 'as is    '} matched {q[3] / q[5]:.3f}, of these within 0.1 px {q[4] / q[3]:.3f}")
            r = D[D[:, 0] == 1]
            r = r[np.argsort(r[:, 1])]
            for q in np.array_split(r, 3):
                print(f"real, |ratio - 1| {q[0, 1]:.3f} to {q[-1, 1]:.3f}: {q[:, 4].sum() / q[:, 3].sum():.3f} of the disparities differ by more than 0.1 px")
        if mode == "same":
            D = np.array(sum(P.map(same, FIVE, chunksize=1), []), float)
            for g in (1.0, 0.98, 0.95, 0.9, 0.7, 0.5, -1):
                q = [D[(D[:, 0] == 0) & (D[:, 1] == g) & (D[:, 2] == k)].sum(0) for k in range(3)]
                print(f"exact, g {g if g > 0 else 'uneven'}: matched / within 0.1 px  " + "   ".join(f"{n} {x[4] / x[3]:.3f} / {x[5] / x[4]:.3f}" for n, x in zip(("as is", "whole image", "same points"), q)),
                      "" if g < 0 else "B3 " + ("PASS" if q[2][4] / q[2][3] >= 0.95 and q[2][5] / q[2][4] >= 0.95 else "FAIL"))
            r = D[D[:, 0] == 1]
            for lo, hi in ((0, 0.015), (0.015, 0.03), (0.03, 0.05)):
                m = (r[:, 1] >= lo) & (r[:, 1] < hi)
                print(f"real, |ratio - 1| {lo} to {hi}, {m.sum() // 2} pairs, median spread of the rows (px): " + ", ".join(
                    f"g {g}: as is {np.nanmedian(r[m & (r[:, 2] == g), 3]):.4f} ({np.isnan(r[m & (r[:, 2] == g), 3]).sum()} pairs without matches), corrected {np.nanmedian(r[m & (r[:, 2] == g), 4]):.4f}" for g in (1.0, 0.5)))
        if mode == "count":
            for s, r in zip(SEQS, P.map(count, SEQS, chunksize=1)):
                r = np.array(r)
                np.save(CACHE / f"brightness_{s}.npy", r)
                print(f"{s:16s} pairs {len(r)}, right/left: 1 % {np.quantile(r[:, 1], .01):.2f}, median {np.median(r[:, 1]):.2f}, 99 % {np.quantile(r[:, 1], .99):.2f}; "
                      f"left/left before off by over 5 %: {np.mean(np.abs(r[:, 4] - 1) > .05):.1%}")
                for lo, hi in ((0, .6), (.6, .8), (.8, .9), (.9, .95), (.95, .98), (.98, 1.02), (1.02, 1.05), (1.05, 1.1), (1.1, 9)):
                    m = (r[:, 1] >= lo) & (r[:, 1] < hi)
                    if m.any():
                        print(f"    {lo:.2f} to {hi:.2f}: {m.mean():6.1%} of pairs, median matches {np.median(r[m, 2]):.0f} -> {np.median(r[m, 3]):.0f}")
        if mode == "spread":
            D = P.map(job, [(s, False, k) for s in FIVE for k in range(1, 9)], chunksize=1)
            (CACHE / "brightness_spread.json").write_text(json.dumps(D))
            for s in FIVE:
                a, n = (np.array([d[k] for d in D if d["seq"] == s]) for k in ("ate", "nees"))
                print(f"{s:16s} ATE {np.median(a):6.1f} mm, sd {a.std(ddof=1) / a.mean():.1%}, {a.min():.1f} to {a.max():.1f}; NEES {np.median(n):.2f}, {n.min():.2f} to {n.max():.2f}")
        if mode in ("smoke", "library"):
            a, b = P.apply(front, ("V2_01_easy", False, 400))["tracks"], frontend("V2_01_easy")["tracks"][:200]
            same_ = len(a) == 200 and all(x[0] == y[0] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2], equal_nan=True) for x, y in zip(a, b))
            r, e = P.apply(job, (("V2_01_easy", False, 0),)), next(d for d in json.loads((CACHE / "equalize.json").read_text()) if d["seq"] == "V2_01_easy" and not d["eq"])
            print("tracks bit for bit:", same_, "| ATE", r["ate"], "stored", e["ate"], "| NEES", r["nees"], "stored", e["nees"])
            print("smoke", "PASS" if same_ and abs(r["ate"] - e["ate"]) < 1e-6 and abs(r["nees"] - e["nees"]) < 1e-6 else "FAIL")
        if mode in ("fly", "library"):
            P.map(front, SEQS, chunksize=1)
            V = SEQS[-1]
            with get_context("fork").Pool(12) as Q:
                D = Q.map(job, [(s, True, k) for s in SEQS for k in range(9)] + [(V, False, k) for k in range(9)], chunksize=1)
            (CACHE / f"brightness_{mode}.json").write_text(json.dumps(D))
            D += json.loads((CACHE / "brightness_spread.json").read_text())
            for s in SEQS:
                q = {(k, f): np.array([d[k] for d in D if d["seq"] == s and d["fix"] == f and d["seed"]]) for k in ("ate", "nees") for f in (False, True)}
                a0, a1, n0, n1 = (np.median(q[k]) for k in (("ate", False), ("ate", True), ("nees", False), ("nees", True)))
                one = next(d for d in D if d["seq"] == s and d["fix"] and not d["seed"])
                ok = one["ate"] < 150 and 1.5 <= one["nees"] <= 6 if s == V else a1 <= 1.2 * a0
                print(f"{'F1' if s == V else 'F2'} {'PASS' if ok else 'FAIL'} {s:16s} ATE {a0:7.1f} -> {a1:6.1f} mm ({a1 / a0 - 1:+.1%}; {q['ate', True].min():.1f} to {q['ate', True].max():.1f}), "
                      f"NEES {n0:.2f} -> {n1:.2f}; unperturbed {one['ate']:.1f} mm, {one['nees']:.2f}")
        if mode == "cause":
            V = SEQS[-1]
            fe = P.apply(front_time, (V,))
            for n, tr in (("as is", frontend(V)["tracks"]), ("stereo corrected", pickle.loads((CACHE / f"fe_lib_{V}.pkl").read_bytes())["tracks"]), ("time corrected too", fe["tracks"])):
                keep = [len(np.intersect1d(x[1], y[1])) / max(len(x[1]), 1) for x, y in zip(tr, tr[1:])]
                print(f"{n:18s} tracks a keyframe {np.median([len(x[1]) for x in tr]):.0f}, kept to the next {np.mean(keep):.3f}, worst tenth {np.quantile(keep, .1):.3f}; "
                      f"stereo {np.median([np.isfinite(x[2][:, 2]).sum() for x in tr]):.0f}")
            with get_context("fork").Pool(12) as Q:
                D = Q.map(cause_job, [(V, k, a) for k in (False, True) for a in (*GRID, 13.237)], chunksize=1)
                fit = {k: peak(GRID, np.array([d["ll"] for d in D if d["time_too"] == k and d["a"] in GRID])) for k in (False, True)}
                D += Q.map(cause_job, [(V, k, a) for k, a in fit.items() if np.isfinite(a)], chunksize=1)
            (CACHE / "brightness_cause.json").write_text(json.dumps(D))
            for k in (False, True):
                for d in sorted((d for d in D if d["time_too"] == k), key=lambda d: d["a"]):
                    print(f"{'time too' if k else 'stereo  '} a {d['a']:6.2f}{' (maximum)' if d['a'] == fit[k] else '          '} ll {d['ll']:10.1f}  ATE {d['ate']:8.1f} mm  NEES {d['nees']:8.2f}  band {d['band']}")
        if mode == "final":
            V = SEQS[-1]
            with get_context("fork").Pool(9) as Q:
                D = Q.map(cause_job, [(V, "libtime", a) for a in (*GRID, 13.237)], chunksize=1)
                a = peak(GRID, np.array([d["ll"] for d in D if d["a"] in GRID]))
                if np.isfinite(a):                                # NaN: the maximum lies at the edge of the grid, no value is found
                    D += [Q.apply(cause_job, ((V, "libtime", a),)) | {"found": True}]
            (CACHE / "brightness_final.json").write_text(json.dumps(D))
            for d in sorted(D, key=lambda d: d["a"]):
                print(f"a {d['a']:6.2f}{' (maximum)' if 'found' in d else '          '} ll {d['ll']:10.1f}  ATE {d['ate']:8.1f} mm  NEES {d['nees']:8.2f}  band {d['band']}")
        if mode == "retrack":
            s = sys.argv[2] if len(sys.argv) > 2 else "MH_01_easy"
            with get_context("fork").Pool(18) as Q:
                D = Q.map(retrack, [(s, h, k) for k in range(6) for h in ("none", "stereo", "time")], chunksize=1)
            (CACHE / f"brightness_retrack_{s}.json").write_text(json.dumps(D))
            for h in ("none", "stereo", "time"):
                d = [x for x in D if x["how"] == h]
                a = np.array([x["ate"] for x in d])
                print(f"{s} {h:7s} ATE median {np.median(a):6.1f} mm, sd {a.std(ddof=1) / a.mean():.1%}, runs {a}; NEES {np.median([x['nees'] for x in d]):.2f}; "
                      f"keyframes a track {np.mean([x['life'] for x in d]):.2f}, stereo {np.median([x['stereo'] for x in d]):.0f}")
