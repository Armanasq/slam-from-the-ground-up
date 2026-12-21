"""Chapter 16, F1r2 answerability (2026-12-21, after the owner's direction to test relocalisation at real revisits).
Written before its first run. Nothing here reads a held-out sequence's images; on 05, 06 and 07 only poses.txt.

1. Working range of slamkit's relocaliser, measured on KITTI 00 (the development sequence, already used by F1/F1r):
   - geometric verification and PnP (KeyframeSLAM._verify, unchanged): a map from the system itself (loops, culling
     and relocalisation off) on frames j-12..j+12, the candidate keyframe c the one made nearest frame j; query frames
     i of a later pass (i >= j + 100, within 30 m of j) and of the same pass (j +- 20..40, for larger view changes).
     Success: _verify returns a pose (>= 50 inliers) whose error relative to keyframe c, against the ground truth's,
     is below 1 m and 3 deg. (First smoke: the error was taken relative to the map's first frame and so included
     the map's own drift from a cold start, 0.41 m over 10 m at j = 20, while PnP agreed with the map's pose of the
     same frame to 3 mm; K3 failed on that. Fixed to relative to c, as F1r2 scores; the thresholds are unchanged.)
     Post hoc (first full run, 2026-12-21): every failure within 10 m was a verified pose 1.00 to 1.15 m from the
     ground truth, all on later-pass queries, none on same-pass ones. Chapter 25 measured KITTI 00's ground truth
     against LiDAR ICP at these revisits: median 0.71 m, max 2.25 m and 1.68 deg (results.json loop_err_*); so the
     1 m criterion sits below the reference's own error (rule 2). d* stays as registered (it only places the gaps);
     the d* with chapter 25's max as tolerance is reported as d_star_posthoc and not used.
     d* is the largest distance-bin edge up to which every bin (view change <= 10 deg) succeeds in >= 80 % of at
     least 5 queries; yaw* the same over view-change bins for queries within d* / 2.
   - place recognition (the bag of words of relocalise, euroc vocabulary as in validate.py): a database of every 3rd
     frame up to i - 100 (keyframes are ~3.7 frames apart on KITTI 00), query frames i every 5th with an earlier
     frame within d* and yaw*. Hit: one of the 3 best-scoring frames lies within d* and yaw* of i. Reported, used
     for the minimum detectable effect, not to set d* (the oracle control of F1r2 separates the two).
2. Gap length L (premise of F1r2: a gap must lose tracking). Step is given each frame's index (commit 9e3ad17), so
   the prediction spans the gap. L is the shortest of 15, 30, 45 frames that loses tracking (reloc off) at >= 80 %
   of 10 KITTI 00 places (F1's and F1r's six gaps and four straights, the least rotation, >= 300 frames apart).
3. N, the minimum frames between a revisit and the earlier pass: the frames 30 keyframes (the tracker's local map)
   span in this probe's maps, plus L, so the earlier pass is outside the tracker's reach after the gap.
4. Revisits from ground-truth poses: frames i with an earlier frame j <= i - N within d* and yaw*; stretches of
   consecutive such frames; one gap per stretch, ending at its first frame (gap a..a+L-1, first frame after it a+L).
   Answerability: with n gaps all relocalised, the 95 % upper bound on the failure rate is 1 - 0.05^(1/n); F1r asked
   for 5 gaps (bound 45 %). Fewer than 5 qualifying revisits over 05, 06, 07: the question is not answerable; stop.
Smoke (--smoke): 3 anchors, 1 gap place, L 15 only. Pass criterion, known answers: KITTI 00's (4 m, 100 frames)
stretches equal chapter 16's results.json (1562 to 1640, 2434 to 2469, 3276 to 3850, 4440 to 4540); frame 3560 has
earlier frames within 10 m and 20 deg (ledger: 592 to 614); a query of the map's own frame j verifies with error
< 0.1 m and 0.5 deg (first full run: the query was frame j, not keyframe c's own
image, so it included the map's error from c to j, 0.08 to 0.20 m; fixed to c's image against c's map pose, test
k3_full in the ledger); a query >= 300 m from every map frame does not verify within 1 m. No warnings.
Run: python chapters/16-keyframe-slam/revisits.py [--smoke]   Writes data/revisits.json (smoke/data with --smoke).
"""
import json
import multiprocessing as mp
import os
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)                                            # 16 workers on a shared machine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slamkit import place, system, vo
from slamkit import camera as cam
from slamkit.pose import inv_T, rotation_angle

SMOKE = "--smoke" in sys.argv
HERE = Path(__file__).resolve().parent
EXTRA = Path(os.environ["SLAM_EXTRA"])
OUT = HERE / ("smoke" if SMOKE else ".") / "data"
OUT.mkdir(parents=True, exist_ok=True)


def seq_dir(s):
    return Path(os.environ["SLAM_KITTI"]) / s if s == "00" else EXTRA / "kitti" / s


def poses(s):
    P = np.loadtxt(seq_dir(s) / "poses.txt")
    T = np.tile(np.eye(4), (len(P), 1, 1))
    T[:, :3, :] = P.reshape(-1, 3, 4)
    return T


def calib(s):
    P = {l.split(":")[0]: np.array(l.split(":")[1].split(), float).reshape(3, 4)
         for l in (seq_dir(s) / "calib.txt").read_text().splitlines() if ":" in l}
    f, b = cam.stereo_from_P(P["P0"], P["P1"])
    return P["P0"][:, :3], b


def image(s, i):
    d = seq_dir(s)
    return (cv2.imread(str(d / "image_0" / f"{i:06d}.png"), 0), cv2.imread(str(d / "image_1" / f"{i:06d}.png"), 0))


def vocabulary():
    """validate.py's cached euroc vocabulary (used on KITTI), loaded the same way."""
    z = np.load(EXTRA / "ch16_cache" / "voc_euroc.npz", allow_pickle=True)
    v = place.Vocabulary.__new__(place.Vocabulary)
    v.k, v.L, v.centres, v.word, v.idf = 10, 4, z["centres"], z["word"], z["idf"]
    v.children = [np.array(c[1:], int) for c in z["children"]]
    v.W = len(v.idf)
    return v


def ang(Ta, Tb):
    return float(np.degrees(rotation_angle(Ta[:3, :3].T @ Tb[:3, :3])))


def revisits(T, d, a, N):
    """has[i]: some j <= i - N within d m and a deg of view of frame i; also the earliest such frame per stretch."""
    x, n = T[:, :3, 3], len(T)
    has = np.zeros(n, bool)
    for i in range(N, n):
        J = np.flatnonzero(np.linalg.norm(x[:i - N + 1] - x[i], axis=1) <= d)
        if len(J) and min(ang(T[j], T[i]) for j in J) <= a:
            has[i] = True
    idx = np.flatnonzero(has)
    return [s for s in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(s)]


TG00 = poses("00")
K00, B00 = calib("00")
CFG = system.Settings(loops=False, cull=False, reloc=False)


def build_map(j, half=12):
    s = system.KeyframeSLAM(K00, B00, VOC, CFG)
    for i in range(j - half, j + half + 1):
        s.step(*image("00", i), k=i)
    kf = np.array(s.kf_frame) + j - half                           # KITTI frame of each keyframe
    return s, kf


def probe_anchor(args):
    j, queries = args
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        s, kf = build_map(j)
        c = int(np.argmin(np.abs(kf - j)))
        Tc, Gc = s.kf_pose_wc(c), TG00[kf[c]]                        # errors relative to keyframe c (smoke K3 cause)
        rows = []
        for i, kind in queries:
            i = int(kf[c]) if i < 0 else i
            pts, desc, oc = vo.orb_features(image("00", i)[0], 2000)
            ks = [q for q in range(max(0, c - 2), min(len(kf), c + 3))]
            _, _, D = s._kf_points(ks)
            n_match = len(vo.match(D, desc, None, max_dist=50, ratio=0.8)[0])
            r = s._verify([c], pts, desc, oc)
            et, ea = np.inf, np.inf
            if r is not None:
                E = inv_T(inv_T(Gc) @ TG00[i]) @ (inv_T(Tc) @ inv_T(r[0]))
                et, ea = float(np.linalg.norm(E[:3, 3])), float(np.degrees(rotation_angle(E[:3, :3])))
            if kind == "self" and r is not None:                    # against the map's own pose of c, not the ground truth
                E = Tc @ r[0]
                et, ea = float(np.linalg.norm(E[:3, 3])), float(np.degrees(rotation_angle(E[:3, :3])))
            rows.append(dict(j=j, c_frame=int(kf[c]), i=int(i), kind=kind,
                             d=float(np.linalg.norm(TG00[i, :3, 3] - TG00[kf[c], :3, 3])), a=ang(TG00[kf[c]], TG00[i]),
                             n_match=n_match, inl=0 if r is None else r[1], et=et, ea=ea))
    return rows, sorted({str(x.message) for x in w})


def gap_probe(args):
    """Tracker with relocalisation off on frames a-60..a+L, frames a..a+L-1 dropped, given each frame's index."""
    a, L = args
    s = system.KeyframeSLAM(K00, B00, VOC, CFG)
    for i in [i for i in range(a - 60, a + L + 1) if not a <= i < a + L]:
        s.step(*image("00", i), k=i)
    return dict(a=a, L=L, lost=bool(s.st["lost"][-1]), inl=int(s.st["inliers"][-1]))


def bow_db(i):
    return place.bow(VOC.transform(vo.orb_features(image("00", i)[0], 2000)[1]), VOC.idf).astype(np.float32)


def bins(rows, key, edges, sel):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        r = [x for x in rows if sel(x) and lo <= x[key] < hi]
        ok = [x["inl"] >= 50 and x["et"] < 1.0 and x["ea"] < 3.0 for x in r]
        out.append(dict(lo=lo, hi=hi, n=len(r), rate=float(np.mean(ok)) if r else None))
    return out


def edge_of(b):
    e = 0.0
    for x in b:
        if x["n"] < 5 or x["rate"] < 0.8:
            break
        e = x["hi"]
    return e


if __name__ == "__main__":
    VOC = vocabulary()
    R, checks = {}, []
    chk = lambda name, ok, det: (checks.append(dict(name=name, ok=bool(ok), detail=det)),
                                 print(f"{'PASS' if ok else 'FAIL'}  {name}: {det}", flush=True))
    x00 = TG00[:, :3, 3]
    # known answers on KITTI 00
    idx = np.flatnonzero([i >= 100 and np.linalg.norm(x00[:i - 99] - x00[i], axis=1).min() <= 4.0 for i in range(len(x00))])
    st4 = [f"{s[0]} to {s[-1]}" for s in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)]
    pub = json.loads((HERE / "results.json").read_text())["values"]["stretches"]
    chk("K1 KITTI 00 revisit stretches (4 m, 100 frames) equal results.json", ", ".join(st4) == pub, f"{st4} vs {pub}")
    J = [j for j in range(3560 - 99) if np.linalg.norm(x00[j] - x00[3560]) <= 10 and ang(TG00[j], TG00[3560]) <= 20]
    chk("K2 frame 3560 has earlier frames within 10 m and 20 deg (ledger: 592 to 614)", J and J[0] == 592 and J[-1] == 614,
        f"{J[0] if J else None} to {J[-1] if J else None}")

    # 1. verification / PnP range
    later = [j for j in range(20, len(x00) - 120, 10)
             if np.any(np.linalg.norm(x00[j + 100:] - x00[j], axis=1) <= 30)]
    if SMOKE:
        later = later[::max(1, len(later) // 3)][:3]
    jobs = []
    for j in later:
        L_ = np.flatnonzero(np.linalg.norm(x00[j + 100:] - x00[j], axis=1) <= 30) + j + 100
        L_ = L_[np.argsort(np.linalg.norm(x00[L_] - x00[j], axis=1))]
        q = [(int(i), "later") for i in L_[np.unique(np.linspace(0, len(L_) - 1, 10).astype(int))]]
        q += [(j + m, "same") for m in (-40, -30, -20, 20, 30, 40) if 0 <= j + m < len(x00)]
        far = int(np.argmax(np.linalg.norm(x00 - x00[j], axis=1)))
        q += [(-1, "self"), (far, "far")]                           # -1: keyframe c's own frame
        jobs.append((j, q))
    with mp.get_context("fork").Pool(16) as pool:
        res = pool.map(probe_anchor, jobs)
        rows = [r for rr, _ in res for r in rr]
        warn = sorted({w for _, ww in res for w in ww})
        self_ = [r for r in rows if r["kind"] == "self"]
        far_ = [r for r in rows if r["kind"] == "far"]
        chk("K3 a map's own frame verifies (error < 0.1 m, 0.5 deg)",
            all(r["inl"] >= 50 and r["et"] < 0.1 and r["ea"] < 0.5 for r in self_),
            f"worst {max(r['et'] for r in self_):.3f} m {max(r['ea'] for r in self_):.3f} deg, "
            f"min inliers {min(r['inl'] for r in self_)} over {len(self_)}")
        chk("K4 the farthest frame does not verify within 1 m", all(not r["et"] < 1.0 for r in far_),
            f"{sum(r['inl'] >= 50 for r in far_)} of {len(far_)} returned a pose; min distance "
            f"{min(r['d'] for r in far_):.0f} m")
        probe = [r for r in rows if r["kind"] in ("later", "same")]
        bd = bins(probe, "d", [0, 2.5, 5, 7.5, 10, 15, 20, 30], lambda x: x["a"] <= 10)
        dstar = edge_of(bd)
        ba_ = bins(probe, "a", [0, 5, 10, 20, 30, 45, 90], lambda x: x["d"] <= max(dstar, 2.5) / 2)
        astar = edge_of(ba_)
        ch25 = json.loads((HERE.parent / "25-lidar-2d" / "results.json").read_text())["values"]
        tol = float(ch25["loop_err_max_cm"]) / 100, float(ch25["loop_err_max_deg"])
        ok_ph = lambda x: x["inl"] >= 50 and x["et"] < 1.0 + tol[0] and x["ea"] < 3.0 + tol[1]
        bd_ph = [dict(b, rate=float(np.mean([ok_ph(x) for x in probe if x["a"] <= 10 and b["lo"] <= x["d"] < b["hi"]]))
                      if b["n"] else None) for b in bd]
        R.update(probe_rows=probe, bins_d=bd, bins_a=ba_, d_star=dstar, a_star=astar, bins_d_posthoc=bd_ph,
                 d_star_posthoc=edge_of(bd_ph), gt_tol=tol)
        print("post hoc d bins (tolerance + chapter 25's ground-truth error)",
              [(b["hi"], b["n"], None if b["rate"] is None else round(b["rate"], 2)) for b in bd_ph], flush=True)
        print("d bins", [(b["hi"], b["n"], None if b["rate"] is None else round(b["rate"], 2)) for b in bd])
        print("angle bins", [(b["hi"], b["n"], None if b["rate"] is None else round(b["rate"], 2)) for b in ba_])
        print(f"d* = {dstar} m, yaw* = {astar} deg", flush=True)

        # place recognition hit rate inside (d*, yaw*)
        db = list(range(0, len(x00), 3))
        Q = [i for i in range(100, len(x00), 5)
             if any(np.linalg.norm(x00[j] - x00[i]) <= dstar and ang(TG00[j], TG00[i]) <= astar for j in db if j <= i - 100)]
        if SMOKE:
            Q = Q[::max(1, len(Q) // 10)][:10]
            db = sorted({j for i in Q for j in range(max(0, i - 400), i - 99, 3)} | set(range(0, len(x00), 30)))
        V = np.array(pool.map(bow_db, db))
        VQ = np.array(pool.map(bow_db, Q))
    db = np.array(db)
    hits = []
    for i, vq in zip(Q, VQ):
        m = db <= i - 100
        cand = db[m][np.argsort(-np.minimum(V[m], vq).sum(1))[:3]]
        hits.append(any(np.linalg.norm(x00[c] - x00[i]) <= dstar and ang(TG00[c], TG00[i]) <= astar for c in cand))
    R["pr_hit"], R["pr_n"] = float(np.mean(hits)) if hits else None, len(hits)
    print(f"place recognition: top-3 within (d*, yaw*) for {np.sum(hits)} of {len(hits)} queries", flush=True)

    # 2. gap length
    rot = np.array([ang(TG00[a - 1], TG00[a + 15]) for a in range(300, len(x00) - 50)])
    straight = []
    for k in np.argsort(rot):
        a = 300 + int(k)
        if all(abs(a - g) >= 300 for g in straight + [579, 946, 2115, 2981, 3959, 3545]):
            straight.append(a)
        if len(straight) == 4:
            break
    places = [3545, 579, 946, 2115, 2981, 3959] + straight
    Ls = [15] if SMOKE else [15, 30, 45]
    places = places[:1] if SMOKE else places
    with mp.get_context("fork").Pool(16) as pool:
        gp = pool.map(gap_probe, [(a, L) for L in Ls for a in places])
    R["gap_probe"] = gp
    Lsel = next((L for L in Ls if np.mean([g["lost"] for g in gp if g["L"] == L]) >= 0.8), None)
    for L in Ls:
        print(f"L {L}: lost at {sum(g['lost'] for g in gp if g['L'] == L)} of {len(places)} places "
              f"{[(g['a'], g['lost'], g['inl']) for g in gp if g['L'] == L]}", flush=True)
    R["L"] = Lsel

    # 3. N
    span = len(x00) / json.loads((HERE / "results.json").read_text())["values"]["k_full_kf"]   # frames per keyframe, full run
    N = int(np.ceil(30 * span)) + (Lsel or 15)
    R["frames_per_kf"], R["N"] = span, N
    print(f"N = 30 x {span:.2f} + L = {N}", flush=True)

    # 4. revisits on the held-out sequences, poses only
    R["seq"] = {}
    total = 0
    for s in ("05", "06", "07"):
        T = poses(s)
        st = revisits(T, dstar, astar, N) if dstar > 0 else []
        gaps = [int(x[0]) - (Lsel or 15) for x in st]
        info = []
        for x, a in zip(st, gaps):
            i = int(x[0])
            Jm = [j for j in range(i - N + 1) if np.linalg.norm(T[j, :3, 3] - T[i, :3, 3]) <= dstar
                  and ang(T[j], T[i]) <= astar]
            info.append(dict(stretch=[int(x[0]), int(x[-1])], gap=[a, i - 1], first_after=i, earlier=[Jm[0], Jm[-1]],
                             n_earlier=len(Jm), ok=bool(Jm) and Jm[-1] < a - 1))
        R["seq"][s] = dict(n_frames=len(T), revisits=info)
        total += sum(r["ok"] for r in info)
        print(s, len(T), [(r["stretch"], r["gap"], r["earlier"], r["ok"]) for r in info], flush=True)
    R["n_qualifying"] = total
    R["fail_rate_ub95"] = 1 - 0.05 ** (1 / total) if total else 1.0
    chk("W1 no warnings", not warn, f"{warn[:3]}")
    R["checks"] = checks
    (OUT / "revisits.json").write_text(json.dumps(R, indent=1, default=float))
    print(f"qualifying revisits {total}; 95 % upper bound on the failure rate if all pass "
          f"{R['fail_rate_ub95']:.2f}; answerable (>= 5): {total >= 5}")
    print(("SMOKE " if SMOKE else "") + ("PASS" if all(c["ok"] for c in checks) else "FAIL"))
