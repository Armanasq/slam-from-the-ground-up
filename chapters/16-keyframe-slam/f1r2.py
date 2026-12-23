"""Chapter 16, F1r2 (registered 2026-12-21 after the owner's direction: "Investigate 16 F1r using data containing
actual revisits. Verify dataset suitability before designing or executing the replacement experiment."). This is the
registered design, after the review of 2026-12-21 and before any full run; its history (two 07 smokes
and two amendments) is in ledger.md. F1 (retired 2026-12-20) and F1r (failed) stand in results.json.

Data judged: KITTI 05 and 06, sha256-pinned by tools/fetch_data.py. Their revisit frames' images have not been read.
KITTI 07 is the derivation and smoke sequence only: the scoring of an earlier version was changed after seeing its
smoke, so 07 cannot judge F1r2.
Design inputs, measured: d* = 2.5 m and yaw* = 10 deg (revisits.py, relocaliser range on KITTI 00); L from gapL.py
(data/gapL.json: the smallest gap after which, at every non-revisit place of 05 and 06, tracking is lost and no
pre-gap keyframe shares the 50 matches verification needs with the next frame, so a pass can only come from the
earlier pass); N = 30 keyframes (3.65 frames each on KITTI 00) + L.
Test frames: in every revisit stretch (frames with an earlier frame within d* and yaw*, at least N frames back; poses
only), its first frame and then every L + 60 frames (60 frames of tracking rebuild the local map, as in gapL.py);
for test frame t the gap is t-L..t-1. Known-fail gap, one per sequence: the frame, at least N + 100 frames in and
300 frames from every test gap, whose nearest earlier frame is farthest away, ties to the largest rotation.
Every run gives step() the KITTI frame index (4b2fcb0) and asserts v_gap = L + 1 after each gap.
Runs, per sequence, frames 0 to the last gap + L + 60: nogap (every frame), gaps (S(), the gaps dropped), noreloc
(the same without relocalisation), oracle (relocalisation given only c*, the earlier keyframe nearest t in the
ground truth: a perfect place match). Threads: OMP, OpenBLAS and MKL at 1.
Statistic, per test frame t, online right after t: the error of t's pose relative to c* against the ground truth
(m, deg). Bound: the 95th percentile over nogap frames at least 2 L from every gap of the same error relative to the
latest keyframe at least d* behind (the tracker's own floor, every frame present), plus the ground truth's own error
between passes (chapter 25, KITTI 00: 2.25 m, 1.68 deg; assumed for 05 and 06, a stated residual risk).
Premise: at least 3 test gaps lost in noreloc (by construction all should be). Pass: every test gap lost in noreloc
is relocalised at t in gaps within the bound. Controls in the same run: known-pass, the oracle run passes at those
gaps; known-fail, no known-fail gap relocalised within the bound of its error across the gap; noreloc exceeds the
bound at every lost test gap. Design checks: S1 every c* within d* of t, S2 every known-fail gap > 3 d* from any
earlier frame, S3 finite, S4 the shadow call leaves the state unchanged (asserted), W1 no warnings.
Answerability: 8 test frames in 4 stretches (05: 1311, 1401, 1491, 2432, 2581; 06: 833, 923, 1013). If all pass, the
95 % upper bound on the failure rate is 31 % with 8 independent trials and 53 % if only the 4 stretches count: it
can tell "relocalises at a revisit" from "does not", not estimate a rate. No comparison with F1r's 0 of 4, which ran
the pre-4b2fcb0 prediction.
Mechanism (shadow, gaps run, at each t before step, reads the map only): c*'s bag-of-words rank among all keyframes
(as relocalise() queries), the 3 candidates, for c* +- 2 the alive and total points, descriptor matches, RANSAC and
refined inliers; what relocalise() and the oracle would return. One-factor reading: oracle within and relocalise()
not, c* outside the 3 = place recognition missed; matches < 50 = verification (matching) rejected; matches >= 50 and
RANSAC None or refined < 50 = PnP failed; alive < total with the oracle failing = culled points (then a cull=False
rerun of that gap).
Smoke (--smoke): 07, its first test gap and its known-fail gap, all four runs. Pass: B (frame indices change nothing
without a gap, 07 frames 0..99, to 1e-12 m), S1 to S4, W1. F1r2 (smoke) is reported, not a pass criterion.
Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python chapters/16-keyframe-slam/f1r2.py [--smoke]
Writes data/f1r2.json (smoke/data with --smoke).
"""
import json
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revisits as rv                                           # noqa: E402  (loaders only; its main does not run)
from slamkit import system, vo                                  # noqa: E402
from slamkit.pose import inv_T, rotation_angle                  # noqa: E402

SMOKE = rv.SMOKE
RV = json.loads((rv.HERE / "data" / "revisits.json").read_text())
L = json.loads((rv.HERE / "data" / "gapL.json").read_text())["L_star"]         # measured on 05 and 06 (gapL.py)
DSTAR, ASTAR, N = RV["d_star"], RV["a_star"], int(np.ceil(30 * RV["frames_per_kf"])) + L
S = system.Settings
SEQS = ("07",) if SMOKE else ("05", "06")                     # 07: derivation and smoke only


def err(Ta_wc, Tb_wc, Ga, Gb):
    """Error (m, deg) of the estimated relative pose a->b against the ground truth's."""
    E = inv_T(inv_T(Ga) @ Gb) @ (inv_T(Ta_wc) @ Tb_wc)
    return [float(np.linalg.norm(E[:3, 3])), float(np.degrees(rotation_angle(E[:3, :3])))]


def nearest_earlier(T, i, upto):
    d = np.linalg.norm(T[:upto, :3, 3] - T[i, :3, 3], axis=1)
    return int(np.argmin(d)), float(d.min())


def plan(s):
    T = rv.poses(s)
    tests = [t for x in rv.revisits(T, DSTAR, ASTAR, N) for t in range(int(x[0]), int(x[-1]) + 1, L + 60)]
    gaps = [t - L for t in (tests[:1] if SMOKE else tests)]
    cand = [b for b in range(N + 100, len(T) - 60) if all(abs(b - L - g) >= 300 for g in gaps)]
    score = [(nearest_earlier(T, b, max(1, b - 100))[1], rv.ang(T[b - L - 1], T[b])) for b in cand]
    kf_b = cand[int(np.lexsort((np.array(score)[:, 1], np.array(score)[:, 0]))[-1])]
    return T, gaps, kf_b - L


class Probe(system.KeyframeSLAM):
    """KeyframeSLAM with relocalise() recorded (and, for the oracle, given c* as its only candidate)."""

    def __init__(self, *a, frames=None, T=None, oracle=False, **kw):
        super().__init__(*a, **kw)
        self.frames, self.TG, self.oracle, self.diag, self.cstar = frames, T, oracle, {}, None

    def kff(self):
        """KITTI frame of each keyframe."""
        return np.array(self.frames)[np.array(self.kf_frame, int)]

    def _c_diag(self, pts, desc, oc):
        """_verify's steps on c* alone (c* +- 2), and c*'s rank in the bag-of-words query; reads the map only."""
        kf, c = self.kff(), self.cstar
        s = self._scores(self._bow(desc), len(self.kfT))
        s[~self.active()] = -1
        order = np.argsort(-s)
        ks = [j for j in range(max(0, c - 2), min(len(self.kfT), c + 3)) if not self.culled[j]]
        rows = np.flatnonzero(np.isin(self.ob.kf[:self.ob.n], ks) & self.ob.good[:self.ob.n])
        p_all = np.unique(self.ob.pt[rows])
        p, X, D = self._kf_points(ks)
        a, kk = vo.match(D, desc, None, max_dist=50, ratio=0.8)
        T, inl = vo.pnp_ransac(X[a], pts[kk], self.K) if len(a) >= self.cfg.min_inliers else (None, None)
        good = None
        if T is not None:
            sig = 1.2 ** oc
            T, _ = vo.refine_pose(T, X[a[inl]], pts[kk[inl]], self.K, sig[kk[inl]])
            _, e = vo.refine_pose(T, X[a], pts[kk], self.K, sig[kk], iters=0)
            good = int((e < 2.0).sum())
        return dict(frame=int(self.frames[self.i]), cstar=int(c), cstar_frame=int(kf[c]),
                    bow_rank=int(np.flatnonzero(order == c)[0]), cands=[int(kf[x]) for x in order[:self.cfg.n_cand]],
                    alive=len(p), total=len(p_all), matches=int(len(a)), ransac=None if T is None else int(inl.sum()),
                    refined=good)

    def relocalise(self, pts, desc, oc):
        i = self.frames[self.i]
        out = self._c_diag(pts, desc, oc) if self.cstar is not None else {}
        r = self._verify([self.cstar], pts, desc, oc) if self.oracle and self.cstar is not None else \
            super().relocalise(pts, desc, oc)
        out.update(result=None if r is None else dict(cand_frame=int(self.kff()[r[2]]), inliers=r[1]))
        self.diag[int(i)] = out
        return r

    def shadow(self, pts, desc, oc):
        """Amended after the smoke: at a+L, before step, what relocalise and the oracle would return whether or not
        tracking is lost. Reads the map only (the gaps run must equal noreloc wherever neither relocalises)."""
        out = self._c_diag(pts, desc, oc) if self.cstar is not None else {}
        r = system.KeyframeSLAM.relocalise(self, pts, desc, oc)
        o = self._verify([self.cstar], pts, desc, oc) if self.cstar is not None else None
        kf, i = self.kff(), self.frames[self.i]                 # second amendment: the earlier pass among the 3
        sc = self._scores(self._bow(desc), len(self.kfT))
        sc[~self.active()] = -1
        e = self._verify([c for c in np.argsort(-sc)[:self.cfg.n_cand] if kf[c] <= i - N], pts, desc, oc)
        return out, r, o, e


def run_job(job):
    s, name, gaps, cfg, oracle = job
    T = rv.poses(s)
    K, b = rv.calib(s)
    end = min(max(gaps) + L + 60, len(T) - 1)                    # smoke: 07 ends at frame 1100
    drop = set() if name == "nogap" else {g + d for g in gaps for d in range(L)}
    frames = [i for i in range(end + 1) if i not in drop]
    sl = Probe(K, b, rv.vocabulary(), cfg, frames=frames, T=T, oracle=oracle)
    firsts = {g + L for g in gaps}
    online, kfon, rec, shadow = {}, {}, {}, {}
    t0 = time.time()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for i in frames:
            if i in firsts:                                     # the oracle's c*: earlier keyframe nearest frame i
                kf = sl.kff()
                early = np.flatnonzero((kf <= i - N) & sl.active()[:len(kf)])
                sl.cstar = int(early[np.argmin(np.linalg.norm(T[kf[early], :3, 3] - T[i, :3, 3], axis=1))]) if len(early) else None
            im = rv.image(s, i)
            if i in firsts and name == "gaps":
                fp = lambda: (sl.T_cw.tobytes(), np.array(sl.kfT).tobytes(), sl.M.X.tobytes(), sl.M.D.tobytes(),
                              sl.alive.tobytes(), sl.ob.n, sl.i, sl.k_last)
                f0 = fp()
                d, r_b, r_o, r_e = sl.shadow(*vo.orb_features(im[0], sl.cfg.n))
                assert fp() == f0, "shadow changed the system's state"   # S4, at every shadow call
                for key, r_ in (("bow", r_b), ("orc", r_o), ("early", r_e)):
                    if r_ is None:
                        d[key] = None
                        continue
                    cf = int(sl.kff()[r_[2]])                  # error relative to the keyframe it verified against
                    d[key] = dict(cand_frame=cf, inliers=r_[1], earlier=cf <= i - N,
                                  e=err(sl.kf_pose_wc(r_[2]), inv_T(r_[0]), T[cf], T[i]))
                shadow[i] = d
            sl.step(*im, k=i)
            if i in firsts and drop:
                assert sl.v_gap == L + 1, (sl.v_gap, L)        # the 4b2fcb0 gap path was taken
            online[i] = inv_T(sl.T_cw)
            # pose of a reference keyframe at time i, for the floor (latest keyframe >= d* behind) and for c*
            kf = sl.kff()
            dist = np.linalg.norm(T[kf, :3, 3] - T[i, :3, 3], axis=1)
            back = np.flatnonzero((kf < i) & (dist >= DSTAR))
            if len(back):
                k_ = int(back[-1])
                kfon[i] = (int(kf[k_]), sl.kf_pose_wc(k_))
            if i in firsts and sl.cstar is not None:
                rec[i] = (int(kf[sl.cstar]), sl.kf_pose_wc(sl.cstar))
            sl.cstar = None if i in firsts else sl.cstar
    st = sl.st
    ix = {f: r for r, f in enumerate(frames)}
    out = dict(seq=s, name=name, sec=time.time() - t0, warnings=sorted({str(x.message) for x in w}),
               loops=[(frames[c["frame"]], frames[c["frame_l"]]) for c in getattr(sl, "closures", [])], diag=sl.diag,
               shadow=shadow, gaps={})
    for g in gaps:
        f = g + L
        r = ix[f]
        e_gap = err(online[g - 1], online[f], T[g - 1], T[f])
        e_c = err(rec[f][1], online[f], T[rec[f][0]], T[f]) if f in rec else None
        out["gaps"][g] = dict(lost=bool(st["lost"][r]), reloc=bool(st["reloc"][r]), inl=int(st["inliers"][r]),
                              e_gap=e_gap, e_c=e_c, c_frame=rec[f][0] if f in rec else None)
    if name == "nogap":
        far = set()
        for g in gaps:
            far |= set(range(g - 2 * L, g + 3 * L))
        out["floor"] = [err(P, online[i], T[k], T[i]) for i, (k, P) in kfon.items() if i not in far]
    return out


def bit_identity():
    s = "07"
    K, b = rv.calib(s)
    fr = list(range(100))
    T1, _ = system.run((rv.image(s, i) for i in fr), K, b, rv.vocabulary(), S())
    sl = system.KeyframeSLAM(K, b, rv.vocabulary(), S())
    for i in fr:
        sl.step(*rv.image(s, i), k=i)
    return float(np.abs(sl.trajectory()[:, :3, 3] - T1[:, :3, 3]).max())


def main(tag="F1r2", reg="registered 2026-12-21 after the owner's direction", out_name="f1r2.json"):
    """The registered run and its checks; f1r3.py calls it with KITTI 00, its own L and N, and its own name."""
    t_start = time.time()
    checks, R = [], {"d_star": DSTAR, "a_star": ASTAR, "L": L, "N": N}
    chk = lambda name, ok, det: (checks.append(dict(name=name, ok=bool(ok), detail=det)),
                                 print(f"{'PASS' if ok else 'FAIL'}  {name}: {det}", flush=True))
    jobs, P = [], {}
    for s in SEQS:
        T, gaps, kfail = plan(s)
        P[s] = dict(revisit=gaps, known_fail=kfail)
        print(s, "revisit gaps", gaps, "known-fail gap", kfail, flush=True)
        allg = gaps + [kfail]
        jobs += [(s, "nogap", allg, S(), False), (s, "gaps", allg, S(), False),
                 (s, "noreloc", allg, S(reloc=False), False), (s, "oracle", allg, S(), True)]
    R["plan"] = P
    with mp.get_context("fork").Pool(len(jobs) + 1) as pool:
        bi = pool.apply_async(bit_identity) if SMOKE else None
        res = pool.map(run_job, jobs)
        if SMOKE:
            d_bi = bi.get()
            chk("B nogap with frame indices equals system.run without them (07, 100 frames)", d_bi < 1e-12, f"{d_bi:.1e} m")
    RES = {(r["seq"], r["name"]): r for r in res}
    print("runs: " + ", ".join(f"{k[0]}/{k[1]} {v['sec'] / 60:.1f} min" for k, v in RES.items()), flush=True)
    R["runs"] = {f"{k[0]}/{k[1]}": {kk: v[kk] for kk in ("sec", "loops", "gaps", "diag", "shadow", "warnings")} for k, v in RES.items()}
    floor = np.array([x for s in SEQS for x in RES[(s, "nogap")]["floor"]])
    ch25 = json.loads((rv.HERE.parent / "25-lidar-2d" / "results.json").read_text())["values"]
    gt_tol = np.array([float(ch25["loop_err_max_cm"]) / 100, float(ch25["loop_err_max_deg"])])
    floor95 = np.percentile(floor, 95, axis=0)
    bound = floor95 + gt_tol
    R["floor95"], R["gt_tol"] = floor95.tolist(), gt_tol.tolist()
    R["floor_n"], R["bound"] = len(floor), bound.tolist()
    R["floor_median"] = np.median(floor, axis=0).tolist()
    print(f"floor: {len(floor)} frames, median {R['floor_median']}, bound (95th pct) {bound.tolist()}", flush=True)
    rows, n_lost, ok_all, ctl_pass, ctl_nr = [], 0, True, True, True
    for s in SEQS:
        for g in P[s]["revisit"]:
            gg, nr, orc, ng = (RES[(s, n)]["gaps"][g] for n in ("gaps", "noreloc", "oracle", "nogap"))
            lost = nr["lost"]
            within = lambda x: x["e_c"] is not None and x["e_c"][0] <= bound[0] and x["e_c"][1] <= bound[1]
            ok = gg["reloc"] and within(gg)
            okp = orc["reloc"] and within(orc)
            if lost:
                n_lost += 1
                ok_all &= ok
                ctl_pass &= okp
                ctl_nr &= not within(nr)
            d = RES[(s, "gaps")]["diag"].get(g + L, {})
            rows.append(dict(seq=s, gap=g, lost_noreloc=lost, reloc=gg["reloc"], e_c=gg["e_c"], e_gap=gg["e_gap"],
                             oracle_reloc=orc["reloc"], oracle_e_c=orc["e_c"], noreloc_e_c=nr["e_c"], nogap_e_c=ng["e_c"],
                             nogap_e_gap=ng["e_gap"], diag=d, pass_=bool(ok), oracle_pass=bool(okp)))
            print(f"{s} gap {g}..{g + L - 1}: lost(noreloc) {lost}; reloc {gg['reloc']} e_c {gg['e_c']} "
                  f"(e_gap {gg['e_gap']}); oracle reloc {orc['reloc']} e_c {orc['e_c']}; noreloc e_c {nr['e_c']}; "
                  f"nogap e_c {ng['e_c']}; diag {d}", flush=True)
    kf_rows = []
    for s in SEQS:
        g = P[s]["known_fail"]
        gg = RES[(s, "gaps")]["gaps"][g]
        bad = gg["reloc"] and gg["e_gap"][0] <= bound[0] and gg["e_gap"][1] <= bound[1]
        kf_rows.append(dict(seq=s, gap=g, **gg, diag=RES[(s, "gaps")]["diag"].get(g + L, {}), counted_pass=bool(bad)))
        print(f"{s} known-fail gap {g}: lost {gg['lost']} reloc {gg['reloc']} e_gap {gg['e_gap']}", flush=True)
    ctl_fail = not any(r["counted_pass"] for r in kf_rows)
    # shadow (mechanism data, not a check): the relocaliser's and the oracle's answer at every gap
    wb = lambda d: d is not None and d["e"][0] <= bound[0] and d["e"][1] <= bound[1]
    sh = {(s, g): RES[(s, "gaps")]["shadow"][g + L] for s in SEQS for g in P[s]["revisit"] + [P[s]["known_fail"]]}
    rv_sh = [sh[(s, g)] for s in SEQS for g in P[s]["revisit"]]
    kf_sh = [sh[(s, P[s]["known_fail"])] for s in SEQS]
    R["shadow"] = {f"{s}/{g}": v for (s, g), v in sh.items()}
    for (s, g), v in sh.items():
        print(f"shadow {s} {g + L}: c* {v.get('cstar_frame')} rank {v.get('bow_rank')} cands {v.get('cands')} "
              f"alive/total {v.get('alive')}/{v.get('total')} matches {v.get('matches')} ransac {v.get('ransac')} "
              f"refined {v.get('refined')}; bow {v['bow']}; early {v['early']}; oracle {v['orc']}", flush=True)
    R["shadow_summary"] = dict(bow_within=sum(wb(v["bow"]) for v in rv_sh), early_within=sum(wb(v["early"]) for v in rv_sh),
                               oracle_within=sum(wb(v["orc"]) for v in rv_sh), n=len(rv_sh),
                               known_fail_oracle_within=sum(wb(v["orc"]) for v in kf_sh))
    print("shadow summary", R["shadow_summary"], flush=True)
    R["rows"], R["known_fail_rows"] = rows, kf_rows
    R["n_revisit_gaps"], R["n_lost"] = len(rows), n_lost
    R["n_reloc"] = sum(r["reloc"] and r["lost_noreloc"] for r in rows)
    R["n_pass"] = sum(r["pass_"] and r["lost_noreloc"] for r in rows)
    f1r2 = n_lost >= (1 if SMOKE else 3) and ok_all and ctl_pass and ctl_fail and ctl_nr
    det = (f"bound {bound[0]:.2f} m, {bound[1]:.2f} deg (95th pct of {len(floor)} no-gap frames {floor95[0]:.2f} m "
           f"{floor95[1]:.2f} deg + ground truth {gt_tol[0]:.2f} m {gt_tol[1]:.2f} deg); {n_lost} of "
           f"{len(rows)} revisit gaps lost without relocalisation, {R['n_reloc']} relocalised, {R['n_pass']} within; "
           f"controls: oracle passes {ctl_pass}, known-fail not passed {ctl_fail}, noreloc exceeds {ctl_nr}")
    chk(f"{tag}{' (smoke)' if SMOKE else ''} ({reg}) relocalisation at "
        "held-out revisits, within the no-gap floor", f1r2, det)
    warn = sorted({w for r in res for w in r["warnings"]})
    dd, dk = [], []
    for r in rows:
        Ts = rv.poses(r["seq"])
        cf = RES[(r["seq"], "oracle")]["gaps"][r["gap"]]["c_frame"]
        dd.append(float(np.linalg.norm(Ts[cf, :3, 3] - Ts[r["gap"] + L, :3, 3])) if cf is not None else np.inf)
    for s in SEQS:
        g = P[s]["known_fail"]
        dk.append(nearest_earlier(rv.poses(s), g + L, max(1, g + L - 100))[1])
    chk("S1 every oracle c* lies within d* of a+L (ground truth)", max(dd) <= DSTAR, f"{np.round(dd, 2).tolist()} m")
    chk("S2 every known-fail gap has no earlier frame within 3 d*", min(dk) > 3 * DSTAR, f"{np.round(dk, 1).tolist()} m")
    chk("S4 the shadow call left the state unchanged (asserted at each call)", True, "")
    fin = all(np.isfinite(x).all() for x in [floor] + [r["e_gap"] for r in rows])
    chk("S3 every number finite", fin, "")
    chk("W1 no warnings", not warn, f"{warn[:3]}")
    R["checks"], R["min"] = checks, (time.time() - t_start) / 60
    out = rv.OUT / out_name
    out.write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    smoke_ok = all(c["ok"] for c in checks if not c["name"].startswith(tag))
    print(("SMOKE " + ("PASS" if smoke_ok else "FAIL")) if SMOKE else ("PASS" if all(c["ok"] for c in checks) else "FAIL"))


if __name__ == "__main__":
    main()
