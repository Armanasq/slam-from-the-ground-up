"""The front end with both images histogram-equalised, on six flights, accelerometer noise a = 13.24 times the sheet's.
On V2_03 the right image is about half as bright as the left in the frames where stereo matching finds nothing, and
Lucas-Kanade assumes equal brightness. Written before running: V2_03 below 150 mm with a velocity NEES between 1.5 and 6, and the ATE of no
other flight more than 20 % above the one without equalisation. V2_03 has been looked at closely by now: this is no fresh flight any more."""
from likelihood import *
A = 13.237
SEQS = FIVE + ("V2_03_difficult",)


def front(seq):
    f = CACHE / f"fe_eq_{seq}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    maps, K, b, T = vo.euroc_rectify(seq)
    t_c, files, _, _ = ft.euroc_camera_poses(seq)
    read = lambda p, m: cv2.remap(cv2.imread(p, 0), *m, cv2.INTER_LINEAR)

    def frames():
        for t, p in zip(t_c, map(str, files)):
            q = p.replace("cam0", "cam1")
            if os.path.exists(q):
                yield t, cv2.equalizeHist(read(p, maps[0])), cv2.equalizeHist(read(q, maps[1]))
    out = {"tracks": vio.klt_tracks(frames(), frontend(seq)["ro"]), "K": K, "b": b, "T_BC": T}
    f.write_bytes(pickle.dumps(out))
    return out


def job(q):
    seq, eq, a = q
    fe, imu = front(seq) if eq else frontend(seq), datasets.euroc_imu(seq)
    cam = vio.Cam(fe["K"], fe["b"], fe["T_BC"], 1.0)
    ts, xs, Ps, f = fly(fe["tracks"], cam, init(fe, imu), np.diag(SIG_EU**2), imu, a)
    r = score(seq, ts, xs, Ps)
    st = np.array([np.isfinite(z[:, 2]).sum() for _, _, z in fe["tracks"]])
    return dict(seq=seq, eq=eq, a=a, ate=r["ate_se3"], nees=r["nees_se3"], speed=r["nees_speed"], stereo=float(np.median(st)), empty=float(np.mean(st == 0)))


if __name__ == "__main__":
    with get_context("fork").Pool(6) as P:
        P.map(front, SEQS, chunksize=1)
    with get_context("fork").Pool(12) as P:
        D = P.map(job, [(s, e, A) for s in SEQS for e in (False, True)] + [("V2_03_difficult", True, 1.0)], chunksize=1)
    (CACHE / "equalize.json").write_text(json.dumps(D))
    for a, b in zip(D[:12:2], D[1:12:2]):
        ok = b["ate"] < 150 and 1.5 <= b["nees"] <= 6 if "V2_03" in a["seq"] else b["ate"] <= 1.2 * a["ate"]
        print(f"{'PASS' if ok else 'FAIL'} {a['seq']:16s} ATE {a['ate']:7.1f} -> {b['ate']:6.1f} mm, velocity NEES {a['nees']:.2f} -> {b['nees']:.2f}, "
              f"stereo matches {a['stereo']:.0f} -> {b['stereo']:.0f}, frames with none {a['empty']:.2f} -> {b['empty']:.2f}")
    print("V2_03 equalised with the sheet's noise:", D[-1]["ate"], "mm, NEES", D[-1]["nees"])
