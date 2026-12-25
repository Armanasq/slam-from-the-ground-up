"""Freeze the slamfoundry surface that chapters use, from a reference tree, for tests/test_surface.py (the migration guard).

    python tools/freeze_surface.py <reference_course_root>      # e.g. a `git archive HEAD` copy, of a commit that has slamfoundry/

Writes tests/surface.json and tests/surface_golden.npz in the current course tree:
- surface.json: every module.name that tools/slamfoundry_surface.py finds in the reference chapters, with its kind
  (function, class, or the type of a constant), its call signature, and a digest of a constant's value;
- surface_golden.npz: the outputs of every Lie-group function that slamfoundry 2 turns into an alias of slamfoundry.core.lie,
  on fixed inputs that include the small-angle and near-pi branches, computed by the reference code.
The test then imports the current slamfoundry and checks the same facts and the same outputs."""
import hashlib, importlib, inspect, json, pathlib, re, subprocess, sys
import numpy as np
import scipy.linalg

here = pathlib.Path(__file__).resolve().parents[1]
FALSE_POSITIVES = {"py", "json", "seg", "traj", "ev"}          # design appendix: regex hits that are not slamfoundry names


def surface(root):
    out = subprocess.run([sys.executable, str(here / "tools/slamfoundry_surface.py"), str(root / "chapters")],
                         capture_output=True, text=True, check=True).stdout
    names = {}
    for line in out.splitlines():
        m = re.match(r"(\w+) \(\d+\): (.*)", line)
        if m:
            for n, ch in re.findall(r"(\w+)\[([\d,]+)\]", m.group(2)):
                if n not in FALSE_POSITIVES:
                    names[f"{m.group(1)}.{n}"] = ch.split(",")
    return names


def _repr(obj):
    """repr without memory addresses, which change from run to run, and without the type that NumPy 2 prints: np.float64(2.0)."""
    return re.sub(r"np\.float64\(([^()]*)\)", r"\1", re.sub(r" at 0x[0-9a-f]+", "", repr(obj)))


def describe(obj):
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):        # Group, Kernel: fields and their non-callable values
        val = [(f, "callable" if callable(v) else _repr(v)) for f, v in zip(obj._fields, obj)]
        return {"kind": type(obj).__name__, "digest": hashlib.sha256(repr(val).encode()).hexdigest()}
    if inspect.isclass(obj):
        try:
            sig = _repr(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = None
        return {"kind": "class", "signature": sig}
    if callable(obj):
        try:
            sig = _repr(inspect.signature(obj))
        except (TypeError, ValueError):
            sig = None
        return {"kind": "callable", "signature": sig}
    if isinstance(obj, np.ndarray):
        return {"kind": "ndarray", "digest": hashlib.sha256(obj.tobytes()).hexdigest(), "shape": list(obj.shape),
                "dtype": str(obj.dtype)}
    if inspect.ismodule(obj):
        return {"kind": "module"}
    return {"kind": type(obj).__name__, "digest": hashlib.sha256(_repr(obj).encode()).hexdigest()}


def inputs():
    """Fixed inputs. Angles sweep 1e-12 .. pi on a log scale plus every branch point the old code has: 1e-8 and 1e-4
    (series thresholds of imu, calib, pose and vio), 0.2 (lie.SERIES_BELOW), 3 rad (vio._log's stated limit), and
    pi - 1e-6, pi - 1e-9, pi."""
    rng = np.random.default_rng(20261221)
    th = np.r_[0.0, np.logspace(-12, np.log10(np.pi - 1e-6), 40), 1e-8 * (1 + np.r_[-1e-9, 1e-9]), 1e-4, 0.2 - 1e-12,
               0.2, 0.2 + 1e-12, 1.0, 2.9, np.pi - 1e-6, np.pi - 1e-9, np.pi]
    ax = rng.normal(size=(len(th), 3))
    ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    W = th[:, None] * ax
    rho = rng.normal(size=(len(th), 3)) * 2
    sig = np.r_[0.0, rng.uniform(-1, 1, len(th) - 1)]
    sig[1:6] = [1e-12, -1e-9, 1e-6, -1e-3, 0.5]
    X3 = np.c_[rho[:, :2], np.r_[th[:-1] * np.sign(rng.normal(size=len(th) - 1)), np.pi]]
    return dict(th=th, W=W, X6=np.c_[rho, W], Z7=np.c_[rho, W, sig], X3=X3)


def arithmetic():
    """A digest of how NumPy and SciPy round here. It differs between processors (AVX-512 has its own sine) and between BLAS libraries,
    and with it the last bits of everything below."""
    x = np.linspace(-4, 4, 4001)
    A = np.stack([np.sin(x[:900]), np.cos(x[:900]), x[:900]]).T.reshape(-1, 3, 3)
    B = np.sin(np.outer(x[:40], x[40:80])) + 3 * np.eye(40)
    parts = (*scipy.linalg.lu(B), scipy.linalg.eigh(B + B.T)[1], np.sin(x), np.cos(x), np.arctan2(x, x[::-1] + 0.1), np.arccos(x / 4), np.exp(x), A @ A, np.linalg.svd(A)[0], np.linalg.inv(A + 9 * np.eye(3)))
    return hashlib.sha256(b"".join(p.tobytes() for p in parts)).hexdigest()


def golden(sk):
    """Outputs of the reference functions. `sk` maps module names to the reference modules."""
    lie, graph, vio, calib, spline, imu, pose = (sk[m] for m in ("lie", "graph", "vio", "calib", "spline", "imu", "pose"))
    I = inputs()
    th, W, X6, Z7, X3 = I["th"], I["W"], I["X6"], I["Z7"], I["X3"]
    R = lie.exp_so3(W)
    T = lie.exp_se3(X6)
    S = np.stack([lie.exp_sim3(z) for z in Z7])
    T2 = graph.exp_se2(X3)
    each = lambda f, xs: np.stack([f(x) for x in xs])
    g = {}
    for k in "ABCDEF":
        g[f"lie._{k}"] = getattr(lie, "_" + k)(th)
    g["lie.hat"], g["lie.vee"] = lie.hat(W), lie.vee(lie.hat(W))
    for f in ("exp_so3", "jr_so3", "jl_so3", "jr_inv_so3", "jl_inv_so3"):
        g["lie." + f] = getattr(lie, f)(W)
        g["lie." + f + "[each]"] = each(getattr(lie, f), W)
    g["lie.log_so3"] = each(lie.log_so3, R)
    g["lie.hat_se3"], g["lie.exp_se3"] = lie.hat_se3(X6), lie.exp_se3(X6)
    g["lie.exp_se3[each]"] = each(lie.exp_se3, X6)
    g["lie.log_se3"], g["lie.Ad_se3"] = each(lie.log_se3, T), each(lie.Ad_se3, T)
    for f in ("ad_se3", "jl_se3", "jr_se3", "jl_inv_se3", "jr_inv_se3"):
        g["lie." + f] = each(getattr(lie, f), X6)
    g["lie._q_se3"] = np.stack([lie._q_se3(x[:3], x[3:]) for x in X6])
    for f in ("hat_sim3", "exp_sim3", "ad_sim3", "jl_sim3", "jr_sim3", "jl_inv_sim3", "jr_inv_sim3"):
        g["lie." + f] = each(getattr(lie, f), Z7)
    for f in ("log_sim3", "inv_sim3", "Ad_sim3"):
        g["lie." + f] = each(getattr(lie, f), S)
    for G in (lie.SO3, lie.SE3, lie.Sim3):
        X = {"SO(3)": R, "SE(3)": T, "Sim(3)": S}[G.name]
        d = {"SO(3)": W, "SE(3)": X6, "Sim(3)": Z7}[G.name] * 0.3
        n = G.name
        g[f"lie.plus[{n}]"] = np.stack([lie.plus(G, X[i], d[-1 - i]) for i in range(len(X))])
        g[f"lie.minus[{n}]"] = np.stack([lie.minus(G, X[i], X[-1 - i]) for i in range(len(X))])
        g[f"lie.plus_left[{n}]"] = np.stack([lie.plus_left(G, X[i], d[-1 - i]) for i in range(len(X))])
        g[f"lie.minus_left[{n}]"] = np.stack([lie.minus_left(G, X[i], X[-1 - i]) for i in range(len(X))])
        g[f"lie.jac_inverse[{n}]"] = each(lambda x: lie.jac_inverse(G, x), X)
        g[f"lie.jac_compose[{n}]"] = np.stack([lie.jac_compose(G, X[i], X[-1 - i])[0] for i in range(len(X))])
        g[f"lie.jac_act[{n}]"] = np.stack([np.hstack(lie.jac_act(G, X[i], X6[i, :3])) for i in range(len(X))])
        g[f"lie.numdiff[{n}]"] = lie.numdiff(lambda x: G.inv(x), X[7], lambda x, e: lie.plus(G, x, e),
                                             lambda y, x: lie.minus(G, y, x), G.dim)
    g["lie.act"] = np.stack([lie.act(T[i], X6[i, :3]) for i in range(len(T))])
    g["lie.propagate_cov"] = lie.propagate_cov(T[:20] @ lie.exp_se3(0.0 * X6[:20]), np.diag([1e-2] * 3 + [1e-3] * 3))
    g["lie.sample_end_poses"] = lie.sample_end_poses(T[0], T[1:6], np.diag([1e-2] * 3 + [1e-3] * 3), 5,
                                                     np.random.default_rng(1))
    g["graph._rot2"] = graph._rot2(X3[:, 2])
    g["graph.exp_se2"], g["graph.log_se2"] = T2, graph.log_se2(T2)
    g["graph.inv_se2"], g["graph.Ad_se2"], g["graph.jr_se2"] = graph.inv_se2(T2), graph.Ad_se2(T2), graph.jr_se2(X3)
    g["graph.SE2.jl"], g["graph.SE2.jr_inv"], g["graph.SE2.jl_inv"] = (each(graph.SE2.jl, X3),
                                                                       each(graph.SE2.jr_inv, X3), each(graph.SE2.jl_inv, X3))
    g["graph._log_so3_b"], g["graph._log_se3_b"] = graph._log_so3_b(R), graph._log_se3_b(T)
    g["graph._q_se3_b"], g["graph._jr_inv_se3_b"] = graph._q_se3_b(X6[:, :3], X6[:, 3:]), graph._jr_inv_se3_b(X6)
    g["graph._Ad_se3_b"] = graph._Ad_se3_b(T)
    below3 = th < 3
    g["vio._exp"], g["vio._log"] = vio._exp(W), vio._log(R[below3])
    g["calib._exp_batch"], g["calib.hat_batch"], g["calib.log_batch"] = calib._exp_batch(W), calib.hat_batch(W), calib.log_batch(R)
    g["spline.log_so3_batch"] = spline.log_so3_batch(R)
    g["imu.so3_exp"] = imu.so3_exp(W)
    g["pose.hat"], g["pose.rotvec_to_R"] = each(pose.hat, W), each(pose.rotvec_to_R, W)
    g["pose.R_to_rotvec"], g["pose.inv_T"] = each(pose.R_to_rotvec, R), pose.inv_T(T)
    # Matrices off SO(3) by 1e-6 (a symmetric error, as accumulated products and unnormalised quaternions give):
    # log functions that project onto SO(3) first (scipy) and those that read the antisymmetric part differ here by
    # far more than rounding, which exact rotations would hide (chapter 22's check D3 found it).
    E = np.random.default_rng(7).normal(size=(len(R), 3, 3)) * 1e-6
    Roff = R @ (np.eye(3) + E + np.swapaxes(E, -1, -2))
    g["lie.log_so3[off SO(3)]"], g["graph._log_so3_b[off SO(3)]"] = each(lie.log_so3, Roff), graph._log_so3_b(Roff)
    g["vio._log[off SO(3)]"], g["calib.log_batch[off SO(3)]"] = vio._log(Roff[below3]), calib.log_batch(Roff)
    g["spline.log_so3_batch[off SO(3)]"], g["pose.R_to_rotvec[off SO(3)]"] = spline.log_so3_batch(Roff), each(pose.R_to_rotvec, Roff)
    return g


if __name__ == "__main__":
    if len(sys.argv) != 2 or not (pathlib.Path(sys.argv[1]) / "chapters").is_dir():      # anything else would empty the reference
        sys.exit(__doc__)
    ref = pathlib.Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(ref))
    names = surface(ref)
    facts, absent = {}, []
    for full in sorted(names):
        mod, name = full.split(".")
        m = importlib.import_module("slamfoundry." + mod)
        assert pathlib.Path(m.__file__).resolve().is_relative_to(ref), m.__file__   # the reference tree, not ours
        if not hasattr(m, name):
            absent.append(full)
            continue
        facts[full] = describe(getattr(m, name)) | {"chapters": names[full]}
    sk = {m: importlib.import_module("slamfoundry." + m) for m in ("lie", "graph", "vio", "calib", "spline", "imu", "pose")}
    g = golden(sk)
    (here / "tests/surface.json").write_text(json.dumps({"reference": str(ref), "names": facts, "absent": absent, "arithmetic": arithmetic()},
                                                         indent=1, sort_keys=True))
    np.savez(here / "tests/surface_golden.npz", **g)
    print(f"{len(facts)} names, {len(absent)} not module attributes: {absent}; {len(g)} golden outputs")
