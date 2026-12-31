"""Compiled kernels (C++17, pybind11), each the twin of a NumPy function that stays the reference and the fallback.

A kernel is used when it has been built and is switched on. Off: SLAMFOUNDRY_NATIVE=0 in the environment, or `with off():`, which counts for
the thread (and the asyncio task) that is inside it and for no other: another thread, one started inside the block too, still takes the kernels.
Rules for adding one (docs/native-kernels.md): the same inputs give the same outputs as the NumPy twin
(exactly, or to 1e-12 for sums of floats), it is at least 5 times faster on real input, and tests/test_native.py checks
the first of these. A kernel checks shapes and index ranges before it touches memory, and raises ValueError.

Some jobs also have a CUDA kernel (<name>_cuda.cu, built where nvcc is found). It runs only when asked for, because starting CUDA costs each
process time and memory. SLAMFOUNDRY_CUDA=1 asks for it and a kernel that is not there is an error; SLAMFOUNDRY_CUDA=auto takes the card
where the kernel is built and a card answers, and the processor elsewhere. Do not fork a process that has used it; start new ones (spawn).
The ORB and tracker kernels promise OpenCV's bytes: the first time a process takes one, a fixed image is run through both, and a
difference is a RuntimeWarning; under auto the processor then does the work.

SLAMFOUNDRY_THREADS=n lets the kernels of the k-d tree, of registration, of the local map of LiDAR odometry, of the distance and
occupancy maps and of bundle adjustment use n threads (threads.h), 1 by default. The results are the same bits with any number.

SLAMFOUNDRY_MEMORY=g lets the rule that picks a solver take up to g GB for one factorisation, 4 by default (optim.solve.budget)."""
import contextlib
import contextvars
import importlib
import os
import warnings

import numpy as np

CPU = "ba", "chol", "direct", "features", "graph", "grid", "lidar", "maps", "msckf", "place", "preint", "registration", "tree", "tsdf", "window"   # <name>.cpp
CUDA = "ba", "features", "grid", "klt", "maps", "orb", "registration", "tsdf"                                         # <name>_cuda.cu
HOW = ("Build them with `python setup.py build_ext --inplace` in the repository and read what nvcc says: the nvcc on the PATH "
       "has to know this card. `python -m slamfoundry` shows what is there")

_on = os.environ.get("SLAMFOUNDRY_NATIVE", "1") != "0"
_cuda = {"1": True, "auto": "auto"}.get(os.environ.get("SLAMFOUNDRY_CUDA"), False)
_off = contextvars.ContextVar("slamfoundry._native.off", default=False)      # inside off(); one value per thread
_loaded = {}
_answers = None                  # whether a card answers, asked once
_equal = {}                      # kernel: whether it gave OpenCV's results


def load(name):
    """The compiled module `name`, or None when it is switched off or was not built. Call it where the kernel is used,
    not at import, so that `off` works."""
    if not _on or _off.get():
        return None
    if name not in _loaded:
        try:
            _loaded[name] = importlib.import_module(f"{__name__}.{name}")
        except ModuleNotFoundError:
            _loaded[name] = None
    return _loaded[name]


def card():
    """Whether a card answers: the smallest kernel compares two descriptors on it. False where that kernel is not built."""
    global _answers
    if _answers is None:
        try:
            probe = load("features_cuda")
            if probe is None:
                return False
            probe.nearest(np.zeros((1, 32), np.uint8), np.zeros((2, 32), np.uint8))
            _answers = True
        except (ImportError, RuntimeError):
            _answers = False
    return _answers


def cuda(name):
    """The CUDA module of kernel `name`, or None when it was not asked for, or under SLAMFOUNDRY_CUDA=auto when it cannot be had. Asked for with
    SLAMFOUNDRY_CUDA=1 and not built is an error: the processor would do the work, and nobody would notice."""
    if not (_cuda and _on) or _off.get():
        return None
    try:
        kernel = load(f"{name}_cuda")
    except ImportError:                                      # built, and it does not load
        if _cuda == "auto":
            return None
        raise
    if _cuda == "auto" and (kernel is None or not card()):
        return None
    if kernel is None:
        raise ImportError(f"SLAMFOUNDRY_CUDA=1, but slamfoundry._native.{name}_cuda is not built. {HOW}")
    if name in ("orb", "klt") and kernel not in _equal:
        _equal[kernel] = _same_as_opencv(name, kernel)
        if not _equal[kernel]:
            import cv2
            warnings.warn(f"the CUDA kernel {name} does not give the results of OpenCV {cv2.__version__} on a fixed image: another version of "
                          "OpenCV, or a processor without AVX2 and FMA, may round differently. "
                          + ("The processor does the work" if _cuda == "auto" else "Without SLAMFOUNDRY_CUDA the results are OpenCV's"),
                          RuntimeWarning, stacklevel=2)
    if _cuda == "auto" and not _equal.get(kernel, True):
        return None
    return kernel


def _same_as_opencv(name, kernel):
    """Whether kernel orb or klt gives OpenCV's bytes on one image: noise on blocks of 4 pixels, of a seed (found by trying) on which OpenCV
    without its AVX2 and FMA code gives other descriptors and other corners."""
    from concurrent.futures import ThreadPoolExecutor
    try:
        import cv2
        cv2.__version__                                      # a lazy import runs here, not in the thread
    except ImportError:
        return True                                          # nothing to differ from
    rng = np.random.default_rng(294)
    im = ((np.kron(rng.integers(0, 256, (51, 61)), np.ones((4, 4), int))[:200, :240] + rng.integers(0, 256, (200, 240))) // 2).astype(np.uint8)
    y, x = np.indices(im.shape, np.float32)
    u, v, mask = x * np.float32(1.013) - np.float32(1.3), y * np.float32(0.991) + np.float32(0.7), np.full(im.shape, 255, np.uint8)

    def opencv():
        cv2.ocl.setUseOpenCL(False)              # of this thread only; else the first ORB call looks for OpenCL devices, 0.25 s and more
        if name == "orb":
            kp, d = cv2.ORB_create(1500, 1.2, 8, fastThreshold=7).detectAndCompute(im, None)
            return np.array([k.pt for k in kp], float), d, np.array([k.octave for k in kp], np.int64), np.array([k.response for k in kp], np.float32)
        other = cv2.remap(im, u, v, cv2.INTER_LINEAR)
        corners = cv2.goodFeaturesToTrack(im, 10**6, 0.01, 1, mask=mask)[:, 0]
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))     # vio's
        q, s, _ = cv2.calcOpticalFlowPyrLK(im, other, corners[:200, None], None, **lk)
        p, t, _ = cv2.calcOpticalFlowPyrLK(other, im, q, None, **lk)
        return other, corners, q[:, 0], s[:, 0] == 1, p[:, 0], t[:, 0] == 1

    with ThreadPoolExecutor(1) as thread:
        ref = thread.submit(opencv).result()
    if name == "orb":
        got = kernel.orb(im, 1500)
    else:
        a, b = kernel.Image(im), kernel.Image(im, kernel.Maps(u, v))
        got = (b.numpy(), kernel.corners(a, 10**6, 0.01, 1, mask), *kernel.flow(a, b, ref[1][:200]))
    return all(g.shape == r.shape and g.tobytes() == r.tobytes() for g, r in zip(got, ref))


@contextlib.contextmanager
def off():
    """Run the NumPy code inside this block, in this thread or asyncio task. Threads started inside it, those of a ThreadPoolExecutor included,
    start with the kernels on; to hand the block's setting to one, run its function in contextvars.copy_context()."""
    token = _off.set(True)
    try:
        yield
    finally:
        _off.reset(token)
