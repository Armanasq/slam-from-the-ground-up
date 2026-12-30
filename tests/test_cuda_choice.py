"""SLAMFOUNDRY_CUDA=auto, the card where there is one, and the check of the kernels that promise OpenCV's results. The answers from outside are OpenCV's
bytes, and OpenCV without its AVX2 and fused code (OPENCV_CPU_DISABLE), which rounds differently: a difference that was not made by hand."""
import json
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from slamfoundry import __main__ as doctor, _native
from test_cuda import usable

card = pytest.mark.skipif(not (usable("orb") and usable("klt")), reason="orb_cuda or klt_cuda is not built, or there is no card")

# one process per setting, which is read at import; prints the bytes of ORB and of a few tracks on made images, and what was warned
CHILD = """
import hashlib, json, warnings
import numpy as np
from slamfoundry import _native, vio, vo
rng = np.random.default_rng(0)
scene = ((np.kron(rng.integers(0, 256, (80, 100)), np.ones((6, 6), int)) + rng.integers(0, 256, (480, 600))) // 2).astype(np.uint8)
with warnings.catch_warnings(record=True) as said:
    warnings.simplefilter("always")
    h = hashlib.sha256()
    for x in vo.orb_features(scene, 500):
        h.update(x.tobytes())
    frames = [(0.05 * k, scene[k:k + 380, 2 * k + 10:2 * k + 570].copy(), scene[k:k + 380, 2 * k + 18:2 * k + 578].copy()) for k in range(5)]
    for _, ids, z in vio.klt_tracks(frames, 0.0):
        h.update(ids.tobytes()), h.update(z.tobytes())
print(json.dumps(dict(bytes=h.hexdigest(), used=[_native.cuda(k) is not None for k in ("orb", "klt")],
                      said=[str(w.message) for w in said if issubclass(w.category, RuntimeWarning) and "OpenCV" in str(w.message)])))
"""


def child(**env):
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, env={**os.environ, **env})
    assert r.returncode == 0, r.stderr[-3000:]
    return json.loads(r.stdout.splitlines()[-1])


def test_auto_without_a_card_is_the_processor():
    ref = child(SLAMFOUNDRY_CUDA="0")
    hidden = child(SLAMFOUNDRY_CUDA="auto", CUDA_VISIBLE_DEVICES="-1")
    assert hidden == ref and ref["used"] == [False, False] and not ref["said"]


@card
def test_auto_with_a_card_is_the_card():
    ref, auto = child(SLAMFOUNDRY_CUDA="0"), child(SLAMFOUNDRY_CUDA="auto")
    assert auto == {**ref, "used": [True, True]}


@card
def test_opencv_that_rounds_otherwise_is_reported():
    import cv2
    said = child(SLAMFOUNDRY_CUDA="1", OPENCV_CPU_DISABLE="AVX2,FMA3")["said"]
    assert len(said) == 2 and all(cv2.__version__ in s for s in said)
    assert "kernel orb" in said[0] and "kernel klt" in said[1]


def test_auto_without_the_kernels_is_no_error(monkeypatch):
    monkeypatch.setattr(_native, "_on", True)
    for k in ("orb_cuda", "features_cuda"):
        monkeypatch.setitem(_native._loaded, k, None)
    monkeypatch.setattr(_native, "_answers", None, raising=False)
    monkeypatch.setattr(_native, "_cuda", "auto")
    assert _native.cuda("orb") is None
    monkeypatch.setattr(_native, "_cuda", True)                 # asked for: still an error
    with pytest.raises(ImportError, match="orb_cuda is not built"):
        _native.cuda("orb")


@pytest.mark.parametrize("answers, word", [(True, "the card"), (False, "the processor")])
def test_the_report_says_which(monkeypatch, answers, word):
    monkeypatch.setattr(_native, "_on", True)
    monkeypatch.setattr(_native, "_cuda", "auto")
    monkeypatch.setattr(_native, "_answers", answers, raising=False)
    lines, bad = doctor.kernels()
    assert any(f"auto: {word}" in line for line in lines) and not bad


class Wrong:
    """The kernel with one bit of one answer turned over."""
    def __init__(self, kernel, part):
        self.kernel, self.part = kernel, part
        if kernel.__name__.endswith("klt_cuda"):
            self.Image, self.Maps = kernel.Image, kernel.Maps

    def turned(self, x):
        x = x.copy()
        x.view(np.uint8).flat[0] ^= 1
        return x

    def orb(self, *a):
        out = list(self.kernel.orb(*a))
        out[self.part] = self.turned(out[self.part])
        return out

    def corners(self, *a):
        out = self.kernel.corners(*a)
        return self.turned(out) if self.part == "corners" else out

    def flow(self, *a):
        out = list(self.kernel.flow(*a))
        if self.part != "corners":
            out[self.part] = self.turned(out[self.part])
        return out


@card
@pytest.mark.parametrize("name, part", [("orb", 0), ("orb", 1), ("orb", 2), ("orb", 3), ("klt", "corners"), ("klt", 0), ("klt", 1), ("klt", 2), ("klt", 3)])
def test_a_planted_difference_is_reported_once(monkeypatch, name, part):
    monkeypatch.setattr(_native, "_on", True)
    monkeypatch.setattr(_native, "_cuda", True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _native.cuda(name) is not None                   # the real kernel passes
    wrong = Wrong(_native.load(f"{name}_cuda"), part)
    monkeypatch.setitem(_native._loaded, f"{name}_cuda", wrong)
    with pytest.warns(RuntimeWarning, match=f"kernel {name} .*OpenCV [0-9]"):
        assert _native.cuda(name) is wrong
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _native.cuda(name) is wrong                      # once a process
        monkeypatch.setattr(_native, "_cuda", "auto")
        assert _native.cuda(name) is None                       # auto promises the processor's results
