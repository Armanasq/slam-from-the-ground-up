"""python -m slamkit, and what happens when a kernel that was asked for is not there."""
import subprocess
import sys
from pathlib import Path

import pytest

from slamkit import __main__ as doctor, _native

SRC = Path(_native.__file__).parent


def test_the_lists_of_kernels_are_the_files():
    assert sorted(_native.CPU) == sorted(p.stem for p in SRC.glob("*.cpp"))
    assert sorted(f"{n}_cuda" for n in _native.CUDA) == sorted(p.stem for p in SRC.glob("*.cu"))


def test_cuda_asked_for_and_not_built_is_an_error(monkeypatch):
    monkeypatch.setitem(_native._loaded, "ba_cuda", None)
    monkeypatch.setattr(_native, "_on", True)
    monkeypatch.setattr(_native, "_cuda", False)
    assert _native.cuda("ba") is None                       # not asked for
    monkeypatch.setattr(_native, "_cuda", True)
    with pytest.raises(ImportError, match="ba_cuda is not built"):
        _native.cuda("ba")
    with _native.off():
        assert _native.cuda("ba") is None                   # everything compiled is off


def test_the_report_names_a_blas_that_does_not_know_the_processor(monkeypatch):
    tpc = pytest.importorskip("threadpoolctl")
    one = dict(user_api="blas", internal_api="openblas", version="0.3.23", num_threads=1)
    monkeypatch.setattr(doctor.Path, "read_text", lambda self: "flags : fpu avx avx2 fma")
    monkeypatch.setattr(doctor.Path, "exists", lambda self: True)
    for code, n in (("Prescott", 1), ("Haswell", 0), ("Zen", 0)):
        monkeypatch.setattr(tpc, "threadpool_info", lambda: [one | dict(architecture=code)])
        assert len(doctor.blas()[1]) == n, code


def test_a_folder_that_is_not_there_fails_the_report(tmp_path):
    import os
    env = {**os.environ, "SLAMKIT_CUDA": "0", "SLAM_KITTI": str(tmp_path), "SLAM_EUROC": "", "SLAM_EXTRA": "", "KITTI_DEVKIT": ""}
    run = lambda e: subprocess.run([sys.executable, "-W", "error", "-m", "slamkit"], capture_output=True, text=True, env=e)
    good, bad = run(env), run(env | {"SLAM_KITTI": str(tmp_path / "gone")})
    assert good.returncode == 0, good.stdout + good.stderr
    assert bad.returncode == 1 and "NO SUCH FOLDER" in bad.stdout
