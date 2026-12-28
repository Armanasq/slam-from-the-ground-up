"""slamfoundry.system against its own code of an earlier commit. Of the course only: the library's own repository does not have that commit."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from slamfoundry import _native, system

_EXTRA = Path(os.environ.get("SLAM_EXTRA", "/nonexistent"))

_OLD_RUN = """
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
import revisits as rv
from slamfoundry import system
assert system.__file__.startswith(sys.argv[2]), system.__file__
K, b = rv.calib("06")
sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings())
for i in range(40):
    sl.step(*rv.image("06", i), k=i)
np.savez(sys.argv[3], T=sl.trajectory(), D=sl.M.D, kf=np.array(sl.kf_frame))
"""


@pytest.mark.skipif(not (_EXTRA / "kitti/06/image_0/000040.png").exists() or
                    not (_EXTRA / "ch16_cache/voc_euroc.npz").exists(), reason="KITTI 06 or chapter 16's cache missing")
def test_newest_policy_is_the_code_before_a9a7953(tmp_path, monkeypatch):
    # descriptor_policy="newest" must be slamfoundry/system.py at a9a7953^ (tracking overwrote descriptors, no
    # representative), bit for bit: 40 frames of KITTI 06, default Settings (no loop closes this early, so the merge
    # case of correct_loop, also new in a9a7953, is not reached). The old code runs from git archive, PYTHONPATH
    import subprocess
    root = Path(__file__).resolve().parents[1]
    if subprocess.run(["git", "-C", str(root), "cat-file", "-e", "a9a7953^:slamkit/system.py"], capture_output=True).returncode:
        pytest.skip("the old commit is not here: a clone with --depth 1, or no repository")
    old = tmp_path / "old"
    (old / "slamfoundry").mkdir(parents=True)              # the library had its former name in that commit
    subprocess.run(f"git -C {root} archive a9a7953^:slamkit/ | tar -x -C {old / 'slamfoundry'}", shell=True, check=True)
    ch16 = root / "chapters" / "16-keyframe-slam"
    env = dict(os.environ, PYTHONPATH=str(old))
    subprocess.run([sys.executable, "-c", _OLD_RUN, str(ch16), str(old), str(tmp_path / "old.npz")], cwd=tmp_path,
                   env=env, check=True)
    ref = np.load(tmp_path / "old.npz")
    monkeypatch.syspath_prepend(str(ch16))
    rv = pytest.importorskip("revisits", reason="the course is not here")
    K, b = rv.calib("06")

    def run(pol):
        sl = system.KeyframeSLAM(K, b, rv.vocabulary(), system.Settings(descriptor_policy=pol))
        for i in range(40):
            sl.step(*rv.image("06", i), k=i)
        return sl.trajectory(), sl.M.D, np.array(sl.kf_frame)

    with _native.off():                                    # the old commit has NumPy code only: compare like with like
        out = {pol: run(pol) for pol in ("newest", "representative")}
    T, D, kf = out["newest"]
    assert np.array_equal(kf, ref["kf"]) and np.array_equal(D, ref["D"]) and np.array_equal(T, ref["T"])
    # The compiled kernels round differently: the same decisions, and positions within the 1e-6 m that
    # docs/native-kernels.md allows a kernel
    Tk, Dk, kfk = run("newest")
    assert np.array_equal(kfk, kf) and np.array_equal(Dk, D) and np.abs(Tk - T)[:, :3, 3].max() <= 1e-6
    assert not np.array_equal(out["representative"][1], D[:len(out["representative"][1])])   # the run tells them apart
