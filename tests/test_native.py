"""Every compiled kernel against its NumPy twin, on random input and on the edges where compiled code goes wrong: empty
arrays, strided views, odd sizes, wrong shapes. Skipped, kernel by kernel, where the kernels were not built.
The known answers that do not come from slamfoundry are marked as such."""
import numpy as np
import pytest

from slamfoundry import _native, features


def built(name):
    if _native.load(name) is None:
        pytest.skip(f"slamfoundry._native.{name} is not built (python setup.py build_ext --inplace) or is switched off")
    return _native.load(name)


def test_off_restores_the_state_and_load_survives_a_missing_module():
    before = _native.load("features")
    with _native.off():
        assert _native.load("features") is None
        with _native.off():
            pass
        assert _native.load("features") is None
    assert _native.load("features") is before
    assert _native.load("no_such_kernel") is None


# ---------------------------------------------------------------- features
def test_hamming_by_hand():
    built("features")
    a = np.array([[0b0, 0b0], [0xFF, 0x0F]], np.uint8)
    b = np.array([[0b1, 0b0], [0xFF, 0xFF], [0, 0]], np.uint8)
    assert features.hamming(a, b).tolist() == [[1, 16, 0], [11, 4, 12]]           # counted by hand


@pytest.mark.parametrize("w", [1, 7, 8, 9, 32, 61])
@pytest.mark.parametrize("n, m", [(0, 5), (5, 0), (1, 1), (130, 77)])
def test_hamming_equals_numpy(w, n, m):
    built("features")
    rng = np.random.default_rng(w)
    a, b = rng.integers(0, 256, (n, w), np.uint8), rng.integers(0, 256, (2 * m, w), np.uint8)[::2]
    got = features.hamming(a, b)
    with _native.off():
        ref = features.hamming(a, b)
    assert got.dtype == ref.dtype and got.shape == ref.shape and np.array_equal(got, ref)


def test_hamming_refuses_what_it_cannot_compare():
    k = built("features")
    with pytest.raises(ValueError):
        k.hamming(np.zeros((2, 32), np.uint8), np.zeros((2, 16), np.uint8))
    with pytest.raises(TypeError):
        k.hamming(np.full((2, 32), 300), np.zeros((2, 32), np.uint8))
