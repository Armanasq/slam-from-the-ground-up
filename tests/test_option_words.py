"""An option given as a word is never taken for another one: an unknown word raises ValueError with the words there are."""
import numpy as np
import pytest
from slamfoundry import ba, direct, dynamic, filters, grid, learned, opt, profile, registration, robust, vo

I2, P = np.eye(2), np.zeros((10, 3))
LINE = opt.VectorProblem(lambda x: x - 1.0, lambda x: np.eye(1))

CALLS = {
    "opt.solve method": (lambda w: opt.solve(LINE, np.zeros(1), method=w), "'lm', 'gn'"),
    "opt.solve update": (lambda w: opt.solve(LINE, np.zeros(1), update=w), "'nielsen', 'marquardt'"),
    "opt.solve scaling": (lambda w: opt.solve(LINE, np.zeros(1), scaling=w), "'marquardt', 'levenberg'"),
    "ba.solve method": (lambda w: ba.solve(None, None, method=w), "'lm', 'gn'"),
    "ba.solve update": (lambda w: ba.solve(None, None, update=w), "'nielsen', 'marquardt'"),
    "ba.solve scaling": (lambda w: ba.solve(None, None, scaling=w), "'marquardt', 'levenberg'"),
    "robust.gnc loss": (lambda w: robust.gnc(None, None, None, 1.0, loss=w), "'tls', 'gm'"),
    "robust.gnc_weights loss": (lambda w: robust.gnc_weights(np.ones(2), 1.0, 1.0, w), "'tls', 'gm'"),
    "robust.gnc_mu0 loss": (lambda w: robust.gnc_mu0(np.ones(2), 1.0, w), "'tls', 'gm'"),
    "robust.inject policy": (lambda w: robust.inject(None, [], 1, w, None, []), "'random', 'group'"),
    "learned.implicit_grad hessian": (lambda w: learned.implicit_grad(None, None, None, None, None, hessian=w), "'exact', 'gn'"),
    "filters.kf_update form": (lambda w: filters.kf_update(np.zeros(2), I2, np.zeros(2), I2, I2, form=w), "'joseph', 'short'"),
    "grid.thin rule": (lambda w: grid.thin(np.zeros((3, 2)), 1.0, rule=w), "'centroid', 'first'"),
    "dynamic odometry reject": (lambda w: dynamic.rgbd_vo([], np.eye(3), reject=w), "None, 'mask', 'mc'"),
    "vo.need_keyframe rule": (lambda w: vo.need_keyframe(w, 100, 100, 1), "'every'"),
    "vo.need_keyframe kind": (lambda w: vo.need_keyframe((w, 3), 100, 100, 1), "'ratio', 'every_n'"),
    "direct.align_affine method": (lambda w: direct.align_affine(np.zeros((8, 8)), np.zeros((8, 8)), (4, 4), 3, np.zeros(6), method=w), "'ic', 'fa'"),
    "direct.align_se3 method": (lambda w: direct.align_se3(None, None, None, None, None, method=w), "'ic', 'fc'"),
    "registration.register method": (lambda w: registration.register(None, None, method=w), "'point_to_point', 'point_to_plane', 'gicp', 'ndt'"),
    "profile.simulate_queue policy": (lambda w: profile.simulate_queue([0.0], [1.0], policy=w), "'drop_oldest', 'drop_newest'"),
    "profile.run_realtime policy": (lambda w: profile.run_realtime(None, None, 1, [0.0], policy=w), "'drop_oldest', 'drop_newest'"),
}


@pytest.mark.parametrize("name", sorted(CALLS))
def test_an_unknown_word_is_refused_with_the_list(name):
    call, words = CALLS[name]
    with pytest.raises(ValueError) as e:
        call("Gauss")
    assert words in str(e.value) and "'Gauss'" in str(e.value), e.value
