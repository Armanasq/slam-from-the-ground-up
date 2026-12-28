"""sensors.gnss against a published example and against places whose answer follows from the ellipsoid alone."""
import numpy as np
import pytest
from slamfoundry import gnss


def test_the_worked_example_of_the_iogp():
    """IOGP Publication 373-7-2 (September 2019), sections 4.1.2 and 4.1.3: numbers printed to a millimetre, the origin to 0.1 mm."""
    here = gnss.Local(55, 5, 200)
    p = [53 + 48 / 60 + 33.82 / 3600, 2 + 7 / 60 + 46.38 / 3600, 73.0]
    u = np.array([-189013.869, -128642.040, -4220.171])
    assert abs(here.origin - [3652755.3058, 319574.6799, 5201547.3536]).max() < 1e-4
    assert abs(gnss.to_ecef(p) - [3771793.968, 140253.342, 5124304.349]).max() < 1e-3
    assert abs(here.to_enu(p) - u).max() < 1e-3
    back = here.from_enu(u)
    assert abs(back - p)[:2].max() < 2e-8 and abs(back - p)[2] < 1e-3


def test_equator_and_poles_by_hand():
    b = gnss.A * (1 - gnss.F)                                                   # the polar radius
    x = np.array([[gnss.A + 7, 0, 0], [0, gnss.A, 0], [0, 0, b + 5], [0, 0, -b]])
    llh = [[0, 0, 7], [0, 90, 0], [90, 0, 5], [-90, 0, 0]]
    assert abs(gnss.from_ecef(x) - llh).max() < 1e-8 and abs(gnss.to_ecef(llh) - x).max() < 1e-8


def test_east_north_up_and_the_curve_of_the_earth():
    here = gnss.Local(48.98, 8.39, 116)
    e, n, u = here.to_enu([[48.98, 8.391, 116], [48.981, 8.39, 116], [48.98, 8.39, 117]])
    assert 73 < e[0] < 73.4 and abs(e[1]) < 1e-3 and 111.1 < n[1] < 111.3 and abs(n[0]) < 1e-9 and abs(u - [0, 0, 1]).max() < 1e-8
    far = here.to_enu([48.98 + 10 / 111.2, 8.39, 116])
    assert abs(far[2] + 1e8 / (2 * 6.37e6)) < 0.05                               # 7.85 m below the horizon after 10 km


def test_there_and_back_anywhere():
    rng = np.random.default_rng(3)
    llh = np.c_[rng.uniform(-90, 90, 5000), rng.uniform(-180, 180, 5000), rng.uniform(-11e3, 1e6, 5000)]
    x = gnss.to_ecef(llh)
    assert abs(gnss.to_ecef(gnss.from_ecef(x)) - x).max() < 1e-7


@pytest.mark.parametrize("row, says", [([116.4, 39.9, 50], "longitude first"), ([np.nan, 8, 100], "no fix"), ([48, 8], "height")])
def test_what_is_no_position_is_refused(row, says):
    with pytest.raises(ValueError, match=says):
        gnss.Local(48, 8, 100).to_enu(row)
