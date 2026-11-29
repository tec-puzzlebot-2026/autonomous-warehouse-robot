"""Per-wheel radius split in MotionModel.

The equivalence tests re-implement the pre-split equations inline and assert the
new code matches them whenever r_right == r_left, so the refactor cannot
silently change anything already validated on the robot.
"""

import math

import numpy as np
import pytest

from main_ros.navigation.motion_model import MotionModel, dead_reckon

R = 0.0511
L = 0.1791
S0 = (0.2234457776636210, 0.2186389003828616)
K0 = (0.0197519399420197, 0.0023105132965385)
ALPHA = 3.3225251471357464

# measured from runs.csv: r_R - r_L = -0.3837 mm (the left wheel is the larger)
RR = 0.050908
RL = 0.051292


def model(**kw):
    """Build a MotionModel with the calibrated Puzzlebot parameters."""
    kw.setdefault('wheel_radius', R)
    return MotionModel(wheelbase=L, sigma0=S0, k=K0, alpha=ALPHA, **kw)


def old_twist(wR, wL):
    """Pre-split wheels_to_twist."""
    return R * (wR + wL) / 2.0, R * (wR - wL) / L


def old_wheels(v, w):
    """Pre-split twist_to_wheels."""
    return (v + w * L / 2.0) / R, (v - w * L / 2.0) / R


def old_jacobian(th, dt):
    """Pre-split jacobian_wheels."""
    c = R * dt / 2.0
    return c * np.array([[math.cos(th), math.cos(th)],
                         [math.sin(th), math.sin(th)],
                         [2.0 / L, -2.0 / L]])


@pytest.mark.parametrize('wR,wL', [(3.0, 3.0), (0.0, 0.0), (-2.0, 2.0), (5.0, 1.0)])
def test_wheels_to_twist_matches_pre_split(wR, wL):
    """Equal radii must reproduce v = r(wR+wL)/2, w = r(wR-wL)/L."""
    assert model().wheels_to_twist(wR, wL) == pytest.approx(old_twist(wR, wL))


@pytest.mark.parametrize('v,w', [(0.15, 0.0), (0.0, 1.0), (-0.1, 0.5)])
def test_twist_to_wheels_matches_pre_split(v, w):
    """Equal radii must reproduce the shared-radius inverse kinematics."""
    assert model().twist_to_wheels(v, w) == pytest.approx(old_wheels(v, w))


@pytest.mark.parametrize('th', [0.0, 0.7, -2.3, math.pi])
def test_jacobian_wheels_matches_pre_split(th):
    """Equal radii must reproduce J = (r dt/2)[[c,c],[s,s],[2/L,-2/L]]."""
    assert model().jacobian_wheels((1.0, 2.0, th), 0.02) == pytest.approx(old_jacobian(th, 0.02))


@pytest.mark.parametrize('th', [0.0, 0.7, -2.3])
def test_Q_matches_pre_split(th):
    """Q_k must be unchanged when the radii are equal."""
    J = old_jacobian(th, 0.02)
    sR = S0[0] + K0[0] * 3.0
    sL = S0[1] + K0[1] * 2.5
    want = ALPHA * J @ np.diag([sR ** 2, sL ** 2]) @ J.T
    assert model().Q((0.0, 0.0, th), 3.0, 2.5, 0.02) == pytest.approx(want)


def test_dead_reckon_unchanged_when_radii_equal():
    """A full integration must land on the same pose and covariance."""
    t = np.arange(0, 5, 1 / 84.0)
    w = np.full_like(t, 0.15 / R)
    s, P, _ = dead_reckon(model(), t, w, w)
    assert s[0] == pytest.approx(0.15 * t[-1], abs=2e-3)
    assert s[2] == pytest.approx(0.0, abs=1e-12)
    assert P == pytest.approx(P.T)


def test_larger_left_wheel_veers_right():
    """r_L > r_R must give a clockwise yaw rate for equal wheel rates."""
    _, w = model(wheel_radius_right=RR, wheel_radius_left=RL).wheels_to_twist(4.0, 4.0)
    assert w < 0


def test_split_reproduces_the_measured_drift():
    """A -0.751 % split over 1 m at 0.15 m/s gives about -2.4 deg of heading."""
    n = int(round(84.0 / 0.15))
    t = np.arange(n + 1) / 84.0
    w = np.full(n + 1, 0.15 / R)
    s, _, _ = dead_reckon(model(wheel_radius_right=RR, wheel_radius_left=RL), t, w, w)
    assert math.degrees(s[2]) == pytest.approx(-2.4, abs=0.3)
    assert s[0] == pytest.approx(1.0, abs=0.02)


def test_in_place_turn_is_blind_to_the_split():
    """w = 2 w_wheel r_mean / L, so a symmetric split must not change it."""
    _, even = model().wheels_to_twist(3.0, -3.0)
    _, split = model(wheel_radius_right=RR, wheel_radius_left=RL).wheels_to_twist(3.0, -3.0)
    assert split == pytest.approx(even, rel=1e-12)


def test_straight_speed_is_blind_to_a_symmetric_split():
    """The mean radius is preserved, so forward speed is unchanged."""
    v_even, _ = model().wheels_to_twist(4.0, 4.0)
    v_split, _ = model(wheel_radius_right=RR, wheel_radius_left=RL).wheels_to_twist(4.0, 4.0)
    assert v_split == pytest.approx(v_even, rel=1e-12)


def test_twist_to_wheels_inverts_wheels_to_twist():
    """Forward and inverse kinematics must round-trip with a split."""
    m = model(wheel_radius_right=RR, wheel_radius_left=RL)
    assert m.twist_to_wheels(*m.wheels_to_twist(5.0, 3.0)) == pytest.approx((5.0, 3.0))


def test_r_setter_preserves_the_split():
    """Rescaling the mean radius must keep the measured asymmetry."""
    m = model(wheel_radius_right=RR, wheel_radius_left=RL)
    delta = m.r_delta
    m.r = 0.0520
    assert m.r == pytest.approx(0.0520)
    assert m.r_delta == pytest.approx(delta)


def test_split_survives_a_dict_roundtrip():
    """to_dict/from_dict must not lose the per-wheel radii."""
    m = MotionModel.from_dict(model(wheel_radius_right=RR, wheel_radius_left=RL).to_dict())
    assert (m.r_right, m.r_left) == pytest.approx((RR, RL))


def test_unsplit_model_writes_no_split_keys():
    """An unsplit model must keep motion_model.yaml clean."""
    assert 'wheel_radius_right' not in model().to_dict()


def test_from_dict_falls_back_to_shared_radius():
    """A YAML without the split keys must still load."""
    m = MotionModel.from_dict({'wheel_radius': R, 'wheelbase': L})
    assert m.r_right == m.r_left == pytest.approx(R)


def test_rejects_non_positive_radius():
    """A zero or negative radius must raise."""
    with pytest.raises(ValueError):
        MotionModel(wheel_radius=R, wheelbase=L, wheel_radius_left=0.0)


def test_Q_stays_symmetric_psd_with_a_split():
    """Q_k must remain a valid covariance with asymmetric radii."""
    Q = model(wheel_radius_right=RR, wheel_radius_left=RL).Q((0.0, 0.0, 0.4), 3.0, 2.5, 0.02)
    assert Q == pytest.approx(Q.T)
    assert np.linalg.eigvalsh(Q).min() >= -1e-15