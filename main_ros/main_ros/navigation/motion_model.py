"""Puzzlebot motion model (differential drive) and its noise, without ROS.

Model (state s = [sx, sy, sθ], input u = [v, ω]):

    sx,k = sx,k-1 + Δt·v·cos(sθ,k-1)
    sy,k = sy,k-1 + Δt·v·sin(sθ,k-1)
    sθ,k = sθ,k-1 + Δt·ω                    + q_k, q_k ~ N(0, Q_k)

with, from the wheel velocities measured by the encoders (rad/s),

    v = (r_R·ωR + r_L·ωL)/2 and ω = (r_R·ωR - r_L·ωL)/L

Each wheel carries its own radius. They default to the same value, in which
case the equations collapse to the classic v = r(ωR + ωL)/2, ω = r(ωR - ωL)/L.
A radius difference is what makes the robot curve while both wheels are
commanded at the same rate; it is measured from the heading drift of straight
validation runs (analyze_wheel_split.py), since an in-place turn has
ω = 2·ω_wheel·r_mean/L and is blind to it.

Noise (measured with motion_noise_analysis): the velocity of each wheel, in
steady state, has a standard deviation that increases with speed:

    σ_wheel(|ω_wheel|) = σ0 + k·|ω_wheel|   [rad/s]

Q_k is obtained by propagating the wheel noise through the model:

    Σ_w = diag(σ_R², σ_L²)
    J = ∂h/∂[ωR, ωL] = (Δt/2)·[[r_R·cosθ, r_L·cosθ],
                                [r_R·sinθ, r_L·sinθ],
                                [2·r_R/L,  -2·r_L/L]]
    Q_k = α · J Σ_w Jᵀ

α (consistency factor, 1 by default) is adjusted with the tape-measure
validation: the encoder noise does not see systematic errors (wheel slip,
radius or wheelbase bias), so normally α > 1.  Removing a radius bias with the
per-wheel split should let α come down.

Increment model (noise_model = 'increment', used when any a_* is given):
the variance is proportional to how far the robot moved in the step, so it
adds up the same whatever the EKF rate and is exactly zero while the robot is
still.  With Δs = (r_R·ωR + r_L·ωL)·Δt/2 and Δθ = (r_R·ωR − r_L·ωL)·Δt/L,

    var(Δs) = a_ss·|Δs| + a_st·|Δθ|        [m²]
    var(Δθ) = a_ts·|Δs| + a_tt·|Δθ|        [rad²]
    B = [[cosθ, 0], [sinθ, 0], [0, 1]]
    Q_k = α · B·diag(var(Δs), var(Δθ))·Bᵀ

a_ts and a_ss come from repeated straight runs (heading and along-track
scatter per metre), a_tt from repeated in-place turns (heading scatter per
radian turned).  The scatter is taken around the mean error, after the
systematic part (r_R, r_L, L) has been calibrated out.
"""

import math

import numpy as np
import yaml


def wrap(a):
    """Angle a wrapped to (-π, π] (equivalent to MATLAB wrapToPi)."""
    return math.atan2(math.sin(a), math.cos(a))


class MotionModel:
    """Physical parameters + wheel noise model."""

    def __init__(self, wheel_radius=0.05, wheelbase=0.19, sigma0=(0.0, 0.0),
                 k=(0.0, 0.0), alpha=1.0, min_sigma=1e-3,
                 wheel_radius_right=None, wheel_radius_left=None,
                 a_ss=None, a_st=None, a_ts=None, a_tt=None):
        rR = wheel_radius if wheel_radius_right is None else wheel_radius_right
        rL = wheel_radius if wheel_radius_left is None else wheel_radius_left
        if rR <= 0 or rL <= 0 or wheelbase <= 0:
            raise ValueError('wheel radii and wheelbase must be > 0')
        self.r_right = float(rR)
        self.r_left = float(rL)
        self.L = float(wheelbase)
        # (right, left)
        self.sigma0 = tuple(float(v) for v in sigma0)
        self.k = tuple(float(v) for v in k)
        self.alpha = float(alpha)
        self.min_sigma = float(min_sigma)
        inc = (a_ss, a_st, a_ts, a_tt)
        self.noise_model = 'increment' if any(v is not None for v in inc) else 'wheel_sigma'
        self.a_ss, self.a_st, self.a_ts, self.a_tt = (float(v or 0.0) for v in inc)

    # ------------------------------------------------------------- radii
    @property
    def r(self):
        """Mean wheel radius. Setting it rescales both wheels, keeping the split."""
        return 0.5 * (self.r_right + self.r_left)

    @r.setter
    def r(self, value):
        value = float(value)
        if value <= 0:
            raise ValueError('wheel_radius must be > 0')
        half = 0.5 * self.r_delta
        self.r_right = value + half
        self.r_left = value - half

    @property
    def r_delta(self):
        """r_R - r_L. Negative means the left wheel is larger (robot veers right)."""
        return self.r_right - self.r_left

    # ------------------------------------------------------------ kinematics
    def wheels_to_twist(self, wR, wL):
        vR = self.r_right * wR
        vL = self.r_left * wL
        v = (vR + vL) / 2.0
        w = (vR - vL) / self.L
        return v, w

    def twist_to_wheels(self, v, w):
        wR = (v + w * self.L / 2.0) / self.r_right
        wL = (v - w * self.L / 2.0) / self.r_left
        return wR, wL

    def predict_mean(self, s, v, w, dt):
        """h(s_{k-1}, u_k): Euler integration."""
        x, y, th = s
        return np.array([x + dt * v * math.cos(th),
                         y + dt * v * math.sin(th),
                         wrap(th + dt * w)])

    @staticmethod
    def jacobian_state(s, v, dt):
        """H_k = ∂h/∂s_{k-1}."""
        th = s[2]
        return np.array([[1.0, 0.0, -dt * v * math.sin(th)],
                         [0.0, 1.0, dt * v * math.cos(th)],
                         [0.0, 0.0, 1.0]])

    def jacobian_wheels(self, s, dt):
        th = s[2]
        c, sn = math.cos(th), math.sin(th)
        h = dt / 2.0
        rR, rL, L = self.r_right, self.r_left, self.L
        return np.array([[h * rR * c, h * rL * c],
                         [h * rR * sn, h * rL * sn],
                         [h * 2.0 * rR / L, -h * 2.0 * rL / L]])

    # ----------------------------------------------------------------- noise
    def wheel_sigma(self, wR, wL):
        sR = self.sigma0[0] + self.k[0] * abs(wR)
        sL = self.sigma0[1] + self.k[1] * abs(wL)
        return max(sR, self.min_sigma), max(sL, self.min_sigma)

    def Q(self, s, wR, wL, dt):
        """Process noise of one step (see the module docstring for both models)."""
        if self.noise_model == 'increment':
            return self.Q_increment(s, wR, wL, dt)
        # Legacy: Q_k = α·J·diag(σR², σL²)·Jᵀ. Depends on the step rate, and with the
        # robot still (ω = 0) σ = σ0 keeps inflating P.
        sR, sL = self.wheel_sigma(wR, wL)
        J = self.jacobian_wheels(s, dt)
        return self.alpha * J @ np.diag([sR ** 2, sL ** 2]) @ J.T

    def Q_increment(self, s, wR, wL, dt):
        dsR = self.r_right * wR * dt
        dsL = self.r_left * wL * dt
        ds = 0.5 * (dsR + dsL)
        dth = (dsR - dsL) / self.L
        var_s = self.a_ss * abs(ds) + self.a_st * abs(dth)
        var_t = self.a_ts * abs(ds) + self.a_tt * abs(dth)
        c, sn = math.cos(s[2]), math.sin(s[2])
        B = np.array([[c, 0.0], [sn, 0.0], [0.0, 1.0]])
        return self.alpha * B @ np.diag([var_s, var_t]) @ B.T

    # ----------------------------------------------------------------- files
    def to_dict(self):
        d = {'wheel_radius': self.r, 'wheelbase': self.L,
             'sigma0_right': self.sigma0[0], 'sigma0_left': self.sigma0[1],
             'k_right': self.k[0], 'k_left': self.k[1],
             'alpha': self.alpha, 'min_sigma': self.min_sigma}
        # only write the split when there is one, so existing files stay clean
        if self.r_delta != 0.0:
            d['wheel_radius_right'] = self.r_right
            d['wheel_radius_left'] = self.r_left
        if self.noise_model == 'increment':
            d.update({'a_ss': self.a_ss, 'a_st': self.a_st,
                      'a_ts': self.a_ts, 'a_tt': self.a_tt})
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d.get('wheel_radius', 0.05), d.get('wheelbase', 0.19),
                   (d.get('sigma0_right', 0.0), d.get('sigma0_left', 0.0)),
                   (d.get('k_right', 0.0), d.get('k_left', 0.0)),
                   d.get('alpha', 1.0), d.get('min_sigma', 1e-3),
                   d.get('wheel_radius_right'), d.get('wheel_radius_left'),
                   d.get('a_ss'), d.get('a_st'), d.get('a_ts'), d.get('a_tt'))

    @classmethod
    def load(cls, path):
        with open(str(path)) as f:
            d = yaml.safe_load(f)
        return cls.from_dict(d.get('motion_model', d))


def dead_reckon(model, t, wR, wL, s0=(0.0, 0.0, 0.0), P0=None):
    """Integrate encoder series (same length) and propagate Σ with Q_k.

    Returns (s_final, Σ_final, trajectory Nx3). Uses the real Δt between samples;
    Δt <= 0 or > 0.5 s (a gap in the data) is skipped to avoid inventing motion.
    """
    s = np.array(s0, dtype=float)
    P = np.zeros((3, 3)) if P0 is None else np.array(P0, dtype=float)
    traj = [s.copy()]
    for i in range(1, len(t)):
        dt = float(t[i] - t[i - 1])
        if dt <= 0 or dt > 0.5:
            continue
        # Interval input = velocity measured at the start of the interval
        v, w = model.wheels_to_twist(wR[i - 1], wL[i - 1])
        H = model.jacobian_state(s, v, dt)
        Qk = model.Q(s, wR[i - 1], wL[i - 1], dt)
        s = model.predict_mean(s, v, w, dt)
        P = H @ P @ H.T + Qk
        traj.append(s.copy())
    return s, P, np.array(traj)