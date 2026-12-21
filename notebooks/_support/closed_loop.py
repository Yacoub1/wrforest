"""Simulated closed loop of paper Fig. 3 for ``03_closed_loop_control.ipynb`` (SPEC §6).

Every number here that is not from the paper is *chosen for this repo* and only serves the
illustration. The human is a stand-in model, not a model of the paper's participants.

Signal flow per control step::

    human force (world) ──► sensor frame, + payload gravity + sensor bias + noise
        ──► internal force compensation (subtract payload model + bias) ──► wrench f_H
    f_H ──► learned model ──► v_ref ──(+)──► PI ──► u ──► velocity plant ──► v, x
                                       ▲(-)                                │
                                       └────────────── measured v ◄────────┘
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Predictor = Callable[[np.ndarray], np.ndarray]


def estimate_frame(force_sensor: np.ndarray, velocity_world: np.ndarray) -> np.ndarray:
    """Rotation R (world → sensor) that best aligns velocities with forces (Kabsch).

    The recordings give the wrench in the F/T sensor frame and the velocity in the VICON world
    frame; the transform between them was not recorded (``data/README.md``). Assuming the
    applied force points roughly along the motion, R maximises the alignment of the centred
    data: ``force_sensor ≈ R @ (c * velocity_world)``.
    """
    f = force_sensor - force_sensor.mean(axis=0)
    v = velocity_world - velocity_world.mean(axis=0)
    u, _, vt = np.linalg.svd(f.T @ v)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rot: np.ndarray = u @ d @ vt
    return rot


def _skew(a: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def estimate_lever_arm(force: np.ndarray, torque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed lever arm r (sensor frame, m) with ``torque ≈ cross(r, force)``, by least squares.

    Returns ``r`` and the R² of the fit per torque axis.
    """
    a = np.vstack([-_skew(f) for f in force])
    r = np.linalg.lstsq(a, torque.ravel(), rcond=None)[0]
    pred = np.cross(r, force)
    ss_res = ((torque - pred) ** 2).sum(axis=0)
    ss_tot = ((torque - torque.mean(axis=0)) ** 2).sum(axis=0)
    return r, 1.0 - ss_res / ss_tot


@dataclass
class SimConfig:
    """Parameters of the simulation; all chosen for this repo unless noted."""

    dt: float = 0.01  # control period [s] (100 Hz; the paper's control rate is not known)
    duration: float = 30.0  # [s]
    tau: float = 0.3  # first-order velocity lag of the robot [s]
    v_max: float = 0.06  # speed limit [m/s], the HR safety limit from paper §6.1
    gross: tuple[float, float] = (41.0, 0.5)  # PI (P, I) far from target, paper Table 1
    fine: tuple[float, float] = (2.5, 0.0)  # PI (P, I) near target, paper Table 1
    switch_radius: float = 0.02  # XY distance for gain switching [m], paper §5.3 (20 mm)
    k_h: float = 300.0  # human stiffness [N/m]
    k_i: float = 600.0  # human integral effort [N/(m·s)]
    d_h: float = 100.0  # human damping [N·s/m]
    f_max: float = 150.0  # human force limit [N]
    noise: float = 3.0  # force noise, standard deviation [N]
    payload_mass: float = 2.0  # [kg], compensated exactly by the IFC model
    sensor_bias: np.ndarray = field(default_factory=lambda: np.array([5.0, -3.0, 2.0]))  # [N]
    goal_radius: float = 0.02  # "goal reached" when within this distance [m]


def simulate(
    predict: Predictor,
    rot: np.ndarray,
    lever: np.ndarray,
    start: np.ndarray,
    goal: np.ndarray,
    *,
    gain_switching: bool,
    cfg: SimConfig | None = None,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Run one co-manipulation episode; return time series ``t, x, v, v_ref, f_human``.

    ``predict`` maps a wrench row ``[Fx, Fy, Fz, Tx, Ty, Tz]`` (sensor frame, N and N·m) to a
    world-frame velocity ``[vx, vy, vz]`` (m/s).
    """
    cfg = cfg or SimConfig()
    rng = np.random.RandomState(seed)
    n = round(cfg.duration / cfg.dt)
    x = np.asarray(start, dtype=float).copy()
    v = np.zeros(3)
    pi_int = np.zeros(3)
    h_int = np.zeros(3)
    gravity_sensor = rot @ np.array([0.0, 0.0, -9.81 * cfg.payload_mass])
    log: dict[str, list[np.ndarray]] = {"x": [], "v": [], "v_ref": [], "f_human": []}

    for _ in range(n):
        # Human stand-in: spring-damper towards the goal plus effort that builds up while the
        # load lags behind (integral term, with anti-windup at the force limit).
        err = goal - x
        h_int += err * cfg.dt
        f_w = cfg.k_h * err + cfg.k_i * h_int - cfg.d_h * v
        norm = np.linalg.norm(f_w)
        if norm > cfg.f_max:
            f_w *= cfg.f_max / norm
            h_int -= err * cfg.dt
        f_w = f_w + cfg.noise * rng.normal(size=3)

        # Sensor measures human force + payload gravity + bias; IFC removes the known parts.
        f_s = rot @ f_w
        measured = f_s + gravity_sensor + cfg.sensor_bias
        f_h = measured - (gravity_sensor + cfg.sensor_bias)
        wrench = np.concatenate([f_h, np.cross(lever, f_h)])

        v_ref = predict(wrench[np.newaxis, :])[0]
        near = gain_switching and np.linalg.norm(err[:2]) < cfg.switch_radius
        kp, ki = cfg.fine if near else cfg.gross
        e = v_ref - v
        pi_int += e * cfg.dt
        u = kp * e + ki * pi_int
        v = v + cfg.dt / cfg.tau * (u - v)
        speed = np.linalg.norm(v)
        if speed > cfg.v_max:
            v *= cfg.v_max / speed
        x = x + v * cfg.dt

        for key, value in (("x", x), ("v", v), ("v_ref", v_ref), ("f_human", f_w)):
            log[key].append(value.copy())

    out = {key: np.asarray(values) for key, values in log.items()}
    out["t"] = np.arange(1, n + 1) * cfg.dt
    return out


def summarise(run: dict[str, np.ndarray], goal: np.ndarray, cfg: SimConfig | None = None) -> dict:
    """Time to goal (first time within ``goal_radius``; NaN if never), final distance, force."""
    cfg = cfg or SimConfig()
    dist = np.linalg.norm(run["x"] - goal, axis=1)
    reached = np.flatnonzero(dist < cfg.goal_radius)
    return {
        "time to goal [s]": float(run["t"][reached[0]]) if reached.size else float("nan"),
        "final distance [mm]": 1e3 * float(dist[-1]),
        "mean |F_human| [N]": float(np.linalg.norm(run["f_human"], axis=1).mean()),
    }
