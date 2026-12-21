"""Quadruple-tank benchmark for notebook 04: plant, controllers, closed-loop runner, animation.

Plant: K.H. Johansson, "The quadruple-tank process: a multivariable laboratory process with an
adjustable zero", IEEE Trans. Control Systems Technology 8(3) (2000) 456-465, Eq. (1).
Parameters and the minimum-phase operating point P- are the paper's Tables I-II, as quoted in
Q. Saeed, V. Uddin, R. Katebi, "Multivariable predictive PID control for quadruple tank",
World Academy of Science, Engineering and Technology (2010), Table II, and in arXiv:1901.03315.
Everything marked "chosen" below is chosen for this repo and is not from those papers.

Helper code for the notebooks only; the ``wrforest`` package never imports it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------- plant (Johansson 2000)
A = (28.0, 32.0, 28.0, 32.0)  # tank cross-sections [cm^2], Table I
a = (0.071, 0.057, 0.071, 0.057)  # outlet holes [cm^2], Table I
KC = 0.50  # level sensor gain [V/cm], Table I
G = 981.0  # [cm/s^2], Table I
P_MINUS = {  # minimum-phase operating point P-, Table II
    "h0": (12.4, 12.7, 1.8, 1.4),  # [cm]
    "v0": (3.00, 3.00),  # [V]
    "k": (3.33, 3.35),  # pump gains [cm^3/(V s)]
    "gamma": (0.70, 0.60),  # valve split ratios
}
PI_MINUS = {"K": (3.0, 2.7), "Ti": (30.0, 40.0)}  # decentralised PI for P- (Johansson 2000)


@dataclass(frozen=True)
class Plant:
    """Quadruple-tank parameters. Defaults: Johansson (2000), operating point P-."""

    k1: float = P_MINUS["k"][0]
    k2: float = P_MINUS["k"][1]
    gamma1: float = P_MINUS["gamma"][0]
    gamma2: float = P_MINUS["gamma"][1]
    v_min: float = 0.0  # chosen: pump voltage limits [V]
    v_max: float = 10.0
    h_max: float = 30.0  # chosen: tank height [cm]; levels are clipped to [0, h_max]

    def deriv(self, h: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Right-hand side of Johansson (2000) Eq. (1); h in cm, v in V, result in cm/s."""
        q = [a[i] * math.sqrt(2.0 * G * max(h[i], 0.0)) for i in range(4)]
        return np.array(
            [
                (-q[0] + q[2] + self.gamma1 * self.k1 * v[0]) / A[0],
                (-q[1] + q[3] + self.gamma2 * self.k2 * v[1]) / A[1],
                (-q[2] + (1.0 - self.gamma2) * self.k2 * v[1]) / A[2],
                (-q[3] + (1.0 - self.gamma1) * self.k1 * v[0]) / A[3],
            ]
        )

    def step(self, h: np.ndarray, v: np.ndarray, dt: float, n_sub: int = 6) -> np.ndarray:
        """Advance ``dt`` seconds with the input held (RK4, ``n_sub`` sub-steps)."""
        hs = dt / n_sub
        for _ in range(n_sub):
            k1 = self.deriv(h, v)
            k2 = self.deriv(h + 0.5 * hs * k1, v)
            k3 = self.deriv(h + 0.5 * hs * k2, v)
            k4 = self.deriv(h + hs * k3, v)
            h = np.clip(h + hs / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, self.h_max)
        return h

    def step_batch(self, h: np.ndarray, v: np.ndarray, dt: float, n_sub: int = 2) -> np.ndarray:
        """Vectorised RK4 step for a batch, h (B, 4), v (B, 2); used inside NMPC."""
        area, hole = np.array(A), np.array(a)
        mix = np.array(
            [
                [self.gamma1 * self.k1, 0.0],
                [0.0, self.gamma2 * self.k2],
                [0.0, (1.0 - self.gamma2) * self.k2],
                [(1.0 - self.gamma1) * self.k1, 0.0],
            ]
        )
        inflow = (v @ mix.T) / area
        # outflow of every tank, plus tanks 3 and 4 draining into tanks 1 and 2
        drain = (
            np.array([[-1, 0, 1, 0], [0, -1, 0, 1], [0, 0, -1, 0], [0, 0, 0, -1]]) / area[:, None]
        ).T
        scale = hole * math.sqrt(2.0 * G)

        def f(x: np.ndarray) -> np.ndarray:
            return inflow + (scale * np.sqrt(np.maximum(x, 0.0))) @ drain

        hs = dt / n_sub
        for _ in range(n_sub):
            k1 = f(h)
            k2 = f(h + 0.5 * hs * k1)
            k3 = f(h + 0.5 * hs * k2)
            k4 = f(h + hs * k3)
            h = np.clip(h + hs / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0, self.h_max)
        return h

    def equilibrium(self, v: np.ndarray) -> np.ndarray:
        """Steady-state levels for constant pump voltages ``v`` (closed form of Eq. (1))."""
        q3 = (1.0 - self.gamma2) * self.k2 * v[1]
        q4 = (1.0 - self.gamma1) * self.k1 * v[0]
        q1 = self.gamma1 * self.k1 * v[0] + q3
        q2 = self.gamma2 * self.k2 * v[1] + q4
        flows = (q1, q2, q3, q4)
        return np.array([q**2 / (2.0 * G * ai**2) for q, ai in zip(flows, a, strict=True)])


@dataclass(frozen=True)
class Setup:
    """Sampling, noise and scenario settings. All values are chosen for this repo."""

    ts: float = 3.0  # control sample time [s]
    noise: float = 0.05  # level sensor noise, std [cm]
    horizon: int = 5  # H: look-ahead of the learned inverse model [samples]
    tau_ref: float = 60.0  # time constant of the desired closed-loop response [s]
    setpoints: tuple[tuple[float, float, float], ...] = (  # (time [s], r1, r2) [cm]
        (0.0, 12.4, 12.7),
        (60.0, 16.0, 12.7),
        (360.0, 16.0, 16.0),
        (660.0, 10.0, 14.0),
        (960.0, 8.0, 9.0),
    )
    duration: float = 1260.0  # [s]
    fault_time: float = 360.0  # pump-1 degradation starts here (fault scenario) [s]
    fault_k1_factor: float = 0.7  # k1 drops to 70 % (fault scenario)

    def reference(self, t: float) -> np.ndarray:
        """Piecewise-constant set points for tanks 1 and 2 at time ``t``."""
        r = self.setpoints[0][1:]
        for t0, r1, r2 in self.setpoints:
            if t >= t0:
                r = (r1, r2)
        return np.array(r, dtype=float)


# ---------------------------------------------------------------- identification data
def excitation_run(
    plant: Plant, setup: Setup, duration: float, seed: int, v_range: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Open-loop experiment: random piecewise-constant pump voltages (chosen design).

    Each pump holds a uniform random voltage in ``v_range`` for a random 15-120 s, independently.
    Returns measured levels (N+1, 4) and applied voltages (N, 2), sampled every ``setup.ts``.
    """
    rng = np.random.default_rng(seed)
    n = round(duration / setup.ts)
    v = np.empty((n, 2))
    for j in range(2):
        k = 0
        while k < n:
            hold = int(rng.uniform(15.0, 120.0) / setup.ts) + 1
            v[k : k + hold, j] = rng.uniform(*v_range)
            k += hold
    h = np.empty((n + 1, 4))
    h[0] = plant.equilibrium(np.array(P_MINUS["v0"]))
    for k in range(n):
        h[k + 1] = plant.step(h[k], v[k], setup.ts)
    return h + rng.normal(0.0, setup.noise, h.shape), v


def inverse_dataset(h: np.ndarray, v: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-model samples: x = [h(k), h1(k+H), h2(k+H)], y = mean pump voltage over [k, k+H)."""
    n = len(v) - horizon + 1
    X = np.hstack([h[:n], h[horizon : horizon + n, :2]])
    Y = np.stack([v[k : k + horizon].mean(axis=0) for k in range(n)])
    return X, Y


# ---------------------------------------------------------------- controllers
class Controller:
    """Interface: ``__call__(t, h_meas, r) -> v`` (pump voltages)."""

    name = "controller"

    def reset(self) -> None:
        """Clear internal state before a run."""

    def __call__(self, t: float, h: np.ndarray, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class PIController(Controller):
    """Decentralised PI, pairing v1-y1 and v2-y2, on sensor voltages y = kc h (Johansson 2000).

    ``v = v0 + K (e + (1/Ti) int e dt)`` with e = kc (r - h); integration stops while the
    output saturates (anti-windup; chosen).
    """

    def __init__(self, plant: Plant, setup: Setup, K=PI_MINUS["K"], Ti=PI_MINUS["Ti"]) -> None:
        self.plant, self.ts = plant, setup.ts
        self.K, self.Ti = np.array(K), np.array(Ti)
        self.name = "PI (Johansson)"
        self.reset()

    def reset(self) -> None:
        self.integral = np.zeros(2)

    def __call__(self, t: float, h: np.ndarray, r: np.ndarray) -> np.ndarray:
        e = KC * (r - h[:2])
        raw = np.array(P_MINUS["v0"]) + self.K * (e + self.integral / self.Ti)
        v = np.clip(raw, self.plant.v_min, self.plant.v_max)
        self.integral += np.where(raw == v, e * self.ts, 0.0)
        return v


class NMPCController(Controller):
    """Nonlinear MPC with the exact plant model (model-based reference, chosen design).

    Minimises sum ||h12 - r||^2 + lam ||dv||^2 over ``n_pred`` prediction steps of ``pred_dt``
    seconds (60 s horizon), with ``n_blocks`` piecewise-constant input moves (move blocking).
    SLSQP with bounds and a batched finite-difference gradient, warm-started; the first move is
    applied every ``ts`` (receding horizon). Offset-free by output-bias correction, as in
    industrial DMC: a parallel model is driven by the applied inputs, and the filtered mismatch
    ``d = h_measured - h_model`` is added to every prediction made from the model state.
    """

    def __init__(
        self,
        model: Plant,
        setup: Setup,
        n_pred: int = 10,
        n_blocks: int = 3,
        lam: float = 0.5,
        pred_dt: float = 6.0,
        bias_gain: float = 1.0,
        max_solver_iter: int = 50,
    ) -> None:
        self.model, self.ts, self.pred_dt = model, setup.ts, pred_dt
        self.n_pred, self.n_blocks, self.lam = n_pred, n_blocks, lam
        self.bias_gain, self.max_solver_iter = bias_gain, max_solver_iter
        self.block = np.array_split(np.arange(n_pred), n_blocks)
        self.name = "NMPC (exact model)"
        self.reset()

    def reset(self) -> None:
        self.u_prev = np.array(P_MINUS["v0"])
        self.z0 = np.tile(self.u_prev, self.n_blocks)
        self.h_model: np.ndarray | None = None
        self.bias = np.zeros(4)

    def _costs(self, Z: np.ndarray, h0: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Cost for a batch of decision vectors Z (B, 2 n_blocks)."""
        U = Z.reshape(len(Z), self.n_blocks, 2)
        h = np.repeat(h0[None, :], len(Z), axis=0)
        J, last = np.zeros(len(Z)), np.repeat(self.u_prev[None, :], len(Z), axis=0)
        for b, idx in enumerate(self.block):
            J += self.lam * np.sum((U[:, b] - last) ** 2, axis=1)
            last = U[:, b]
            for _ in idx:
                h = self.model.step_batch(h, U[:, b], self.pred_dt, n_sub=1)
                J += np.sum((h[:, :2] + self.bias[:2] - r) ** 2, axis=1)
        return J

    def _fun_jac(self, z: np.ndarray, h0: np.ndarray, r: np.ndarray) -> tuple[float, np.ndarray]:
        eps = 1e-4
        Z = np.vstack([z, z + eps * np.eye(len(z))])
        J = self._costs(Z, h0, r)
        return float(J[0]), (J[1:] - J[0]) / eps

    def __call__(self, t: float, h: np.ndarray, r: np.ndarray) -> np.ndarray:
        if self.h_model is None:
            self.h_model = h.copy()
        self.bias += self.bias_gain * (h - self.h_model - self.bias)
        h = self.h_model
        bounds = [(self.model.v_min, self.model.v_max)] * (2 * self.n_blocks)
        res = minimize(
            self._fun_jac, self.z0, args=(h, r), jac=True, method="SLSQP", bounds=bounds,
            options={"maxiter": self.max_solver_iter, "ftol": 1e-6},
        )  # fmt: skip
        z = np.clip(res.x, self.model.v_min, self.model.v_max)
        self.z0 = z  # warm start (blocks are longer than one sample)
        self.u_prev = z[:2]
        self.h_model = self.model.step(h, z[:2], self.ts)
        return z[:2]


class InverseModelController(Controller):
    """Learned feedforward + Johansson's PI feedback (chosen design, same for every model).

    Desired levels H samples ahead follow a first-order reference model,
    ``h_des = h + (r - h) (1 - exp(-H ts / tau_ref))``. The learned inverse model maps
    ``[h, h_des]`` to the pump voltages that produce that change (feedforward). The decentralised
    PI of :class:`PIController`, with the operating-point voltage v0 replaced by the
    feedforward, closes the loop. ``on_sample``, if given, receives every completed
    inverse-model sample ``(x, y)`` seen in closed loop (used for online weighting).
    """

    def __init__(
        self,
        name: str,
        predict: Callable[[np.ndarray], np.ndarray],
        plant: Plant,
        setup: Setup,
        on_sample: Callable[[np.ndarray, np.ndarray], None] | None = None,
        K: tuple[float, float] = PI_MINUS["K"],
        Ti: tuple[float, float] = PI_MINUS["Ti"],
    ) -> None:
        self.name, self.predict, self.plant, self.setup = name, predict, plant, setup
        self.beta = 1.0 - math.exp(-setup.horizon * setup.ts / setup.tau_ref)
        self.K, self.Ti = np.array(K), np.array(Ti)
        self.on_sample = on_sample
        self.reset()

    def reset(self) -> None:
        self.integral = np.zeros(2)
        self.h_hist: list[np.ndarray] = []
        self.v_hist: list[np.ndarray] = []

    def __call__(self, t: float, h: np.ndarray, r: np.ndarray) -> np.ndarray:
        H = self.setup.horizon
        self.h_hist.append(h)
        if self.on_sample is not None and len(self.v_hist) >= H:
            x = np.concatenate([self.h_hist[-H - 1], h[:2]])
            self.on_sample(x, np.mean(self.v_hist[-H:], axis=0))
        h_des = h[:2] + (r - h[:2]) * self.beta
        ff = self.predict(np.concatenate([h, h_des])[None, :])[0]
        e = KC * (r - h[:2])
        raw = ff + self.K * (e + self.integral / self.Ti)
        v = np.clip(raw, self.plant.v_min, self.plant.v_max)
        self.integral += np.where(raw == v, e * self.setup.ts, 0.0)
        self.v_hist.append(v)
        return v


# ---------------------------------------------------------------- closed loop
@dataclass
class Run:
    """Closed-loop trajectories sampled every ``ts`` (true levels, without sensor noise)."""

    name: str
    t: np.ndarray
    h: np.ndarray  # (N+1, 4)
    v: np.ndarray  # (N, 2)
    r: np.ndarray  # (N, 2)
    step_time: np.ndarray  # controller compute time per step [s]
    extra: dict[str, list[float]] = field(default_factory=dict)


def simulate(
    controller: Controller,
    plant: Plant,
    setup: Setup,
    *,
    fault: bool = False,
    seed: int = 0,
    after_step: Callable[[int], None] | None = None,
) -> Run:
    """Run one closed-loop scenario. With ``fault``, k1 drops at ``setup.fault_time``."""
    rng = np.random.default_rng(seed)
    n = round(setup.duration / setup.ts)
    h = np.empty((n + 1, 4))
    h[0] = plant.equilibrium(np.array(P_MINUS["v0"]))
    v, r, dt = np.empty((n, 2)), np.empty((n, 2)), np.empty(n)
    faulty = replace(plant, k1=plant.k1 * setup.fault_k1_factor)
    controller.reset()
    for k in range(n):
        t = k * setup.ts
        r[k] = setup.reference(t)
        meas = h[k] + rng.normal(0.0, setup.noise, 4)
        t0 = time.perf_counter()
        v[k] = controller(t, meas, r[k])
        dt[k] = time.perf_counter() - t0
        active = faulty if fault and t >= setup.fault_time else plant
        h[k + 1] = active.step(h[k], v[k], setup.ts)
        if after_step is not None:
            after_step(k)
    return Run(controller.name, np.arange(n + 1) * setup.ts, h, v, r, dt)


def metrics(run: Run, setup: Setup) -> dict[str, float]:
    """Tracking and effort metrics over the whole run (definitions chosen for this repo).

    IAE = sum |r - h| ts over tanks 1-2 [cm s]; max overshoot past each new set point [cm];
    total variation of the pump voltages [V]; mean controller time per step [ms].
    """
    e = run.r - run.h[1:, :2]
    overshoot = 0.0
    times = [s[0] for s in setup.setpoints[1:]] + [setup.duration]
    for (t0, *_), t1 in zip(setup.setpoints[1:], times[1:], strict=True):
        k0, k1 = int(t0 / setup.ts), int(t1 / setup.ts)
        step = run.r[k0] - run.h[k0, :2]
        for j in range(2):
            if abs(step[j]) > 1e-9:
                overshoot = max(overshoot, float(np.max(-e[k0:k1, j] * np.sign(step[j]))))
    return {
        "IAE [cm s]": float(np.sum(np.abs(e)) * setup.ts),
        "max overshoot [cm]": max(overshoot, 0.0),
        "input variation [V]": float(np.sum(np.abs(np.diff(run.v, axis=0)))),
        "time per step [ms]": float(1e3 * np.mean(run.step_time)),
    }


# ---------------------------------------------------------------- online weighting (extension)
class OnlineWeighting:
    """Feeds closed-loop samples to ``partial_fit_weights`` (wrforest extension; chosen schedule).

    Every ``every`` control steps, once ``min_samples`` samples exist, one LMS pass runs over the
    latest ``window`` samples. The trees stay fixed; only weights and intercept change.
    ``weight_sum`` records the per-output sum of tree weights after every step.
    """

    def __init__(self, model, every: int = 5, window: int = 60, min_samples: int = 20) -> None:
        self.model, self.every, self.window, self.min_samples = model, every, window, min_samples
        self.X: list[np.ndarray] = []
        self.Y: list[np.ndarray] = []
        self.weight_sum: list[np.ndarray] = []

    def on_sample(self, x: np.ndarray, y: np.ndarray) -> None:
        """Store one completed inverse-model sample from the loop."""
        self.X.append(x)
        self.Y.append(y)

    def after_step(self, k: int) -> None:
        """Run the scheduled LMS pass and record the weight sums."""
        if k % self.every == 0 and len(self.X) >= self.min_samples:
            self.model.partial_fit_weights(
                np.array(self.X[-self.window :]), np.array(self.Y[-self.window :])
            )
        self.weight_sum.append(self.model.weights_.sum(axis=1).copy())


# ---------------------------------------------------------------- animation
_TANK_XY = {2: (0.05, 0.58), 3: (0.55, 0.58), 0: (0.05, 0.05), 1: (0.55, 0.05)}  # Fig. 1 layout
_TANK_W, _TANK_H = 0.4, 0.37


def animate_runs(
    runs: list[Run],
    plant: Plant,
    *,
    stride: int = 8,
    extra: tuple[str, dict[str, np.ndarray]] | None = None,
    interval: int = 100,
):
    """Animate tank levels for several runs side by side, plus level traces with a time cursor.

    Top row: one schematic per run (tanks 3-4 on top, 1-2 below, as in Johansson's Fig. 1);
    water in blue, set points of tanks 1-2 as red lines, pump voltages as text. Bottom: h1 and h2
    for every run. ``extra = (ylabel, {name: series})`` adds a third panel (e.g. weight sums).
    Returns a ``matplotlib.animation.FuncAnimation``.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle

    n_rows = 3 if extra else 2
    fig = plt.figure(figsize=(3.2 * len(runs), 3.0 + 2.2 * (n_rows - 1)), dpi=60)
    gs = fig.add_gridspec(n_rows, len(runs), height_ratios=[1.4] + [1.0] * (n_rows - 1))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    t = runs[0].t
    frames = range(0, len(t) - 1, stride)
    water, labels, sp_lines = [], [], []
    for i, run in enumerate(runs):
        ax = fig.add_subplot(gs[0, i])
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], title=run.name)
        ax.title.set_color(colors[i % len(colors)])
        rects, lines = [], []
        for j in range(4):
            x0, y0 = _TANK_XY[j]
            ax.add_patch(Rectangle((x0, y0), _TANK_W, _TANK_H, fill=False, lw=1.2))
            rect = Rectangle((x0, y0), _TANK_W, 0.0, color="tab:blue", alpha=0.6)
            ax.add_patch(rect)
            rects.append(rect)
            ax.text(x0 + 0.02, y0 + _TANK_H - 0.07, f"T{j + 1}", fontsize=8)
            if j < 2:
                (ln,) = ax.plot([x0, x0 + _TANK_W], [y0, y0], "r--", lw=1.2)
                lines.append(ln)
        water.append(rects)
        sp_lines.append(lines)
        labels.append(ax.text(0.5, 0.48, "", ha="center", va="center", fontsize=8))
    ax_h = fig.add_subplot(gs[1, :])
    for i, run in enumerate(runs):
        c = colors[i % len(colors)]
        ax_h.plot(run.t, run.h[:, 0], color=c, lw=1.2, label=f"{run.name}")
        ax_h.plot(run.t, run.h[:, 1], color=c, lw=1.2, ls=":")
    ax_h.step(t[:-1], runs[0].r[:, 0], "k--", lw=0.8, where="post", label="set points")
    ax_h.step(t[:-1], runs[0].r[:, 1], "k--", lw=0.8, where="post")
    ax_h.set(xlabel="time [s]", ylabel="level [cm]  (solid h1, dotted h2)")
    ax_h.legend(fontsize=7, ncol=len(runs) + 1, loc="upper right")
    cursors = [ax_h.axvline(0.0, color="grey", lw=1)]
    if extra:
        ax_e = fig.add_subplot(gs[2, :], sharex=ax_h)
        for name, series in extra[1].items():
            ax_e.plot(t[: len(series)], series, label=name)
        ax_e.set(xlabel="time [s]", ylabel=extra[0])
        ax_e.legend(fontsize=7)
        cursors.append(ax_e.axvline(0.0, color="grey", lw=1))
    fig.tight_layout()

    def draw(k: int) -> list:
        for run, rects, lines, label in zip(runs, water, sp_lines, labels, strict=True):
            for j in range(4):
                rects[j].set_height(_TANK_H * min(run.h[k, j] / plant.h_max, 1.0))
            for j in range(2):
                y = _TANK_XY[j][1] + _TANK_H * run.r[k, j] / plant.h_max
                lines[j].set_ydata([y, y])
            label.set_text(f"t = {t[k]:4.0f} s  v1 = {run.v[k, 0]:.2f} V  v2 = {run.v[k, 1]:.2f} V")
        for cur in cursors:
            cur.set_xdata([t[k], t[k]])
        return []

    anim = FuncAnimation(fig, draw, frames=frames, interval=interval, blit=False)
    plt.close(fig)
    return anim
