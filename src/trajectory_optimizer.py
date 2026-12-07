"""Real-time Trajectory Optimization Pipeline for SO-101 Imitation Learning (ACT).

Combines three stages:
1. Temporal Ensembling across overlapping ACT action chunks.
2. Minimum-Jerk / Smoothness Quadratic Program (QP) with Cholesky caching &
   kinematic constraint projection.
3. Online Kinematic Safety Filter enforcing position, velocity, acceleration,
   and max-delta-from-state limits before commands reach the SO-101 servos.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OptimizationResult:
    """Output of a single trajectory optimization control tick."""

    raw_action: np.ndarray
    ensembled_action: np.ndarray
    qp_action: np.ndarray
    opt_action: np.ndarray
    opt_horizon: np.ndarray | None
    opt_time_ms: float
    safety_flags: dict[str, bool] = field(default_factory=dict)


class TemporalEnsembler:
    """Exponentially-weighted blending of overlapping ACT action chunks.

    For each future offset `h` from current `step`, blends all stored chunks
    that cover `step + h` with weight `exp(-coeff * chunk_age)`.
    """

    def __init__(self, coeff: float = 0.01, max_history: int = 128) -> None:
        self.coeff = float(coeff)
        self.max_history = int(max_history)
        # List of (start_step, chunk_array[H, D])
        self._chunks: list[tuple[int, np.ndarray]] = []
        self._latest_chunk: tuple[int, np.ndarray] | None = None

    def reset(self) -> None:
        self._chunks.clear()
        self._latest_chunk = None

    def add_chunk(self, start_step: int, chunk: np.ndarray) -> None:
        arr = np.asarray(chunk, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D action chunk (H, D), got shape {arr.shape}")
        self._chunks.append((int(start_step), arr.copy()))
        self._latest_chunk = (int(start_step), arr.copy())
        if len(self._chunks) > self.max_history:
            self._chunks = self._chunks[-self.max_history :]

    def _prune(self, current_step: int) -> None:
        self._chunks = [
            (s, c) for (s, c) in self._chunks if s + c.shape[0] > current_step
        ]

    def get_raw_action(self, step: int) -> np.ndarray:
        """Return the unblended action from the most recently added chunk."""
        if self._latest_chunk is None:
            raise RuntimeError("No action chunks have been added yet.")
        start_step, chunk = self._latest_chunk
        idx = int(np.clip(step - start_step, 0, chunk.shape[0] - 1))
        return chunk[idx].copy()

    def get_ensembled_horizon(
        self, step: int, horizon: int, enabled: bool = True
    ) -> np.ndarray:
        """Return a `(horizon, D)` reference trajectory starting at `step`."""
        if not self._chunks:
            raise RuntimeError("No action chunks have been added yet.")
        self._prune(step)
        if not self._chunks:
            # Fallback to holding last action from latest chunk
            assert self._latest_chunk is not None
            last_act = self._latest_chunk[1][-1]
            return np.repeat(last_act[None, :], horizon, axis=0)

        if not enabled or len(self._chunks) == 1:
            start_step, chunk = self._chunks[-1]
            out = np.empty((horizon, chunk.shape[1]), dtype=np.float64)
            for h in range(horizon):
                idx = int(np.clip((step + h) - start_step, 0, chunk.shape[0] - 1))
                out[h] = chunk[idx]
            return out

        dim = self._chunks[-1][1].shape[1]
        out = np.zeros((horizon, dim), dtype=np.float64)
        for h in range(horizon):
            target_step = step + h
            w_sum = 0.0
            acc = np.zeros(dim, dtype=np.float64)
            for start_step, chunk in self._chunks:
                idx = target_step - start_step
                if 0 <= idx < chunk.shape[0]:
                    age = max(0, step - start_step)
                    w = float(np.exp(-self.coeff * age))
                    acc += w * chunk[idx]
                    w_sum += w
            if w_sum > 0.0:
                out[h] = acc / w_sum
            else:
                out[h] = out[h - 1] if h > 0 else self._chunks[-1][1][-1]
        return out


def _finite_diff_matrix(n: int, order: int) -> np.ndarray:
    """Build `(n - order, n)` finite difference matrix of given order."""
    if n <= order:
        return np.zeros((0, n), dtype=np.float64)
    mat = np.eye(n, dtype=np.float64)
    for _ in range(order):
        mat = np.diff(mat, axis=0)
    return mat


class MinimumJerkQPOptimizer:
    """Fast Cholesky-cached Minimum-Jerk Quadratic Program trajectory smoother.

    Minimizes for each joint j over horizon H:
        0.5 * w_track * ||q - q_ref||^2
      + 0.5 * w_vel   * ||D1 q / dt||^2
      + 0.5 * w_acc   * ||D2 q / dt^2||^2
      + 0.5 * w_jerk  * ||D3 q / dt^3||^2
      + 0.5 * w_pos0  * (q[0] - q_curr)^2
      + 0.5 * w_vel0  * ((q[1] - q[0]) / dt - dq_curr)^2

    Optionally refines with projected proximal iterations to respect
    position and velocity box constraints over the horizon.
    """

    def __init__(
        self,
        num_joints: int = 6,
        horizon: int = 30,
        w_track: float = 1.0,
        w_vel: float = 0.05,
        w_acc: float = 0.5,
        w_jerk: float = 2.0,
        w_init_pos: float = 20.0,
        w_init_vel: float = 5.0,
        joint_track_scale: list[float] | None = None,
        joint_smooth_scale: list[float] | None = None,
        admm_iterations: int = 8,
        pos_min: np.ndarray | None = None,
        pos_max: np.ndarray | None = None,
        vel_max: np.ndarray | None = None,
    ) -> None:
        self.num_joints = int(num_joints)
        self.horizon = int(horizon)
        self.w_track = float(w_track)
        self.w_vel = float(w_vel)
        self.w_acc = float(w_acc)
        self.w_jerk = float(w_jerk)
        self.w_init_pos = float(w_init_pos)
        self.w_init_vel = float(w_init_vel)
        self.admm_iterations = int(admm_iterations)

        self.joint_track_scale = (
            np.asarray(joint_track_scale, dtype=np.float64)
            if joint_track_scale is not None
            else np.ones(self.num_joints, dtype=np.float64)
        )
        self.joint_smooth_scale = (
            np.asarray(joint_smooth_scale, dtype=np.float64)
            if joint_smooth_scale is not None
            else np.ones(self.num_joints, dtype=np.float64)
        )
        self.pos_min = None if pos_min is None else np.asarray(pos_min, dtype=np.float64)
        self.pos_max = None if pos_max is None else np.asarray(pos_max, dtype=np.float64)
        self.vel_max = None if vel_max is None else np.asarray(vel_max, dtype=np.float64)

        # Cache of (H, rounded_dt_ms) -> list of Cholesky lower-triangular L per joint
        self._cholesky_cache: dict[tuple[int, int], list[np.ndarray]] = {}

    def _build_cholesky_factors(self, n: int, dt: float) -> list[np.ndarray]:
        """Build Cholesky factors for length `n = horizon + 1` (knot 0 = current state)."""
        dt = max(float(dt), 1e-4)
        d1 = _finite_diff_matrix(n, 1) / dt
        d2 = _finite_diff_matrix(n, 2) / (dt ** 2)
        d3 = _finite_diff_matrix(n, 3) / (dt ** 3)

        # Normalize derivative energy scale so weights are intuitive across control frequencies
        s1 = dt ** 2
        s2 = dt ** 4
        s3 = dt ** 6

        p_vel = (d1.T @ d1) * s1
        p_acc = (d2.T @ d2) * s2
        p_jerk = (d3.T @ d3) * s3

        # Tracking applies to future knots 1..n-1; knot 0 is anchored to q_curr
        track_mask = np.eye(n, dtype=np.float64)
        track_mask[0, 0] = 0.0

        e0 = np.zeros((n, n), dtype=np.float64)
        e0[0, 0] = 1.0

        ev0 = np.zeros((n, n), dtype=np.float64)
        if n >= 2:
            v_row = np.zeros((1, n), dtype=np.float64)
            v_row[0, 0] = -1.0 / dt
            v_row[0, 1] = 1.0 / dt
            ev0 = (v_row.T @ v_row) * s1

        eye = np.eye(n, dtype=np.float64)
        factors: list[np.ndarray] = []
        for j in range(self.num_joints):
            wt = self.w_track * self.joint_track_scale[j]
            ws = self.joint_smooth_scale[j]
            hess = (
                wt * track_mask
                + ws * (self.w_vel * p_vel + self.w_acc * p_acc + self.w_jerk * p_jerk)
                + self.w_init_pos * e0
                + self.w_init_vel * ev0
                + 1e-9 * eye
            )
            factors.append(np.linalg.cholesky(hess))
        return factors

    def _get_factors(self, h: int, dt: float) -> list[np.ndarray]:
        key = (h, int(round(dt * 10000)))
        if key not in self._cholesky_cache:
            if len(self._cholesky_cache) > 16:
                self._cholesky_cache.clear()
            self._cholesky_cache[key] = self._build_cholesky_factors(h, dt)
        return self._cholesky_cache[key]

    @staticmethod
    def _chol_solve(lower: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        y = np.linalg.solve(lower, rhs)
        return np.linalg.solve(lower.T, y)

    def _project_kinematics(self, q_traj: np.ndarray, dt: float) -> np.ndarray:
        """Project trajectory onto joint position and velocity box constraints."""
        q = q_traj.copy()
        if self.pos_min is not None and self.pos_max is not None:
            q = np.clip(q, self.pos_min[None, :], self.pos_max[None, :])
        if self.vel_max is not None:
            max_step = self.vel_max * dt
            for k in range(1, q.shape[0]):
                delta = np.clip(q[k] - q[k - 1], -max_step, max_step)
                q[k] = q[k - 1] + delta
            if self.pos_min is not None and self.pos_max is not None:
                q = np.clip(q, self.pos_min[None, :], self.pos_max[None, :])
        return q

    def solve(
        self,
        q_ref: np.ndarray,
        q_curr: np.ndarray,
        dq_curr: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Optimize reference trajectory `q_ref (H, D)` given current state.

        Prepends `q_curr` as knot 0 to enforce C0/C1 continuity without phase lag,
        and returns the optimized future horizon `(H, D)` corresponding to `q_ref`.
        """
        q_ref = np.asarray(q_ref, dtype=np.float64)
        q_curr = np.asarray(q_curr, dtype=np.float64)
        dq_curr = np.asarray(dq_curr, dtype=np.float64)
        dt = max(float(dt), 1e-4)

        h, d = q_ref.shape
        if d != self.num_joints:
            raise ValueError(f"Expected {self.num_joints} joints, got {d}")

        n = h + 1
        factors = self._get_factors(n, dt)
        s1 = dt ** 2

        def _solve_once(ref_h: np.ndarray) -> np.ndarray:
            q_full = np.empty((n, d), dtype=np.float64)
            for j in range(d):
                wt = self.w_track * self.joint_track_scale[j]
                rhs = np.zeros(n, dtype=np.float64)
                rhs[1:] = wt * ref_h[:, j]
                rhs[0] += self.w_init_pos * q_curr[j]
                c = self.w_init_vel * s1 * dq_curr[j] / dt
                rhs[0] -= c
                rhs[1] += c
                q_full[:, j] = self._chol_solve(factors[j], rhs)
            return q_full

        q_full = _solve_once(q_ref)

        # Iterative projection + re-smoothing refinement if constraints are configured
        has_constraints = (
            (self.pos_min is not None and self.pos_max is not None)
            or self.vel_max is not None
        )
        if has_constraints and self.admm_iterations > 0:
            z = self._project_kinematics(q_full, dt)
            if not np.allclose(z[1:], q_full[1:], atol=1e-5):
                for _ in range(self.admm_iterations):
                    blended_ref = 0.5 * q_ref + 0.5 * z[1:]
                    q_full = _solve_once(blended_ref)
                    z = self._project_kinematics(q_full, dt)
                q_full = z

        return q_full[1:]


class KinematicSafetyFilter:
    """Hard per-step kinematic limiter before commands are sent to SO-101 servos."""

    def __init__(
        self,
        pos_min: list[float] | np.ndarray,
        pos_max: list[float] | np.ndarray,
        vel_max: list[float] | np.ndarray,
        acc_max: list[float] | np.ndarray,
        max_step_delta: list[float] | np.ndarray,
    ) -> None:
        self.pos_min = np.asarray(pos_min, dtype=np.float64)
        self.pos_max = np.asarray(pos_max, dtype=np.float64)
        self.vel_max = np.asarray(vel_max, dtype=np.float64)
        self.acc_max = np.asarray(acc_max, dtype=np.float64)
        self.max_step_delta = np.asarray(max_step_delta, dtype=np.float64)

        self._prev_cmd: np.ndarray | None = None
        self._prev_vel: np.ndarray | None = None

    def reset(self, initial_q: np.ndarray | None = None) -> None:
        if initial_q is None:
            self._prev_cmd = None
            self._prev_vel = None
        else:
            self._prev_cmd = np.asarray(initial_q, dtype=np.float64).copy()
            self._prev_vel = np.zeros_like(self._prev_cmd)

    def filter(
        self,
        cmd_q: np.ndarray,
        meas_q: np.ndarray,
        dt: float,
    ) -> tuple[np.ndarray, dict[str, bool]]:
        dt = max(float(dt), 1e-4)
        q = np.asarray(cmd_q, dtype=np.float64).copy()
        meas = np.asarray(meas_q, dtype=np.float64)

        if self._prev_cmd is None:
            self._prev_cmd = meas.copy()
            self._prev_vel = np.zeros_like(meas)

        flags = {
            "pos_clamped": False,
            "vel_clamped": False,
            "acc_clamped": False,
            "delta_clamped": False,
        }

        # 1. Acceleration limit
        des_vel = (q - self._prev_cmd) / dt
        des_acc = (des_vel - self._prev_vel) / dt
        clamped_acc = np.clip(des_acc, -self.acc_max, self.acc_max)
        if not np.allclose(clamped_acc, des_acc, atol=1e-6):
            flags["acc_clamped"] = True
            des_vel = self._prev_vel + clamped_acc * dt
            q = self._prev_cmd + des_vel * dt

        # 2. Velocity limit
        clamped_vel = np.clip(des_vel, -self.vel_max, self.vel_max)
        if not np.allclose(clamped_vel, des_vel, atol=1e-6):
            flags["vel_clamped"] = True
            q = self._prev_cmd + clamped_vel * dt

        # 3. Max single-step delta from measured joint state
        delta_meas = q - meas
        clamped_delta = np.clip(delta_meas, -self.max_step_delta, self.max_step_delta)
        if not np.allclose(clamped_delta, delta_meas, atol=1e-6):
            flags["delta_clamped"] = True
            q = meas + clamped_delta

        # 4. Joint position limits
        clamped_pos = np.clip(q, self.pos_min, self.pos_max)
        if not np.allclose(clamped_pos, q, atol=1e-6):
            flags["pos_clamped"] = True
            q = clamped_pos

        self._prev_vel = (q - self._prev_cmd) / dt
        self._prev_cmd = q.copy()
        return q, flags


class TrajectoryOptimizerPipeline:
    """End-to-end trajectory optimization wrapper for ACT inference on SO-101."""

    def __init__(self, config: dict[str, Any], num_joints: int = 6) -> None:
        self.cfg = config
        self.num_joints = int(num_joints)
        self.enabled = bool(config.get("enabled", True))
        self.startup_ramp_steps = int(config.get("startup_ramp_steps", 0))

        te_cfg = config.get("temporal_ensemble", {})
        self.te_enabled = bool(te_cfg.get("enabled", True))
        self.ensembler = TemporalEnsembler(coeff=float(te_cfg.get("coeff", 0.01)))

        sf_cfg = config.get("safety_filter", {})
        self.sf_enabled = bool(sf_cfg.get("enabled", True))
        self.safety_filter = KinematicSafetyFilter(
            pos_min=sf_cfg.get("pos_min", [-120, -100, -100, -110, -160, 0]),
            pos_max=sf_cfg.get("pos_max", [120, 100, 100, 110, 160, 100]),
            vel_max=sf_cfg.get("vel_max", [90, 90, 100, 120, 150, 120]),
            acc_max=sf_cfg.get("acc_max", [350, 350, 400, 450, 600, 600]),
            max_step_delta=sf_cfg.get("max_step_delta", [10, 10, 12, 15, 18, 20]),
        )

        qp_cfg = config.get("qp_smoother", {})
        self.qp_enabled = bool(qp_cfg.get("enabled", True))
        self.qp_horizon = int(qp_cfg.get("horizon", 30))
        self.qp_optimizer = MinimumJerkQPOptimizer(
            num_joints=self.num_joints,
            horizon=self.qp_horizon,
            w_track=float(qp_cfg.get("w_track", 1.0)),
            w_vel=float(qp_cfg.get("w_vel", 0.05)),
            w_acc=float(qp_cfg.get("w_acc", 0.5)),
            w_jerk=float(qp_cfg.get("w_jerk", 2.0)),
            w_init_pos=float(qp_cfg.get("w_init_pos", 20.0)),
            w_init_vel=float(qp_cfg.get("w_init_vel", 5.0)),
            joint_track_scale=qp_cfg.get("joint_track_scale"),
            joint_smooth_scale=qp_cfg.get("joint_smooth_scale"),
            admm_iterations=int(qp_cfg.get("admm_iterations", 8)),
            pos_min=self.safety_filter.pos_min if self.sf_enabled else None,
            pos_max=self.safety_filter.pos_max if self.sf_enabled else None,
            vel_max=self.safety_filter.vel_max if self.sf_enabled else None,
        )

        self._initial_q: np.ndarray | None = None

    def reset(self, initial_q: np.ndarray | None = None) -> None:
        self.ensembler.reset()
        self.safety_filter.reset(initial_q)
        self._initial_q = (
            None if initial_q is None else np.asarray(initial_q, dtype=np.float64).copy()
        )

    def push_chunk(self, step: int, action_chunk: np.ndarray) -> None:
        self.ensembler.add_chunk(step, action_chunk)

    def optimize_step(
        self,
        step: int,
        obs_q: np.ndarray,
        obs_dq: np.ndarray,
        dt: float,
    ) -> OptimizationResult:
        t0 = time.perf_counter()
        obs_q = np.asarray(obs_q, dtype=np.float64)
        obs_dq = np.asarray(obs_dq, dtype=np.float64)

        if self._initial_q is None:
            self._initial_q = obs_q.copy()

        raw_action = self.ensembler.get_raw_action(step)

        if not self.enabled:
            opt_ms = (time.perf_counter() - t0) * 1000.0
            return OptimizationResult(
                raw_action=raw_action,
                ensembled_action=raw_action.copy(),
                qp_action=raw_action.copy(),
                opt_action=raw_action.copy(),
                opt_horizon=None,
                opt_time_ms=opt_ms,
                safety_flags={
                    "pos_clamped": False,
                    "vel_clamped": False,
                    "acc_clamped": False,
                    "delta_clamped": False,
                },
            )

        # Stage 1: Temporal Ensembling over the optimization horizon
        ref_horizon = self.ensembler.get_ensembled_horizon(
            step=step, horizon=self.qp_horizon, enabled=self.te_enabled
        )
        ensembled_action = ref_horizon[0].copy()

        # Optional smooth cosine startup ramp from initial robot pose
        if self.startup_ramp_steps > 0 and step < self.startup_ramp_steps:
            alpha = 0.5 * (1.0 - np.cos(np.pi * (step + 1) / self.startup_ramp_steps))
            ref_horizon = (1.0 - alpha) * self._initial_q[None, :] + alpha * ref_horizon

        # Stage 2: Minimum-Jerk QP Optimization
        opt_horizon: np.ndarray | None = None
        if self.qp_enabled and ref_horizon.shape[0] >= 4:
            opt_horizon = self.qp_optimizer.solve(
                q_ref=ref_horizon, q_curr=obs_q, dq_curr=obs_dq, dt=dt
            )
            # Execute step 1 if anchored tightly at step 0, or step 0?
            # Since q[0] is softly anchored to q_curr and tracked to ref_horizon[0],
            # q_opt[0] is the optimal next target at this tick.
            qp_action = opt_horizon[0].copy()
        else:
            qp_action = ref_horizon[0].copy()

        # Stage 3: Online Kinematic Safety Filter
        if self.sf_enabled:
            opt_action, safety_flags = self.safety_filter.filter(qp_action, obs_q, dt)
        else:
            opt_action = qp_action.copy()
            safety_flags = {
                "pos_clamped": False,
                "vel_clamped": False,
                "acc_clamped": False,
                "delta_clamped": False,
            }

        opt_ms = (time.perf_counter() - t0) * 1000.0
        return OptimizationResult(
            raw_action=raw_action,
            ensembled_action=ensembled_action,
            qp_action=qp_action,
            opt_action=opt_action,
            opt_horizon=opt_horizon,
            opt_time_ms=opt_ms,
            safety_flags=safety_flags,
        )
