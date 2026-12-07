"""Real-time State & Trajectory Logger for SO-101 IL Inference.

Logs every control tick (measured joint state, velocity, acceleration, jerk,
raw IL action, optimized action, safety flags, and timing) to CSV, JSONL,
NPZ, and a summary JSON with quantitative smoothness metrics.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_JOINT_NAMES = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def _finite_diff_series(arr: np.ndarray, dt_arr: np.ndarray) -> np.ndarray:
    """Compute first derivative along axis 0 using per-step dt."""
    if arr.shape[0] < 2:
        return np.zeros_like(arr)
    dt_safe = np.maximum(dt_arr[1:, None], 1e-4)
    diff = np.diff(arr, axis=0) / dt_safe
    return np.vstack([np.zeros((1, arr.shape[1]), dtype=np.float64), diff])


def compute_trajectory_metrics(
    obs_q: np.ndarray,
    raw_action: np.ndarray,
    opt_action: np.ndarray,
    dt_arr: np.ndarray,
    inference_ms: np.ndarray,
    opt_ms: np.ndarray,
    loop_ms: np.ndarray,
    safety_counts: dict[str, int],
) -> dict[str, Any]:
    """Compute quantitative smoothness, tracking, and timing metrics."""
    n = obs_q.shape[0]
    if n < 4:
        return {"num_steps": int(n)}

    def _kinematics(traj: np.ndarray) -> dict[str, float]:
        vel = _finite_diff_series(traj, dt_arr)
        acc = _finite_diff_series(vel, dt_arr)
        jerk = _finite_diff_series(acc, dt_arr)
        # Exclude first 3 startup finite-diff transient samples
        sl = slice(3, None)
        path_len = float(np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1)))
        return {
            "rms_vel": float(np.sqrt(np.mean(vel[sl] ** 2))),
            "max_vel": float(np.max(np.abs(vel[sl]))),
            "rms_acc": float(np.sqrt(np.mean(acc[sl] ** 2))),
            "max_acc": float(np.max(np.abs(acc[sl]))),
            "rms_jerk": float(np.sqrt(np.mean(jerk[sl] ** 2))),
            "max_jerk": float(np.max(np.abs(jerk[sl]))),
            "path_length_deg": path_len,
        }

    raw_m = _kinematics(raw_action)
    opt_m = _kinematics(opt_action)
    obs_m = _kinematics(obs_q)

    jerk_reduction_pct = (
        100.0 * (1.0 - opt_m["rms_jerk"] / raw_m["rms_jerk"])
        if raw_m["rms_jerk"] > 1e-9
        else 0.0
    )
    acc_reduction_pct = (
        100.0 * (1.0 - opt_m["rms_acc"] / raw_m["rms_acc"])
        if raw_m["rms_acc"] > 1e-9
        else 0.0
    )

    tracking_rmse = float(np.sqrt(np.mean((opt_action - obs_q) ** 2)))
    opt_deviation_rmse = float(np.sqrt(np.mean((opt_action - raw_action) ** 2)))

    nonzero_inf = inference_ms[inference_ms > 0.0]
    mean_dt = float(np.mean(dt_arr[1:])) if n > 1 else 0.0

    return {
        "num_steps": int(n),
        "duration_s": float(np.sum(dt_arr[1:])) if n > 1 else 0.0,
        "effective_fps": float(1.0 / mean_dt) if mean_dt > 1e-6 else 0.0,
        "raw_action": raw_m,
        "opt_action": opt_m,
        "measured_state": obs_m,
        "improvements": {
            "rms_jerk_reduction_pct": float(jerk_reduction_pct),
            "rms_acc_reduction_pct": float(acc_reduction_pct),
            "opt_vs_raw_rmse_deg": opt_deviation_rmse,
            "state_tracking_rmse_deg": tracking_rmse,
        },
        "latency_ms": {
            "inference_mean": float(np.mean(nonzero_inf)) if len(nonzero_inf) else 0.0,
            "inference_max": float(np.max(nonzero_inf)) if len(nonzero_inf) else 0.0,
            "optimizer_mean": float(np.mean(opt_ms)),
            "optimizer_max": float(np.max(opt_ms)),
            "loop_mean": float(np.mean(loop_ms)),
            "loop_max": float(np.max(loop_ms)),
        },
        "safety_interventions": dict(safety_counts),
    }


class StateTrajectoryLogger:
    """Streams state and action trajectories to disk during live inference."""

    def __init__(
        self,
        log_dir: str | Path = "logs",
        run_name_prefix: str = "so101_act_optr",
        joint_names: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        flush_every_n_steps: int = 10,
        save_csv: bool = True,
        save_jsonl: bool = True,
        save_npz: bool = True,
    ) -> None:
        self.joint_names = list(joint_names or DEFAULT_JOINT_NAMES)
        self.num_joints = len(self.joint_names)
        self.flush_every_n_steps = max(1, int(flush_every_n_steps))
        self.save_csv = bool(save_csv)
        self.save_jsonl = bool(save_jsonl)
        self.save_npz = bool(save_npz)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(log_dir) / f"{run_name_prefix}_{ts}"
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metadata = dict(metadata or {})
        self.metadata["run_dir"] = str(self.run_dir)
        self.metadata["joint_names"] = self.joint_names
        self.metadata["started_at_utc"] = datetime.now(timezone.utc).isoformat()

        self._t_start = time.perf_counter()
        self._step_count = 0

        # In-memory buffers for fast NPZ export & summary metrics
        self._steps: list[int] = []
        self._timestamps: list[float] = []
        self._dts: list[float] = []
        self._chunk_ids: list[int] = []
        self._chunk_steps: list[int] = []
        self._policy_queried: list[bool] = []
        self._inference_ms: list[float] = []
        self._opt_ms: list[float] = []
        self._loop_ms: list[float] = []

        self._obs_q: list[np.ndarray] = []
        self._obs_dq: list[np.ndarray] = []
        self._obs_ddq: list[np.ndarray] = []
        self._obs_jerk: list[np.ndarray] = []
        self._raw_action: list[np.ndarray] = []
        self._ensembled_action: list[np.ndarray] = []
        self._qp_action: list[np.ndarray] = []
        self._opt_action: list[np.ndarray] = []

        self._safety_counts = {
            "pos_clamped": 0,
            "vel_clamped": 0,
            "acc_clamped": 0,
            "delta_clamped": 0,
        }

        # State derivative tracking
        self._prev_q: np.ndarray | None = None
        self._prev_dq: np.ndarray | None = None
        self._prev_ddq: np.ndarray | None = None

        self._csv_file = None
        self._csv_writer = None
        self._jsonl_file = None

        if self.save_csv:
            self._csv_file = open(
                self.run_dir / "trajectory.csv", "w", newline="", encoding="utf-8"
            )
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(self._build_csv_header())

        if self.save_jsonl:
            self._jsonl_file = open(
                self.run_dir / "trajectory.jsonl", "w", encoding="utf-8"
            )

        # Save initial metadata right away
        with open(self.run_dir / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2, default=str)

    def _build_csv_header(self) -> list[str]:
        cols = [
            "step",
            "timestamp_s",
            "dt_s",
            "chunk_id",
            "chunk_step",
            "policy_queried",
            "inference_ms",
            "opt_ms",
            "loop_ms",
            "pos_clamped",
            "vel_clamped",
            "acc_clamped",
            "delta_clamped",
        ]
        for prefix in [
            "obs_q",
            "obs_dq",
            "obs_ddq",
            "obs_jerk",
            "raw_act",
            "ens_act",
            "qp_act",
            "opt_act",
            "track_err",
            "opt_dev",
        ]:
            for jn in self.joint_names:
                cols.append(f"{prefix}_{jn}")
        return cols

    def estimate_state_derivatives(
        self, obs_q: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Online finite-difference estimate of joint velocity, acceleration, jerk."""
        q = np.asarray(obs_q, dtype=np.float64)
        dt_safe = max(float(dt), 1e-4)
        if self._prev_q is None:
            dq = np.zeros_like(q)
            ddq = np.zeros_like(q)
            jerk = np.zeros_like(q)
        else:
            dq = (q - self._prev_q) / dt_safe
            ddq = (
                (dq - self._prev_dq) / dt_safe
                if self._prev_dq is not None
                else np.zeros_like(q)
            )
            jerk = (
                (ddq - self._prev_ddq) / dt_safe
                if self._prev_ddq is not None
                else np.zeros_like(q)
            )
        return dq, ddq, jerk

    def log_step(
        self,
        step: int,
        dt_s: float,
        obs_q: np.ndarray,
        raw_action: np.ndarray,
        ensembled_action: np.ndarray,
        qp_action: np.ndarray,
        opt_action: np.ndarray,
        chunk_id: int = 0,
        chunk_step: int = 0,
        policy_queried: bool = False,
        inference_ms: float = 0.0,
        opt_ms: float = 0.0,
        loop_ms: float = 0.0,
        safety_flags: dict[str, bool] | None = None,
        timestamp_s: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Record a single control tick and return `(obs_dq, obs_ddq, obs_jerk)`."""
        t_rel = (
            float(timestamp_s)
            if timestamp_s is not None
            else (time.perf_counter() - self._t_start)
        )
        q = np.asarray(obs_q, dtype=np.float64)
        raw_a = np.asarray(raw_action, dtype=np.float64)
        ens_a = np.asarray(ensembled_action, dtype=np.float64)
        qp_a = np.asarray(qp_action, dtype=np.float64)
        opt_a = np.asarray(opt_action, dtype=np.float64)

        dq, ddq, jerk = self.estimate_state_derivatives(q, dt_s)
        self._prev_q = q.copy()
        self._prev_dq = dq.copy()
        self._prev_ddq = ddq.copy()

        flags = safety_flags or {}
        pos_c = bool(flags.get("pos_clamped", False))
        vel_c = bool(flags.get("vel_clamped", False))
        acc_c = bool(flags.get("acc_clamped", False))
        del_c = bool(flags.get("delta_clamped", False))

        if pos_c:
            self._safety_counts["pos_clamped"] += 1
        if vel_c:
            self._safety_counts["vel_clamped"] += 1
        if acc_c:
            self._safety_counts["acc_clamped"] += 1
        if del_c:
            self._safety_counts["delta_clamped"] += 1

        track_err = opt_a - q
        opt_dev = opt_a - raw_a

        self._steps.append(int(step))
        self._timestamps.append(t_rel)
        self._dts.append(float(dt_s))
        self._chunk_ids.append(int(chunk_id))
        self._chunk_steps.append(int(chunk_step))
        self._policy_queried.append(bool(policy_queried))
        self._inference_ms.append(float(inference_ms))
        self._opt_ms.append(float(opt_ms))
        self._loop_ms.append(float(loop_ms))

        self._obs_q.append(q.copy())
        self._obs_dq.append(dq.copy())
        self._obs_ddq.append(ddq.copy())
        self._obs_jerk.append(jerk.copy())
        self._raw_action.append(raw_a.copy())
        self._ensembled_action.append(ens_a.copy())
        self._qp_action.append(qp_a.copy())
        self._opt_action.append(opt_a.copy())

        if self._csv_writer is not None:
            row: list[Any] = [
                int(step),
                f"{t_rel:.6f}",
                f"{dt_s:.6f}",
                int(chunk_id),
                int(chunk_step),
                int(policy_queried),
                f"{inference_ms:.3f}",
                f"{opt_ms:.3f}",
                f"{loop_ms:.3f}",
                int(pos_c),
                int(vel_c),
                int(acc_c),
                int(del_c),
            ]
            for vec in (q, dq, ddq, jerk, raw_a, ens_a, qp_a, opt_a, track_err, opt_dev):
                row.extend(f"{float(v):.6f}" for v in vec)
            self._csv_writer.writerow(row)

        if self._jsonl_file is not None:
            record = {
                "step": int(step),
                "timestamp_s": round(t_rel, 6),
                "dt_s": round(float(dt_s), 6),
                "chunk_id": int(chunk_id),
                "chunk_step": int(chunk_step),
                "policy_queried": bool(policy_queried),
                "inference_ms": round(float(inference_ms), 3),
                "opt_ms": round(float(opt_ms), 3),
                "loop_ms": round(float(loop_ms), 3),
                "obs_q": [round(float(x), 5) for x in q],
                "obs_dq": [round(float(x), 5) for x in dq],
                "obs_ddq": [round(float(x), 5) for x in ddq],
                "obs_jerk": [round(float(x), 5) for x in jerk],
                "raw_action": [round(float(x), 5) for x in raw_a],
                "ensembled_action": [round(float(x), 5) for x in ens_a],
                "qp_action": [round(float(x), 5) for x in qp_a],
                "opt_action": [round(float(x), 5) for x in opt_a],
                "safety_flags": {
                    "pos_clamped": pos_c,
                    "vel_clamped": vel_c,
                    "acc_clamped": acc_c,
                    "delta_clamped": del_c,
                },
            }
            self._jsonl_file.write(json.dumps(record) + "\n")

        self._step_count += 1
        if self._step_count % self.flush_every_n_steps == 0:
            self.flush()

        return dq, ddq, jerk

    def flush(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
        if self._jsonl_file is not None:
            self._jsonl_file.flush()

    def close(self) -> dict[str, Any]:
        """Flush and close files, write NPZ archive and summary metrics JSON."""
        self.flush()
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None

        summary: dict[str, Any] = {"num_steps": self._step_count}
        if self._step_count > 0:
            obs_q_arr = np.asarray(self._obs_q, dtype=np.float64)
            obs_dq_arr = np.asarray(self._obs_dq, dtype=np.float64)
            obs_ddq_arr = np.asarray(self._obs_ddq, dtype=np.float64)
            obs_jerk_arr = np.asarray(self._obs_jerk, dtype=np.float64)
            raw_arr = np.asarray(self._raw_action, dtype=np.float64)
            ens_arr = np.asarray(self._ensembled_action, dtype=np.float64)
            qp_arr = np.asarray(self._qp_action, dtype=np.float64)
            opt_arr = np.asarray(self._opt_action, dtype=np.float64)
            dt_arr = np.asarray(self._dts, dtype=np.float64)
            ts_arr = np.asarray(self._timestamps, dtype=np.float64)
            inf_arr = np.asarray(self._inference_ms, dtype=np.float64)
            opt_ms_arr = np.asarray(self._opt_ms, dtype=np.float64)
            loop_ms_arr = np.asarray(self._loop_ms, dtype=np.float64)

            if self.save_npz:
                np.savez_compressed(
                    self.run_dir / "trajectory.npz",
                    steps=np.asarray(self._steps, dtype=np.int64),
                    timestamp_s=ts_arr,
                    dt_s=dt_arr,
                    chunk_id=np.asarray(self._chunk_ids, dtype=np.int64),
                    chunk_step=np.asarray(self._chunk_steps, dtype=np.int64),
                    policy_queried=np.asarray(self._policy_queried, dtype=bool),
                    inference_ms=inf_arr,
                    opt_ms=opt_ms_arr,
                    loop_ms=loop_ms_arr,
                    obs_q=obs_q_arr,
                    obs_dq=obs_dq_arr,
                    obs_ddq=obs_ddq_arr,
                    obs_jerk=obs_jerk_arr,
                    raw_action=raw_arr,
                    ensembled_action=ens_arr,
                    qp_action=qp_arr,
                    opt_action=opt_arr,
                    joint_names=np.asarray(self.joint_names),
                )

            summary = compute_trajectory_metrics(
                obs_q=obs_q_arr,
                raw_action=raw_arr,
                opt_action=opt_arr,
                dt_arr=dt_arr,
                inference_ms=inf_arr,
                opt_ms=opt_ms_arr,
                loop_ms=loop_ms_arr,
                safety_counts=self._safety_counts,
            )

        summary["run_dir"] = str(self.run_dir)
        summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
