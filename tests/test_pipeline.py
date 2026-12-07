"""Unit and integration tests for the SO-101 Trajectory Optimization & State Logging Pipeline."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.run_inference import load_config, run_pipeline
from src.state_logger import StateTrajectoryLogger
from src.trajectory_optimizer import (
    KinematicSafetyFilter,
    MinimumJerkQPOptimizer,
    TemporalEnsembler,
)


class TestTrajectoryOptimizer(unittest.TestCase):
    def test_temporal_ensembler_blends_overlapping_chunks(self) -> None:
        ens = TemporalEnsembler(coeff=0.0)  # equal weights
        c1 = np.zeros((10, 6))
        c2 = np.ones((10, 6)) * 10.0
        ens.add_chunk(0, c1)
        ens.add_chunk(2, c2)

        horizon = ens.get_ensembled_horizon(step=2, horizon=5, enabled=True)
        # At step 2..6 both chunks overlap with equal weight -> average = 5.0
        np.testing.assert_allclose(horizon, 5.0, atol=1e-6)

    def test_minimum_jerk_qp_reduces_jerk_significantly(self) -> None:
        rng = np.random.default_rng(7)
        dt = 1.0 / 30.0
        h = 30
        t = np.arange(h) * dt
        clean = np.column_stack([25.0 * np.sin(1.2 * t + j * 0.4) for j in range(6)])
        noisy = clean + rng.normal(0.0, 2.0, size=clean.shape)

        qp = MinimumJerkQPOptimizer(
            num_joints=6,
            horizon=h,
            w_track=1.0,
            w_vel=0.05,
            w_acc=0.5,
            w_jerk=3.0,
        )
        opt = qp.solve(noisy, q_curr=clean[0], dq_curr=np.zeros(6), dt=dt)

        raw_jerk = np.diff(noisy, n=3, axis=0) / (dt ** 3)
        opt_jerk = np.diff(opt, n=3, axis=0) / (dt ** 3)
        raw_rms_jerk = float(np.sqrt(np.mean(raw_jerk ** 2)))
        opt_rms_jerk = float(np.sqrt(np.mean(opt_jerk ** 2)))

        # Expect at least 70% RMS jerk reduction on noisy reference
        self.assertLess(opt_rms_jerk, raw_rms_jerk * 0.30)
        # And still closely tracks the underlying clean trajectory
        rmse_to_clean = float(np.sqrt(np.mean((opt - clean) ** 2)))
        self.assertLess(rmse_to_clean, 2.5)

    def test_kinematic_safety_filter_enforces_hard_limits(self) -> None:
        dt = 1.0 / 30.0
        sf = KinematicSafetyFilter(
            pos_min=[-100.0] * 6,
            pos_max=[100.0] * 6,
            vel_max=[60.0] * 6,
            acc_max=[300.0] * 6,
            max_step_delta=[5.0] * 6,
        )
        sf.reset(np.zeros(6))

        # Command a huge sudden jump of +200 deg
        safe_q, flags = sf.filter(
            cmd_q=np.full(6, 200.0),
            meas_q=np.zeros(6),
            dt=dt,
        )
        self.assertTrue(flags["acc_clamped"] or flags["vel_clamped"] or flags["delta_clamped"])
        # Velocity must not exceed vel_max * dt
        self.assertTrue(np.all(np.abs(safe_q) <= 60.0 * dt + 1e-6))
        self.assertTrue(np.all(safe_q <= 100.0 + 1e-6))


class TestStateLoggerAndPipeline(unittest.TestCase):
    def test_state_logger_writes_all_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = StateTrajectoryLogger(
                log_dir=tmpdir,
                run_name_prefix="unit_test",
                flush_every_n_steps=2,
            )
            dt = 1.0 / 30.0
            for step in range(10):
                q = np.full(6, float(step))
                logger.log_step(
                    step=step,
                    dt_s=dt,
                    obs_q=q,
                    raw_action=q + 0.5,
                    ensembled_action=q + 0.3,
                    qp_action=q + 0.2,
                    opt_action=q + 0.2,
                    chunk_id=step // 5,
                    chunk_step=step % 5,
                    policy_queried=(step % 5 == 0),
                    inference_ms=12.0 if step % 5 == 0 else 0.0,
                    opt_ms=0.4,
                    loop_ms=1.5,
                )
            summary = logger.close()
            run_dir = Path(summary["run_dir"])

            self.assertTrue((run_dir / "trajectory.csv").exists())
            self.assertTrue((run_dir / "trajectory.jsonl").exists())
            self.assertTrue((run_dir / "trajectory.npz").exists())
            self.assertTrue((run_dir / "metadata.json").exists())
            self.assertTrue((run_dir / "summary.json").exists())

            with open(run_dir / "trajectory.csv", "r", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 11)  # header + 10 steps

            with open(run_dir / "trajectory.jsonl", "r", encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 10)
            self.assertEqual(len(lines[0]["obs_q"]), 6)

    def test_end_to_end_sim_pipeline_reduces_jerk(self) -> None:
        cfg = load_config("configs/so101_act_optr.yaml")
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg["logging"]["log_dir"] = tmpdir
            cfg["logging"]["auto_plot"] = True
            summary = run_pipeline(cfg, mode="sim", max_steps=120, realtime=False)

            self.assertEqual(summary["num_steps"], 120)
            # Expect substantial RMS jerk reduction from Raw ACT -> Optimized Action
            self.assertGreater(summary["improvements"]["rms_jerk_reduction_pct"], 50.0)
            run_dir = Path(summary["run_dir"])
            self.assertTrue((run_dir / "trajectory_comparison.png").exists())
            self.assertTrue((run_dir / "kinematics_profile.png").exists())
            self.assertTrue((run_dir / "latency_profile.png").exists())


if __name__ == "__main__":
    unittest.main()
