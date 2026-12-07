"""Post-run analysis and visualization for logged SO-101 state trajectories.

Usage:
    python -m src.analyze_log logs/<run_dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.state_logger import _finite_diff_series


def generate_plots(run_dir: str | Path) -> list[Path]:
    """Generate trajectory, kinematics, and latency plots from a logged run."""
    run_path = Path(run_dir)
    npz_path = run_path / "trajectory.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Could not find {npz_path}")

    data = np.load(npz_path, allow_pickle=True)
    t = data["timestamp_s"]
    dt = data["dt_s"]
    obs_q = data["obs_q"]
    raw_a = data["raw_action"]
    opt_a = data["opt_action"]
    inf_ms = data["inference_ms"]
    opt_ms = data["opt_ms"]
    loop_ms = data["loop_ms"]
    joint_names = [str(x) for x in data["joint_names"]]

    generated: list[Path] = []
    num_joints = obs_q.shape[1]

    # 1. Per-joint position trajectory comparison
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    axes_flat = axes.flatten()
    for j in range(min(num_joints, 6)):
        ax = axes_flat[j]
        ax.plot(t, raw_a[:, j], label="Raw ACT Action", alpha=0.55, linestyle="--", linewidth=1.2)
        ax.plot(t, opt_a[:, j], label="Optimized Action", linewidth=1.8)
        ax.plot(t, obs_q[:, j], label="Measured State (obs_q)", linewidth=1.4, alpha=0.9)
        ax.set_title(joint_names[j])
        ax.set_ylabel("Position (deg / %)")
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(loc="best", fontsize=8)
    axes_flat[-2].set_xlabel("Time (s)")
    axes_flat[-1].set_xlabel("Time (s)")
    fig.suptitle("SO-101 Trajectory Comparison: Raw ACT vs Optimized vs Measured State", fontsize=13)
    fig.tight_layout()
    p1 = run_path / "trajectory_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    generated.append(p1)

    # 2. Kinematics norms (Velocity, Acceleration, Jerk)
    raw_v = _finite_diff_series(raw_a, dt)
    raw_acc = _finite_diff_series(raw_v, dt)
    raw_j = _finite_diff_series(raw_acc, dt)

    opt_v = _finite_diff_series(opt_a, dt)
    opt_acc = _finite_diff_series(opt_v, dt)
    opt_j = _finite_diff_series(opt_acc, dt)

    obs_v = _finite_diff_series(obs_q, dt)
    obs_acc = _finite_diff_series(obs_v, dt)
    obs_j = _finite_diff_series(obs_acc, dt)

    sl = slice(3, None) if len(t) > 4 else slice(None)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(t[sl], np.linalg.norm(raw_v[sl], axis=1), label="Raw ACT", alpha=0.55, linestyle="--")
    axes[0].plot(t[sl], np.linalg.norm(opt_v[sl], axis=1), label="Optimized", linewidth=1.8)
    axes[0].plot(t[sl], np.linalg.norm(obs_v[sl], axis=1), label="Measured State", alpha=0.85)
    axes[0].set_ylabel("||Velocity|| (deg/s)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(t[sl], np.linalg.norm(raw_acc[sl], axis=1), label="Raw ACT", alpha=0.55, linestyle="--")
    axes[1].plot(t[sl], np.linalg.norm(opt_acc[sl], axis=1), label="Optimized", linewidth=1.8)
    axes[1].plot(t[sl], np.linalg.norm(obs_acc[sl], axis=1), label="Measured State", alpha=0.85)
    axes[1].set_ylabel("||Accel|| (deg/s^2)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t[sl], np.linalg.norm(raw_j[sl], axis=1), label="Raw ACT", alpha=0.55, linestyle="--")
    axes[2].plot(t[sl], np.linalg.norm(opt_j[sl], axis=1), label="Optimized", linewidth=1.8)
    axes[2].plot(t[sl], np.linalg.norm(obs_j[sl], axis=1), label="Measured State", alpha=0.85)
    axes[2].set_ylabel("||Jerk|| (deg/s^3)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("SO-101 Kinematics Profile (Smoothness & Jerk Reduction)", fontsize=13)
    fig.tight_layout()
    p2 = run_path / "kinematics_profile.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    generated.append(p2)

    # 3. Timing & latency profile
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].plot(t, loop_ms, label="Total Loop Compute (ms)", linewidth=1.4)
    axes[0].plot(t, opt_ms, label="Trajectory Optimizer (ms)", linewidth=1.4)
    axes[0].set_ylabel("Time (ms)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    inf_mask = inf_ms > 0
    if np.any(inf_mask):
        axes[1].stem(t[inf_mask], inf_ms[inf_mask], label="ACT Inference (ms)")
    axes[1].set_ylabel("Inference (ms)")
    axes[1].set_xlabel("Time (s)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")

    fig.suptitle("SO-101 Control Loop & Optimizer Latency Profile", fontsize=13)
    fig.tight_layout()
    p3 = run_path / "latency_profile.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    generated.append(p3)

    return generated


def print_summary(summary: dict[str, Any]) -> None:
    """Print human-readable summary metrics."""
    print("\n================ SO-101 Trajectory Optimization Summary ================")
    print(f"Run directory       : {summary.get('run_dir', 'N/A')}")
    print(f"Total steps         : {summary.get('num_steps', 0)}")
    print(f"Duration / FPS      : {summary.get('duration_s', 0.0):.2f} s @ {summary.get('effective_fps', 0.0):.1f} Hz")
    if "improvements" in summary:
        imp = summary["improvements"]
        raw_m = summary["raw_action"]
        opt_m = summary["opt_action"]
        obs_m = summary["measured_state"]
        lat = summary["latency_ms"]
        print(f"RMS Jerk (Raw->Opt) : {raw_m['rms_jerk']:.1f} -> {opt_m['rms_jerk']:.1f} deg/s^3 ({imp['rms_jerk_reduction_pct']:+.1f}%)")
        print(f"RMS Acc  (Raw->Opt) : {raw_m['rms_acc']:.1f} -> {opt_m['rms_acc']:.1f} deg/s^2 ({imp['rms_acc_reduction_pct']:+.1f}%)")
        print(f"Measured RMS Jerk   : {obs_m['rms_jerk']:.1f} deg/s^3 | Max Vel: {obs_m['max_vel']:.1f} deg/s")
        print(f"Opt vs Raw RMSE     : {imp['opt_vs_raw_rmse_deg']:.2f} deg | State Tracking RMSE: {imp['state_tracking_rmse_deg']:.2f} deg")
        print(f"Latency (mean/max)  : Opt {lat['optimizer_mean']:.2f}/{lat['optimizer_max']:.2f} ms | Inf {lat['inference_mean']:.2f}/{lat['inference_max']:.2f} ms")
        print(f"Safety clamps       : {summary.get('safety_interventions', {})}")
    print("========================================================================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze and plot a logged SO-101 trajectory run.")
    parser.add_argument("run_dir", type=str, help="Path to run directory inside logs/")
    args = parser.parse_args()

    run_path = Path(args.run_dir)
    summary_path = run_path / "summary.json"
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        print_summary(summary)

    plots = generate_plots(run_path)
    print("Generated plots:")
    for p in plots:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
