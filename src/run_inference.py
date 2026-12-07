"""Main SO-101 Imitation Learning Inference + Trajectory Optimization Runner.

Usage (Real SO-101 + HuggingFace ACT model):
    python -m src.run_inference --mode real --port COM3

Usage (Offline Simulation / Dry-Run to tune optimizer & verify state logging):
    python -m src.run_inference --mode sim --max-steps 240
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.analyze_log import generate_plots, print_summary
from src.policy_adapter import (
    BasePolicyAdapter,
    LeRobotACTPolicyAdapter,
    MockACTPolicyAdapter,
)
from src.robot_adapter import (
    BaseRobotAdapter,
    LeRobotSO101Adapter,
    SimulatedSO101Adapter,
)
from src.state_logger import DEFAULT_JOINT_NAMES, StateTrajectoryLogger
from src.trajectory_optimizer import TrajectoryOptimizerPipeline


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(
    cfg: dict[str, Any],
    mode: str = "sim",
    max_steps: int = 240,
    realtime: bool = False,
    policy: BasePolicyAdapter | None = None,
    robot: BaseRobotAdapter | None = None,
) -> dict[str, Any]:
    """Execute the IL inference + trajectory optimization + state logging loop."""
    model_cfg = cfg.get("model", {})
    robot_cfg = cfg.get("robot", {})
    opt_cfg = cfg.get("optimizer", {})
    log_cfg = cfg.get("logging", {})

    control_fps = float(robot_cfg.get("control_fps", 30.0))
    target_dt = 1.0 / control_fps
    n_action_steps = max(1, int(model_cfg.get("n_action_steps", 25)))
    joint_names = list(robot_cfg.get("joint_names", DEFAULT_JOINT_NAMES))

    # Build adapters if not injected
    if policy is None:
        if mode == "real":
            policy = LeRobotACTPolicyAdapter(
                repo_id=str(model_cfg.get("repo_id", "spectrecipher/so101-act-demo-20k")),
                device=str(model_cfg.get("device", "cuda")),
                use_amp=bool(model_cfg.get("use_amp", False)),
                fallback_chunk_size=int(model_cfg.get("chunk_size", 100)),
            )
        else:
            policy = MockACTPolicyAdapter(
                chunk_size=int(model_cfg.get("chunk_size", 100)),
                control_fps=control_fps,
            )

    if robot is None:
        if mode == "real":
            robot = LeRobotSO101Adapter(robot_cfg)
        else:
            robot = SimulatedSO101Adapter(robot_cfg)

    optimizer = TrajectoryOptimizerPipeline(opt_cfg, num_joints=len(joint_names))

    run_prefix = str(log_cfg.get("run_name_prefix", "so101_act_optr"))
    if not opt_cfg.get("enabled", True):
        run_prefix = f"{run_prefix}_raw"
    if mode == "sim":
        run_prefix = f"{run_prefix}_sim"

    logger = StateTrajectoryLogger(
        log_dir=log_cfg.get("log_dir", "logs"),
        run_name_prefix=run_prefix,
        joint_names=joint_names,
        metadata={
            "mode": mode,
            "model_repo_id": model_cfg.get("repo_id", "spectrecipher/so101-act-demo-20k"),
            "control_fps": control_fps,
            "n_action_steps": n_action_steps,
            "optimizer_config": opt_cfg,
            "robot_config": {
                k: v for k, v in robot_cfg.items() if k != "cameras"
            },
        },
        flush_every_n_steps=int(log_cfg.get("flush_every_n_steps", 10)),
        save_csv=bool(log_cfg.get("save_csv", True)),
        save_jsonl=bool(log_cfg.get("save_jsonl", True)),
        save_npz=bool(log_cfg.get("save_npz", True)),
    )

    robot.connect()
    policy.reset()

    obs_q, images = robot.get_observation()
    optimizer.reset(initial_q=obs_q)

    chunk_id = -1
    chunk_step = 0
    obs_dq = np.zeros_like(obs_q)
    last_tick_t = time.perf_counter()
    sim_time_s = 0.0

    print(
        f"[SO-101 OpTr] Started mode={mode} | model={model_cfg.get('repo_id')} | "
        f"optimizer={'ON' if opt_cfg.get('enabled', True) else 'OFF'} | "
        f"fps={control_fps:.1f} | log_dir={logger.run_dir}"
    )

    try:
        step = 0
        while max_steps <= 0 or step < max_steps:
            tick_start = time.perf_counter()
            if mode == "real" or realtime:
                dt = target_dt if step == 0 else max(tick_start - last_tick_t, 1e-4)
                last_tick_t = tick_start
                ts_override = None
            else:
                dt = target_dt
                sim_time_s = step * target_dt
                ts_override = sim_time_s

            # 1. Read current robot state (and camera frames on real robot)
            obs_q, images = robot.get_observation()

            # 2. Query IL ACT policy for a new action chunk when needed
            policy_queried = (step % n_action_steps == 0)
            inference_ms = 0.0
            if policy_queried:
                action_chunk, inference_ms = policy.predict_chunk(obs_q, images, step=step)
                optimizer.push_chunk(step, action_chunk)
                chunk_id += 1
                chunk_step = 0

            # 3. Optimize trajectory (Temporal Ensemble + Min-Jerk QP + Safety Filter)
            opt_res = optimizer.optimize_step(
                step=step,
                obs_q=obs_q,
                obs_dq=obs_dq,
                dt=dt,
            )

            # 4. Send optimized action to SO-101
            robot.send_action(opt_res.opt_action)

            loop_ms = (time.perf_counter() - tick_start) * 1000.0

            # 5. Log full state & action trajectory
            obs_dq, _, _ = logger.log_step(
                step=step,
                dt_s=dt,
                obs_q=obs_q,
                raw_action=opt_res.raw_action,
                ensembled_action=opt_res.ensembled_action,
                qp_action=opt_res.qp_action,
                opt_action=opt_res.opt_action,
                chunk_id=chunk_id,
                chunk_step=chunk_step,
                policy_queried=policy_queried,
                inference_ms=inference_ms,
                opt_ms=opt_res.opt_time_ms,
                loop_ms=loop_ms,
                safety_flags=opt_res.safety_flags,
                timestamp_s=ts_override,
            )

            chunk_step += 1
            step += 1

            # Maintain real-time control frequency
            if mode == "real" or realtime:
                elapsed = time.perf_counter() - tick_start
                sleep_s = target_dt - elapsed
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n[SO-101 OpTr] Interrupted by user (Ctrl+C). Saving trajectory logs...")
    finally:
        robot.disconnect()
        summary = logger.close()

    print_summary(summary)

    if log_cfg.get("auto_plot", True) and summary.get("num_steps", 0) >= 4:
        plots = generate_plots(logger.run_dir)
        print("Saved diagnostic plots:")
        for p in plots:
            print(f"  - {p}")

    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SO-101 IL Inference with Real-time Trajectory Optimization & State Logging"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/so101_act_optr.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--mode",
        choices=["real", "sim"],
        default="sim",
        help="'real' for physical SO-101 + HuggingFace ACT model, 'sim' for offline dry-run.",
    )
    parser.add_argument(
        "--model-repo",
        type=str,
        default=None,
        help="Override HuggingFace model repo_id (default: spectrecipher/so101-act-demo-20k).",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Override SO-101 serial port (e.g. COM3 or /dev/ttyACM0).",
    )
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help="Re-query ACT policy every N steps (1 = full closed-loop temporal ensembling).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=240,
        help="Max control steps to run (0 = run continuously until Ctrl+C).",
    )
    parser.add_argument(
        "--no-optimize",
        action="store_true",
        help="Disable trajectory optimization (logs raw ACT baseline for A/B comparison).",
    )
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Pace simulation loop at real-time control_fps.",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip automatic matplotlib plot generation at end of run.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    if args.model_repo is not None:
        cfg.setdefault("model", {})["repo_id"] = args.model_repo
    if args.port is not None:
        cfg.setdefault("robot", {})["port"] = args.port
    if args.n_action_steps is not None:
        cfg.setdefault("model", {})["n_action_steps"] = args.n_action_steps
    if args.no_optimize:
        cfg.setdefault("optimizer", {})["enabled"] = False
    if args.no_plot:
        cfg.setdefault("logging", {})["auto_plot"] = False

    run_pipeline(
        cfg=cfg,
        mode=args.mode,
        max_steps=args.max_steps,
        realtime=args.realtime,
    )


if __name__ == "__main__":
    main()
