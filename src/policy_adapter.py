"""Policy adapters for HuggingFace LeRobot ACT models (SO-101) and offline simulation.

Target model: https://huggingface.co/spectrecipher/so101-act-demo-20k
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np


class BasePolicyAdapter:
    """Common interface for ACT action-chunk policies."""

    chunk_size: int = 100

    def reset(self) -> None:
        pass

    def predict_chunk(
        self, obs_q: np.ndarray, images: dict[str, np.ndarray], step: int = 0
    ) -> tuple[np.ndarray, float]:
        """Return `(action_chunk[H, D], inference_time_ms)`."""
        raise NotImplementedError


class LeRobotACTPolicyAdapter(BasePolicyAdapter):
    """Loads a pretrained ACT policy from HuggingFace Hub via LeRobot.

    Supports both LeRobot v0.4+ (`lerobot.policies.act.modeling_act`) and
    LeRobot v0.3 (`lerobot.common.policies.act.modeling_act`), extracting the
    full predicted action chunk `(chunk_size, 6)` for trajectory optimization.
    """

    def __init__(
        self,
        repo_id: str = "spectrecipher/so101-act-demo-20k",
        device: str = "cuda",
        use_amp: bool = False,
        fallback_chunk_size: int = 100,
    ) -> None:
        import torch

        self.repo_id = repo_id
        self.device = torch.device(
            device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        )
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        # Import ACTPolicy across LeRobot versions
        act_policy_cls = None
        for mod_path in (
            "lerobot.policies.act.modeling_act",
            "lerobot.common.policies.act.modeling_act",
        ):
            try:
                mod = __import__(mod_path, fromlist=["ACTPolicy"])
                act_policy_cls = getattr(mod, "ACTPolicy")
                break
            except ImportError:
                continue

        if act_policy_cls is None:
            raise ImportError(
                "Could not import LeRobot ACTPolicy. Install LeRobot first:\n"
                "  pip install lerobot huggingface_hub"
            )

        self.policy = act_policy_cls.from_pretrained(self.repo_id)
        self.policy.to(self.device)
        self.policy.eval()

        # Optional LeRobot v0.4+ pre/post-processors
        self.preprocessor = None
        self.postprocessor = None
        try:
            from lerobot.policies.factory import make_pre_post_processors

            self.preprocessor, self.postprocessor = make_pre_post_processors(
                policy_cfg=self.policy.config,
                pretrained_path=self.repo_id,
            )
        except Exception:
            # LeRobot v0.3 handles normalization internally inside ACTPolicy
            pass

        self.chunk_size = int(
            getattr(self.policy.config, "chunk_size", fallback_chunk_size)
        )
        self.image_feature_keys = [
            k
            for k in getattr(self.policy.config, "input_features", {}).keys()
            if "image" in k
        ]

    def reset(self) -> None:
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _prepare_batch(
        self, obs_q: np.ndarray, images: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        import torch

        batch: dict[str, Any] = {
            "observation.state": torch.as_tensor(
                obs_q, dtype=torch.float32, device=self.device
            ).unsqueeze(0)
        }

        for cam_name, img in images.items():
            key = (
                cam_name
                if cam_name.startswith("observation.images.")
                else f"observation.images.{cam_name}"
            )
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[-1] in (1, 3, 4):
                # HWC -> CHW
                arr = np.transpose(arr[..., :3], (2, 0, 1))
            tensor = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
            if tensor.max() > 1.5:
                tensor = tensor / 255.0
            batch[key] = tensor.unsqueeze(0)

        if self.preprocessor is not None:
            batch = self.preprocessor(batch)
        return batch

    def predict_chunk(
        self, obs_q: np.ndarray, images: dict[str, np.ndarray], step: int = 0
    ) -> tuple[np.ndarray, float]:
        import torch

        t0 = time.perf_counter()
        batch = self._prepare_batch(obs_q, images)

        with torch.inference_mode():
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.float16)
                if self.use_amp
                else torch.no_grad()
            )
            with amp_ctx:
                if hasattr(self.policy, "predict_action_chunk"):
                    actions = self.policy.predict_action_chunk(batch)
                else:
                    # Fallback for older versions without predict_action_chunk
                    actions = self.policy.select_action(batch)

        if self.postprocessor is not None:
            # Handle both (1, H, D) and (1, D)
            if actions.ndim == 3:
                unnorm_steps = []
                for h in range(actions.shape[1]):
                    unnorm_steps.append(self.postprocessor(actions[:, h, :]))
                actions = torch.stack(unnorm_steps, dim=1)
            else:
                actions = self.postprocessor(actions)

        arr = actions.detach().cpu().numpy().astype(np.float64)
        if arr.ndim == 3:
            arr = arr[0]  # (H, D)
        elif arr.ndim == 2:
            if arr.shape[0] == 1:
                arr = np.repeat(arr, self.chunk_size, axis=0)
        elif arr.ndim == 1:
            arr = np.repeat(arr[None, :], self.chunk_size, axis=0)

        inf_ms = (time.perf_counter() - t0) * 1000.0
        return arr, inf_ms


class MockACTPolicyAdapter(BasePolicyAdapter):
    """Synthetic ACT policy that mimics real IL chunk jitter & boundary jumps.

    Useful for tuning trajectory optimizer weights and verifying state logging
    offline before running on the physical SO-101 robot.
    """

    def __init__(
        self,
        chunk_size: int = 100,
        control_fps: float = 30.0,
        jitter_std_deg: float = 1.6,
        chunk_bias_std_deg: float = 2.5,
        seed: int = 42,
    ) -> None:
        self.chunk_size = int(chunk_size)
        self.dt = 1.0 / float(control_fps)
        self.jitter_std = float(jitter_std_deg)
        self.chunk_bias_std = float(chunk_bias_std_deg)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def reset(self) -> None:
        self._rng = np.random.default_rng(self.seed)

    def _ideal_trajectory(self, t: np.ndarray) -> np.ndarray:
        """Smooth 6-DOF SO-101 pick-and-place motion profile."""
        q = np.zeros((len(t), 6), dtype=np.float64)
        q[:, 0] = 35.0 * np.sin(0.65 * t)                       # shoulder_pan
        q[:, 1] = -15.0 + 25.0 * np.sin(0.50 * t + 0.4)         # shoulder_lift
        q[:, 2] = 20.0 + 30.0 * np.cos(0.55 * t)                # elbow_flex
        q[:, 3] = -10.0 + 20.0 * np.sin(0.80 * t - 0.3)         # wrist_flex
        q[:, 4] = 40.0 * np.sin(0.45 * t)                       # wrist_roll
        # Gripper opens and closes smoothly between 15 and 85
        q[:, 5] = 50.0 + 35.0 * np.tanh(3.0 * np.sin(0.9 * t))
        return q

    def predict_chunk(
        self, obs_q: np.ndarray, images: dict[str, np.ndarray], step: int = 0
    ) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        t_horizon = (step + np.arange(1, self.chunk_size + 1)) * self.dt
        clean = self._ideal_trajectory(t_horizon)

        # Simulate realistic ACT artifacts:
        # 1. Per-chunk offset (causes inter-chunk discontinuities without optimization)
        chunk_bias = self._rng.normal(0.0, self.chunk_bias_std, size=(1, 6))
        chunk_bias[0, 5] *= 0.4  # smaller bias on gripper

        # 2. High-frequency per-step prediction noise
        jitter = self._rng.normal(0.0, self.jitter_std, size=clean.shape)
        jitter[:, 5] *= 0.35

        # 3. Occasional outlier spike inside chunk
        if self._rng.random() < 0.35:
            spike_idx = int(self._rng.integers(0, min(25, self.chunk_size)))
            jitter[spike_idx, :5] += self._rng.normal(0.0, 5.5, size=5)

        chunk = clean + chunk_bias + jitter
        chunk[:, 5] = np.clip(chunk[:, 5], 0.0, 100.0)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        return chunk, inf_ms
