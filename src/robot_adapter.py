"""Robot hardware and simulator adapters for SO-101."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.state_logger import DEFAULT_JOINT_NAMES


class BaseRobotAdapter:
    """Common interface for real SO-101 hardware and simulated SO-101."""

    joint_names: list[str]

    def connect(self) -> None:
        raise NotImplementedError

    def disconnect(self) -> None:
        raise NotImplementedError

    def get_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Return `(joint_positions[6], camera_images_dict)`."""
        raise NotImplementedError

    def send_action(self, action_q: np.ndarray) -> None:
        """Send 6-DOF joint position target to the robot."""
        raise NotImplementedError


class LeRobotSO101Adapter(BaseRobotAdapter):
    """Wraps LeRobot's `SO101Follower` hardware interface."""

    def __init__(self, robot_cfg: dict[str, Any]) -> None:
        self.cfg = robot_cfg
        self.joint_names = list(robot_cfg.get("joint_names", DEFAULT_JOINT_NAMES))
        self._robot = None

    def connect(self) -> None:
        try:
            from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
            from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
        except ImportError as exc:
            raise ImportError(
                "LeRobot SO-101 driver not found. Install LeRobot with Feetech support:\n"
                "  pip install 'lerobot[feetech]'"
            ) from exc

        cameras = {}
        for cam_name, cam_cfg in (self.cfg.get("cameras") or {}).items():
            cameras[cam_name] = OpenCVCameraConfig(
                index_or_path=cam_cfg.get("index_or_path", 0),
                width=int(cam_cfg.get("width", 640)),
                height=int(cam_cfg.get("height", 480)),
                fps=int(cam_cfg.get("fps", 30)),
            )

        robot_config = SO101FollowerConfig(
            port=str(self.cfg.get("port", "COM3")),
            id=str(self.cfg.get("id", "my_so101_follower")),
            cameras=cameras,
            use_degrees=bool(self.cfg.get("use_degrees", True)),
            max_relative_target=self.cfg.get("max_relative_target", 15.0),
        )
        self._robot = SO101Follower(robot_config)
        self._robot.connect()

    def disconnect(self) -> None:
        if self._robot is not None:
            try:
                self._robot.disconnect()
            finally:
                self._robot = None

    def get_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if self._robot is None:
            raise RuntimeError("SO-101 robot is not connected.")
        obs = self._robot.get_observation()
        q = np.array([float(obs[jn]) for jn in self.joint_names], dtype=np.float64)
        images: dict[str, np.ndarray] = {}
        for k, v in obs.items():
            if k not in self.joint_names and isinstance(v, np.ndarray):
                images[k] = v
        return q, images

    def send_action(self, action_q: np.ndarray) -> None:
        if self._robot is None:
            raise RuntimeError("SO-101 robot is not connected.")
        action_dict = {
            jn: float(action_q[i]) for i, jn in enumerate(self.joint_names)
        }
        self._robot.send_action(action_dict)


class SimulatedSO101Adapter(BaseRobotAdapter):
    """Second-order servo dynamics simulator for SO-101 (STS3215-like response).

    Models realistic joint tracking lag, damping, velocity saturation, and
    encoder measurement noise so logged state trajectories mirror real hardware.
    """

    def __init__(
        self,
        robot_cfg: dict[str, Any],
        initial_q: list[float] | None = None,
        natural_freq_hz: float = 5.5,
        damping_ratio: float = 0.85,
        sensor_noise_std: float = 0.08,
        seed: int = 123,
    ) -> None:
        self.cfg = robot_cfg
        self.joint_names = list(robot_cfg.get("joint_names", DEFAULT_JOINT_NAMES))
        self.dt = 1.0 / float(robot_cfg.get("control_fps", 30.0))
        self.omega = 2.0 * np.pi * float(natural_freq_hz)
        self.zeta = float(damping_ratio)
        self.sensor_noise_std = float(sensor_noise_std)
        self._rng = np.random.default_rng(seed)

        self._q = np.array(
            initial_q if initial_q is not None else [0.0, -15.0, 20.0, -10.0, 0.0, 50.0],
            dtype=np.float64,
        )
        self._dq = np.zeros_like(self._q)
        self._connected = False

    def connect(self) -> None:
        self._connected = True

    def disconnect(self) -> None:
        self._connected = False

    def get_observation(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if not self._connected:
            raise RuntimeError("Simulated SO-101 is not connected.")
        noisy_q = self._q + self._rng.normal(0.0, self.sensor_noise_std, size=self._q.shape)
        return noisy_q, {}

    def send_action(self, action_q: np.ndarray) -> None:
        if not self._connected:
            raise RuntimeError("Simulated SO-101 is not connected.")
        target = np.asarray(action_q, dtype=np.float64)
        # Sub-step integration for numerical stability
        substeps = 5
        sub_dt = self.dt / substeps
        for _ in range(substeps):
            ddq = (self.omega ** 2) * (target - self._q) - 2.0 * self.zeta * self.omega * self._dq
            self._dq = np.clip(self._dq + ddq * sub_dt, -240.0, 240.0)
            self._q = self._q + self._dq * sub_dt
        self._q[5] = float(np.clip(self._q[5], 0.0, 100.0))
