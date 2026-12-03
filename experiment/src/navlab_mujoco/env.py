"""直接使用 MuJoCo Python bindings 的二维二连杆 Reacher 环境。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT / "assets" / "mujoco" / "reacher2d.xml"


@dataclass(frozen=True)
class ReacherConfig:
    link1: float = 0.35
    link2: float = 0.35
    frame_skip: int = 5
    max_steps: int = 150
    success_radius: float = 0.05
    success_hold_steps: int = 5
    action_limit: float = 1.0
    target_radius_min: float = 0.15
    target_radius_max: float = 0.62
    initial_velocity_scale: float = 0.05
    velocity_obs_scale: float = 5.0


class ReacherEnv:
    """固定目标的平面二连杆连续控制任务。"""

    obs_dim = 8
    action_dim = 2

    def __init__(
        self,
        cfg: ReacherConfig | None = None,
        *,
        model_path: str | Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.cfg = cfg or ReacherConfig()
        self.model_path = Path(model_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.fingertip_id = self.model.site("fingertip").id
        self.target_mocap_id = int(self.model.body("target").mocapid[0])
        if self.target_mocap_id < 0:
            raise RuntimeError("target body 必须声明为 mocap body")

        self.target = np.zeros(2, dtype=np.float64)
        self.steps = 0
        self.success_streak = 0
        self.min_distance = float("inf")
        self.last_action = np.zeros(self.action_dim, dtype=np.float64)

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep * self.cfg.frame_skip)

    @property
    def total_length(self) -> float:
        return self.cfg.link1 + self.cfg.link2

    def _sample_target(self, rng: np.random.Generator) -> np.ndarray:
        radius = rng.uniform(
            self.cfg.target_radius_min,
            self.cfg.target_radius_max,
        )
        angle = rng.uniform(-np.pi, np.pi)
        return np.array(
            [radius * np.cos(angle), radius * np.sin(angle)],
            dtype=np.float64,
        )

    def _set_target(self, target: np.ndarray) -> None:
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (2,):
            raise ValueError(f"target 应为形状 (2,)，实际为 {target.shape}")
        radius = float(np.linalg.norm(target))
        inner = abs(self.cfg.link1 - self.cfg.link2)
        outer = self.cfg.link1 + self.cfg.link2
        if not inner <= radius <= outer:
            raise ValueError(f"目标半径 {radius:.4f} 超出可达范围 [{inner}, {outer}]")
        self.target = target.copy()
        self.data.mocap_pos[self.target_mocap_id] = np.array(
            [target[0], target[1], 0.04], dtype=np.float64
        )

    def reset(self, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:2] = rng.uniform(-np.pi, np.pi, size=2)
        self.data.qvel[:2] = rng.uniform(
            -self.cfg.initial_velocity_scale,
            self.cfg.initial_velocity_scale,
            size=2,
        )
        self._set_target(self._sample_target(rng))
        self.steps = 0
        self.success_streak = 0
        self.last_action.fill(0.0)
        mujoco.mj_forward(self.model, self.data)
        self.min_distance = self.distance_to_target()
        return self._obs()

    def fingertip_position(self) -> np.ndarray:
        return self.data.site_xpos[self.fingertip_id, :2].copy()

    def distance_to_target(self) -> float:
        return float(np.linalg.norm(self.target - self.fingertip_position()))

    def _obs(self) -> np.ndarray:
        q = self.data.qpos[:2]
        dq = self.data.qvel[:2] / self.cfg.velocity_obs_scale
        delta = (self.target - self.fingertip_position()) / self.total_length
        return np.asarray(
            [
                np.sin(q[0]),
                np.cos(q[0]),
                np.sin(q[1]),
                np.cos(q[1]),
                dq[0],
                dq[1],
                delta[0],
                delta[1],
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (self.action_dim,):
            raise ValueError(
                f"action 应为形状 {(self.action_dim,)}，实际为 {action.shape}"
            )
        action = np.clip(
            action,
            -self.cfg.action_limit,
            self.cfg.action_limit,
        )
        self.data.ctrl[:] = action
        self.last_action = action.copy()
        for _ in range(self.cfg.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.steps += 1
        distance = self.distance_to_target()
        self.min_distance = min(self.min_distance, distance)
        if distance < self.cfg.success_radius:
            self.success_streak += 1
        else:
            self.success_streak = 0

        success = self.success_streak >= self.cfg.success_hold_steps
        timeout = self.steps >= self.cfg.max_steps and not success
        done = success or timeout
        reward = -distance - 0.01 * float(np.square(action).sum())
        if success:
            reward += 1.0
        info = {
            "success": bool(success),
            "timeout": bool(timeout),
            "distance": distance,
            "min_distance": float(self.min_distance),
            "steps": int(self.steps),
            "action_norm": float(np.linalg.norm(action)),
        }
        return self._obs(), float(reward), bool(done), info
