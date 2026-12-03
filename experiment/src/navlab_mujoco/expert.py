"""二连杆解析逆运动学与 PD 专家。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import ReacherEnv


def wrap_angle(value: np.ndarray | float) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def inverse_kinematics(
    target: np.ndarray,
    current_q: np.ndarray,
    link1: float,
    link2: float,
) -> np.ndarray:
    """返回与当前关节状态直达距离较近的解析逆运动学解。

    模型存在 [-pi, pi] 硬关节限位，因此不能用环形角距离选择需要
    穿越限位的“捷径”。
    """
    x, y = np.asarray(target, dtype=np.float64)
    cosine_q2 = (
        x * x + y * y - link1 * link1 - link2 * link2
    ) / (2.0 * link1 * link2)
    cosine_q2 = float(np.clip(cosine_q2, -1.0, 1.0))
    q2_abs = float(np.arccos(cosine_q2))

    solutions = []
    for q2 in (q2_abs, -q2_abs):
        q1 = np.arctan2(y, x) - np.arctan2(
            link2 * np.sin(q2),
            link1 + link2 * np.cos(q2),
        )
        solutions.append(wrap_angle(np.array([q1, q2], dtype=np.float64)))

    current_q = np.asarray(current_q, dtype=np.float64)
    costs = [np.square(q - current_q).sum() for q in solutions]
    return solutions[int(np.argmin(costs))]


@dataclass(frozen=True)
class ExpertConfig:
    kp_joint1: float = 4.5
    kp_joint2: float = 3.5
    kd_joint1: float = 0.65
    kd_joint2: float = 0.50


class ReacherExpert:
    def __init__(
        self,
        env: ReacherEnv,
        cfg: ExpertConfig | None = None,
    ) -> None:
        self.env = env
        self.cfg = cfg or ExpertConfig()

    def reset(self) -> None:
        return None

    def target_joints(self) -> np.ndarray:
        return inverse_kinematics(
            self.env.target,
            self.env.data.qpos[:2],
            self.env.cfg.link1,
            self.env.cfg.link2,
        )

    def act(self) -> np.ndarray:
        q = self.env.data.qpos[:2]
        dq = self.env.data.qvel[:2]
        q_target = self.target_joints()
        error = q_target - q
        kp = np.array(
            [self.cfg.kp_joint1, self.cfg.kp_joint2], dtype=np.float64
        )
        kd = np.array(
            [self.cfg.kd_joint1, self.cfg.kd_joint2], dtype=np.float64
        )
        torque = kp * error - kd * dq
        return np.clip(
            torque,
            -self.env.cfg.action_limit,
            self.env.cfg.action_limit,
        ).astype(np.float32)
