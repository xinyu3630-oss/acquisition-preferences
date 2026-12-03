"""MuJoCo Reacher 的专家示范与主动查询候选池。"""

from __future__ import annotations

import numpy as np

from navlab.data import Dataset

from .env import ReacherEnv
from .expert import ReacherExpert


def collect_expert_demos(
    env: ReacherEnv,
    n_episodes: int,
    *,
    seed: int,
) -> Dataset:
    """收集完整专家轨迹，每个控制周期计为一个标注。"""
    obs_rows: list[np.ndarray] = []
    act_rows: list[np.ndarray] = []
    for episode in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + episode)
        expert = ReacherExpert(env)
        expert.reset()
        done = False
        while not done:
            action = expert.act()
            obs_rows.append(obs.copy())
            act_rows.append(action.copy())
            obs, _, done, _ = env.step(action)
    return Dataset(
        np.asarray(obs_rows, dtype=np.float32),
        np.asarray(act_rows, dtype=np.float32),
    )


def collect_policy_candidates(
    env: ReacherEnv,
    policy,
    n_episodes: int,
    *,
    seed: int,
) -> Dataset:
    """让当前策略执行，缓存其访问状态上的专家动作。

    候选池的标签仅用作仿真 oracle 缓存；只有经选择准则取出的状态
    才会加入训练集并计入专家查询预算。
    """
    obs_rows: list[np.ndarray] = []
    act_rows: list[np.ndarray] = []
    for episode in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + episode)
        expert = ReacherExpert(env)
        expert.reset()
        done = False
        while not done:
            policy_action = np.asarray(policy.act(obs), dtype=np.float32)
            expert_action = expert.act()
            obs_rows.append(obs.copy())
            act_rows.append(expert_action.copy())
            obs, _, done, _ = env.step(policy_action)
    return Dataset(
        np.asarray(obs_rows, dtype=np.float32),
        np.asarray(act_rows, dtype=np.float32),
    )
