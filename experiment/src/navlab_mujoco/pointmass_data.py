"""E11 PointMass 的专家示范与策略候选池收集。"""

from __future__ import annotations

import numpy as np

from navlab.data import Dataset

from .pointmass_env import PointMassObstacleEnv
from .pointmass_expert import PointMassExpert


def collect_expert_demos(
    env: PointMassObstacleEnv,
    n_episodes: int,
    *,
    seed: int,
) -> Dataset:
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for episode in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + episode)
        expert = PointMassExpert(env)
        expert.reset()
        done = False
        while not done:
            action = expert.act()
            observations.append(obs.copy())
            actions.append(action.copy())
            obs, _, done, _ = env.step(action)
    return Dataset(
        np.asarray(observations, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
    )


def collect_policy_candidates(
    env: PointMassObstacleEnv,
    policy,
    n_episodes: int,
    *,
    seed: int,
) -> Dataset:
    """策略执行，专家只为候选状态提供oracle缓存标签。"""
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for episode in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + episode)
        expert = PointMassExpert(env)
        expert.reset()
        done = False
        while not done:
            policy_action = np.asarray(policy.act(obs), dtype=np.float32)
            expert_action = expert.act()
            observations.append(obs.copy())
            actions.append(expert_action.copy())
            obs, _, done, _ = env.step(policy_action)
    return Dataset(
        np.asarray(observations, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
    )
