"""MuJoCo Reacher 的固定场景配对评测。"""

from __future__ import annotations

import numpy as np

from .env import ReacherEnv


def rollout(env: ReacherEnv, policy, seed: int) -> dict:
    obs = env.reset(seed=seed)
    done = False
    saturated = 0
    action_sum = 0.0
    while not done:
        action = np.asarray(policy.act(obs), dtype=np.float64)
        saturated += int(np.any(np.abs(action) >= env.cfg.action_limit - 1e-4))
        action_sum += float(np.linalg.norm(action))
        obs, _, done, info = env.step(action)
    return {
        "episode_seed": int(seed),
        "success": float(info["success"]),
        "timeout": float(info["timeout"]),
        "steps": float(info["steps"]),
        "final_distance": float(info["distance"]),
        "min_distance": float(info["min_distance"]),
        "action_saturation_rate": float(saturated / info["steps"]),
        "mean_action_norm": float(action_sum / info["steps"]),
    }


def evaluate_episodes(env: ReacherEnv, policy, seeds: list[int]) -> list[dict]:
    return [rollout(env, policy, seed) for seed in seeds]


def aggregate_episode_metrics(rows: list[dict]) -> dict:
    metrics = (
        "success",
        "timeout",
        "steps",
        "final_distance",
        "min_distance",
        "action_saturation_rate",
        "mean_action_norm",
    )
    return {
        **{name: float(np.mean([row[name] for row in rows])) for name in metrics},
        "n_eval_episodes": len(rows),
    }
