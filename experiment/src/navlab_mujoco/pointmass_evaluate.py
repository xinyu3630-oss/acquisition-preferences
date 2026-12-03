"""E11 PointMass 的固定场景配对评测。"""

from __future__ import annotations

import numpy as np

from .pointmass_env import PointMassObstacleEnv
from .pointmass_expert import PointMassAStar, shortcut_path


def shortest_path_length(env: PointMassObstacleEnv) -> float:
    planner = PointMassAStar(env, safety_margin=0.02)
    path = planner.plan(env.pos, env.goal)
    if path is None:
        return float(np.linalg.norm(env.goal - env.pos))
    path = shortcut_path(env, path, margin=0.0)
    return float(
        sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:]))
    )


def rollout(env: PointMassObstacleEnv, policy, seed: int) -> dict:
    obs = env.reset(seed=seed)
    shortest = shortest_path_length(env)
    done = False
    saturated = 0
    speed_sum = 0.0
    action_sum = 0.0
    info = {}
    while not done:
        action = np.asarray(policy.act(obs), dtype=np.float64)
        saturated += int(
            np.any(np.abs(action) >= env.cfg.action_limit - 1e-4)
        )
        action_sum += float(np.linalg.norm(action))
        obs, _, done, info = env.step(action)
        speed_sum += float(info["speed"])
    spl = (
        shortest / max(shortest, float(info["path_length"]))
        if info["success"]
        else 0.0
    )
    steps = int(info["steps"])
    return {
        "episode_seed": int(seed),
        "success": float(info["success"]),
        "collision": float(info["collision"]),
        "timeout": float(info["timeout"]),
        "spl": float(spl),
        "steps": float(steps),
        "path_length": float(info["path_length"]),
        "shortest_path_length": float(shortest),
        "final_distance": float(info["distance"]),
        "min_distance": float(info["min_distance"]),
        "min_clearance": float(info["min_clearance"]),
        "mean_speed": float(speed_sum / steps),
        "mean_action_norm": float(action_sum / steps),
        "action_saturation_rate": float(saturated / steps),
    }


def evaluate_episodes(
    env: PointMassObstacleEnv,
    policy,
    seeds: list[int],
) -> list[dict]:
    return [rollout(env, policy, seed) for seed in seeds]


def aggregate_episode_metrics(rows: list[dict]) -> dict:
    metrics = (
        "success",
        "collision",
        "timeout",
        "spl",
        "steps",
        "path_length",
        "final_distance",
        "min_distance",
        "min_clearance",
        "mean_speed",
        "mean_action_norm",
        "action_saturation_rate",
    )
    return {
        **{
            metric: float(np.mean([row[metric] for row in rows]))
            for metric in metrics
        },
        "n_eval_episodes": len(rows),
    }
