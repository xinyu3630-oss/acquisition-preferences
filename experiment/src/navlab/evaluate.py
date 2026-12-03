"""评测：在一批固定场景上跑策略，统计成功率、SPL 等指标。

两个容易被忽略、但决定论文可信度的细节：

  1. 所有方法必须在**同一批测试场景**上评测（paired evaluation），
     否则成功率差 3% 可能只是场景难度不同。
  2. 每个实验至少跑 3 个随机种子，汇报 均值 ± 标准差。
     只报一个种子的结果，审稿人一定会让你补。
"""

from __future__ import annotations

import numpy as np

from .data import get_obs
from .env import PointNavEnv
from .planner import AStarPlanner, shortcut_path


def shortest_path_length(env: PointNavEnv, resolution: float = 0.1) -> float:
    """当前场景下专家走得出的最短路径长度（用于 SPL 的分母）。"""
    planner = AStarPlanner(env, resolution=resolution)
    path = planner.plan(env.pos, env.goal)
    if path is None:
        return float(np.linalg.norm(env.goal - env.pos))
    path = shortcut_path(env, path, margin=0.0)
    return float(sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:])))


def rollout(
    env: PointNavEnv,
    policy,
    seed: int,
    obs_mode: str = "full",
    *,
    shortest_len: float | None = None,
    record: bool = False,
) -> tuple[dict, dict]:
    """跑一个 episode，返回 (指标, 轨迹)。"""
    env.reset(seed=seed)
    start = env.pos.copy()
    if shortest_len is None:
        shortest_len = shortest_path_length(env)

    traj = {"pos": [env.pos.copy()], "obs": [], "act": []} if record else None
    done = False
    info = {"success": False, "collision": False, "timeout": False}
    while not done:
        obs = get_obs(env, obs_mode)
        a = policy.act(obs)
        if record:
            traj["obs"].append(np.asarray(obs, dtype=np.float32).copy())
            traj["act"].append(np.asarray(a, dtype=np.float32).copy())
        obs, _, done, info = env.step(a)
        if record:
            traj["pos"].append(env.pos.copy())

    path_len = env.path_length
    spl = (shortest_len / max(path_len, shortest_len)) if info["success"] else 0.0
    metrics = {
        "success": float(info["success"]),
        "collision": float(info["collision"]),
        "timeout": float(info["timeout"]),
        "spl": float(spl),
        "path_len": float(path_len),
        "shortest_len": float(shortest_len),
        "steps": float(env.steps),
        "final_dist": float(np.linalg.norm(env.goal - env.pos)),
    }
    if record:
        traj["goal"] = env.goal.copy()
        traj["start"] = start
        traj["obstacles"] = env.obstacles.copy()
        traj["success"] = info["success"]
    return metrics, traj


def evaluate(
    policy,
    env: PointNavEnv,
    seeds: list[int],
    obs_mode: str = "full",
    shortest_lens: dict[int, float] | None = None,
) -> dict:
    """在固定场景集合上评测，返回汇总指标（成功率 / SPL / 碰撞率 ...）。"""
    rows = evaluate_episodes(
        policy,
        env,
        seeds,
        obs_mode=obs_mode,
        shortest_lens=shortest_lens,
    )
    return aggregate_episode_metrics(rows)


def evaluate_episodes(
    policy,
    env: PointNavEnv,
    seeds: list[int],
    obs_mode: str = "full",
    shortest_lens: dict[int, float] | None = None,
) -> list[dict]:
    """逐个测试场景运行策略，返回每个场景的完整指标。"""
    rows = []
    for s in seeds:
        sl = None if shortest_lens is None else shortest_lens.get(s)
        m, _ = rollout(env, policy, s, obs_mode=obs_mode, shortest_len=sl)
        rows.append({"episode_seed": int(s), **m})
    return rows


def aggregate_episode_metrics(rows: list[dict]) -> dict:
    """把逐场景指标汇总为旧版 evaluate() 返回的字典。"""
    keys = ["success", "collision", "timeout", "spl", "path_len", "steps", "final_dist"]
    out = {f"{k}": float(np.mean([r[k] for r in rows])) for k in keys}
    out["success_std"] = float(np.std([r["success"] for r in rows]))
    out["n_episodes"] = len(rows)
    return out


def build_eval_seeds(base: int, n: int) -> list[int]:
    """固定测试集：从 base 开始连续取 n 个种子，所有方法共用。"""
    return [base + i for i in range(n)]


def precompute_shortest_lens(env: PointNavEnv, seeds: list[int]) -> dict[int, float]:
    """预先算好每个测试场景的最短路径长度，避免每个方法重复计算。"""
    lens = {}
    for s in seeds:
        env.reset(seed=s)
        lens[s] = shortest_path_length(env)
    return lens
