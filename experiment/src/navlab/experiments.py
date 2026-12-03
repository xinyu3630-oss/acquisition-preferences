"""实验矩阵。这里对应论文里的每一个表格 / 每一张图。

本项目要回答的科学问题（research question）：

    RQ1  模仿学习的效果随专家示范数据量如何变化？（数据缩放，data scaling）
    RQ2  朴素 BC 在闭环执行时会失败多少？DAgger 能修复多少？（核心实验）
    RQ3  性能提升来自"更多的数据"还是"更对的数据"？（BC+噪声 vs DAgger）
    RQ4  观测里的哪个成分是必要的？（消融实验，ablation）
    RQ5  训练时没见过的传感器噪声下还稳不稳定？（鲁棒性 / 泛化）

跑实验的工程习惯：
    * 所有方法共用同一套测试场景（paired evaluation）
    * 每个设置跑多个随机种子，汇报 均值 ± 标准差
    * 结果一律落盘成 CSV，画图脚本只读 CSV，不重跑实验
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Dataset, collect_dagger_data, collect_expert_demos, obs_dim_of
from .env import EnvConfig, PointNavEnv
from .evaluate import build_eval_seeds, evaluate, precompute_shortest_lens
from .planner import ExpertPolicy
from .train import train_bc


@dataclass
class ExpConfig:
    seeds: tuple = (0, 1, 2)            # 随机种子（至少 3 个）
    eval_seed_base: int = 20000         # 测试集场景编号起点
    eval_episodes: int = 50             # 每个方法评测多少个场景
    train_seed_base: int = 0            # 训练集场景编号起点
    epochs: int = 300                   # 每个策略训练多少个 epoch
    demo_counts: tuple = (5, 10, 20, 40, 80, 160)  # RQ1 的数据量网格（含"数据太少"和"数据很多"两端）
    dagger_demos: int = 20              # RQ2/RQ3 固定 20 个示范
    dagger_iters: int = 5               # DAgger 迭代轮数
    dagger_eps_per_iter: int = 10       # 每轮采集多少个 episode
    noise_levels: tuple = (0.0, 0.05, 0.15, 0.30, 0.60)  # RQ5 的传感器噪声强度
    device: str = "cpu"


def _make_env(cfg: ExpConfig, sensor_noise: float = 0.0) -> PointNavEnv:
    env_cfg = EnvConfig(sensor_noise=sensor_noise)
    return PointNavEnv(env_cfg)


def _train_kwargs(cfg: ExpConfig):
    return dict(epochs=cfg.epochs, v_max=1.0, hidden=256)


# ---------------------------------------------------------------------- #
# 基线：专家上界与随机策略下界
# ---------------------------------------------------------------------- #
def run_baselines(cfg: ExpConfig) -> pd.DataFrame:
    env = _make_env(cfg)
    seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
    shortest = precompute_shortest_lens(env, seeds)

    class RandomPolicy:
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        def reset(self):
            pass

        def act(self, obs):
            a = self.rng.normal(0, 1, size=2)
            return a / max(np.linalg.norm(a), 1e-8) * 0.5

    class ExpertWrapper:
        def __init__(self, env):
            self.env = env
            self.expert = ExpertPolicy(env)

        def reset(self):
            self.expert.reset()

        def act(self, obs):
            return self.expert.act()

    rows = []
    for name, policy in [("expert", ExpertWrapper(env)),
                         ("random", RandomPolicy(cfg.seeds[0]))]:
        # 专家需要每个 episode 重新规划，因此手动循环
        per_ep = []
        for s in seeds:
            env.reset(seed=s)
            policy.reset()
            done = False
            info = {"success": False, "collision": False, "timeout": False}
            while not done:
                a = policy.act(None)
                _, _, done, info = env.step(a)
            per_ep.append({
                "success": float(info["success"]),
                "collision": float(info["collision"]),
                "timeout": float(info["timeout"]),
                "spl": float(shortest[s] / max(env.path_length, shortest[s])) if info["success"] else 0.0,
                "path_len": float(env.path_length),
            })
        rows.append({
            "method": name,
            "success": np.mean([r["success"] for r in per_ep]),
            "success_std": np.std([r["success"] for r in per_ep]),
            "spl": np.mean([r["spl"] for r in per_ep]),
            "collision": np.mean([r["collision"] for r in per_ep]),
            "timeout": np.mean([r["timeout"] for r in per_ep]),
            "path_len": np.mean([r["path_len"] for r in per_ep]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# RQ1：数据缩放 —— 示范越多，BC 越好吗？好到什么程度就饱和了？
# ---------------------------------------------------------------------- #
def run_data_scaling(cfg: ExpConfig, log=print) -> pd.DataFrame:
    env = _make_env(cfg)
    eval_seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
    shortest = precompute_shortest_lens(env, eval_seeds)
    rows = []
    for n_demos in cfg.demo_counts:
        for seed in cfg.seeds:
            data = collect_expert_demos(
                env, n_demos, seed=cfg.train_seed_base + seed
            )
            policy, _ = train_bc(
                data, obs_dim_of(env), seed=seed, **_train_kwargs(cfg)
            )
            m = evaluate(policy, env, eval_seeds, shortest_lens=shortest)
            rows.append({"method": "BC", "n_demos": n_demos, "seed": seed,
                         "n_samples": len(data), **m})
            log(f"  [RQ1] BC demos={n_demos:4d} seed={seed} "
                f"success={m['success']:.3f} spl={m['spl']:.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# RQ2 + RQ3：BC vs BC+动作噪声 vs DAgger
# ---------------------------------------------------------------------- #
def run_dagger(cfg: ExpConfig, log=print) -> pd.DataFrame:
    env = _make_env(cfg)
    eval_seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
    shortest = precompute_shortest_lens(env, eval_seeds)
    rows = []
    for seed in cfg.seeds:
        # --- 基线 1：纯 BC ---
        base = collect_expert_demos(env, cfg.dagger_demos, seed=cfg.train_seed_base + seed)
        policy, _ = train_bc(base, obs_dim_of(env), seed=seed, **_train_kwargs(cfg))
        m = evaluate(policy, env, eval_seeds, shortest_lens=shortest)
        rows.append({"method": "BC", "iter": 0, "seed": seed, "n_samples": len(base), **m})
        log(f"  [RQ2] BC              seed={seed} success={m['success']:.3f} spl={m['spl']:.3f}")

        # --- 基线 2：BC + 专家动作噪声（更"多样"的数据，但不是更"对"的状态）---
        noisy = collect_expert_demos(
            env, cfg.dagger_demos, seed=cfg.train_seed_base + seed, action_noise=0.4
        )
        policy_noise, _ = train_bc(noisy, obs_dim_of(env), seed=seed, **_train_kwargs(cfg))
        m = evaluate(policy_noise, env, eval_seeds, shortest_lens=shortest)
        rows.append({"method": "BC+noise", "iter": 0, "seed": seed,
                     "n_samples": len(noisy), **m})
        log(f"  [RQ3] BC+noise        seed={seed} success={m['success']:.3f} spl={m['spl']:.3f}")

        # --- 主角：DAgger 迭代 ---
        data = base
        for it in range(1, cfg.dagger_iters + 1):
            new = collect_dagger_data(
                env, policy, cfg.dagger_eps_per_iter, seed=1000 + seed * 100 + it
            )
            data = data.append(new)
            policy, _ = train_bc(data, obs_dim_of(env), seed=seed, **_train_kwargs(cfg))
            m = evaluate(policy, env, eval_seeds, shortest_lens=shortest)
            rows.append({"method": "DAgger", "iter": it, "seed": seed,
                         "n_samples": len(data), **m})
            log(f"  [RQ2] DAgger iter={it}     seed={seed} success={m['success']:.3f} "
                f"spl={m['spl']:.3f} n={len(data)}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# RQ4：消融实验 —— 去掉雷达、去掉目标，性能掉多少？
# ---------------------------------------------------------------------- #
def run_ablation_obs(cfg: ExpConfig, log=print) -> pd.DataFrame:
    rows = []
    for obs_mode in ("full", "no_lidar", "no_goal"):
        env = _make_env(cfg)
        eval_seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
        shortest = precompute_shortest_lens(env, eval_seeds)
        for seed in cfg.seeds:
            data = collect_expert_demos(
                env, 50, seed=cfg.train_seed_base + seed, obs_mode=obs_mode
            )
            policy, _ = train_bc(
                data, obs_dim_of(env, obs_mode), seed=seed, **_train_kwargs(cfg)
            )
            m = evaluate(policy, env, eval_seeds, obs_mode=obs_mode, shortest_lens=shortest)
            rows.append({"obs_mode": obs_mode, "obs_dim": obs_dim_of(env, obs_mode),
                         "seed": seed, **m})
            log(f"  [RQ4] obs={obs_mode:9s} seed={seed} success={m['success']:.3f} "
                f"collision={m['collision']:.3f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# RQ5：鲁棒性 —— 训练在无噪声环境，测试在带噪声的传感器上
# ---------------------------------------------------------------------- #
def run_noise_robustness(cfg: ExpConfig, log=print) -> pd.DataFrame:
    rows = []
    for seed in cfg.seeds:
        train_env = _make_env(cfg, sensor_noise=0.0)
        data = collect_expert_demos(train_env, 50, seed=cfg.train_seed_base + seed)
        policy, _ = train_bc(data, obs_dim_of(train_env), seed=seed, **_train_kwargs(cfg))
        for noise in cfg.noise_levels:
            test_env = _make_env(cfg, sensor_noise=noise)
            eval_seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
            shortest = precompute_shortest_lens(test_env, eval_seeds)
            m = evaluate(policy, test_env, eval_seeds, shortest_lens=shortest)
            rows.append({"sensor_noise": noise, "seed": seed, **m})
            log(f"  [RQ5] noise={noise:.2f} seed={seed} success={m['success']:.3f} "
                f"collision={m['collision']:.3f}")
    return pd.DataFrame(rows)
