"""数据收集：专家示范（demonstrations）与 DAgger 的在线标注。

模仿学习的核心流程：

    BC（Behavior Cloning，行为克隆）
        → 专家跑 N 个 episode，把 (obs, action) 成对记录下来
        → 神经网络做监督学习，最小化 ||π(obs) - a_expert||²
        → 问题：训练时只看过"专家走过的状态"，一旦自己走偏就懵了（covariate shift）

    DAgger（Dataset Aggregation，Ross et al. 2011）
        → 每轮先让当前策略自己跑，遇到什么状态都让专家标注"此处该怎么做"
        → 把新数据并回数据集重新训练
        → 用"在线纠错数据"修补 covariate shift

本文件同时提供两种数据的收集函数，接口保持一致，方便你扩展成别的算法。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .env import PointNavEnv
from .planner import ExpertPolicy


# ---------------------------------------------------------------------- #
# 观测模式（消融实验用）：名字 -> (取观测的函数名, 维度)
# ---------------------------------------------------------------------- #
def get_obs(env: PointNavEnv, mode: str = "full") -> np.ndarray:
    if mode == "full":
        return env._obs()
    if mode == "no_lidar":
        return env.obs_without_lidar()
    if mode == "no_goal":
        return env.obs_without_goal()
    raise ValueError(f"未知观测模式: {mode}")


def obs_dim_of(env: PointNavEnv, mode: str = "full") -> int:
    return len(get_obs(env, mode))


@dataclass
class Dataset:
    obs: np.ndarray   # (N, obs_dim)
    act: np.ndarray   # (N, action_dim)

    def __len__(self) -> int:
        return len(self.obs)

    def append(self, other: "Dataset") -> "Dataset":
        return Dataset(
            np.concatenate([self.obs, other.obs], axis=0),
            np.concatenate([self.act, other.act], axis=0),
        )


def collect_expert_demos(
    env: PointNavEnv,
    n_episodes: int,
    seed: int = 0,
    obs_mode: str = "full",
    action_noise: float = 0.0,
    label_noise: float = 0.0,
) -> Dataset:
    """让专家跑 n_episodes 个 episode，记录所有 (obs, action)。

    action_noise > 0 时给**执行**动作加噪声，机器人会偏离专家轨迹；
    默认标签仍是干净专家动作，这是 DART 式数据增强。
    label_noise > 0 时另外给记录的动作标签加噪，用于模拟低质量专家。
    """
    rng = np.random.default_rng(seed)
    label_rng = np.random.default_rng(seed + 1_000_003)
    obs_list, act_list = [], []
    for ep in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + ep)
        expert = ExpertPolicy(env)
        expert.reset()
        done = False
        while not done:
            a_expert = expert.act()
            a = a_expert
            if action_noise > 0:
                a = a + rng.normal(0.0, action_noise, size=a.shape)
            a_label = a_expert
            if label_noise > 0:
                a_label = a_label + label_rng.normal(
                    0.0, label_noise, size=a_label.shape
                )
            obs_list.append(get_obs(env, obs_mode))
            act_list.append(a_label)
            obs, _, done, _ = env.step(a)
    return Dataset(np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32))


def collect_dagger_data(
    env: PointNavEnv,
    policy,
    n_episodes: int,
    seed: int = 0,
    obs_mode: str = "full",
    label_noise: float = 0.0,
) -> Dataset:
    """DAgger 的一轮数据收集：策略自己开车，专家坐在副驾随时标注正确答案。"""
    return collect_policy_candidates(
        env,
        policy,
        n_episodes,
        seed=seed,
        obs_mode=obs_mode,
        label_noise=label_noise,
    )


def collect_policy_candidates(
    env: PointNavEnv,
    policy,
    n_episodes: int,
    seed: int = 0,
    obs_mode: str = "full",
    label_noise: float = 0.0,
) -> Dataset:
    """收集策略访问到的候选状态及其专家标签。

    固定预算协议先用策略生成候选状态池，但只把被选中的样本计入标注预算。
    仿真中为了后续能对任意历史状态查询专家，这里预先计算专家动作作为 oracle 缓存；
    标注成本仍只按最终被选中的状态数计算，不能把候选池大小当作成本。
    """
    obs_list, act_list = [], []
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        obs = env.reset(seed=seed * 1000 + ep)
        expert = ExpertPolicy(env)
        expert.reset()
        done = False
        while not done:
            a_policy = policy.act(get_obs(env, obs_mode))   # 策略执行的动作
            a_expert = expert.act()                          # 专家给出的标签
            a_label = a_expert
            if label_noise > 0:
                a_label = a_label + rng.normal(
                    0.0, label_noise, size=a_label.shape
                )
            obs_list.append(get_obs(env, obs_mode))
            act_list.append(a_label)
            obs, _, done, _ = env.step(a_policy)             # 用策略的动作推进环境
    return Dataset(np.asarray(obs_list, dtype=np.float32), np.asarray(act_list, dtype=np.float32))
