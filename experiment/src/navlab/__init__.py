"""embodied-nav-lab：一个小而完整的具身智能算法实验项目。

模块划分对应一篇论文的标准结构：

    env.py        -> 实验平台（任务、观测、动作、动力学）
    planner.py    -> 专家策略 / 上界
    data.py       -> 数据（专家示范、DAgger 在线标注）
    model.py      -> 模型（策略网络）
    train.py      -> 训练（监督学习 / 行为克隆）
    evaluate.py   -> 评测（成功率、SPL、paired evaluation）
    experiments.py-> 实验矩阵（数据缩放、算法对比、消融、鲁棒性）
"""

from .data import (
    Dataset,
    collect_dagger_data,
    collect_expert_demos,
    collect_policy_candidates,
    get_obs,
    obs_dim_of,
)
from .env import EnvConfig, PointNavEnv
from .evaluate import (
    aggregate_episode_metrics,
    build_eval_seeds,
    evaluate,
    evaluate_episodes,
    precompute_shortest_lens,
    rollout,
)
from .planner import ExpertPolicy

# 模型与训练依赖 PyTorch。单独拆开是为了让你在没有 torch 的机器上
# 也能先调试环境和专家策略（这一步往往比训练更容易出 bug）。
try:
    from .acquisition import (
        SelectionResult,
        select_states,
        state_novelty,
        subset_dataset,
    )
    from .model import EnsemblePolicy, MLPPolicy, count_parameters
    from .train import train_bc
except ImportError as exc:  # pragma: no cover
    print(f"[navlab] 警告：PyTorch 相关模块不可用（{exc}）。"
          f"环境/专家/数据模块仍可正常使用。")
    MLPPolicy = None
    EnsemblePolicy = None
    count_parameters = None
    train_bc = None
    select_states = None
    subset_dataset = None
    SelectionResult = None
    state_novelty = None

__all__ = [
    "EnvConfig", "PointNavEnv",
    "ExpertPolicy",
    "Dataset", "collect_expert_demos", "collect_dagger_data",
    "collect_policy_candidates", "get_obs", "obs_dim_of",
    "MLPPolicy", "EnsemblePolicy", "count_parameters",
    "SelectionResult", "select_states", "state_novelty", "subset_dataset",
    "train_bc",
    "evaluate", "evaluate_episodes", "aggregate_episode_metrics",
    "rollout", "build_eval_seeds", "precompute_shortest_lens",
]
