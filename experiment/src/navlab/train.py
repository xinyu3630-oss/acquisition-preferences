"""训练脚本：把 (obs, action) 数据用监督学习的方式拟合出一个策略。

这就是行为克隆的全部内容——没有强化学习的探索、没有 reward，
只有一个回归损失：让策略输出的动作尽量接近专家标注的动作。
（论文里的 "BC"、"IL"、"SFT" 在算法层面基本都是这件事。）
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .data import Dataset
from .model import MLPPolicy


def train_bc(
    data: Dataset,
    obs_dim: int,
    *,
    action_dim: int = 2,
    v_max: float = 1.0,
    hidden: int = 256,
    epochs: int = 60,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    verbose: bool = False,
):
    """返回 (policy, loss_history)。"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cpu")  # 这个项目规模很小，CPU 足够，避免 GPU 环境依赖

    policy = MLPPolicy(obs_dim, action_dim, hidden=hidden, v_max=v_max).to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    obs = torch.as_tensor(data.obs, dtype=torch.float32, device=device)
    act = torch.as_tensor(data.act, dtype=torch.float32, device=device)
    n = len(obs)
    rng = np.random.default_rng(seed)
    history = []

    for ep in range(epochs):
        perm = rng.permutation(n)
        total = 0.0
        policy.train()
        for i in range(0, n, batch_size):
            idx = torch.as_tensor(perm[i:i + batch_size], dtype=torch.long)
            pred = policy(obs[idx])
            loss = loss_fn(pred, act[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / n)
        if verbose and (ep + 1) % 10 == 0:
            print(f"    epoch {ep + 1:3d}/{epochs}  train MSE = {history[-1]:.5f}")

    policy.eval()
    return policy, history
