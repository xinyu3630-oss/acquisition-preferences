"""策略网络：一个朴素的多层感知机（MLP）。

输入 observation，输出动作（期望速度）。这就是最基础的 end-to-end 策略网络。
之后你要换成 CNN / Transformer / Diffusion Policy，换的就是这一个文件。
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int = 2, hidden: int = 256, v_max: float = 1.0):
        super().__init__()
        self.v_max = v_max
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # 用 tanh 把输出限制在 [-v_max, v_max]，使预测动作天然落在执行器允许范围内
        return self.v_max * torch.tanh(self.net(obs))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """单步推理：ndarray 进，ndarray 出，接口与专家策略完全一致。"""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        return self(x).squeeze(0).numpy()


class EnsemblePolicy:
    """把多个 MLP 组合成一个策略，并用动作方差估计状态不确定性。"""

    def __init__(self, members: list[MLPPolicy]):
        if not members:
            raise ValueError("EnsemblePolicy 至少需要一个成员")
        self.members = members

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """执行时使用集成平均动作。"""
        actions, _ = self.predict_with_uncertainty(np.asarray(obs)[None, :])
        return actions[0]

    @torch.no_grad()
    def predict_with_uncertainty(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回集成平均动作和每个状态的标量动作方差。"""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32))
        preds = torch.stack([member(x) for member in self.members], dim=0)
        mean = preds.mean(dim=0)
        variance = preds.var(dim=0, unbiased=False).mean(dim=-1)
        return mean.numpy(), variance.numpy()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
