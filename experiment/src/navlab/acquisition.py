"""固定预算主动模仿学习的状态选择准则。

候选池由当前策略产生，但只有被选中的状态真正加入训练集并计入查询预算。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .model import EnsemblePolicy


@dataclass(frozen=True)
class SelectionResult:
    """一次状态选择的索引及用于诊断的得分。"""

    indices: np.ndarray
    uncertainty: np.ndarray
    novelty: np.ndarray


def subset_dataset(data: Dataset, indices: np.ndarray) -> Dataset:
    """按行索引构造候选数据的子集。"""
    idx = np.asarray(indices, dtype=np.int64)
    return Dataset(data.obs[idx].copy(), data.act[idx].copy())


def _check_k(data: Dataset, k: int) -> None:
    if k < 0 or k > len(data):
        raise ValueError(f"k 必须在 [0, {len(data)}] 内，实际为 {k}")


def _standardize(
    covered_obs: np.ndarray | None,
    candidate_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按状态池统计量标准化距离，避免某个观测维度主导样本选择。"""
    candidate_obs = np.asarray(candidate_obs, dtype=np.float64)
    if covered_obs is None or len(covered_obs) == 0:
        reference = candidate_obs
        covered_scaled = np.empty(
            (0, candidate_obs.shape[1]), dtype=np.float64
        )
    else:
        covered_obs = np.asarray(covered_obs, dtype=np.float64)
        reference = np.concatenate([covered_obs, candidate_obs], axis=0)
        covered_scaled = covered_obs

    mean = reference.mean(axis=0)
    scale = reference.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    covered_scaled = (covered_scaled - mean) / scale
    candidate_scaled = (candidate_obs - mean) / scale
    return covered_scaled, candidate_scaled


def _min_distance_to_bank(
    candidate_scaled: np.ndarray,
    covered_scaled: np.ndarray,
    *,
    chunk_size: int = 128,
) -> np.ndarray:
    """分块计算每个候选状态到已覆盖集合的最近欧氏距离。"""
    n = len(candidate_scaled)
    if covered_scaled.size == 0:
        return np.full(n, np.inf, dtype=np.float64)
    out = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        diff = candidate_scaled[start:stop, None, :] - covered_scaled[None, :, :]
        out[start:stop] = np.linalg.norm(diff, axis=2).min(axis=1)
    return out


def state_novelty(
    candidate_obs: np.ndarray,
    covered_obs: np.ndarray | None,
) -> np.ndarray:
    """计算候选状态到已覆盖集合的标准化最近距离。"""
    covered_scaled, candidate_scaled = _standardize(covered_obs, candidate_obs)
    return _min_distance_to_bank(candidate_scaled, covered_scaled)


def _greedy_k_center(
    candidate_obs: np.ndarray,
    k: int,
    covered_obs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """用贪心 k-center 选择 k 个最少重复的状态。"""
    n = len(candidate_obs)
    if k < 0 or k > n:
        raise ValueError(f"k 必须在 [0, {n}] 内，实际为 {k}")
    if k == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, np.empty(0, dtype=np.float64)

    covered_scaled, candidate_scaled = _standardize(covered_obs, candidate_obs)
    min_dist = state_novelty(candidate_obs, covered_obs)
    if not np.isfinite(min_dist).any():
        min_dist = np.linalg.norm(candidate_scaled, axis=1)

    selected = []
    novelty = []
    available = np.ones(n, dtype=bool)
    for _ in range(k):
        scores = np.where(available, min_dist, -np.inf)
        idx = int(np.argmax(scores))
        if not np.isfinite(scores[idx]):
            break
        selected.append(idx)
        novelty.append(float(min_dist[idx]))
        available[idx] = False
        delta = np.linalg.norm(
            candidate_scaled - candidate_scaled[idx][None, :], axis=1
        )
        min_dist = np.minimum(min_dist, delta)
        min_dist[idx] = -np.inf

    return np.asarray(selected, dtype=np.int64), np.asarray(
        novelty, dtype=np.float32
    )


def select_random(
    data: Dataset, k: int, rng: np.random.Generator
) -> SelectionResult:
    """均匀随机选择 k 个不同状态。"""
    _check_k(data, k)
    indices = rng.choice(len(data), size=k, replace=False).astype(np.int64)
    return SelectionResult(
        indices=indices,
        uncertainty=np.full(k, np.nan, dtype=np.float32),
        novelty=np.full(k, np.nan, dtype=np.float32),
    )


def select_uncertainty(
    data: Dataset, k: int, ensemble: EnsemblePolicy
) -> SelectionResult:
    """选择集成动作方差最大的 k 个状态。"""
    _check_k(data, k)
    _, uncertainty = ensemble.predict_with_uncertainty(data.obs)
    indices = np.argsort(-uncertainty, kind="stable")[:k].astype(np.int64)
    return SelectionResult(
        indices=indices,
        uncertainty=uncertainty[indices].astype(np.float32),
        novelty=np.full(k, np.nan, dtype=np.float32),
    )


def select_coverage(
    data: Dataset,
    k: int,
    covered_obs: np.ndarray | None,
) -> SelectionResult:
    """用 Core-set / 贪心 k-center 选择状态空间中最不重复的 k 个状态。"""
    _check_k(data, k)
    indices, novelty = _greedy_k_center(data.obs, k, covered_obs)
    return SelectionResult(
        indices=indices,
        uncertainty=np.full(len(indices), np.nan, dtype=np.float32),
        novelty=novelty,
    )


def select_coverage_history(
    data: Dataset,
    k: int,
    covered_obs: np.ndarray | None,
) -> SelectionResult:
    """只按到历史标签库的最近距离取 Top-K，不做轮内去重。"""
    _check_k(data, k)
    novelty = state_novelty(data.obs, covered_obs)
    if not np.isfinite(novelty).any():
        _, candidate_scaled = _standardize(covered_obs, data.obs)
        novelty = np.linalg.norm(
            candidate_scaled - candidate_scaled.mean(axis=0, keepdims=True),
            axis=1,
        )
    indices = np.argsort(-novelty, kind="stable")[:k].astype(np.int64)
    return SelectionResult(
        indices=indices,
        uncertainty=np.full(len(indices), np.nan, dtype=np.float32),
        novelty=novelty[indices].astype(np.float32),
    )


def select_coverage_batch(
    data: Dataset,
    k: int,
    covered_obs: np.ndarray | None,
) -> SelectionResult:
    """只扩大当前查询批次内部的多样性，不使用历史库作为覆盖目标。

    为避免把特征尺度变化混入消融，标准化统计量仍与完整 Coverage 一致，
    使用历史库与当前候选池的合并统计量；历史状态不参与 k-center 距离目标。
    """
    _check_k(data, k)
    if k == 0:
        empty = np.empty(0, dtype=np.int64)
        return SelectionResult(
            empty,
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )

    _, candidate_scaled = _standardize(covered_obs, data.obs)
    center = candidate_scaled.mean(axis=0, keepdims=True)
    min_dist = np.linalg.norm(candidate_scaled - center, axis=1)
    selected = []
    batch_distance = []
    available = np.ones(len(data), dtype=bool)
    for _ in range(k):
        scores = np.where(available, min_dist, -np.inf)
        idx = int(np.argmax(scores))
        selected.append(idx)
        batch_distance.append(float(min_dist[idx]))
        available[idx] = False
        delta = np.linalg.norm(
            candidate_scaled - candidate_scaled[idx][None, :], axis=1
        )
        min_dist = np.minimum(min_dist, delta)
        min_dist[idx] = -np.inf

    indices = np.asarray(selected, dtype=np.int64)
    return SelectionResult(
        indices=indices,
        uncertainty=np.full(len(indices), np.nan, dtype=np.float32),
        novelty=np.asarray(batch_distance, dtype=np.float32),
    )


def select_hybrid(
    data: Dataset,
    k: int,
    ensemble: EnsemblePolicy,
    covered_obs: np.ndarray | None,
    *,
    uncertainty_multiplier: int = 3,
) -> SelectionResult:
    """先取不确定性 Top-M，再用 Core-set 从 M 个状态中选出 K 个。

    Hybrid 的第一阶段保证候选状态有较高查询价值，第二阶段避免把预算
    全部花在同一困难区域。`uncertainty_multiplier` 控制 M / K。
    """
    _check_k(data, k)
    if k == 0:
        empty = np.empty(0, dtype=np.int64)
        return SelectionResult(
            empty,
            np.empty(0, dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
    if uncertainty_multiplier < 1:
        raise ValueError("uncertainty_multiplier 必须大于等于 1")

    _, uncertainty = ensemble.predict_with_uncertainty(data.obs)
    m = min(len(data), max(k, k * uncertainty_multiplier))
    top = np.argsort(-uncertainty, kind="stable")[:m]
    local, novelty = _greedy_k_center(data.obs[top], k, covered_obs)
    indices = top[local].astype(np.int64)
    return SelectionResult(
        indices=indices,
        uncertainty=uncertainty[indices].astype(np.float32),
        novelty=novelty,
    )


def select_states(
    method: str,
    data: Dataset,
    k: int,
    *,
    ensemble: EnsemblePolicy,
    rng: np.random.Generator,
    covered_obs: np.ndarray | None = None,
    hybrid_multiplier: int = 3,
) -> SelectionResult:
    """按方法名调用对应的选择准则。"""
    if method == "random":
        return select_random(data, k, rng)
    if method == "uncertainty":
        return select_uncertainty(data, k, ensemble)
    if method == "coverage":
        return select_coverage(data, k, covered_obs)
    if method == "coverage_history":
        return select_coverage_history(data, k, covered_obs)
    if method == "coverage_batch":
        return select_coverage_batch(data, k, covered_obs)
    if method == "hybrid":
        return select_hybrid(
            data,
            k,
            ensemble,
            covered_obs,
            uncertainty_multiplier=hybrid_multiplier,
        )
    raise ValueError(f"未知采样准则: {method}")
