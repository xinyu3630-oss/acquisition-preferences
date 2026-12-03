"""汇总主动查询选中的状态分布，分析选择偏差。

输入是 08_budget_mvp.py 自动生成的 selection_log.csv。图中展示的是：
被选中状态特征均值 - 当轮候选状态池特征均值。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


METRICS = {
    "min_lidar_shift": "closer to obstacles\n(lower is tighter)",
    "goal_distance_shift": "goal-distance shift",
    "speed_shift": "speed shift",
    "uncertainty_shift": "uncertainty shift",
    "novelty_shift": "coverage-novelty shift",
    "low_clearance_shift": "low-clearance fraction shift",
    "within_round_diversity": "within-round nearest-neighbor\ndiversity (higher is better)",
}

COLORS = {
    "random": "tab:blue",
    "uncertainty": "tab:orange",
    "coverage_history": "tab:purple",
    "coverage_batch": "tab:brown",
    "coverage": "tab:green",
    "hybrid": "tab:red",
}


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    rows["low_clearance"] = rows["low_clearance"].astype(float)
    feature_cols = ["min_lidar_m", "goal_distance_m", "speed_norm"]
    features = rows[feature_cols].to_numpy(dtype=np.float64)
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    diversity_input = rows[
        ["method", "seed", "checkpoint", "round", *feature_cols]
    ].copy()
    diversity_input[feature_cols] = (features - mean) / scale

    diversity_rows = []
    for keys, group in diversity_input.groupby(
        ["method", "seed", "checkpoint", "round"]
    ):
        points = group[feature_cols].to_numpy(dtype=np.float64)
        if len(points) <= 1:
            continue
        distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        nearest = distance.min(axis=1)
        diversity_rows.append(
            {
                "method": keys[0],
                "checkpoint": keys[2],
                "within_round_diversity": float(nearest.mean()),
            }
        )
    diversity = (
        pd.DataFrame(diversity_rows)
        .groupby(["method", "checkpoint"], as_index=False)
        .agg(within_round_diversity=("within_round_diversity", "mean"))
    )

    grouped = (
        rows.groupby(["method", "checkpoint"], as_index=False)
        .agg(
            selected_min_lidar=("min_lidar_m", "mean"),
            selected_goal_distance=("goal_distance_m", "mean"),
            selected_speed=("speed_norm", "mean"),
            selected_uncertainty=("selected_uncertainty", "mean"),
            selected_novelty=("selected_novelty", "mean"),
            selected_low_clearance=("low_clearance", "mean"),
            pool_min_lidar=("pool_min_lidar_mean", "mean"),
            pool_goal_distance=("pool_goal_distance_mean", "mean"),
            pool_speed=("pool_speed_mean", "mean"),
            pool_uncertainty=("pool_uncertainty_mean", "mean"),
            pool_novelty=("pool_novelty_mean", "mean"),
            pool_low_clearance=("pool_low_clearance_frac", "mean"),
            n_selected=("selected_index", "size"),
            n_seeds=("seed", "nunique"),
        )
        .sort_values(["method", "checkpoint"])
    )
    grouped = grouped.merge(diversity, on=["method", "checkpoint"], how="left")
    grouped["min_lidar_shift"] = (
        grouped["selected_min_lidar"] - grouped["pool_min_lidar"]
    )
    grouped["goal_distance_shift"] = (
        grouped["selected_goal_distance"] - grouped["pool_goal_distance"]
    )
    grouped["speed_shift"] = grouped["selected_speed"] - grouped["pool_speed"]
    grouped["uncertainty_shift"] = (
        grouped["selected_uncertainty"] - grouped["pool_uncertainty"]
    )
    grouped["novelty_shift"] = (
        grouped["selected_novelty"] - grouped["pool_novelty"]
    )
    grouped["low_clearance_shift"] = (
        grouped["selected_low_clearance"] - grouped["pool_low_clearance"]
    )
    return grouped


def plot_summary(summary: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    for ax, metric in zip(axes.ravel(), METRICS):
        for method, group in summary.groupby("method"):
            group = group.sort_values("checkpoint")
            ax.plot(
                group["checkpoint"],
                group[metric],
                marker="o",
                lw=2,
                color=COLORS.get(method),
                label=method,
            )
        ax.axhline(0.0, color="black", lw=1, alpha=0.5)
        ax.set_title(METRICS[metric], fontsize=10)
        ax.grid(alpha=0.25)
        if metric in {"low_clearance_shift"}:
            ax.set_ylabel("selected - pool")
    for ax in axes[-1, :]:
        ax.set_xlabel("cumulative expert queries")
    for ax in axes.ravel()[len(METRICS):]:
        ax.axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False)
    fig.suptitle(
        "Selected-state distribution minus candidate-pool distribution",
        y=0.98,
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results" / "e2_four_methods_3seed_20261104",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    log_path = args.results / "selection_log.csv"
    if not log_path.exists():
        raise FileNotFoundError(
            f"缺少 {log_path}。请先使用当前版本 08_budget_mvp.py 重新运行实验。"
        )
    rows = pd.read_csv(log_path)
    required = {
        "method",
        "seed",
        "checkpoint",
        "min_lidar_m",
        "goal_distance_m",
        "speed_norm",
        "selected_uncertainty",
        "selected_novelty",
        "low_clearance",
        "pool_min_lidar_mean",
        "pool_goal_distance_mean",
        "pool_speed_mean",
        "pool_uncertainty_mean",
        "pool_novelty_mean",
        "pool_low_clearance_frac",
    }
    missing = required - set(rows.columns)
    if missing:
        raise RuntimeError(f"selection_log.csv 缺少字段: {sorted(missing)}")

    summary = summarize(rows)
    out_dir = args.out or args.results
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "selection_summary.csv", index=False)
    (out_dir / "selection_summary.md").write_text(
        summary.round(4).to_string(index=False) + "\n",
        encoding="utf-8",
    )
    plot_summary(summary, out_dir / "fig_selection_bias.png")
    print(f"已保存: {out_dir / 'selection_summary.csv'}")
    print(f"已保存: {out_dir / 'fig_selection_bias.png'}")


if __name__ == "__main__":
    main()
