"""E11 PointMass结果审计、配对bootstrap与论文图生成。"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "embodied-nav-mplconfig"))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


METRICS = {
    "success": ("Success rate", 1.0),
    "collision": ("Collision rate", -1.0),
    "spl": ("SPL", 1.0),
    "final_distance": ("Final distance (m)", -1.0),
    "timeout": ("Timeout rate", -1.0),
}
LABELS = {
    "random": "Random",
    "uncertainty": "Uncertainty",
    "coverage": "Coverage",
    "coverage_speed_cap": "SpeedCap",
    "coverage_distance_cap": "DistanceCap",
    "coverage_dual_cap": "DualCap",
}
COLORS = {
    "random": "#4C78A8",
    "uncertainty": "#EDC948",
    "coverage": "#59A14F",
    "coverage_speed_cap": "#F28E2B",
    "coverage_distance_cap": "#B279A2",
    "coverage_dual_cap": "#E15759",
}


def validate(rows: pd.DataFrame, episodes: pd.DataFrame) -> list[str]:
    row_required = {
        "method",
        "seed",
        "budget",
        "actual_queries",
        *METRICS,
    }
    episode_required = {
        "method",
        "training_seed",
        "budget",
        "episode_seed",
        *METRICS,
    }
    if missing := row_required - set(rows.columns):
        raise RuntimeError(f"rows.csv缺少字段: {sorted(missing)}")
    if missing := episode_required - set(episodes.columns):
        raise RuntimeError(f"episodes.csv缺少字段: {sorted(missing)}")
    if (rows["actual_queries"] != rows["budget"]).any():
        raise RuntimeError("存在actual_queries与budget不一致")
    keys = ["method", "training_seed", "budget", "episode_seed"]
    if episodes.duplicated(keys).any():
        raise RuntimeError("episodes.csv存在重复配对键")
    methods = sorted(episodes["method"].unique())
    if not {"random", "coverage"}.issubset(methods):
        raise RuntimeError("E11至少需要random和coverage")
    reference_keys = set(
        map(
            tuple,
            episodes[episodes["method"] == "coverage"][[
                "training_seed",
                "budget",
                "episode_seed",
            ]].to_numpy(),
        )
    )
    for method in methods:
        method_keys = set(
            map(
                tuple,
                episodes[episodes["method"] == method][[
                    "training_seed",
                    "budget",
                    "episode_seed",
                ]].to_numpy(),
            )
        )
        if method_keys != reference_keys:
            raise RuntimeError(f"{method}与Coverage的种子/预算/场景不配对")
    return methods


def paired_matrix(
    episodes: pd.DataFrame,
    budget: int,
    metric: str,
    reference: str,
    comparison: str,
) -> tuple[np.ndarray, int, int]:
    subset = episodes[episodes["budget"] == budget]
    pivot = subset.pivot(
        index="training_seed",
        columns=["method", "episode_seed"],
        values=metric,
    )
    seeds = sorted(subset["training_seed"].unique())
    scenes = sorted(subset["episode_seed"].unique())
    reference_values = pivot.loc[
        seeds, pd.IndexSlice[reference, scenes]
    ].to_numpy()
    comparison_values = pivot.loc[
        seeds, pd.IndexSlice[comparison, scenes]
    ].to_numpy()
    return comparison_values - reference_values, len(seeds), len(scenes)


def two_way_bootstrap(
    diff: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_seeds, n_scenes = diff.shape
    output = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        seed_indices = rng.integers(0, n_seeds, size=n_seeds)
        scene_indices = rng.integers(0, n_scenes, size=n_scenes)
        output[idx] = diff[np.ix_(seed_indices, scene_indices)].mean()
    return output


def comparison_pairs(methods: list[str]) -> list[tuple[str, str]]:
    pairs = [("random", "coverage")]
    for method in methods:
        if method in {"random", "coverage"}:
            continue
        pairs.append(("coverage", method))
        pairs.append(("random", method))
    return pairs


def analyze_pairs(
    episodes: pd.DataFrame,
    methods: list[str],
    *,
    n_boot: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(bootstrap_seed)
    records = []
    for reference, comparison in comparison_pairs(methods):
        for budget in sorted(episodes["budget"].unique()):
            for metric, (label, direction) in METRICS.items():
                diff, n_seeds, n_scenes = paired_matrix(
                    episodes,
                    int(budget),
                    metric,
                    reference,
                    comparison,
                )
                boot = two_way_bootstrap(diff, n_boot=n_boot, rng=rng)
                records.append(
                    {
                        "reference": reference,
                        "comparison": comparison,
                        "budget": int(budget),
                        "metric": metric,
                        "metric_label": label,
                        "beneficial_direction": (
                            "higher" if direction > 0 else "lower"
                        ),
                        "mean_diff_comparison_minus_reference": float(
                            diff.mean()
                        ),
                        "ci95_low": float(np.quantile(boot, 0.025)),
                        "ci95_high": float(np.quantile(boot, 0.975)),
                        "bootstrap_probability_better": float(
                            (direction * boot > 0).mean()
                        ),
                        "n_training_seeds": n_seeds,
                        "n_test_scenes": n_scenes,
                        "n_paired_observations": int(diff.size),
                    }
                )
    return pd.DataFrame(records)


def summarize_selection(selection: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "selected_novelty",
        "distance_to_target",
        "speed",
        "min_clearance",
        "low_clearance",
    ]
    required = {"method", "checkpoint", "training_seed", *metrics}
    if missing := required - set(selection.columns):
        raise RuntimeError(f"selection_log.csv缺少字段: {sorted(missing)}")
    per_seed = (
        selection.groupby(
            ["method", "checkpoint", "training_seed"], as_index=False
        )[metrics]
        .mean()
    )
    summary = per_seed.groupby(["method", "checkpoint"], as_index=False).agg(
        training_seeds=("training_seed", "nunique"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    )
    return summary.sort_values(["checkpoint", "method"])


def plot_performance(rows: pd.DataFrame, methods: list[str], path: Path) -> None:
    budgets = sorted(rows["budget"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    settings = (
        ("success", "Success rate"),
        ("collision", "Collision rate"),
        ("spl", "SPL"),
        ("final_distance", "Final distance (m)"),
    )
    for method in methods:
        data = rows[rows["method"] == method]
        for ax, (metric, label) in zip(axes.flat, settings):
            means = data.groupby("budget")[metric].mean().reindex(budgets)
            stds = (
                data.groupby("budget")[metric]
                .std()
                .reindex(budgets)
                .fillna(0.0)
            )
            ax.errorbar(
                budgets,
                means,
                yerr=stds,
                marker="o",
                capsize=3,
                lw=1.6,
                color=COLORS[method],
                label=LABELS[method],
            )
            ax.set_ylabel(label)
    for ax in axes.flat:
        ax.set_xlabel("Cumulative expert queries")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_primary_effects(paired: pd.DataFrame, path: Path) -> None:
    comparisons = [
        ("random", "uncertainty", "Uncertainty minus Random"),
        ("coverage", "uncertainty", "Uncertainty minus Coverage"),
        ("coverage", "coverage_speed_cap", "SpeedCap minus Coverage"),
        ("random", "coverage_speed_cap", "SpeedCap minus Random"),
        ("coverage", "coverage_dual_cap", "DualCap minus Coverage"),
        ("random", "coverage_dual_cap", "DualCap minus Random"),
    ]
    comparisons = [
        item
        for item in comparisons
        if not paired[
            (paired["reference"] == item[0])
            & (paired["comparison"] == item[1])
        ].empty
    ]
    if not comparisons:
        comparisons = [("random", "coverage", "Coverage minus Random")]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax, metric, scale, ylabel in (
        (axes[0], "success", 100.0, "Success difference (pp)"),
        (axes[1], "collision", 100.0, "Collision difference (pp)"),
    ):
        for idx, (reference, comparison, label) in enumerate(comparisons):
            group = paired[
                (paired["reference"] == reference)
                & (paired["comparison"] == comparison)
                & (paired["metric"] == metric)
            ].sort_values("budget")
            value = group["mean_diff_comparison_minus_reference"].to_numpy() * scale
            low = group["ci95_low"].to_numpy() * scale
            high = group["ci95_high"].to_numpy() * scale
            ax.errorbar(
                group["budget"],
                value,
                yerr=np.vstack([value - low, high - value]),
                marker="o",
                capsize=3,
                lw=1.5,
                label=label,
                color=list(COLORS.values())[idx],
            )
        ax.axhline(0.0, color="black", lw=1, alpha=0.6)
        ax.set_xlabel("Expert-query budget")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_selection(
    summary: pd.DataFrame, methods: list[str], path: Path
) -> None:
    budgets = sorted(summary["checkpoint"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    settings = (
        ("selected_novelty", "Selected-state novelty"),
        ("distance_to_target", "Distance to target (m)"),
        ("speed", "Planar speed"),
        ("min_clearance", "Minimum lidar clearance (m)"),
    )
    for method in methods:
        data = summary[summary["method"] == method].set_index("checkpoint")
        for ax, (metric, label) in zip(axes.flat, settings):
            ax.errorbar(
                budgets,
                data.loc[budgets, f"{metric}_mean"],
                yerr=data.loc[budgets, f"{metric}_std"].fillna(0.0),
                marker="o",
                capsize=3,
                lw=1.5,
                color=COLORS[method],
                label=LABELS[method],
            )
            ax.set_ylabel(label)
    for ax in axes.flat:
        ax.set_xlabel("Budget checkpoint")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261107)
    parser.add_argument(
        "--figure-prefix",
        default="e11",
        help="输出图片文件名前缀；E12分析时可设为e12",
    )
    args = parser.parse_args()
    if args.n_boot <= 0:
        parser.error("--n-boot必须大于0")

    rows = pd.read_csv(args.results / "rows.csv")
    episodes = pd.read_csv(args.results / "episodes.csv")
    selection = pd.read_csv(args.results / "selection_log.csv")
    methods = validate(rows, episodes)
    paired = analyze_pairs(
        episodes,
        methods,
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
    )
    selection_summary = summarize_selection(selection)
    paired.to_csv(args.results / "paired_analysis.csv", index=False)
    selection_summary.to_csv(
        args.results / "selection_summary.csv", index=False
    )
    (args.results / "paired_analysis.md").write_text(
        paired.round(5).to_string(index=False) + "\n", encoding="utf-8"
    )
    (args.results / "selection_summary.md").write_text(
        selection_summary.round(5).to_string(index=False) + "\n",
        encoding="utf-8",
    )
    plot_performance(
        rows,
        methods,
        args.results / f"fig_{args.figure_prefix}_performance.png",
    )
    plot_primary_effects(
        paired,
        args.results / f"fig_{args.figure_prefix}_paired_effect.png",
    )
    plot_selection(
        selection_summary,
        methods,
        args.results / f"fig_{args.figure_prefix}_selection_mechanism.png",
    )
    print("预算一致性、逐场景配对和选择日志检查通过")
    print(
        paired[paired["metric"].isin(["success", "collision", "spl"])].to_string(
            index=False
        )
    )
    print(f"分析结果已写入: {args.results}")


if __name__ == "__main__":
    main()
