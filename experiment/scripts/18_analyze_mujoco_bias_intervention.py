"""分析MuJoCo Coverage困难状态选择偏差干预实验（E8）。"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "embodied-nav-mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


METRICS = {
    "success": ("Success rate", 1.0),
    "final_distance": ("Final distance (m)", -1.0),
    "timeout": ("Timeout rate", -1.0),
}
CAP_METHODS = (
    "coverage_speed_cap",
    "coverage_distance_cap",
    "coverage_dual_cap",
)
LABELS = {
    "random": "Random",
    "coverage": "Coverage",
    "coverage_speed_cap": "Coverage-SpeedCap",
    "coverage_distance_cap": "Coverage-DistanceCap",
    "coverage_dual_cap": "Coverage-DualCap",
}
COLORS = {
    "random": "#4C78A8",
    "coverage": "#59A14F",
    "coverage_speed_cap": "#F28E2B",
    "coverage_distance_cap": "#B279A2",
    "coverage_dual_cap": "#E15759",
}


def validate(rows: pd.DataFrame, episodes: pd.DataFrame) -> list[str]:
    row_required = {"method", "seed", "budget", "actual_queries", *METRICS}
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
        raise RuntimeError("存在actual_queries与budget不一致的记录")
    keys = ["method", "training_seed", "budget", "episode_seed"]
    if episodes.duplicated(keys).any():
        raise RuntimeError("逐场景结果存在重复键")

    methods = sorted(episodes["method"].unique())
    if not {"random", "coverage"}.issubset(methods):
        raise RuntimeError("E8至少需要random和coverage")
    cap_methods = [method for method in CAP_METHODS if method in methods]
    if not cap_methods:
        raise RuntimeError("E8至少需要一个Coverage cap变体")

    reference_keys = set(
        map(
            tuple,
            episodes[episodes["method"] == "coverage"][[
                "training_seed", "budget", "episode_seed"
            ]].to_numpy(),
        )
    )
    for method in methods:
        method_keys = set(
            map(
                tuple,
                episodes[episodes["method"] == method][[
                    "training_seed", "budget", "episode_seed"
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
    ref = pivot.loc[seeds, pd.IndexSlice[reference, scenes]].to_numpy()
    cmp = pivot.loc[seeds, pd.IndexSlice[comparison, scenes]].to_numpy()
    return cmp - ref, len(seeds), len(scenes)


def two_way_bootstrap(
    diff: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_seeds, n_scenes = diff.shape
    out = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        seed_idx = rng.integers(0, n_seeds, size=n_seeds)
        scene_idx = rng.integers(0, n_scenes, size=n_scenes)
        out[idx] = diff[np.ix_(seed_idx, scene_idx)].mean()
    return out


def analyze_pairs(
    episodes: pd.DataFrame,
    methods: list[str],
    *,
    n_boot: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    comparisons = [("random", "coverage")]
    comparisons.extend(
        ("random", method) for method in CAP_METHODS if method in methods
    )
    comparisons.extend(
        ("coverage", method) for method in CAP_METHODS if method in methods
    )
    rng = np.random.default_rng(bootstrap_seed)
    records = []
    for reference, comparison in comparisons:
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
                        "beneficial_direction": "higher" if direction > 0 else "lower",
                        "mean_diff_comparison_minus_reference": float(diff.mean()),
                        "ci95_low": float(np.quantile(boot, 0.025)),
                        "ci95_high": float(np.quantile(boot, 0.975)),
                        "bootstrap_probability_better": float((direction * boot > 0).mean()),
                        "n_training_seeds": n_seeds,
                        "n_test_scenes": n_scenes,
                        "n_paired_observations": int(diff.size),
                    }
                )
    return pd.DataFrame(records)


def summarize_selection(selection: pd.DataFrame) -> pd.DataFrame:
    metrics = ["selected_novelty", "distance_to_target", "joint_speed"]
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
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for method in methods:
        data = rows[rows["method"] == method]
        for ax, metric in zip(axes, ("success", "final_distance")):
            means = data.groupby("budget")[metric].mean().reindex(budgets)
            stds = data.groupby("budget")[metric].std().reindex(budgets).fillna(0.0)
            ax.errorbar(
                budgets,
                means,
                yerr=stds,
                marker="o",
                capsize=3,
                lw=1.8,
                color=COLORS[method],
                label=LABELS[method],
            )
    axes[0].set_ylabel("Success rate")
    axes[1].set_ylabel("Final distance (m)")
    for ax in axes:
        ax.set_xlabel("Cumulative expert queries")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    axes[0].set_title("(a) Task success")
    axes[1].set_title("(b) Distance to target")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_effects(paired: pd.DataFrame, path: Path) -> None:
    data = paired[
        (paired["comparison"] == "coverage_speed_cap")
        & (paired["reference"].isin(["random", "coverage"]))
    ]
    budgets = sorted(data["budget"].unique())
    fig, axes = plt.subplots(
        1, 2, figsize=(12.0, 4.6), constrained_layout=True
    )
    settings = (
        ("success", 100.0, "Success difference (percentage points)"),
        ("final_distance", 1.0, "Final-distance difference (m)"),
    )
    for ax, (metric, scale, ylabel) in zip(axes, settings):
        for reference in ("coverage", "random"):
            group = data[
                (data["reference"] == reference)
                & (data["metric"] == metric)
            ].sort_values("budget")
            y = group["mean_diff_comparison_minus_reference"].to_numpy() * scale
            lo = group["ci95_low"].to_numpy() * scale
            hi = group["ci95_high"].to_numpy() * scale
            ax.errorbar(
                group["budget"],
                y,
                yerr=np.vstack([y - lo, hi - y]),
                marker="o",
                capsize=4,
                lw=1.8,
                color=COLORS[reference],
                label=f"SpeedCap minus {LABELS[reference]}",
            )
        ax.axhline(0.0, color="black", lw=1, alpha=0.6)
        ax.set_xticks(budgets)
        ax.set_xlabel("Expert-query budget")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    axes[0].set_title("(a) Success effect")
    axes[1].set_title("(b) Final-distance effect")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_selection(summary: pd.DataFrame, methods: list[str], path: Path) -> None:
    budgets = sorted(summary["checkpoint"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    settings = (
        ("selected_novelty", "Selected-state novelty"),
        ("distance_to_target", "Selected distance to target (m)"),
        ("joint_speed", "Selected joint speed"),
    )
    for method in methods:
        data = summary[summary["method"] == method].set_index("checkpoint")
        for ax, (metric, ylabel) in zip(axes, settings):
            ax.errorbar(
                budgets,
                data.loc[budgets, f"{metric}_mean"],
                yerr=data.loc[budgets, f"{metric}_std"].fillna(0.0),
                marker="o",
                capsize=3,
                lw=1.6,
                color=COLORS[method],
                label=LABELS[method],
            )
            ax.set_ylabel(ylabel)
    for ax in axes:
        ax.set_xlabel("Budget checkpoint")
        ax.set_xticks(budgets)
        ax.grid(alpha=0.25)
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261106)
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

    paired.to_csv(args.results / "paired_intervention.csv", index=False)
    selection_summary.to_csv(args.results / "selection_summary.csv", index=False)
    (args.results / "paired_intervention.md").write_text(
        paired.round(5).to_string(index=False) + "\n", encoding="utf-8"
    )
    (args.results / "selection_summary.md").write_text(
        selection_summary.round(5).to_string(index=False) + "\n",
        encoding="utf-8",
    )
    plot_performance(rows, methods, args.results / "fig_intervention_performance.png")
    plot_effects(paired, args.results / "fig_intervention_effect.png")
    plot_selection(
        selection_summary,
        methods,
        args.results / "fig_intervention_selection.png",
    )
    print("E8数据完整性、预算一致性和逐场景配对检查通过")
    print(
        paired[paired["metric"].isin(["success", "final_distance"])].to_string(index=False)
    )
    print(f"分析结果已写入: {args.results}")


if __name__ == "__main__":
    main()
