"""对逐测试场景结果做配对比较和 cluster bootstrap。

每个训练种子下，各方法都在完全相同的 50 个测试场景上评测。脚本按
“训练种子 + 测试场景”进行配对，并同时对训练种子和场景做 bootstrap。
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


COLORS = {
    "uncertainty": "tab:orange",
    "coverage_history": "tab:purple",
    "coverage_batch": "tab:brown",
    "coverage": "tab:green",
    "hybrid": "tab:red",
}

METRICS = ("success", "collision", "timeout", "spl")


def paired_arrays(
    episodes: pd.DataFrame,
    reference: str,
    comparison: str,
    budget: int,
    seed: int,
) -> pd.DataFrame:
    base = episodes[
        (episodes["method"] == reference)
        & (episodes["budget"] == budget)
        & (episodes["training_seed"] == seed)
    ]
    other = episodes[
        (episodes["method"] == comparison)
        & (episodes["budget"] == budget)
        & (episodes["training_seed"] == seed)
    ]
    if base.empty or other.empty:
        raise RuntimeError(f"缺少配对数据: {comparison} vs {reference}, B={budget}, seed={seed}")
    keep = ["episode_seed", *METRICS]
    merged = base[keep].merge(
        other[keep],
        on="episode_seed",
        suffixes=("_ref", "_cmp"),
        validate="one_to_one",
    )
    if len(merged) != len(base) or len(merged) != len(other):
        raise RuntimeError("配对场景数量不一致")
    return merged


def cluster_bootstrap(
    seed_to_diff: dict[int, np.ndarray],
    *,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """先重采样训练种子，再在选中的种子内重采样测试场景。"""
    seed_ids = np.asarray(sorted(seed_to_diff), dtype=np.int64)
    means = []
    for _ in range(n_boot):
        chosen_seeds = rng.choice(seed_ids, size=len(seed_ids), replace=True)
        sampled = []
        for seed in chosen_seeds:
            values = seed_to_diff[int(seed)]
            sampled.append(rng.choice(values, size=len(values), replace=True))
        means.append(float(np.concatenate(sampled).mean()))
    means_array = np.asarray(means)
    return (
        float(means_array.mean()),
        float(np.quantile(means_array, 0.025)),
        float(np.quantile(means_array, 0.975)),
        float((means_array > 0).mean()),
    )


def analyze(
    episodes: pd.DataFrame,
    reference: str,
    comparisons: list[str],
    *,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for comparison in comparisons:
        for budget in sorted(episodes["budget"].unique()):
            seed_diffs: dict[int, dict[str, np.ndarray]] = {}
            seed_scene_wins = {}
            for training_seed in sorted(episodes["training_seed"].unique()):
                pair = paired_arrays(
                    episodes, reference, comparison, int(budget), int(training_seed)
                )
                seed_diffs[int(training_seed)] = {
                    metric: (
                        pair[f"{metric}_cmp"] - pair[f"{metric}_ref"]
                    ).to_numpy(dtype=np.float64)
                    for metric in METRICS
                }
                seed_scene_wins[int(training_seed)] = float(
                    (pair["success_cmp"] > pair["success_ref"]).mean()
                )

            for metric in METRICS:
                metric_diffs = {
                    training_seed: values[metric]
                    for training_seed, values in seed_diffs.items()
                }
                all_diff = np.concatenate(list(metric_diffs.values()))
                boot_mean, ci_low, ci_high, p_gt0 = cluster_bootstrap(
                    metric_diffs,
                    n_boot=n_boot,
                    rng=rng,
                )
                rows.append(
                    {
                        "reference": reference,
                        "comparison": comparison,
                        "budget": int(budget),
                        "metric": metric,
                        "mean_diff": float(all_diff.mean()),
                        "bootstrap_mean": boot_mean,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                        "bootstrap_prob_gt0": p_gt0,
                        "scene_win_rate": float((all_diff > 0).mean()),
                        "scene_loss_rate": float((all_diff < 0).mean()),
                        "n_training_seeds": len(metric_diffs),
                        "n_scene_pairs": len(all_diff),
                    }
                )
    return pd.DataFrame(rows)


def plot_effects(summary: pd.DataFrame, out_path: Path) -> None:
    success = summary[summary["metric"] == "success"].copy()
    budgets = sorted(success["budget"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for (reference, comparison), group in success.groupby(
        ["reference", "comparison"]
    ):
        group = group.sort_values("budget")
        x = np.arange(len(budgets))
        y = group.set_index("budget").loc[budgets, "mean_diff"].to_numpy()
        lo = group.set_index("budget").loc[budgets, "ci95_low"].to_numpy()
        hi = group.set_index("budget").loc[budgets, "ci95_high"].to_numpy()
        color = COLORS.get(comparison, "tab:purple")
        axes[0].errorbar(
            x,
            y,
            yerr=np.vstack([y - lo, hi - y]),
            marker="o",
            capsize=4,
            lw=2,
            color=color,
            label=f"{comparison} - {reference}",
        )
        win = group.set_index("budget").loc[budgets, "scene_win_rate"].to_numpy()
        axes[1].plot(
            x,
            win,
            marker="o",
            lw=2,
            color=color,
            label=f"{comparison} - {reference}",
        )
    for ax in axes:
        ax.set_xticks(np.arange(len(budgets)), [str(b) for b in budgets])
        ax.set_xlabel("cumulative expert queries")
        ax.grid(alpha=0.25)
    axes[0].axhline(0.0, color="black", lw=1, alpha=0.5)
    axes[0].set_ylabel("paired success-rate difference")
    axes[0].set_title("Mean effect with 95% cluster-bootstrap CI")
    axes[0].legend()
    axes[1].axhline(0.5, color="black", lw=1, alpha=0.5)
    axes[1].set_ylabel("paired scene win rate")
    axes[1].set_title("Scene-level win rate")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results" / "e2_random_coverage_10seed_20261104",
    )
    parser.add_argument("--reference", default="random")
    parser.add_argument("--compare", default="coverage")
    parser.add_argument(
        "--pairs",
        default=None,
        help=(
            "可选的成对比较，逗号分隔且格式为reference:comparison；"
            "例如random:coverage,random:uncertainty,coverage:uncertainty"
        ),
    )
    parser.add_argument("--n-boot", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261104)
    args = parser.parse_args()

    episode_path = args.results / "episodes.csv"
    if not episode_path.exists():
        raise FileNotFoundError(
            f"缺少 {episode_path}。请用当前版本 08_budget_mvp.py 重新运行。"
        )
    episodes = pd.read_csv(episode_path)
    required = {
        "method",
        "training_seed",
        "budget",
        "episode_seed",
        *METRICS,
    }
    missing = required - set(episodes.columns)
    if missing:
        raise RuntimeError(f"episodes.csv 缺少字段: {sorted(missing)}")

    if args.pairs is not None:
        pair_specs = []
        for value in args.pairs.split(","):
            value = value.strip()
            if not value:
                continue
            parts = [part.strip() for part in value.split(":")]
            if len(parts) != 2 or not all(parts):
                parser.error(f"--pairs格式错误: {value!r}")
            pair_specs.append((parts[0], parts[1]))
        if not pair_specs:
            parser.error("--pairs不能为空")
        summaries = [
            analyze(
                episodes,
                reference,
                [comparison],
                n_boot=args.n_boot,
                seed=args.bootstrap_seed + pair_index,
            )
            for pair_index, (reference, comparison) in enumerate(pair_specs)
        ]
        summary = pd.concat(summaries, ignore_index=True)
    else:
        comparisons = [
            value.strip() for value in args.compare.split(",") if value.strip()
        ]
        if not comparisons:
            parser.error("--compare 不能为空")
        summary = analyze(
            episodes,
            args.reference,
            comparisons,
            n_boot=args.n_boot,
            seed=args.bootstrap_seed,
        )
    summary.to_csv(args.results / "paired_analysis.csv", index=False)
    (args.results / "paired_analysis.md").write_text(
        summary.round(4).to_string(index=False) + "\n",
        encoding="utf-8",
    )
    plot_effects(summary, args.results / "fig_paired_effect.png")
    print(f"已保存: {args.results / 'paired_analysis.csv'}")
    print(f"已保存: {args.results / 'fig_paired_effect.png'}")


if __name__ == "__main__":
    main()
