"""分析E9 MuJoCo SpeedCap阈值敏感性实验。"""

from __future__ import annotations

import argparse
import json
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
}
CONFIG_FIELDS = (
    "seeds",
    "initial_demos",
    "budgets",
    "query_batch",
    "candidate_episodes",
    "ensemble_size",
    "epochs",
    "eval_seed_base",
    "eval_episodes",
    "hybrid_multiplier",
)
COLORS = {1000: "#4C78A8", 2000: "#F28E2B", 3000: "#59A14F"}


def method_name(quantile: float) -> str:
    return f"speedcap_q{int(round(100 * quantile)):02d}"


def read_run(path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    required = ("config.json", "rows.csv", "episodes.csv", "selection_log.csv")
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{path}缺少文件: {missing}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return (
        config,
        pd.read_csv(path / "rows.csv"),
        pd.read_csv(path / "episodes.csv"),
        pd.read_csv(path / "selection_log.csv"),
    )


def load_campaign(root: Path):
    baseline_dir = root / "baseline_random_coverage"
    base_cfg, base_rows, base_episodes, base_selection = read_run(baseline_dir)
    if set(base_cfg["methods"]) != {"random", "coverage"}:
        raise RuntimeError("baseline_random_coverage必须只包含random和coverage")

    configs = [(baseline_dir, base_cfg)]
    rows_frames = [base_rows.assign(retained_quantile=np.nan)]
    episode_frames = [base_episodes.assign(retained_quantile=np.nan)]
    selection_frames = [base_selection.assign(retained_quantile=np.nan)]
    quantiles: list[float] = []

    for directory in sorted(root.glob("speedcap_q*")):
        cfg, rows, episodes, selection = read_run(directory)
        if list(cfg["methods"]) != ["coverage_speed_cap"]:
            raise RuntimeError(f"{directory}必须只包含coverage_speed_cap")
        quantile = float(cfg["difficulty_quantile"])
        name = method_name(quantile)
        quantiles.append(quantile)
        configs.append((directory, cfg))
        rows_frames.append(
            rows.assign(method=name, retained_quantile=quantile)
        )
        episode_frames.append(
            episodes.assign(method=name, retained_quantile=quantile)
        )
        selection_frames.append(
            selection.assign(method=name, retained_quantile=quantile)
        )

    if not quantiles:
        raise RuntimeError(f"{root}下没有speedcap_q*实验目录")
    if len(set(quantiles)) != len(quantiles):
        raise RuntimeError("存在重复的SpeedCap分位数")

    for path, config in configs[1:]:
        differences = {
            field: (base_cfg.get(field), config.get(field))
            for field in CONFIG_FIELDS
            if base_cfg.get(field) != config.get(field)
        }
        if differences:
            detail = "\n".join(
                f"  {field}: {left!r} != {right!r}"
                for field, (left, right) in differences.items()
            )
            raise RuntimeError(f"{path}实验协议与基线不一致:\n{detail}")

    return (
        base_cfg,
        sorted(quantiles),
        pd.concat(rows_frames, ignore_index=True),
        pd.concat(episode_frames, ignore_index=True),
        pd.concat(selection_frames, ignore_index=True),
    )


def validate(
    config: dict,
    quantiles: list[float],
    rows: pd.DataFrame,
    episodes: pd.DataFrame,
    selection: pd.DataFrame,
) -> list[str]:
    methods = ["random", "coverage", *(method_name(q) for q in quantiles)]
    budgets = [int(value) for value in config["budgets"]]
    seeds = [int(value) for value in config["seeds"]]
    expected = {(m, s, b) for m in methods for s in seeds for b in budgets}

    if rows.duplicated(["method", "seed", "budget"]).any():
        raise RuntimeError("rows.csv合并后存在重复键")
    actual = set(map(tuple, rows[["method", "seed", "budget"]].to_numpy()))
    if actual != expected:
        raise RuntimeError("方法×训练种子×预算组合不完整")
    if (rows["actual_queries"] != rows["budget"]).any():
        raise RuntimeError("存在actual_queries与budget不一致")

    episode_keys = ["method", "training_seed", "budget", "episode_seed"]
    if episodes.duplicated(episode_keys).any():
        raise RuntimeError("episodes.csv合并后存在重复键")
    counts = episodes.groupby(["method", "training_seed", "budget"]).size()
    if not (counts == int(config["eval_episodes"])).all():
        raise RuntimeError("部分方法/种子/预算的测试场景数量不正确")
    reference = set(
        map(
            tuple,
            episodes[episodes["method"] == "coverage"][[
                "training_seed", "budget", "episode_seed"
            ]].to_numpy(),
        )
    )
    for method in methods:
        keys = set(
            map(
                tuple,
                episodes[episodes["method"] == method][[
                    "training_seed", "budget", "episode_seed"
                ]].to_numpy(),
            )
        )
        if keys != reference:
            raise RuntimeError(f"{method}与Coverage的种子/预算/测试场景不配对")

    capped = selection[selection["method"].str.startswith("speedcap_q")].copy()
    if capped.empty:
        raise RuntimeError("selection_log中缺少SpeedCap记录")
    if capped[["pool_size", "eligible_pool_size", "joint_speed", "speed_cap"]].isna().any().any():
        raise RuntimeError("SpeedCap选择日志缺少候选池或速度阈值字段")
    capped["eligible_fraction"] = capped["eligible_pool_size"] / capped["pool_size"]
    capped["cap_violation"] = capped["joint_speed"] > capped["speed_cap"] + 1e-10
    if capped["cap_violation"].any():
        bad = int(capped["cap_violation"].sum())
        raise RuntimeError(f"发现{bad}条被选状态超过对应速度阈值")
    for quantile in quantiles:
        data = capped[np.isclose(capped["retained_quantile"], quantile)]
        retained = float(data["eligible_fraction"].mean())
        if abs(retained - quantile) > 0.02:
            raise RuntimeError(
                f"q={quantile:.2f}实际平均保留比例{retained:.4f}偏离预期"
            )
    return methods


def summarize_rows(rows: pd.DataFrame) -> pd.DataFrame:
    return (
        rows.groupby(["method", "retained_quantile", "budget"], dropna=False, as_index=False)
        .agg(
            training_seeds=("seed", "nunique"),
            success_mean=("success", "mean"),
            success_std=("success", "std"),
            final_distance_mean=("final_distance", "mean"),
            final_distance_std=("final_distance", "std"),
            actual_queries_mean=("actual_queries", "mean"),
        )
        .sort_values(["budget", "method"])
    )


def paired_matrix(
    episodes: pd.DataFrame,
    budget: int,
    metric: str,
    reference: str,
    comparison: str,
) -> np.ndarray:
    subset = episodes[episodes["budget"] == budget]
    seeds = sorted(subset["training_seed"].unique())
    scenes = sorted(subset["episode_seed"].unique())
    pivot = subset.pivot(
        index="training_seed", columns=["method", "episode_seed"], values=metric
    )
    ref = pivot.loc[seeds, pd.IndexSlice[reference, scenes]].to_numpy()
    cmp = pivot.loc[seeds, pd.IndexSlice[comparison, scenes]].to_numpy()
    return cmp - ref


def two_way_bootstrap(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    n_seeds, n_scenes = diff.shape
    out = np.empty(n_boot, dtype=np.float64)
    for idx in range(n_boot):
        seed_idx = rng.integers(0, n_seeds, n_seeds)
        scene_idx = rng.integers(0, n_scenes, n_scenes)
        out[idx] = diff[np.ix_(seed_idx, scene_idx)].mean()
    return out


def analyze_pairs(
    episodes: pd.DataFrame,
    quantiles: list[float],
    *,
    n_boot: int,
    bootstrap_seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(bootstrap_seed)
    records = []
    for quantile in quantiles:
        comparison = method_name(quantile)
        for reference in ("coverage", "random"):
            for budget in sorted(episodes["budget"].unique()):
                for metric, (label, direction) in METRICS.items():
                    diff = paired_matrix(
                        episodes, int(budget), metric, reference, comparison
                    )
                    boot = two_way_bootstrap(diff, n_boot, rng)
                    records.append(
                        {
                            "reference": reference,
                            "comparison": comparison,
                            "retained_quantile": quantile,
                            "excluded_fraction": 1.0 - quantile,
                            "budget": int(budget),
                            "metric": metric,
                            "metric_label": label,
                            "beneficial_direction": "higher" if direction > 0 else "lower",
                            "mean_diff_comparison_minus_reference": float(diff.mean()),
                            "ci95_low": float(np.quantile(boot, 0.025)),
                            "ci95_high": float(np.quantile(boot, 0.975)),
                            "bootstrap_probability_better": float((direction * boot > 0).mean()),
                            "n_training_seeds": int(diff.shape[0]),
                            "n_test_scenes": int(diff.shape[1]),
                        }
                    )
    return pd.DataFrame(records)


def summarize_selection(selection: pd.DataFrame) -> pd.DataFrame:
    data = selection.copy()
    data["eligible_fraction"] = data["eligible_pool_size"] / data["pool_size"]
    data["cap_violation"] = (
        data["speed_cap"].notna()
        & (data["joint_speed"] > data["speed_cap"] + 1e-10)
    )
    metrics = [
        "selected_novelty",
        "distance_to_target",
        "joint_speed",
        "eligible_fraction",
        "cap_violation",
    ]
    per_seed = (
        data.groupby(
            ["method", "retained_quantile", "checkpoint", "training_seed"],
            dropna=False,
            as_index=False,
        )[metrics]
        .mean()
    )
    return (
        per_seed.groupby(
            ["method", "retained_quantile", "checkpoint"], dropna=False, as_index=False
        )
        .agg(
            training_seeds=("training_seed", "nunique"),
            **{f"{metric}_mean": (metric, "mean") for metric in metrics},
            **{f"{metric}_std": (metric, "std") for metric in metrics},
        )
        .sort_values(["checkpoint", "method"])
    )


def plot_performance(summary: pd.DataFrame, quantiles: list[float], path: Path) -> None:
    budgets = sorted(summary["budget"].unique())
    fig, axes = plt.subplots(1, len(budgets), figsize=(5.1 * len(budgets), 4.3), sharey=True)
    for ax, budget in zip(np.atleast_1d(axes), budgets):
        speedcap = summary[
            (summary["budget"] == budget)
            & summary["method"].str.startswith("speedcap_q")
        ].sort_values("retained_quantile")
        coverage = summary[(summary["budget"] == budget) & (summary["method"] == "coverage")].iloc[0]
        random = summary[(summary["budget"] == budget) & (summary["method"] == "random")].iloc[0]
        x = [*speedcap["retained_quantile"].tolist(), 1.0]
        y = [*speedcap["success_mean"].tolist(), coverage["success_mean"]]
        e = [*speedcap["success_std"].fillna(0.0).tolist(), coverage["success_std"]]
        ax.errorbar(x, y, yerr=e, marker="o", capsize=3, lw=1.8, label="SpeedCap; 1.0 = Coverage")
        ax.axhline(random["success_mean"], color="#4C78A8", ls="--", lw=1.5, label="Random mean")
        ax.fill_between(
            [min(quantiles) - 0.02, 1.02],
            random["success_mean"] - random["success_std"],
            random["success_mean"] + random["success_std"],
            color="#4C78A8",
            alpha=0.12,
        )
        ax.set_title(f"budget = {budget}")
        ax.set_xlabel("Retained speed quantile")
        ax.set_xticks([*quantiles, 1.0])
        ax.set_ylim(0.0, 1.0)
        ax.grid(alpha=0.25)
    axes = np.atleast_1d(axes)
    axes[0].set_ylabel("Success rate")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_effects(paired: pd.DataFrame, path: Path) -> None:
    data = paired[paired["metric"] == "success"]
    budgets = sorted(data["budget"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, reference in zip(axes, ("coverage", "random")):
        for budget in budgets:
            group = data[
                (data["reference"] == reference) & (data["budget"] == budget)
            ].sort_values("retained_quantile")
            y = 100.0 * group["mean_diff_comparison_minus_reference"].to_numpy()
            lo = 100.0 * group["ci95_low"].to_numpy()
            hi = 100.0 * group["ci95_high"].to_numpy()
            ax.errorbar(
                group["retained_quantile"],
                y,
                yerr=np.vstack([y - lo, hi - y]),
                marker="o",
                capsize=3,
                lw=1.5,
                color=COLORS.get(int(budget)),
                label=f"budget {budget}",
            )
        ax.axhline(0.0, color="black", lw=1, alpha=0.6)
        ax.set_xlabel("Retained speed quantile")
        ax.set_ylabel(f"SpeedCap minus {reference} (percentage points)")
        ax.grid(alpha=0.25)
    axes[0].set_title("(a) Reference: Coverage")
    axes[1].set_title("(b) Reference: Random")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_mechanism(selection: pd.DataFrame, quantiles: list[float], path: Path) -> None:
    budgets = sorted(selection["checkpoint"].unique())
    settings = (
        ("selected_novelty", "Selected-state novelty"),
        ("distance_to_target", "Selected distance to target (m)"),
        ("joint_speed", "Selected joint speed"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    for ax, (metric, ylabel) in zip(axes, settings):
        for budget in budgets:
            cap = selection[
                (selection["checkpoint"] == budget)
                & selection["method"].str.startswith("speedcap_q")
            ].sort_values("retained_quantile")
            coverage = selection[
                (selection["checkpoint"] == budget) & (selection["method"] == "coverage")
            ].iloc[0]
            x = [*cap["retained_quantile"].tolist(), 1.0]
            y = [*cap[f"{metric}_mean"].tolist(), coverage[f"{metric}_mean"]]
            e = [*cap[f"{metric}_std"].fillna(0.0).tolist(), coverage[f"{metric}_std"]]
            ax.errorbar(
                x,
                y,
                yerr=e,
                marker="o",
                capsize=3,
                lw=1.5,
                color=COLORS.get(int(budget)),
                label=f"budget {budget}",
            )
        ax.set_xlabel("Retained speed quantile; 1.0 = Coverage")
        ax.set_ylabel(ylabel)
        ax.set_xticks([*quantiles, 1.0])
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

    config, quantiles, rows, episodes, selection = load_campaign(args.results)
    methods = validate(config, quantiles, rows, episodes, selection)
    summary = summarize_rows(rows)
    paired = analyze_pairs(
        episodes,
        quantiles,
        n_boot=args.n_boot,
        bootstrap_seed=args.bootstrap_seed,
    )
    selection_summary = summarize_selection(selection)

    summary.to_csv(args.results / "threshold_summary.csv", index=False)
    paired.to_csv(args.results / "paired_threshold.csv", index=False)
    selection_summary.to_csv(
        args.results / "threshold_selection_summary.csv", index=False
    )
    (args.results / "threshold_tables.md").write_text(
        "# Performance summary\n\n"
        + summary.round(5).to_string(index=False)
        + "\n\n# Paired threshold effects\n\n"
        + paired.round(5).to_string(index=False)
        + "\n\n# Selection mechanism\n\n"
        + selection_summary.round(5).to_string(index=False)
        + "\n",
        encoding="utf-8",
    )
    plot_performance(
        summary, quantiles, args.results / "fig_threshold_performance.png"
    )
    plot_effects(paired, args.results / "fig_threshold_effect.png")
    plot_mechanism(
        selection_summary,
        quantiles,
        args.results / "fig_threshold_mechanism.png",
    )
    audit = {
        "methods": methods,
        "quantiles": quantiles,
        "training_seeds": config["seeds"],
        "budgets": config["budgets"],
        "eval_episodes_per_cell": config["eval_episodes"],
        "n_boot": args.n_boot,
        "bootstrap_seed": args.bootstrap_seed,
        "pilot_mixed_with_formal": False,
    }
    (args.results / "threshold_analysis_config.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("E9预算、测试场景配对、SpeedCap阈值和选择日志检查通过")
    print(summary.to_string(index=False))
    print(f"分析结果已写入: {args.results}")


if __name__ == "__main__":
    main()
