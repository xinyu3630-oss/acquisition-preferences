"""Random/Coverage 等主动模仿学习方法的 MuJoCo Reacher 迁移实验。

预算单位是单个状态上的一次专家动作查询。初始完整示范也计入
累计预算。各方法在同一训练种子下共享初始示范场景、每轮候选
场景种子和固定评测场景。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navlab import (  # noqa: E402
    EnsemblePolicy,
    select_states,
    state_novelty,
    subset_dataset,
    train_bc,
)
from navlab_mujoco import (  # noqa: E402
    ReacherEnv,
    aggregate_episode_metrics,
    collect_expert_demos,
    collect_policy_candidates,
    evaluate_episodes,
)


VALID_METHODS = {
    "random",
    "uncertainty",
    "coverage_history",
    "coverage_batch",
    "coverage",
    "coverage_speed_cap",
    "coverage_distance_cap",
    "coverage_dual_cap",
    "hybrid",
}

CAPPED_COVERAGE_METHODS = {
    "coverage_speed_cap",
    "coverage_distance_cap",
    "coverage_dual_cap",
}

# 固定方法到随机数流的映射。不要再根据VALID_METHODS排序位置生成编号，
# 否则增加新方法会悄悄改变Random等已有基线的抽样序列。
METHOD_RNG_OFFSETS = {
    "coverage": 1,
    "coverage_batch": 2,
    "coverage_history": 3,
    "hybrid": 4,
    "random": 5,
    "uncertainty": 6,
    "coverage_speed_cap": 7,
    "coverage_distance_cap": 8,
    "coverage_dual_cap": 9,
}


@dataclass
class TransferConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    initial_demos: int = 20
    budgets: tuple[int, ...] = (1000, 2000, 3000)
    query_batch: int = 100
    candidate_episodes: int = 20
    ensemble_size: int = 3
    epochs: int = 60
    eval_seed_base: int = 40_000
    eval_episodes: int = 100
    methods: tuple[str, ...] = ("random", "coverage")
    hybrid_multiplier: int = 3
    difficulty_quantile: float = 0.80


def train_ensemble(data, cfg: TransferConfig, seed: int) -> EnsemblePolicy:
    members = []
    for member_idx in range(cfg.ensemble_size):
        member, _ = train_bc(
            data,
            obs_dim=data.obs.shape[1],
            action_dim=data.act.shape[1],
            v_max=1.0,
            hidden=256,
            epochs=cfg.epochs,
            seed=seed * 100 + member_idx,
        )
        members.append(member)
    return EnsemblePolicy(members)


def state_diagnostics(obs: np.ndarray) -> dict[str, np.ndarray]:
    q = np.column_stack(
        [np.arctan2(obs[:, 0], obs[:, 1]), np.arctan2(obs[:, 2], obs[:, 3])]
    )
    qvel = obs[:, 4:6] * 5.0
    distance = np.linalg.norm(obs[:, 6:8], axis=1) * 0.70
    return {
        "distance": distance,
        "joint_speed": np.linalg.norm(qvel, axis=1),
        "joint_limit_margin": np.min(np.pi - np.abs(q), axis=1),
    }


def select_for_method(
    method: str,
    candidates,
    k: int,
    *,
    ensemble: EnsemblePolicy,
    rng: np.random.Generator,
    covered_obs: np.ndarray,
    diagnostics: dict[str, np.ndarray],
    cfg: TransferConfig,
) -> tuple[np.ndarray, dict[str, float]]:
    """选择状态，并为E8机制干预记录候选过滤口径。

    cap变体不使用专家动作或测试结果，只根据当前候选池的状态诊断量
    排除最高难度分位，再在保留候选中执行与完整Coverage相同的
    贪心k-center。这样只改变困难状态暴露，不改变查询预算。
    """
    metadata = {
        "eligible_pool_size": float(len(candidates)),
        "speed_cap": float("nan"),
        "distance_cap": float("nan"),
    }
    if method not in CAPPED_COVERAGE_METHODS:
        selection = select_states(
            method,
            candidates,
            k,
            ensemble=ensemble,
            rng=rng,
            covered_obs=covered_obs,
            hybrid_multiplier=cfg.hybrid_multiplier,
        )
        return selection.indices, metadata

    eligible = np.ones(len(candidates), dtype=bool)
    if method in {"coverage_speed_cap", "coverage_dual_cap"}:
        speed_cap = float(
            np.quantile(diagnostics["joint_speed"], cfg.difficulty_quantile)
        )
        eligible &= diagnostics["joint_speed"] <= speed_cap
        metadata["speed_cap"] = speed_cap
    if method in {"coverage_distance_cap", "coverage_dual_cap"}:
        distance_cap = float(
            np.quantile(diagnostics["distance"], cfg.difficulty_quantile)
        )
        eligible &= diagnostics["distance"] <= distance_cap
        metadata["distance_cap"] = distance_cap

    eligible_indices = np.flatnonzero(eligible)
    metadata["eligible_pool_size"] = float(len(eligible_indices))
    if len(eligible_indices) < k:
        raise RuntimeError(
            f"{method}过滤后只有{len(eligible_indices)}个候选，小于k={k}；"
            "请提高--difficulty-quantile或增大--candidate-episodes"
        )
    filtered = subset_dataset(candidates, eligible_indices)
    selection = select_states(
        "coverage",
        filtered,
        k,
        ensemble=ensemble,
        rng=rng,
        covered_obs=covered_obs,
        hybrid_multiplier=cfg.hybrid_multiplier,
    )
    return eligible_indices[selection.indices], metadata


def run_method(
    method: str,
    training_seed: int,
    cfg: TransferConfig,
    env: ReacherEnv,
    eval_seeds: list[int],
) -> tuple[list[dict], list[dict], list[dict]]:
    data = collect_expert_demos(
        env,
        cfg.initial_demos,
        seed=training_seed,
    )
    initial_budget = len(data)
    if cfg.budgets[0] < initial_budget:
        raise ValueError(
            f"seed={training_seed} 的初始示范已用 {initial_budget} 个标注，"
            f"超过首个预算 {cfg.budgets[0]}"
        )

    ensemble = train_ensemble(data, cfg, training_seed)
    covered_obs = data.obs.copy()
    current_budget = initial_budget
    round_idx = 0
    rng_offset = METHOD_RNG_OFFSETS[method]
    rng = np.random.default_rng(70_000 + 1000 * rng_offset + training_seed)
    rows: list[dict] = []
    selection_rows: list[dict] = []
    episode_rows: list[dict] = []

    for target_budget in cfg.budgets:
        while current_budget < target_budget:
            round_idx += 1
            k = min(cfg.query_batch, target_budget - current_budget)
            pool_seed = 50_000 + training_seed * 1000 + round_idx
            candidates = collect_policy_candidates(
                env,
                ensemble,
                cfg.candidate_episodes,
                seed=pool_seed,
            )
            if len(candidates) < k:
                raise RuntimeError(
                    f"候选池只有 {len(candidates)} 个状态，小于本轮需要的 {k}。"
                    "请增大 --candidate-episodes 或减小 --query-batch。"
                )

            diagnostics = state_diagnostics(candidates.obs)
            selected_indices, cap_metadata = select_for_method(
                method,
                candidates,
                k,
                ensemble=ensemble,
                rng=rng,
                covered_obs=covered_obs,
                diagnostics=diagnostics,
                cfg=cfg,
            )
            _, uncertainty = ensemble.predict_with_uncertainty(candidates.obs)
            novelty = state_novelty(candidates.obs, covered_obs)
            query_before = current_budget
            for rank, candidate_idx in enumerate(selected_indices, start=1):
                idx = int(candidate_idx)
                selection_rows.append(
                    {
                        "method": method,
                        "training_seed": training_seed,
                        "checkpoint": target_budget,
                        "round": round_idx,
                        "selection_order": rank,
                        "query_before": query_before,
                        "query_after": query_before + rank,
                        "selected_index": idx,
                        "selected_uncertainty": float(uncertainty[idx]),
                        "selected_novelty": float(novelty[idx]),
                        "distance_to_target": float(diagnostics["distance"][idx]),
                        "joint_speed": float(diagnostics["joint_speed"][idx]),
                        "joint_limit_margin": float(
                            diagnostics["joint_limit_margin"][idx]
                        ),
                        "expert_action_norm": float(
                            np.linalg.norm(candidates.act[idx])
                        ),
                        "pool_size": len(candidates),
                        "pool_uncertainty_mean": float(uncertainty.mean()),
                        "pool_novelty_mean": float(novelty.mean()),
                        "pool_distance_mean": float(
                            diagnostics["distance"].mean()
                        ),
                        "pool_joint_speed_mean": float(
                            diagnostics["joint_speed"].mean()
                        ),
                        "difficulty_quantile": cfg.difficulty_quantile,
                        **cap_metadata,
                    }
                )

            selected = subset_dataset(candidates, selected_indices)
            data = data.append(selected)
            covered_obs = np.concatenate([covered_obs, selected.obs], axis=0)
            current_budget += len(selected)
            ensemble = train_ensemble(data, cfg, training_seed)

        episodes = evaluate_episodes(env, ensemble, eval_seeds)
        metrics = aggregate_episode_metrics(episodes)
        for episode in episodes:
            episode_rows.append(
                {
                    "method": method,
                    "training_seed": training_seed,
                    "budget": target_budget,
                    **episode,
                }
            )
        checkpoint_log = [
            row for row in selection_rows if row["checkpoint"] == target_budget
        ]
        rows.append(
            {
                "method": method,
                "seed": training_seed,
                "budget": target_budget,
                "initial_budget": initial_budget,
                "queries_added": current_budget - initial_budget,
                "actual_queries": current_budget,
                "rounds": round_idx,
                "ensemble_size": cfg.ensemble_size,
                "candidate_episodes": cfg.candidate_episodes,
                "query_batch": cfg.query_batch,
                "difficulty_quantile": cfg.difficulty_quantile,
                "selected_novelty_mean": float(
                    np.mean([row["selected_novelty"] for row in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                "selected_distance_mean": float(
                    np.mean([row["distance_to_target"] for row in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                **metrics,
            }
        )
        print(
            f"[{method:16s}] seed={training_seed} budget={target_budget} "
            f"success={metrics['success']:.3f} "
            f"distance={metrics['final_distance']:.4f}",
            flush=True,
        )

    return rows, selection_rows, episode_rows


def write_summary(out_dir: Path, rows: pd.DataFrame) -> None:
    summary = (
        rows.groupby(["method", "budget"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            success_mean=("success", "mean"),
            success_std=("success", "std"),
            timeout_mean=("timeout", "mean"),
            final_distance_mean=("final_distance", "mean"),
            min_distance_mean=("min_distance", "mean"),
            steps_mean=("steps", "mean"),
            action_saturation_mean=("action_saturation_rate", "mean"),
            actual_queries_mean=("actual_queries", "mean"),
        )
        .sort_values(["budget", "method"])
    )
    summary["success_std"] = summary["success_std"].fillna(0.0)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "tables.md").write_text(
        summary.round(4).to_string(index=False) + "\n",
        encoding="utf-8",
    )


def parse_int_tuple(value: str, name: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(part.strip()) for part in value.split(",") if part.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name} 格式错误: {exc}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError(f"{name} 不能为空")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "e7_mujoco_transfer",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--methods", default="random,coverage")
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--budgets", default=None)
    parser.add_argument("--query-batch", type=int, default=None)
    parser.add_argument("--candidate-episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--hybrid-multiplier", type=int, default=3)
    parser.add_argument("--difficulty-quantile", type=float, default=0.80)
    args = parser.parse_args()

    methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
    unknown = set(methods) - VALID_METHODS
    if not methods or unknown:
        parser.error(f"未知准则: {sorted(unknown)}")

    cfg = TransferConfig(
        methods=methods,
        hybrid_multiplier=args.hybrid_multiplier,
        difficulty_quantile=args.difficulty_quantile,
    )
    if not 0.0 < cfg.difficulty_quantile <= 1.0:
        parser.error("--difficulty-quantile必须在(0, 1]内")
    if args.quick:
        cfg = replace(
            cfg,
            seeds=(0,),
            budgets=(500, 700),
            query_batch=100,
            candidate_episodes=10,
            epochs=25,
            eval_episodes=50,
        )
    if args.seeds is not None:
        cfg = replace(cfg, seeds=parse_int_tuple(args.seeds, "--seeds"))
    if args.budgets is not None:
        budgets = parse_int_tuple(args.budgets, "--budgets")
        if any(value <= 0 for value in budgets) or tuple(sorted(set(budgets))) != budgets:
            parser.error("--budgets 必须是严格递增的正整数")
        cfg = replace(cfg, budgets=budgets)
    for field, value in (
        ("query_batch", args.query_batch),
        ("candidate_episodes", args.candidate_episodes),
        ("epochs", args.epochs),
        ("eval_episodes", args.eval_episodes),
    ):
        if value is not None:
            if value <= 0:
                parser.error(f"--{field.replace('_', '-')} 必须大于 0")
            cfg = replace(cfg, **{field: value})

    if args.out.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖: {args.out}")
    args.out.mkdir(parents=True)

    env = ReacherEnv()
    eval_seeds = [cfg.eval_seed_base + i for i in range(cfg.eval_episodes)]
    rows: list[dict] = []
    selection_rows: list[dict] = []
    episode_rows: list[dict] = []
    for method in cfg.methods:
        for training_seed in cfg.seeds:
            method_rows, method_selection, method_episodes = run_method(
                method,
                training_seed,
                cfg,
                env,
                eval_seeds,
            )
            rows.extend(method_rows)
            selection_rows.extend(method_selection)
            episode_rows.extend(method_episodes)

    rows_df = pd.DataFrame(rows)
    if (rows_df["actual_queries"] != rows_df["budget"]).any():
        raise RuntimeError("实际累计查询数与目标预算不一致")
    rows_df.to_csv(args.out / "rows.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(
        args.out / "selection_log.csv", index=False
    )
    pd.DataFrame(episode_rows).to_csv(args.out / "episodes.csv", index=False)
    write_summary(args.out, rows_df)
    config_payload = asdict(cfg)
    config_payload["method_rng_offsets"] = {
        method: METHOD_RNG_OFFSETS[method] for method in cfg.methods
    }
    (args.out / "config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"结果已写入: {args.out}")


if __name__ == "__main__":
    main()
