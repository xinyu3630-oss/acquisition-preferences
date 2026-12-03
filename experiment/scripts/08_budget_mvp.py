"""固定查询预算 DAgger 的最小闭环实验。

支持的准则：
    random       - 从状态池均匀随机选 K 个
    uncertainty  - 选择集成动作方差最大的 K 个
    coverage_history - 只按历史覆盖新颖度取 Top-K
    coverage_batch   - 只扩大当前查询批次内部多样性
    coverage     - 用 Core-set / 贪心 k-center 扩大状态覆盖
    hybrid       - 先取不确定性 Top-M，再用 Core-set 选出 K 个

初始示范和所有新增查询都计入累计预算。结果写 CSV，不在实验中覆盖旧结果。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from navlab import (  # noqa: E402
    EnsemblePolicy,
    EnvConfig,
    PointNavEnv,
    aggregate_episode_metrics,
    build_eval_seeds,
    collect_expert_demos,
    collect_policy_candidates,
    evaluate_episodes,
    obs_dim_of,
    precompute_shortest_lens,
    select_states,
    state_novelty,
    subset_dataset,
    train_bc,
)


@dataclass
class BudgetConfig:
    seeds: tuple[int, ...] = (0, 1, 2)
    initial_demos: int = 20
    budgets: tuple[int, ...] = (2000, 3000, 5000)
    query_batch: int = 100
    candidate_episodes: int = 10
    ensemble_size: int = 3
    epochs: int = 100
    eval_seed_base: int = 20000
    eval_episodes: int = 50
    methods: tuple[str, ...] = ("random", "uncertainty")
    hybrid_multiplier: int = 3
    expert_label_noise: float = 0.0


def train_ensemble(
    data,
    obs_dim: int,
    *,
    size: int,
    seed: int,
    epochs: int,
) -> EnsemblePolicy:
    members = []
    for member_idx in range(size):
        member_seed = seed * 100 + member_idx
        member, _ = train_bc(
            data,
            obs_dim,
            epochs=epochs,
            seed=member_seed,
            hidden=256,
            v_max=1.0,
        )
        members.append(member)
    return EnsemblePolicy(members)


def run_method(
    method: str,
    seed: int,
    cfg: BudgetConfig,
    env: PointNavEnv,
    eval_seeds: list[int],
    shortest_lens: dict[int, float],
) -> tuple[list[dict], list[dict], list[dict]]:
    data = collect_expert_demos(
        env,
        cfg.initial_demos,
        seed=seed,
        label_noise=cfg.expert_label_noise,
    )
    initial_budget = len(data)
    if min(cfg.budgets) < initial_budget:
        raise ValueError(
            f"总预算 {min(cfg.budgets)} 小于初始示范预算 {initial_budget}"
        )

    ensemble = train_ensemble(
        data,
        obs_dim_of(env),
        size=cfg.ensemble_size,
        seed=seed,
        epochs=cfg.epochs,
    )
    current_budget = initial_budget
    round_idx = 0
    rng_offsets = {
        "random": 1,
        "uncertainty": 2,
        "coverage": 3,
        "hybrid": 4,
        "coverage_history": 5,
        "coverage_batch": 6,
    }
    rng = np.random.default_rng(70_000 + rng_offsets[method] * 1_000 + seed)
    covered_obs = data.obs.copy()
    rows = []
    selection_rows = []
    episode_rows = []

    for target_budget in cfg.budgets:
        while current_budget < target_budget:
            k = min(cfg.query_batch, target_budget - current_budget)
            round_idx += 1
            # 同一随机种子和轮次下，所有准则使用相同的候选场景序列，
            # 减少“方法不同导致候选场景不同”这一混淆。
            pool_seed = 50_000 + seed * 1_000 + round_idx
            candidates = collect_policy_candidates(
                env,
                ensemble,
                cfg.candidate_episodes,
                seed=pool_seed,
                label_noise=cfg.expert_label_noise,
            )
            if k > len(candidates):
                raise RuntimeError(
                    f"候选池只有 {len(candidates)} 个状态，无法选择 {k} 个"
                )
            selection = select_states(
                method,
                candidates,
                k,
                ensemble=ensemble,
                rng=rng,
                covered_obs=covered_obs,
                hybrid_multiplier=cfg.hybrid_multiplier,
            )
            selected_obs = candidates.obs[selection.indices]
            _, pool_uncertainty = ensemble.predict_with_uncertainty(candidates.obs)
            pool_novelty = state_novelty(candidates.obs, covered_obs)
            selected_uncertainty = pool_uncertainty[selection.indices]
            selected_novelty = pool_novelty[selection.indices]

            lidar = selected_obs[:, 2:18]
            min_lidar_m = lidar.min(axis=1) * 1.5
            goal_distance_m = np.linalg.norm(selected_obs[:, :2], axis=1) * 2.0
            speed_norm = np.linalg.norm(selected_obs[:, 18:20], axis=1)
            pool_min_lidar = candidates.obs[:, 2:18].min(axis=1) * 1.5
            pool_goal_distance = np.linalg.norm(candidates.obs[:, :2], axis=1) * 2.0
            pool_speed = np.linalg.norm(candidates.obs[:, 18:20], axis=1)
            query_before = current_budget
            for rank, (candidate_idx, obs, uncertainty, novelty, clearance, goal_dist, speed) in enumerate(
                zip(
                    selection.indices,
                    selected_obs,
                    selected_uncertainty,
                    selected_novelty,
                    min_lidar_m,
                    goal_distance_m,
                    speed_norm,
                ),
                start=1,
            ):
                selection_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "checkpoint": target_budget,
                        "round": round_idx,
                        "selection_order": rank,
                        "query_before": query_before,
                        "query_after": query_before + rank,
                        "selected_index": int(candidate_idx),
                        "selected_uncertainty": float(uncertainty),
                        "selected_novelty": float(novelty),
                        "min_lidar_m": float(clearance),
                        "goal_distance_m": float(goal_dist),
                        "speed_norm": float(speed),
                        "low_clearance": bool(clearance < 0.25),
                        "pool_size": len(candidates),
                        "pool_min_lidar_mean": float(pool_min_lidar.mean()),
                        "pool_goal_distance_mean": float(pool_goal_distance.mean()),
                        "pool_speed_mean": float(pool_speed.mean()),
                        "pool_uncertainty_mean": float(pool_uncertainty.mean()),
                        "pool_novelty_mean": float(pool_novelty.mean()),
                        "pool_low_clearance_frac": float((pool_min_lidar < 0.25).mean()),
                    }
                )
            selected = subset_dataset(candidates, selection.indices)
            data = data.append(selected)
            covered_obs = np.concatenate([covered_obs, selected.obs], axis=0)
            current_budget += len(selected)
            ensemble = train_ensemble(
                data,
                obs_dim_of(env),
                size=cfg.ensemble_size,
                seed=seed,
                epochs=cfg.epochs,
            )

        episodes = evaluate_episodes(
            ensemble,
            env,
            eval_seeds,
            shortest_lens=shortest_lens,
        )
        metrics = aggregate_episode_metrics(episodes)
        checkpoint_selection = [
            row for row in selection_rows if row["checkpoint"] == target_budget
        ]
        checkpoint_uncertainty = [
            row["selected_uncertainty"]
            for row in checkpoint_selection
            if np.isfinite(row["selected_uncertainty"])
        ]
        checkpoint_novelty = [
            row["selected_novelty"]
            for row in checkpoint_selection
            if np.isfinite(row["selected_novelty"])
        ]
        for episode in episodes:
            episode_rows.append(
                {
                    "method": method,
                    "training_seed": seed,
                    "budget": target_budget,
                    **episode,
                }
            )
        rows.append(
            {
                "method": method,
                "seed": seed,
                "budget": target_budget,
                "initial_budget": initial_budget,
                "queries_added": current_budget - initial_budget,
                "actual_queries": current_budget,
                "rounds": round_idx,
                "ensemble_size": cfg.ensemble_size,
                "candidate_episodes": cfg.candidate_episodes,
                "query_batch": cfg.query_batch,
                "selected_uncertainty_mean": float(
                    np.mean(checkpoint_uncertainty)
                    if checkpoint_uncertainty
                    else np.nan
                ),
                "selected_novelty_mean": float(
                    np.mean(checkpoint_novelty) if checkpoint_novelty else np.nan
                ),
                "coverage_bank_size": len(covered_obs),
                "hybrid_multiplier": cfg.hybrid_multiplier,
                **metrics,
            }
        )
        print(
            f"[{method:11s}] seed={seed} budget={target_budget} "
            f"actual={current_budget} success={metrics['success']:.3f}",
            flush=True,
        )
    return rows, selection_rows, episode_rows


def write_summary(out_dir: Path, df: pd.DataFrame) -> None:
    summary = (
        df.groupby(["method", "budget"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            success_mean=("success", "mean"),
            success_std=("success", "std"),
            collision_mean=("collision", "mean"),
            timeout_mean=("timeout", "mean"),
            spl_mean=("spl", "mean"),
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "e1_budget_mvp",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--methods",
        default="random,uncertainty",
        help=(
            "逗号分隔: random,uncertainty,coverage_history,"
            "coverage_batch,coverage,hybrid"
        ),
    )
    parser.add_argument("--hybrid-multiplier", type=int, default=3)
    parser.add_argument(
        "--budgets",
        default=None,
        help="逗号分隔的累计预算，例如 2000,3000,5000",
    )
    parser.add_argument("--query-batch", type=int, default=None)
    parser.add_argument("--expert-label-noise", type=float, default=0.0)
    parser.add_argument(
        "--seeds",
        default=None,
        help="逗号分隔的训练种子，例如 0,1,2,3,4；--quick 默认仅用 0",
    )
    args = parser.parse_args()

    methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
    valid_methods = {
        "random",
        "uncertainty",
        "coverage_history",
        "coverage_batch",
        "coverage",
        "hybrid",
    }
    unknown = set(methods) - valid_methods
    if not methods or unknown:
        parser.error(f"未知准则: {sorted(unknown)}")

    cfg = BudgetConfig(
        methods=methods,
        hybrid_multiplier=args.hybrid_multiplier,
        expert_label_noise=args.expert_label_noise,
    )
    if args.quick:
        cfg = BudgetConfig(
            seeds=(0,),
            budgets=(1800, 2500, 3500),
            query_batch=250,
            candidate_episodes=10,
            ensemble_size=3,
            epochs=80,
            eval_episodes=50,
            methods=methods,
            hybrid_multiplier=args.hybrid_multiplier,
            expert_label_noise=args.expert_label_noise,
        )
    if args.budgets is not None:
        try:
            parsed_budgets = tuple(
                int(part.strip())
                for part in args.budgets.split(",")
                if part.strip()
            )
        except ValueError as exc:
            parser.error(f"--budgets 格式错误: {exc}")
        if not parsed_budgets or any(b <= 0 for b in parsed_budgets):
            parser.error("--budgets 必须是正整数")
        if list(parsed_budgets) != sorted(set(parsed_budgets)):
            parser.error("--budgets 必须严格递增且不能重复")
        cfg.budgets = parsed_budgets
    if args.query_batch is not None:
        if args.query_batch <= 0:
            parser.error("--query-batch 必须大于 0")
        cfg.query_batch = args.query_batch
    if args.seeds is not None:
        try:
            parsed_seeds = tuple(
                int(part.strip()) for part in args.seeds.split(",") if part.strip()
            )
        except ValueError as exc:
            parser.error(f"--seeds 格式错误: {exc}")
        if not parsed_seeds:
            parser.error("--seeds 不能为空")
        cfg = BudgetConfig(
            seeds=parsed_seeds,
            initial_demos=cfg.initial_demos,
            budgets=cfg.budgets,
            query_batch=cfg.query_batch,
            candidate_episodes=cfg.candidate_episodes,
            ensemble_size=cfg.ensemble_size,
            epochs=cfg.epochs,
            eval_seed_base=cfg.eval_seed_base,
            eval_episodes=cfg.eval_episodes,
            methods=cfg.methods,
            hybrid_multiplier=cfg.hybrid_multiplier,
            expert_label_noise=cfg.expert_label_noise,
        )

    if args.out.exists():
        raise FileExistsError(
            f"输出目录已存在，拒绝覆盖: {args.out}. 请换一个 --out。"
        )
    args.out.mkdir(parents=True)

    env = PointNavEnv(EnvConfig())
    eval_seeds = build_eval_seeds(cfg.eval_seed_base, cfg.eval_episodes)
    shortest_lens = precompute_shortest_lens(env, eval_seeds)

    rows = []
    selection_rows = []
    episode_rows = []
    for method in cfg.methods:
        for seed in cfg.seeds:
            method_rows, method_selection_rows, method_episodes = run_method(
                method,
                seed,
                cfg,
                env,
                eval_seeds,
                shortest_lens,
            )
            rows.extend(method_rows)
            selection_rows.extend(method_selection_rows)
            episode_rows.extend(method_episodes)

    df = pd.DataFrame(rows)
    required = {"method", "seed", "budget", "actual_queries", "success"}
    if not required.issubset(df.columns):
        raise RuntimeError(f"结果缺少字段: {required - set(df.columns)}")
    if (df["actual_queries"] != df["budget"]).any():
        raise RuntimeError("实际累计查询数与目标预算不一致")

    df.to_csv(args.out / "rows.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(
        args.out / "selection_log.csv", index=False
    )
    pd.DataFrame(episode_rows).to_csv(args.out / "episodes.csv", index=False)
    write_summary(args.out, df)
    (args.out / "config.json").write_text(
        json.dumps(asdict(cfg), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"结果已写入: {args.out}")


if __name__ == "__main__":
    main()
