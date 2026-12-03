"""E11: MuJoCo 含障碍 PointMass 的固定预算主动模仿学习实验。"""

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
from navlab_mujoco.pointmass_data import (  # noqa: E402
    collect_expert_demos,
    collect_policy_candidates,
)
from navlab_mujoco.pointmass_env import PointMassObstacleEnv  # noqa: E402
from navlab_mujoco.pointmass_evaluate import (  # noqa: E402
    aggregate_episode_metrics,
    evaluate_episodes,
)
from navlab_mujoco.pointmass_expert import PointMassExpert  # noqa: E402


VALID_METHODS = {
    "random",
    "uncertainty",
    "coverage",
    "coverage_speed_cap",
    "coverage_distance_cap",
    "coverage_dual_cap",
}
CAPPED_METHODS = {
    "coverage_speed_cap",
    "coverage_distance_cap",
    "coverage_dual_cap",
}
METHOD_RNG_OFFSETS = {
    "random": 1,
    "coverage": 2,
    "coverage_speed_cap": 3,
    "coverage_distance_cap": 4,
    "coverage_dual_cap": 5,
    "uncertainty": 6,
}


@dataclass
class E11Config:
    seeds: tuple[int, ...] = (20, 21, 22, 23, 24)
    initial_demos: int = 20
    budgets: tuple[int, ...] = (1000, 2000, 3000)
    query_batch: int = 100
    candidate_episodes: int = 30
    ensemble_size: int = 3
    epochs: int = 60
    eval_seed_base: int = 80_000
    eval_episodes: int = 100
    methods: tuple[str, ...] = (
        "random",
        "coverage",
        "coverage_speed_cap",
        "coverage_dual_cap",
    )
    difficulty_quantile: float = 0.80


def parse_int_tuple(value: str, name: str) -> tuple[int, ...]:
    try:
        parsed = tuple(
            int(part.strip()) for part in value.split(",") if part.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{name}格式错误: {exc}") from exc
    if not parsed:
        raise argparse.ArgumentTypeError(f"{name}不能为空")
    return parsed


def train_ensemble(data, cfg: E11Config, seed: int) -> EnsemblePolicy:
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


def state_diagnostics(obs: np.ndarray, env: PointMassObstacleEnv) -> dict:
    goal_delta = obs[:, :2] * env.cfg.world_size
    lidar = obs[:, 2 : 2 + env.cfg.lidar_beams] * env.cfg.lidar_range
    velocity = obs[:, -2:] * env.cfg.velocity_obs_scale
    return {
        "distance": np.linalg.norm(goal_delta, axis=1),
        "speed": np.linalg.norm(velocity, axis=1),
        "min_clearance": lidar.min(axis=1),
        "low_clearance": (lidar.min(axis=1) < 0.20).astype(np.float64),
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
    cfg: E11Config,
) -> tuple[np.ndarray, dict[str, float]]:
    metadata = {
        "eligible_pool_size": float(len(candidates)),
        "speed_cap": float("nan"),
        "distance_cap": float("nan"),
    }
    if method not in CAPPED_METHODS:
        selected = select_states(
            method,
            candidates,
            k,
            ensemble=ensemble,
            rng=rng,
            covered_obs=covered_obs,
        )
        return selected.indices, metadata

    eligible = np.ones(len(candidates), dtype=bool)
    if method in {"coverage_speed_cap", "coverage_dual_cap"}:
        speed_cap = float(
            np.quantile(diagnostics["speed"], cfg.difficulty_quantile)
        )
        eligible &= diagnostics["speed"] <= speed_cap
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
            "请增大候选轨迹数或提高保留分位数"
        )
    filtered = subset_dataset(candidates, eligible_indices)
    selected = select_states(
        "coverage",
        filtered,
        k,
        ensemble=ensemble,
        rng=rng,
        covered_obs=covered_obs,
    )
    return eligible_indices[selected.indices], metadata


def run_method(
    method: str,
    training_seed: int,
    cfg: E11Config,
    env: PointMassObstacleEnv,
    eval_seeds: list[int],
) -> tuple[list[dict], list[dict], list[dict]]:
    data = collect_expert_demos(env, cfg.initial_demos, seed=training_seed)
    initial_budget = len(data)
    if cfg.budgets[0] < initial_budget:
        raise ValueError(
            f"seed={training_seed}的{cfg.initial_demos}条初始示范使用"
            f"{initial_budget}个标签，超过首个预算{cfg.budgets[0]}"
        )
    ensemble = train_ensemble(data, cfg, training_seed)
    covered_obs = data.obs.copy()
    current_budget = initial_budget
    round_idx = 0
    rng = np.random.default_rng(
        110_000 + METHOD_RNG_OFFSETS[method] * 1000 + training_seed
    )
    rows: list[dict] = []
    selection_rows: list[dict] = []
    episode_rows: list[dict] = []

    for target_budget in cfg.budgets:
        while current_budget < target_budget:
            round_idx += 1
            k = min(cfg.query_batch, target_budget - current_budget)
            pool_seed = 90_000 + training_seed * 1000 + round_idx
            candidates = collect_policy_candidates(
                env,
                ensemble,
                cfg.candidate_episodes,
                seed=pool_seed,
            )
            if len(candidates) < k:
                raise RuntimeError(
                    f"候选池只有{len(candidates)}个状态，小于本轮k={k}"
                )
            diagnostics = state_diagnostics(candidates.obs, env)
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
                        "distance_to_target": float(
                            diagnostics["distance"][idx]
                        ),
                        "speed": float(diagnostics["speed"][idx]),
                        "min_clearance": float(
                            diagnostics["min_clearance"][idx]
                        ),
                        "low_clearance": float(
                            diagnostics["low_clearance"][idx]
                        ),
                        "expert_action_norm": float(
                            np.linalg.norm(candidates.act[idx])
                        ),
                        "pool_size": len(candidates),
                        "pool_novelty_mean": float(novelty.mean()),
                        "pool_distance_mean": float(
                            diagnostics["distance"].mean()
                        ),
                        "pool_speed_mean": float(
                            diagnostics["speed"].mean()
                        ),
                        "pool_clearance_mean": float(
                            diagnostics["min_clearance"].mean()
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
                    np.mean([r["selected_novelty"] for r in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                "selected_distance_mean": float(
                    np.mean([r["distance_to_target"] for r in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                "selected_speed_mean": float(
                    np.mean([r["speed"] for r in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                "selected_clearance_mean": float(
                    np.mean([r["min_clearance"] for r in checkpoint_log])
                    if checkpoint_log
                    else np.nan
                ),
                **metrics,
            }
        )
        print(
            f"[{method:22s}] seed={training_seed} budget={target_budget} "
            f"success={metrics['success']:.3f} "
            f"collision={metrics['collision']:.3f} spl={metrics['spl']:.3f}",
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
            collision_mean=("collision", "mean"),
            collision_std=("collision", "std"),
            timeout_mean=("timeout", "mean"),
            spl_mean=("spl", "mean"),
            final_distance_mean=("final_distance", "mean"),
            min_clearance_mean=("min_clearance", "mean"),
            mean_speed=("mean_speed", "mean"),
            actual_queries_mean=("actual_queries", "mean"),
        )
        .sort_values(["budget", "method"])
    )
    summary[["success_std", "collision_std"]] = summary[
        ["success_std", "collision_std"]
    ].fillna(0.0)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "tables.md").write_text(
        summary.round(5).to_string(index=False) + "\n", encoding="utf-8"
    )


def run_expert_check(
    out_dir: Path,
    n_scenes: int,
    seed_base: int,
) -> None:
    env = PointMassObstacleEnv()
    records = []
    for index in range(n_scenes):
        seed = seed_base + index
        obs = env.reset(seed=seed)
        expert = PointMassExpert(env)
        expert.reset()
        done = False
        info = {}
        while not done:
            obs, _, done, info = env.step(expert.act())
        records.append(
            {
                "episode_seed": seed,
                "success": float(info["success"]),
                "collision": float(info["collision"]),
                "timeout": float(info["timeout"]),
                "steps": int(info["steps"]),
                "final_distance": float(info["distance"]),
                "min_clearance": float(info["min_clearance"]),
            }
        )
    frame = pd.DataFrame(records)
    payload = {
        "n_scenes": n_scenes,
        "seed_base": seed_base,
        "success_rate": float(frame["success"].mean()),
        "collision_rate": float(frame["collision"].mean()),
        "timeout_rate": float(frame["timeout"].mean()),
        "mean_steps": float(frame["steps"].mean()),
        "max_steps": int(frame["steps"].max()),
    }
    out_dir.mkdir(parents=True)
    frame.to_csv(out_dir / "expert_episodes.csv", index=False)
    (out_dir / "expert_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["success_rate"] < 0.95:
        raise RuntimeError("专家成功率低于预注册门槛95%，不要进入正式实验")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results" / "e11_mujoco_pointmass_obstacle",
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--expert-check", type=int, default=0)
    parser.add_argument("--expert-check-seed-base", type=int, default=120_000)
    parser.add_argument(
        "--methods",
        default="random,coverage,coverage_speed_cap,coverage_dual_cap",
    )
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--budgets", default=None)
    parser.add_argument("--initial-demos", type=int, default=None)
    parser.add_argument("--query-batch", type=int, default=None)
    parser.add_argument("--candidate-episodes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-episodes", type=int, default=None)
    parser.add_argument("--difficulty-quantile", type=float, default=0.80)
    args = parser.parse_args()

    if args.out.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖: {args.out}")
    if args.expert_check:
        if args.expert_check <= 0:
            parser.error("--expert-check必须大于0")
        run_expert_check(
            args.out, args.expert_check, args.expert_check_seed_base
        )
        return

    methods = tuple(part.strip() for part in args.methods.split(",") if part.strip())
    unknown = set(methods) - VALID_METHODS
    if not methods or unknown:
        parser.error(f"未知准则: {sorted(unknown)}")
    cfg = E11Config(
        methods=methods,
        difficulty_quantile=args.difficulty_quantile,
    )
    if not 0.0 < cfg.difficulty_quantile <= 1.0:
        parser.error("--difficulty-quantile必须在(0, 1]内")
    if args.quick:
        cfg = replace(
            cfg,
            seeds=(0,),
            initial_demos=4,
            budgets=(200, 300),
            query_batch=50,
            candidate_episodes=10,
            epochs=8,
            eval_episodes=10,
        )
    if args.seeds is not None:
        cfg = replace(cfg, seeds=parse_int_tuple(args.seeds, "--seeds"))
    if args.budgets is not None:
        budgets = parse_int_tuple(args.budgets, "--budgets")
        if tuple(sorted(set(budgets))) != budgets or any(v <= 0 for v in budgets):
            parser.error("--budgets必须是严格递增的正整数")
        cfg = replace(cfg, budgets=budgets)
    for field, value in (
        ("initial_demos", args.initial_demos),
        ("query_batch", args.query_batch),
        ("candidate_episodes", args.candidate_episodes),
        ("epochs", args.epochs),
        ("eval_episodes", args.eval_episodes),
    ):
        if value is not None:
            if value <= 0:
                parser.error(f"--{field.replace('_', '-')}必须大于0")
            cfg = replace(cfg, **{field: value})

    args.out.mkdir(parents=True)
    env = PointMassObstacleEnv()
    eval_seeds = [cfg.eval_seed_base + i for i in range(cfg.eval_episodes)]
    rows: list[dict] = []
    selection_rows: list[dict] = []
    episode_rows: list[dict] = []
    for method in cfg.methods:
        for training_seed in cfg.seeds:
            method_rows, method_selection, method_episodes = run_method(
                method, training_seed, cfg, env, eval_seeds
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
    config = asdict(cfg)
    config["method_rng_offsets"] = {
        method: METHOD_RNG_OFFSETS[method] for method in cfg.methods
    }
    config["task"] = "MuJoCo PointMass-ObstacleNav"
    config["speed_definition"] = "Euclidean norm of planar velocity"
    (args.out / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"E11结果已写入: {args.out}")


if __name__ == "__main__":
    main()
