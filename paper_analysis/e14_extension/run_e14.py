"""E14: matched random filtering and a DWU-RBF adapted baseline.

Uses the existing Reacher runner without modifying its source. Budget means
expert labels USED in training; the existing simulator caches all pool labels.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

METHODS = ("random", "coverage", "coverage_speed_cap", "coverage_random_filter",
           "uncertainty", "density_uncertainty")
PAIRS = (("coverage_random_filter", "coverage_speed_cap"),
         ("coverage", "coverage_speed_cap"),
         ("random", "coverage_speed_cap"),
         ("uncertainty", "density_uncertainty"),
         ("random", "density_uncertainty"),
         ("coverage", "density_uncertainty"),
         ("coverage", "coverage_random_filter"))


def load_base(root):
    sys.path.insert(0, str(root / "src"))
    spec = importlib.util.spec_from_file_location(
        "e14_original_transfer", root / "scripts/15_mujoco_budget_transfer.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.METHOD_RNG_OFFSETS.update(coverage_random_filter=10, density_uncertainty=11)
    return module


def standardized(obs, covered):
    """Exactly the existing Coverage geometry, before any filtering."""
    reference = np.concatenate((covered, obs), axis=0).astype(np.float64)
    mean, scale = reference.mean(0), reference.std(0)
    scale = np.where(scale < 1e-8, 1., scale)
    return (obs - mean) / scale, (covered - mean) / scale


def greedy(z, history, eligible, k):
    eligible = np.asarray(eligible, dtype=np.int64)
    if not 0 < k <= len(eligible):
        raise ValueError(f"eligible={len(eligible)} < k={k}")
    x = z[eligible]
    scores = np.empty(len(x))
    for start in range(0, len(x), 128):
        block = x[start:start+128]
        scores[start:start+128] = np.linalg.norm(
            block[:, None] - history[None], axis=2).min(1)
    answer = []
    for _ in range(k):
        j = int(np.argmax(scores))
        answer.append(int(eligible[j]))
        scores = np.minimum(scores, np.linalg.norm(x - x[j], axis=1))
        # All previously selected entries remain -inf after minimum.
        scores[j] = -np.inf
    return np.asarray(answer, dtype=np.int64)


def density_rbf(z, rng, max_landmarks=512):
    """Leave-self-out mean RBF similarity; a relative density proxy, not a PDF.

    Bandwidth: median positive squared pair distance of uniform landmarks.
    No test states, expert actions, or outcome-based hyperparameter tuning.
    """
    ids = np.sort(rng.choice(len(z), min(max_landmarks, len(z)), replace=False))
    land = z[ids]
    sq = np.square(land[:, None] - land[None]).sum(2)
    positive = sq[np.triu_indices(len(land), 1)]
    positive = positive[positive > 1e-12]
    h2 = float(np.median(positive)) if len(positive) else 1.
    output = np.empty(len(z))
    for start in range(0, len(z), 128):
        x = z[start:start+128]
        dist = np.square(x[:, None] - land[None]).sum(2)
        weights = np.exp(-dist / (2. * h2))
        same = np.arange(start, start+len(x))[:, None] == ids[None]
        weights[same] = 0.
        denom = len(ids) - same.sum(1)
        output[start:start+len(x)] = weights.sum(1) / np.maximum(denom, 1)
    return output, h2, ids


class Selector:
    def __init__(self, base, seed):
        self.base, self.seed = base, seed
        self.round = 0
        self.round_rows, self.detail_rows = [], []
        # Independent from random selection, candidate generation, and training.
        self.filter_rng = np.random.default_rng(np.random.SeedSequence([20261123, seed, 1]))

    def __call__(self, method, candidates, k, *, ensemble, rng, covered_obs,
                 diagnostics, cfg):
        self.round += 1
        started = time.perf_counter()
        n = len(candidates)
        z, hist = standardized(candidates.obs, covered_obs)
        cap = float(np.quantile(diagnostics["joint_speed"], cfg.difficulty_quantile))
        speed_ids = np.flatnonzero(diagnostics["joint_speed"] <= cap)
        m = len(speed_ids)  # Includes ties, matching the quantile mask exactly.
        if m < k:
            raise RuntimeError(f"speed mask retains {m} < batch {k}; do not silently relax cap")
        eligible = np.arange(n)
        _, uncertainty = ensemble.predict_with_uncertainty(candidates.obs)
        # Diagnostic for all methods; never advances the selection RNG.
        density, h2, landmark_ids = density_rbf(
            z, np.random.default_rng(np.random.SeedSequence([20261123, self.seed, self.round, 2])))
        score = uncertainty.astype(np.float64) * density
        if method == "coverage_speed_cap":
            eligible = speed_ids
        elif method == "coverage_random_filter":
            eligible = np.sort(self.filter_rng.choice(n, m, replace=False))
        if method in ("coverage", "coverage_speed_cap", "coverage_random_filter"):
            selected = greedy(z, hist, eligible, k)
        elif method == "density_uncertainty":
            selected = np.argsort(-score, kind="stable")[:k]
        else:
            selected = self.base.select_states(
                method, candidates, k, ensemble=ensemble, rng=rng,
                covered_obs=covered_obs).indices
        if len(selected) != k or len(np.unique(selected)) != k:
            raise RuntimeError("selection size or uniqueness violated")
        if not np.isin(selected, eligible).all():
            raise RuntimeError("selected state outside eligible set")
        violations = int((diagnostics["joint_speed"][selected] > cap).sum())
        if method == "coverage_speed_cap" and violations:
            raise RuntimeError("speed cap violated")
        self.round_rows.append(dict(
            method=method, training_seed=self.seed, round=self.round,
            pool_size=n, selected_count=k, eligible_pool_size=len(eligible),
            retained_fraction=len(eligible)/n, matched_speed_eligible_count=m,
            speed_threshold=cap, selected_above_speed_threshold=violations,
            pool_obs_sha256=hashlib.sha256(candidates.obs.tobytes()).hexdigest(),
            eligible_sha256=hashlib.sha256(eligible.astype('<i8').tobytes()).hexdigest(),
            density_bandwidth_squared=h2, density_landmarks=len(landmark_ids),
            density_mean=float(density.mean()),
            selection_seconds=time.perf_counter()-started))
        for order, idx in enumerate(selected, 1):
            self.detail_rows.append(dict(
                round=self.round, selection_order=order,
                selected_density=float(density[idx]), selected_dwu_score=float(score[idx])))
        return selected, dict(eligible_pool_size=float(len(eligible)),
                              speed_cap=cap if method == "coverage_speed_cap" else np.nan,
                              distance_cap=np.nan)


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def source_hashes(root):
    files = [root / "scripts/15_mujoco_budget_transfer.py"]
    files += sorted((root / "src").rglob("*.py"))
    files += sorted((root / "assets/mujoco").glob("*.xml"))
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    hashes["e14_runner"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--stage", choices=("smoke", "confirm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    root = args.project_root.resolve()
    base = load_base(root)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = base.TransferConfig(methods=METHODS, seeds=tuple(range(100, 110)),
                              eval_seed_base=900_000)
    if args.stage == "smoke":
        cfg = replace(cfg, seeds=(199,), budgets=(1000, 1100), epochs=1,
                      candidate_episodes=5, eval_episodes=3, eval_seed_base=910_000)
    env = base.ReacherEnv()
    # No model fitting or formal evaluation in preflight. Check every initial budget.
    initial_counts = {str(seed): len(base.collect_expert_demos(env, cfg.initial_demos, seed=seed))
                      for seed in cfg.seeds}
    if max(initial_counts.values()) >= cfg.budgets[0]:
        raise RuntimeError(f"initial demo budget is not below first checkpoint: {initial_counts}")
    collisions = []
    for p in (root / "results").rglob("config.json"):
        if p.resolve() == (args.out / "config.json").resolve():
            continue
        old = json.loads(p.read_text())
        used = set(old.get("seeds", []))
        if used.intersection(cfg.seeds):
            collisions.append(str(p))
    if collisions:
        raise RuntimeError(f"training seeds already present in existing results: {collisions}")
    import mujoco
    config = dict(asdict(cfg), experiment="E14_v1_full_pool_geometry", stage=args.stage,
                  project_root=str(root), threads=args.threads,
                  budget_semantics="expert_labels_used_not_total_oracle_calls",
                  initial_counts=initial_counts, source_hashes=source_hashes(root),
                  versions=dict(python=platform.python_version(), numpy=np.__version__,
                                pandas=pd.__version__, torch=torch.__version__, mujoco=mujoco.__version__),
                  primary_comparison=dict(reference="coverage_random_filter",
                                          comparison="coverage_speed_cap", metric="success", budget=2000),
                  exploratory_pairs=PAIRS,
                  density=dict(kind="leave_self_out_mean_rbf", landmarks=512,
                               bandwidth="median_positive_landmark_squared_distance",
                               score="action_variance_times_density", adaptation=True))
    print(json.dumps(dict(stage=args.stage, initial_counts=initial_counts,
                          methods=METHODS, seeds=cfg.seeds, budgets=cfg.budgets), indent=2), flush=True)
    if args.preflight_only:
        print("PREFLIGHT PASSED: no training performed, no output created")
        return
    out = args.out.resolve()
    if out.exists():
        if not args.resume:
            raise FileExistsError(f"{out} exists; use --resume only with unchanged code/config")
        saved = json.loads((out / "config.json").read_text())
        if saved != json.loads(json.dumps(config)):
            raise RuntimeError("resume refused: configuration, source hashes or versions changed")
    else:
        out.mkdir(parents=True)
        write_json(out / "config.json", config)
    jobs = out / "jobs"
    jobs.mkdir(exist_ok=True)
    eval_seeds = list(range(cfg.eval_seed_base, cfg.eval_seed_base + cfg.eval_episodes))
    # Each completed method/seed is committed separately. An interrupted job restarts.
    for seed in cfg.seeds:
        for method in METHODS:
            target = jobs / f"{method}_seed{seed}"
            if (target / "complete.json").exists():
                print(f"SKIP completed {target.name}", flush=True)
                continue
            print(f"START {method} seed={seed}", flush=True)
            selector = Selector(base, seed)
            base.select_for_method = selector
            started = time.perf_counter()
            rows, selection, episodes = base.run_method(method, seed, cfg, env, eval_seeds)
            selected = pd.DataFrame(selection).merge(pd.DataFrame(selector.detail_rows),
                       on=["round", "selection_order"], validate="one_to_one")
            rows_df = pd.DataFrame(rows)
            rows_df["labels_used"] = rows_df["actual_queries"]
            # The inherited field actual_queries is retained for compatibility only.
            rows_df["oracle_cache_calls_cumulative"] = [
                int(initial_counts[str(seed)] + sum(r["pool_size"] for r in selector.round_rows
                                                   if r["round"] <= rounds))
                for rounds in rows_df["rounds"]]
            temp = Path(tempfile.mkdtemp(prefix=".incomplete_", dir=jobs))
            for name, df in (("rows", rows_df), ("episodes", pd.DataFrame(episodes)),
                             ("selection_log", selected), ("round_audit", pd.DataFrame(selector.round_rows))):
                df.to_csv(temp / f"{name}.csv", index=False)
            write_json(temp / "complete.json", dict(seconds=time.perf_counter()-started,
                       method=method, seed=seed))
            temp.rename(target)
    for name in ("rows", "episodes", "selection_log", "round_audit"):
        frames = [pd.read_csv(jobs / f"{method}_seed{seed}" / f"{name}.csv")
                  for seed in cfg.seeds for method in METHODS]
        temp = out / f"{name}.csv.tmp"
        pd.concat(frames, ignore_index=True).to_csv(temp, index=False)
        temp.replace(out / f"{name}.csv")
    write_json(out / "complete.json", dict(completed_jobs=len(cfg.seeds)*len(METHODS)))
    print(f"DONE {out}; run analyze_e14.py next", flush=True)


if __name__ == "__main__":
    main()
