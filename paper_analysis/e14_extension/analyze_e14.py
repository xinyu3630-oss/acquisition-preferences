"""Validate E14 and analyze paired effects. Does not modify raw run files."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

PAIRS = (("coverage_random_filter", "coverage_speed_cap"),
         ("coverage", "coverage_speed_cap"), ("random", "coverage_speed_cap"),
         ("uncertainty", "density_uncertainty"), ("random", "density_uncertainty"),
         ("coverage", "density_uncertainty"), ("coverage", "coverage_random_filter"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(cfg, rows, ep, log, audit):
    methods, seeds, budgets = cfg["methods"], cfg["seeds"], cfg["budgets"]
    scenes = list(range(cfg["eval_seed_base"], cfg["eval_seed_base"] + cfg["eval_episodes"]))
    keys = ["method", "training_seed", "budget", "episode_seed"]
    require(not ep.duplicated(keys).any(), "duplicate episode keys")
    require(set(map(tuple, ep[keys].to_numpy())) == set(itertools.product(methods, seeds, budgets, scenes)),
            "incomplete method x seed x budget x scene grid")
    require(not rows.duplicated(["method", "seed", "budget"]).any(), "duplicate rows")
    require(set(map(tuple, rows[["method", "seed", "budget"]].to_numpy())) ==
            set(itertools.product(methods, seeds, budgets)), "incomplete summary rows")
    require((rows.labels_used == rows.budget).all(), "labels used != budget")
    require((rows.actual_queries == rows.labels_used).all(), "legacy budget field differs")
    require(np.isfinite(ep[["success", "final_distance", "timeout"]]).all().all(), "nonfinite episodes")
    require(ep.success.isin([0, 1]).all() and ep.timeout.isin([0, 1]).all(), "nonbinary outcomes")
    require((ep.success + ep.timeout == 1).all(), "success/timeout mismatch")
    require((ep.final_distance >= 0).all(), "negative distance")
    means = ep.groupby(["method", "training_seed", "budget"])[["success", "final_distance", "timeout"]].mean()
    indexed = rows.rename(columns={"seed": "training_seed"}).set_index(["method", "training_seed", "budget"])
    for metric in means:
        require(np.allclose(indexed.loc[means.index, metric], means[metric], atol=1e-10, rtol=0),
                f"episodes versus rows mismatch: {metric}")
    round_keys = ["method", "training_seed", "round"]
    require(not audit.duplicated(round_keys).any(), "duplicate round audit")
    require(not log.duplicated(round_keys + ["selection_order"]).any(), "duplicate selection order")
    require(not log.duplicated(round_keys + ["selected_index"]).any(), "duplicate selected state")
    counts = log.groupby(round_keys).size()
    a = audit.set_index(round_keys)
    require(set(counts.index) == set(a.index), "selection/round key mismatch")
    require((counts == a.loc[counts.index, "selected_count"]).all(), "selection count mismatch")
    for key, group in log.groupby(round_keys):
        expected = np.arange(1, len(group)+1)
        require(np.array_equal(np.sort(group.selection_order), expected), "noncontiguous selection order")
        require((group.selected_index >= 0).all() and (group.selected_index < group.pool_size).all(),
                "selected index out of bounds")
    for row in rows.itertuples():
        selected = log[(log.method == row.method) & (log.training_seed == row.seed)
                       & (log.checkpoint <= row.budget)]
        require(len(selected) + row.initial_budget == row.budget, "cumulative selected labels mismatch")
        rounds = audit[(audit.method == row.method) & (audit.training_seed == row.seed)
                       & (audit["round"] <= row.rounds)]
        require(rounds.pool_size.sum() + row.initial_budget == row.oracle_cache_calls_cumulative,
                "oracle cache accounting mismatch")
    caps = audit[audit.method.isin(["coverage_speed_cap", "coverage_random_filter"])]
    require((caps.eligible_pool_size == caps.matched_speed_eligible_count).all(), "retention count mismatch")
    require(np.allclose(audit.retained_fraction, audit.eligible_pool_size / audit.pool_size), "fraction mismatch")
    speed = log[log.method == "coverage_speed_cap"]
    require((speed.joint_speed <= speed.speed_cap + 1e-12).all(), "speed threshold violated")
    require((audit[audit.method == "coverage_speed_cap"].selected_above_speed_threshold == 0).all(),
            "speed audit violated")
    # All methods have identical initialization and hence an identical first pool.
    require((audit[audit["round"] == 1].groupby("training_seed").pool_obs_sha256.nunique() == 1).all(),
            "first candidate pools differ across methods")
    return scenes


def paired_bootstrap(diff, seed_weights, scene_weights):
    return np.einsum("bi,ij,bj->b", seed_weights, diff, scene_weights, optimize=True)


def analyze(source, out, n_boot=50000):
    require((source / "complete.json").exists(), "run is not complete")
    cfg = json.loads((source / "config.json").read_text())
    rows, ep, log, audit = [pd.read_csv(source / f"{x}.csv") for x in
                            ("rows", "episodes", "selection_log", "round_audit")]
    scenes = validate(cfg, rows, ep, log, audit)
    require(not out.exists(), f"analysis output already exists: {out}")
    seeds = cfg["seeds"]
    summary = rows.groupby(["method", "budget"]).agg(
        n_training_seeds=("seed", "nunique"), success_mean=("success", "mean"),
        success_std=("success", "std"), final_distance_mean=("final_distance", "mean"),
        final_distance_std=("final_distance", "std"), timeout_mean=("timeout", "mean"),
        labels_used_mean=("labels_used", "mean"),
        oracle_cache_calls_mean=("oracle_cache_calls_cumulative", "mean")).reset_index()
    # Same row/column resamples across all comparisons, metrics, and budgets.
    rng = np.random.default_rng(20261123)
    sw = rng.multinomial(len(seeds), np.full(len(seeds), 1/len(seeds)), size=n_boot) / len(seeds)
    cw = rng.multinomial(len(scenes), np.full(len(scenes), 1/len(scenes)), size=n_boot) / len(scenes)
    records, seed_records = [], []
    primary_exists = 2000 in cfg["budgets"]
    secondary_count = len(PAIRS)*len(cfg["budgets"])*2 - int(primary_exists)
    for budget, metric, (ref, cmp) in itertools.product(cfg["budgets"], ("success", "final_distance"), PAIRS):
        subset = ep[ep.budget == budget]
        matrices = {method: subset[subset.method == method].pivot(
            index="training_seed", columns="episode_seed", values=metric).loc[seeds, scenes].to_numpy()
                    for method in (ref, cmp)}
        diff = matrices[cmp] - matrices[ref]
        boot = paired_bootstrap(diff, sw, cw)
        primary = budget == 2000 and metric == "success" and (ref, cmp) == PAIRS[0]
        tail = .025 if primary else .025 / secondary_count
        records.append(dict(reference=ref, comparison=cmp, budget=budget, metric=metric,
            mean_diff=float(diff.mean()), ci95_low=float(np.quantile(boot, .025)),
            ci95_high=float(np.quantile(boot, .975)),
            family_interval_low=float(np.quantile(boot, tail)),
            family_interval_high=float(np.quantile(boot, 1-tail)),
            inference_role="primary" if primary else "secondary_exploratory",
            family_size=1 if primary else secondary_count, n_boot=n_boot,
            n_training_seeds=len(seeds), n_test_scenes=len(scenes)))
        for seed, value in zip(seeds, diff.mean(1)):
            seed_records.append(dict(reference=ref, comparison=cmp, budget=budget,
                                     metric=metric, training_seed=seed, mean_diff=float(value)))
    mechanism_metrics = ["joint_speed", "distance_to_target", "selected_novelty", "selected_uncertainty",
                         "selected_density", "selected_dwu_score"]
    # Average selected states within seed/checkpoint interval, THEN across seeds.
    mechanism_seed = log.groupby(["method", "checkpoint", "training_seed"])[mechanism_metrics].mean()
    mechanism = mechanism_seed.groupby(["method", "checkpoint"]).agg(["mean", "std"])
    mechanism.columns = ["_".join(c) for c in mechanism.columns]
    out.mkdir(parents=True)
    for name, frame in (("summary", summary), ("paired_analysis", pd.DataFrame(records)),
                        ("paired_seed_differences", pd.DataFrame(seed_records)),
                        ("selection_by_seed", mechanism_seed.reset_index()),
                        ("selection_summary", mechanism.reset_index())):
        frame.to_csv(out / f"{name}.csv", index=False)
    report = dict(validation="passed", stage=cfg["stage"],
        warning="Smoke is pipeline validation only; no inferential claims." if cfg["stage"] == "smoke" else
                "Intervals are approximate; 10 training seeds remain limited. No causal uniqueness claim.",
        budget_semantics=cfg["budget_semantics"],
        pairing="independent resampling of seed rows and shared test scene columns; comparison minus reference",
        standard_deviation="sample SD across training seeds, ddof=1; single-seed SD is unavailable, not zero",
        selection_scope="states acquired since previous budget checkpoint; initial demos excluded",
        family_intervals="primary nominal95%; secondary Bonferroni percentile intervals, approximate family95%",
        secondary_family_size=secondary_count, bootstrap_seed=20261123, n_boot=n_boot,
        input_sha256={name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                      for name in ("config.json", "rows.csv", "episodes.csv", "selection_log.csv", "round_audit.csv")})
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
    print(f"VALIDATION PASSED. Analysis saved: {out}")
    if cfg["stage"] == "smoke":
        print("SMOKE ONLY: single-seed SD unavailable; intervals have no confirmatory interpretation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=50000)
    args = parser.parse_args()
    if args.n_boot < 100:
        parser.error("n-boot must be >=100; formal analyses should use the default 50000")
    analyze(args.input, args.out, args.n_boot)
