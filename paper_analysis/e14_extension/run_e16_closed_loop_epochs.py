"""E16: development-only closed-loop training-duration comparison.

Requires sibling run_e14.py/analyze_e14.py and the original experiment project.
Every fit, including initialization, restarts from scratch at the chosen epochs.
"""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json
import platform
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from run_e14 import METHODS, PAIRS, Selector, load_base, source_hashes, write_json
from analyze_e14 import validate, paired_bootstrap

NAMES = ("rows", "episodes", "selection_log", "round_audit")


def analyze(out, configs, epochs, n_boot):
    all_frames = {name: [] for name in NAMES}
    for epoch in epochs:
        frames = {name: pd.read_csv(out / f"epochs{epoch}" / f"{name}.csv") for name in NAMES}
        validate(configs[epoch], *(frames[name] for name in NAMES))
        for name, frame in frames.items():
            frame["epochs"] = epoch
            all_frames[name].append(frame)
    data = {name: pd.concat(frames, ignore_index=True) for name, frames in all_frames.items()}
    for name, frame in data.items():
        frame.to_csv(out / f"{name}.csv.tmp", index=False)
        (out / f"{name}.csv.tmp").replace(out / f"{name}.csv")
    rows, ep = data["rows"], data["episodes"]
    rows.groupby(["epochs", "method", "budget"]).agg(
        n_training_seeds=("seed", "nunique"), success_mean=("success", "mean"),
        success_std=("success", "std"), final_distance_mean=("final_distance", "mean"),
        final_distance_std=("final_distance", "std"),
        oracle_cache_calls_mean=("oracle_cache_calls_cumulative", "mean")
    ).reset_index().to_csv(out / "summary.csv", index=False)
    cfg = configs[epochs[0]]
    seeds = cfg["seeds"]
    scenes = list(range(cfg["eval_seed_base"], cfg["eval_seed_base"] + cfg["eval_episodes"]))
    rng = np.random.default_rng(20261124)
    sw = rng.multinomial(len(seeds), np.full(len(seeds), 1 / len(seeds)), n_boot) / len(seeds)
    cw = rng.multinomial(len(scenes), np.full(len(scenes), 1 / len(scenes)), n_boot) / len(scenes)
    records, seed_records = [], []

    def record(diff, **meta):
        boot = paired_bootstrap(diff, sw, cw)
        records.append(dict(meta, mean_diff=float(diff.mean()),
            ci95_low=float(np.quantile(boot, .025)), ci95_high=float(np.quantile(boot, .975)),
            n_training_seeds=len(seeds), n_test_scenes=len(scenes), n_boot=n_boot,
            inference_role="development_exploratory_pointwise_unadjusted"))
        seed_records.extend(dict(meta, training_seed=s, mean_diff=float(v))
                            for s, v in zip(seeds, diff.mean(1)))

    for budget in cfg["budgets"]:
        for metric in ("success", "final_distance"):
            sub = ep[ep.budget == budget]
            matrices = {(e, m): sub[(sub.epochs == e) & (sub.method == m)].pivot(
                index="training_seed", columns="episode_seed", values=metric).loc[seeds, scenes].to_numpy()
                for e in epochs for m in METHODS}
            for e in epochs:
                for ref, cmp in PAIRS:
                    record(matrices[e, cmp] - matrices[e, ref], kind="method",
                           epochs=e, reference=ref, comparison=cmp, budget=budget, metric=metric)
            low, high = epochs
            for method in METHODS:
                record(matrices[high, method] - matrices[low, method], kind="duration",
                       method=method, reference_epochs=low, comparison_epochs=high,
                       budget=budget, metric=metric)
            for ref, cmp in PAIRS:
                record((matrices[high, cmp] - matrices[high, ref]) -
                       (matrices[low, cmp] - matrices[low, ref]), kind="interaction",
                       reference=ref, comparison=cmp, reference_epochs=low, comparison_epochs=high,
                       budget=budget, metric=metric)
    pd.DataFrame(records).to_csv(out / "paired_effects.csv", index=False)
    pd.DataFrame(seed_records).to_csv(out / "paired_seed_differences.csv", index=False)
    metrics = ["joint_speed", "distance_to_target", "selected_novelty", "selected_uncertainty"]
    mech = data["selection_log"].groupby(["epochs", "method", "checkpoint", "training_seed"])[metrics].mean()
    mech.reset_index().to_csv(out / "selection_by_seed.csv", index=False)
    summary = mech.groupby(["epochs", "method", "checkpoint"]).agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv(out / "selection_summary.csv", index=False)
    write_json(out / "analysis_audit.json", dict(validation="passed", n_boot=n_boot,
        bootstrap_seed=20261124, stage=cfg["stage"],
        intervals="pointwise percentile 95%, no multiple-comparison correction; exploratory only",
        pairing="resample training seed rows and shared test scene columns independently",
        units="success differences are fractions (multiply by 100 for percentage points); distance in metres",
        sd="sample standard deviation across training seeds, ddof=1; undefined for one seed",
        interaction="(comparison-reference) at higher epochs minus (comparison-reference) at lower epochs",
        selection="average acquired states within each checkpoint interval per seed, then across seeds",
        warning="Development seeds/scenes reused from E15, not independent confirmation or proof of convergence.",
        input_sha256={n: hashlib.sha256((out / n).read_bytes()).hexdigest()
                      for n in ("config.json", *(f"{x}.csv" for x in NAMES))}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--n-boot", type=int, default=10000)
    args = p.parse_args()
    if args.n_boot < 100:
        p.error("--n-boot must be >=100")
    root, out = args.project_root.resolve(), args.out.resolve()
    base = load_base(root)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    epochs = (1, 2) if args.smoke else (60, 120)
    cfg = base.TransferConfig(methods=METHODS, seeds=(210, 211, 212),
        budgets=(1000, 2000, 3000), eval_seed_base=1_600_000_000)
    if args.smoke:
        cfg = replace(cfg, seeds=(219,), initial_demos=2, budgets=(150, 200),
                      query_batch=50, candidate_episodes=5, eval_episodes=3,
                      eval_seed_base=1_700_000_000)
    env = base.ReacherEnv()
    initial = {str(s): len(base.collect_expert_demos(env, cfg.initial_demos, seed=s)) for s in cfg.seeds}
    if max(initial.values()) >= min(cfg.budgets):
        raise ValueError(f"Initial demos exceed first checkpoint: {initial}")
    hashes = source_hashes(root)
    for filename in ("run_e16_closed_loop_epochs.py", "analyze_e14.py"):
        hashes[filename] = hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest()
    import mujoco
    config = dict(asdict(cfg), epochs=list(epochs), experiment="E16_closed_loop_epochs_v1",
        stage="smoke" if args.smoke else "development_only", project_root=str(root),
        initial_counts=initial, source_hashes=hashes, n_boot=args.n_boot,
        budget_semantics="expert_labels_used_not_total_oracle_calls",
        seed_policy="intentional reuse of E15 development seeds and evaluation scenes; no confirmation",
        training="every fit including initialization retrains from scratch for configured epochs",
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      torch=torch.__version__, mujoco=mujoco.__version__))
    print(json.dumps(dict(stage=config["stage"], seeds=cfg.seeds, epochs=epochs,
                         budgets=cfg.budgets, initial_counts=initial,
                         jobs=len(METHODS)*len(cfg.seeds)*len(epochs)), indent=2), flush=True)
    if args.preflight_only:
        print("PREFLIGHT PASSED; no training or output created")
        return
    if out.exists():
        if not args.resume:
            raise FileExistsError(f"Output exists: {out}; use --resume for unchanged configuration")
        if json.loads((out / "config.json").read_text()) != json.loads(json.dumps(config)):
            raise ValueError("Resume refused: source/config/runtime changed")
    else:
        out.mkdir(parents=True)
        write_json(out / "config.json", config)
    configs = {}
    for epoch in epochs:
        current = replace(cfg, epochs=epoch)
        configs[epoch] = dict(config, **asdict(current))
        folder = out / f"epochs{epoch}"
        jobs = folder / "jobs"
        jobs.mkdir(parents=True, exist_ok=True)
        write_json(folder / "config.json", configs[epoch])
        targets = []
        for seed in cfg.seeds:
            for method in METHODS:
                target = jobs / f"{method}_seed{seed}"
                targets.append(target)
                if (target / "complete.json").exists():
                    manifest = json.loads((target / "complete.json").read_text())
                    for name in NAMES:
                        if hashlib.sha256((target / f"{name}.csv").read_bytes()).hexdigest() != manifest["sha256"][name]:
                            raise ValueError(f"Completed job modified: {target}")
                    print(f"SKIP epochs={epoch} {target.name}", flush=True)
                    continue
                print(f"START epochs={epoch} {target.name}", flush=True)
                started = time.perf_counter()
                selector = Selector(base, seed)
                base.select_for_method = selector
                rows, selection, episodes = base.run_method(method, seed, current, env,
                    list(range(cfg.eval_seed_base, cfg.eval_seed_base + cfg.eval_episodes)))
                selected = pd.DataFrame(selection).merge(pd.DataFrame(selector.detail_rows),
                    on=["round", "selection_order"], validate="one_to_one")
                rows = pd.DataFrame(rows)
                rows["labels_used"] = rows.actual_queries
                rows["oracle_cache_calls_cumulative"] = [initial[str(seed)] + sum(
                    r["pool_size"] for r in selector.round_rows if r["round"] <= n) for n in rows["rounds"]]
                frames = (rows, pd.DataFrame(episodes), selected, pd.DataFrame(selector.round_rows))
                temp = Path(tempfile.mkdtemp(prefix=".incomplete_", dir=jobs))
                for name, frame in zip(NAMES, frames):
                    frame.to_csv(temp / f"{name}.csv", index=False)
                write_json(temp / "complete.json", dict(seconds=time.perf_counter()-started,
                    sha256={n: hashlib.sha256((temp / f"{n}.csv").read_bytes()).hexdigest() for n in NAMES}))
                temp.rename(target)
        for name in NAMES:
            pd.concat([pd.read_csv(t / f"{name}.csv") for t in targets], ignore_index=True).to_csv(
                folder / f"{name}.csv.tmp", index=False)
            (folder / f"{name}.csv.tmp").replace(folder / f"{name}.csv")
    analyze(out, configs, epochs, args.n_boot)
    write_json(out / "complete.json", dict(validation="passed", stage=config["stage"],
                                          completed_jobs=len(METHODS)*len(cfg.seeds)*len(epochs)))
    print(f"DONE, validated and analyzed: {out}", flush=True)


if __name__ == "__main__":
    main()
