#!/usr/bin/env python3
"""Evaluate the archived scripted experts on five fixed evaluation sets.

No training, tuning, bootstrap intervals, or manuscript changes are performed.
Requires the original experiment/src and assets plus protocol.json alongside
this script. See README.txt for the local invocation.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import traceback

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def locate_experiment(explicit):
    if explicit:
        return explicit.expanduser().resolve()
    for ancestor in HERE.parents:
        candidate = ancestor / "outputs/github_upload_20261203/acquisition-preferences/experiment"
        if (candidate / "src/navlab_mujoco/expert.py").is_file():
            return candidate
    candidate = Path("/home/nono/文档/ChatGPT/New project/embodied-nav-lab")
    if (candidate / "src/navlab_mujoco/expert.py").is_file():
        return candidate
    raise ValueError("Specify --experiment-root: directory containing src/, assets/, results/.")


def verify_inputs(root, protocol):
    """Check code identity and scene membership before any evaluation."""
    files = {}
    for relative, expected in protocol["source_sha256"].items():
        actual = sha256(root / relative)
        if actual != expected:
            raise ValueError(f"Source differs from audited version: {relative}")
        files[relative] = actual
    evidence = []
    for dataset in protocol["datasets"]:
        expected_seeds = list(range(dataset["seed_base"],
                                    dataset["seed_base"] + dataset["n_scenes"]))
        for directory in dataset["source_results"]:
            config_path = root / "results" / directory / "config.json"
            episodes_path = config_path.parent / "episodes.csv"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if (config["eval_seed_base"], config["eval_episodes"]) != (
                    dataset["seed_base"], dataset["n_scenes"]):
                raise ValueError(f"Scene configuration mismatch: {directory}")
            with episodes_path.open(newline="", encoding="utf-8") as stream:
                observed = sorted({int(row["episode_seed"])
                                   for row in csv.DictReader(stream)})
            if observed != expected_seeds:
                raise ValueError(f"Recorded scene IDs mismatch: {directory}")
            evidence.append({"results_directory": directory,
                             "config_sha256": sha256(config_path),
                             "episodes_sha256": sha256(episodes_path)})
    versions = {"python": platform.python_version(),
                "numpy": importlib.metadata.version("numpy"),
                "mujoco": importlib.metadata.version("mujoco")}
    if versions != protocol["runtime"]:
        raise ValueError(f"Use the archived runtime {protocol['runtime']}; found {versions}")
    return {"source_sha256": files, "archived_inputs": evidence, "runtime": versions}


def load_factories(root):
    sys.path.insert(0, str(root / "src"))
    from navlab.env import PointNavEnv
    from navlab.planner import ExpertPolicy
    from navlab_mujoco.env import ReacherEnv
    from navlab_mujoco.expert import ReacherExpert
    from navlab_mujoco.pointmass_env import PointMassObstacleEnv
    from navlab_mujoco.pointmass_expert import PointMassExpert
    return {"reacher": (ReacherEnv, ReacherExpert),
            "pointnav": (PointNavEnv, ExpertPolicy),
            "pointmass": (PointMassObstacleEnv, PointMassExpert)}


def rollout_expert(env, expert, task, seed):
    import numpy as np
    env.reset(seed=seed)
    # Reset AFTER the environment: navigation experts plan from the current scene.
    expert.reset()
    for step in range(1, env.cfg.max_steps + 1):
        action = np.asarray(expert.act(), dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid expert action in scene {seed}, step {step}")
        _, _, done, info = env.step(action)
        if done:
            break
    else:
        raise RuntimeError(f"Environment failed to terminate at its limit: {seed}")
    steps = int(env.steps)
    if steps != step:
        raise RuntimeError("Control-step counter mismatch")
    success = int(info["success"])
    timeout = int(info["timeout"])
    collision = int(info["collision"]) if task != "reacher" else None
    if success + timeout + (collision or 0) != 1:
        raise RuntimeError(f"Unexpected terminal flags: {info}")
    final_distance = (float(np.linalg.norm(env.goal - env.pos))
                      if task == "pointnav" else float(info["distance"]))
    if not np.isfinite(final_distance):
        raise RuntimeError("Nonfinite final distance")
    return {"episode_seed": seed, "success": success, "collision": collision,
            "timeout": timeout, "steps": steps, "final_distance": final_distance}


def summarize(rows, dataset, mode):
    n = len(rows)
    expected_n = 1 if mode == "smoke_test" else dataset["n_scenes"]
    if n != expected_n or len({r["episode_seed"] for r in rows}) != n:
        raise RuntimeError("Missing or duplicate scene records")
    successes = sum(r["success"] for r in rows)
    return {"dataset": dataset["id"], "task": dataset["task"], "mode": mode,
            "n_scenes": n, "n_success": successes,
            "success_rate": successes / n, "success_percent": 100 * successes / n,
            "mean_episode_steps": sum(r["steps"] for r in rows) / n,
            "n_timeout": sum(r["timeout"] for r in rows),
            "n_collision": (None if dataset["task"] == "reacher"
                            else sum(r["collision"] for r in rows)),
            "scene_seed_start": rows[0]["episode_seed"],
            "scene_seed_end": rows[-1]["episode_seed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--out", type=Path, help="New output directory; existing paths are refused")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Check inputs and environment configs only")
    modes.add_argument("--smoke-test", action="store_true", help="One complete episode per set; not paper results")
    args = parser.parse_args()
    protocol_path = HERE / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    root = locate_experiment(args.experiment_root)
    evidence = verify_inputs(root, protocol)
    factories = load_factories(root)
    environments = {}
    for dataset in protocol["datasets"]:
        Env, Expert = factories[dataset["task"]]
        env = Env()
        if dataclasses.asdict(env.cfg) != dataset["environment_config"]:
            raise ValueError(f"Environment settings differ: {dataset['id']}")
        environments[dataset["id"]] = (env, Expert(env))
    if args.check_only:
        print("PASS: code, versions, five evaluation sets, and environment settings verified.")
        return
    mode = "smoke_test" if args.smoke_test else "full_evaluation"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = (args.out or HERE / "results" / f"{mode}_{stamp}").expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "protocol.json", protocol)
    manifest = {"status": "running", "mode": mode,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "experiment_root": str(root), "python_executable": sys.executable,
                "script_sha256": sha256(__file__), "protocol_sha256": sha256(protocol_path),
                "evaluation_type": "post_hoc_scripted_expert_reference",
                "mean_steps_denominator": "all evaluated scenes, including failures and timeouts",
                "uncertainty_intervals": "not computed",
                "collision_not_applicable": "Reacher collision fields are empty/null, not measured zeros",
                **evidence}
    save_json(out / "manifest.json", manifest)
    episode_fields = ["dataset", "task", "mode", "episode_seed", "success",
                      "collision", "timeout", "steps", "final_distance"]
    summaries = []
    try:
        with (out / "expert_episodes.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=episode_fields)
            writer.writeheader()
            for dataset in protocol["datasets"]:
                env, expert = environments[dataset["id"]]
                n = 1 if args.smoke_test else dataset["n_scenes"]
                rows = []
                for index in range(n):
                    row = {"dataset": dataset["id"], "task": dataset["task"], "mode": mode,
                           **rollout_expert(env, expert, dataset["task"], dataset["seed_base"] + index)}
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    if (index + 1) % 10 == 0:
                        print(f"{dataset['id']}: {index + 1}/{n}", flush=True)
                summary = summarize(rows, dataset, mode)
                summaries.append(summary)
                print(json.dumps(summary, ensure_ascii=False), flush=True)
        with (out / "expert_summary.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        save_json(out / "expert_summary.json", summaries)
        manifest.update(status="complete", n_episodes=sum(s["n_scenes"] for s in summaries),
                        finished_utc=datetime.now(timezone.utc).isoformat(),
                        output_sha256={name: sha256(out / name) for name in
                                       ["expert_episodes.csv", "expert_summary.csv", "expert_summary.json"]})
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                        finished_utc=datetime.now(timezone.utc).isoformat())
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        save_json(out / "manifest.json", manifest)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
