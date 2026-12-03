"""Development-only E17: 240-epoch closed loop and fixed-bank loss diagnostics.

Read E16 120-epoch results and E15 validation banks without modifying them.
No early stopping, test-based tuning, or validation labels in training.
"""
from pathlib import Path
from dataclasses import replace, asdict
import argparse
import hashlib
import json
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import torch
from run_e14 import load_base, Selector, METHODS, source_hashes, write_json
from run_e16_closed_loop_epochs import analyze, NAMES
from analyze_e14 import validate


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Tracer:
    def __init__(self, bank, method):
        self.vx = torch.as_tensor(bank["obs"], dtype=torch.float32)
        self.vy = torch.as_tensor(bank["act"], dtype=torch.float32)
        self.method, self.records, self.fit_index = method, [], 0

    def __call__(self, data, cfg, seed):
        from navlab.model import MLPPolicy, EnsemblePolicy
        x = torch.as_tensor(data.obs, dtype=torch.float32)
        y = torch.as_tensor(data.act, dtype=torch.float32)
        models, opts, rngs = [], [], []
        for i in range(cfg.ensemble_size):
            ms = seed * 100 + i
            torch.manual_seed(ms)
            np.random.seed(ms)
            model = MLPPolicy(x.shape[1], y.shape[1], hidden=256, v_max=1.)
            models.append(model)
            opts.append(torch.optim.Adam(model.parameters(), lr=.001))
            rngs.append(np.random.default_rng(ms))
        train_seconds = diagnostic_seconds = 0.
        for epoch in range(1, cfg.epochs + 1):
            start = time.perf_counter()
            for model, opt, rng in zip(models, opts, rngs):
                model.train()
                perm = rng.permutation(len(data))
                for j in range(0, len(data), 256):
                    ids = torch.as_tensor(perm[j:j+256], dtype=torch.long)
                    loss = torch.nn.functional.mse_loss(model(x[ids]), y[ids])
                    opt.zero_grad(); loss.backward(); opt.step()
                model.eval()
            train_seconds += time.perf_counter() - start
            if epoch == 1 or epoch % 20 == 0 or epoch == cfg.epochs:
                start = time.perf_counter()
                with torch.no_grad():
                    pred = torch.stack([m(x) for m in models])
                    vp = torch.stack([m(self.vx) for m in models])
                    values = dict(train_ensemble_mse=float(((pred.mean(0)-y)**2).mean()),
                        validation_ensemble_mse=float(((vp.mean(0)-self.vy)**2).mean()),
                        train_member_mse=float(((pred-y)**2).mean()),
                        validation_member_mse=float(((vp-self.vy)**2).mean()))
                diagnostic_seconds += time.perf_counter() - start
                self.records.append(dict(method=self.method, training_seed=seed,
                    fit_index=self.fit_index, labels_used=len(data), epoch=epoch,
                    epochs_per_fit=cfg.epochs, training_seconds_cumulative=train_seconds,
                    diagnostic_seconds_cumulative=diagnostic_seconds, **values))
        self.fit_index += 1
        return EnsemblePolicy(models)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--e16", type=Path)
    p.add_argument("--validation-dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    args = p.parse_args()
    root, out = args.project_root.resolve(), args.out.resolve()
    src = (args.e16 or root / "results/e16_reacher_closed_loop_epochs_dev_20261124").resolve()
    banks = (args.validation_dir or root / "results/e15_reacher_baseline_diagnostics_20261124").resolve()
    base = load_base(root)
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old = json.loads((src / "config.json").read_text())
    assert (src / "complete.json").exists(), "E16 incomplete"
    assert old["stage"] == ("smoke" if args.smoke else "development_only")
    low, high = (2, 3) if args.smoke else (120, 240)
    assert low in old["epochs"]
    cfg = base.TransferConfig(**{k: old[k] for k in asdict(base.TransferConfig()) if k != "epochs"}, epochs=high)
    hashes = source_hashes(root)
    assert all(old["source_hashes"].get(k) == v for k,v in hashes.items()), "E16 training/selector source changed"
    for name in ("run_e17_epochs240.py", "run_e16_closed_loop_epochs.py", "analyze_e14.py"):
        hashes[name] = sha(Path(__file__).with_name(name))
    assert hashes["run_e16_closed_loop_epochs.py"] == old["source_hashes"]["run_e16_closed_loop_epochs.py"]
    import platform, mujoco
    versions = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    torch=torch.__version__, mujoco=mujoco.__version__)
    assert versions == old["versions"], "Runtime differs from E16"
    prior = src / f"epochs{low}"
    validate(dict(old, epochs=low), *(pd.read_csv(prior / f"{n}.csv") for n in NAMES))
    bank_paths = {s: banks / f"validation_seed{s}.npz" for s in cfg.seeds}
    for path in bank_paths.values():
        assert path.exists(), f"Missing frozen E15 validation bank: {path}"
        with np.load(path) as b:
            assert len(b["obs"]) == len(b["act"]) > 0
            assert np.isfinite(b["obs"]).all() and np.isfinite(b["act"]).all()
            assert not set(b["trajectory_seed"]).intersection(range(cfg.eval_seed_base,cfg.eval_seed_base+cfg.eval_episodes))
    config = dict(old, **{"epochs": [low,high], "experiment":"E17_closed_loop_240_v1",
        "source_hashes": hashes, "e16_source":str(src), "validation_source":str(banks),
        "validation_hashes":{str(s):sha(path) for s,path in bank_paths.items()},
        "e16_input_hashes":{n:sha(prior / f"{n}.csv") for n in NAMES},
        "validation_labels":{str(s):len(np.load(path)["obs"]) for s,path in bank_paths.items()},
        "validation_semantics":"reused E15 frozen initial-policy bank; extra expert labels excluded from training; state-weighted MSE, not success rate",
        "loss_scope":"240-epoch closed-loop acquired datasets; inner 60/120 checkpoints are NOT closed-loop E16 policies",
        "training":"from scratch at every fit; no early stopping; fixed 240 epochs"})
    print(json.dumps(dict(seeds=cfg.seeds,epochs=high,jobs=len(cfg.seeds)*len(METHODS),
                          validation_labels=config["validation_labels"]),indent=2),flush=True)
    if args.preflight_only:
        print("PREFLIGHT PASSED; no training performed")
        return
    if out.exists():
        assert args.resume, "Output exists; use --resume"
        assert json.loads((out/"config.json").read_text()) == config, "Resume configuration changed"
    else:
        out.mkdir(parents=True); write_json(out/"config.json", config)
    # Copy only the existing raw lower-duration tables; never modify E16.
    (out/f"epochs{low}").mkdir(exist_ok=True)
    for name in NAMES:
        shutil.copyfile(prior/f"{name}.csv", out/f"epochs{low}"/f"{name}.csv")
    folder=out/f"epochs{high}"; jobs=folder/"jobs"; jobs.mkdir(parents=True,exist_ok=True)
    original_train = base.train_ensemble
    targets=[]
    for seed in cfg.seeds:
        with np.load(bank_paths[seed]) as b:
            bank={k:b[k].copy() for k in b.files}
        # Check instrumentation against unmodified training on initial data.
        env=base.ReacherEnv()
        initial=base.collect_expert_demos(env,cfg.initial_demos,seed=seed)
        assert len(initial)==old["initial_counts"][str(seed)]
        check=replace(cfg,epochs=2)
        ref=original_train(initial,check,seed)
        traced=Tracer(bank,"parity")(initial,check,seed)
        ref_pred=ref.predict_with_uncertainty(bank["obs"])
        new_pred=traced.predict_with_uncertainty(bank["obs"])
        assert all(np.array_equal(a,b) for a,b in zip(ref_pred,new_pred)), "Training parity failed"
        for method in METHODS:
            target=jobs/f"{method}_seed{seed}"; targets.append(target)
            if (target/"complete.json").exists():
                saved=json.loads((target/"complete.json").read_text())
                assert all(sha(target/f"{n}.csv")==v for n,v in saved["sha256"].items())
                print("SKIP",target.name,flush=True); continue
            print("START",target.name,flush=True); started=time.perf_counter()
            tracer=Tracer(bank,method); selector=Selector(base,seed)
            base.train_ensemble=tracer; base.select_for_method=selector
            rows,selection,episodes=base.run_method(method,seed,cfg,env,
                list(range(cfg.eval_seed_base,cfg.eval_seed_base+cfg.eval_episodes)))
            rows=pd.DataFrame(rows); rows["labels_used"]=rows.actual_queries
            rows["oracle_cache_calls_cumulative"]=[len(initial)+sum(r["pool_size"] for r in selector.round_rows
                if r["round"]<=n) for n in rows["rounds"]]
            selected=pd.DataFrame(selection).merge(pd.DataFrame(selector.detail_rows),
                on=["round","selection_order"],validate="one_to_one")
            frames=dict(zip(NAMES,(rows,pd.DataFrame(episodes),selected,pd.DataFrame(selector.round_rows))))
            frames["learning_curves"]=pd.DataFrame(tracer.records)
            assert tracer.fit_index==int(rows["rounds"].max())+1
            temp=Path(tempfile.mkdtemp(prefix=".incomplete_",dir=jobs))
            for name,frame in frames.items(): frame.to_csv(temp/f"{name}.csv",index=False)
            write_json(temp/"complete.json",dict(seconds=time.perf_counter()-started,
                sha256={n:sha(temp/f"{n}.csv") for n in frames}))
            temp.rename(target)
    for name in (*NAMES,"learning_curves"):
        pd.concat([pd.read_csv(t/f"{name}.csv") for t in targets],ignore_index=True).to_csv(folder/f"{name}.csv",index=False)
    curves=pd.read_csv(folder/"learning_curves.csv")
    assert np.isfinite(curves.select_dtypes("number")).all().all()
    analyze(out,{low:dict(config,epochs=low),high:dict(config,epochs=high)},(low,high),config["n_boot"])
    curves.to_csv(out/"learning_curves.csv",index=False)
    final=curves[curves.epoch==high].groupby(["method","training_seed"])[
        ["training_seconds_cumulative","diagnostic_seconds_cumulative"]].sum().reset_index()
    final.to_csv(out/"training_time_by_seed.csv",index=False)
    write_json(out/"complete.json",dict(validation="passed",completed_jobs=len(targets),
        stage=config["stage"],training_parity="exact prediction and uncertainty match at 2 epochs for each seed"))
    print("DONE",out,flush=True)


if __name__ == "__main__":
    main()
