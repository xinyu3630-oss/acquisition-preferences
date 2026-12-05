Post hoc scripted-expert reference evaluation

Five fixed evaluation sets; 450 episodes; no model training or expert tuning.
Results correspond to S1 File, Table I. Each scene is counted once; E16 and E17 share one set. Outcomes are descriptive and have no newly calculated intervals or hypothesis tests.

FILES AND UNITS
results/expert_episodes.csv: dataset, task, run mode, scene seed, success, collision (not applicable to Reacher), timeout, control steps, and final distance in metres.
results/expert_summary.csv and .json: success_rate is a proportion; success_percent is a percentage. mean_episode_steps averages all episodes, including failures and timeouts. Reacher collision entries are empty/null, not measured zeros.
results/manifest.json: execution status, versions, source/input/output hashes, original execution paths, and timestamps.
results/protocol.json and code/protocol.json: the identical fixed evaluation protocol.
verification/record_checks.json: validation of the saved records and independent arithmetic reconstruction of the summaries, not a full experimental rerun.

REPRODUCTION
Requires the original version 1.0.0 experiment tree (src, assets, and results) available through https://doi.org/10.5281/zenodo.24775089, plus Python 3.12.14, NumPy 2.3.5, and MuJoCo 3.13.0. No network access is used by the evaluation script.
From this directory, use a Python interpreter with these versions:
python -B code/evaluate_expert_baselines.py --experiment-root /path/to/experiment --check-only
python -B code/evaluate_expert_baselines.py --experiment-root /path/to/experiment --out /path/to/new_output_directory
The output directory must not already exist. The protocol stays beside the script. Explicit --experiment-root replaces the local automatic path discovery. code/run_evaluation.sh and code/README.txt preserve the original local invocation; their default interpreter path is specific to the authors' machine.

The script checks source hashes, runtime versions, scene IDs and environment settings before running. It resets the environment then expert each episode. It records unsuccessful episodes without filtering or tuning. If interrupted or errored, the manifest is marked failed and partial records must not be used as a complete result. --smoke-test runs one episode per set and must not be used as the full reference evaluation.

PROVENANCE
Results and code are copied byte for byte from the recorded evaluation. Original local paths in execution and verification manifests are provenance, not required reproduction locations. The root manifest_sha256.json covers this supplement's files. The expert evaluation is included in version 1.1.0 (https://doi.org/10.5281/zenodo.24851308), while the fixed version 1.0.0 archive remains unchanged. This submission copy updates documentation only; evaluation code, protocol, records and execution manifests are unchanged. Code uses the project's MIT licence; data and narrative documentation use CC BY 4.0 under the established project licensing.
