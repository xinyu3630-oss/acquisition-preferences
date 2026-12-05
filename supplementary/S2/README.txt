S2 File: Numerical records and reproducible post hoc analysis
Updated supplement, 5 December 2026

Companion to S1 File and the revised manuscript. No new policy training was performed. A separate post hoc evaluation of the unchanged scripted experts on five fixed scene sets has been added; it comprises 450 episodes. The original release remains at https://doi.org/10.5281/zenodo.24775089 (version 1.0.0). The expanded supplement, including the expert evaluation, was archived in version 1.1.0 (https://doi.org/10.5281/zenodo.24851308); it is absent from the fixed version 1.0.0 archive. This submission copy clarifies the two README files and updates manifest_sha256.json. All other files remain byte-identical to the version 1.1.0 supplement.

ARCHIVED RECORDS
archived_file_mapping.json maps byte-identical CSV copies to their paths in the original release. Original estimates, interval endpoints, analysis roles and units are retained. Success means and differences in these archived CSVs are proportions unless their original column explicitly specifies otherwise; multiply proportions by 100 for percentages or percentage points. Final distances are in metres. Consult S1 for analysis families and sign conventions.
E16 and E17 reuse identical 120-epoch development results. development_summary_deduplicated.csv counts these only once; original E16/E17 tables are also retained for provenance. Cohorts must not be pooled as independent replications. PointNav retains its original within-seed scene bootstrap, which differs from the crossed resampling in MuJoCo.

REVISION ANALYSES
budget_effect_changes.csv contains six post hoc contrasts: (SpeedCap minus RandomFilter at lower budget) minus the same effect at higher budget. All effect and interval columns ending in _pp are percentage points. The six-comparison Bonferroni family is separate from the original analysis families. All adjusted intervals include zero under the manuscript's 1e-12 numerical convention.
The three *_SC_RF_paired_matrices.npz files contain success-outcome differences in proportions, with axes budget, training seed, and evaluation scene. Each file also stores budgets, training_seeds and scene_seeds. These arrays are derived from original paired episode records identified in input_sha256.json.
SC_RF_seed_success_differences.csv reports seed-level success differences in percentage points. episode_recomputed_summary.csv reports means and sample SDs in original units (success proportions; distance metres).
E17_loss_checkpoints_per_seed.csv contains archived records for all six methods, three seeds, and checkpoints 120/240 within 240-epoch fits at 2,000 labels. E17_loss_checkpoint_summary.csv contains descriptive means and sample SDs. These checkpoints are not the separate 120-epoch closed-loop runs. No new loss hypothesis tests were introduced.

REPRODUCE NEW BUDGET ANALYSIS
Requires Python 3 and NumPy. Tested using the bundled runtime; the original experimental software versions are documented in S1.
Extract this ZIP, keep the script and companion files together, and run:
python reproduce_budget_analysis.py --out budget_recomputed.csv
Choose a new output filename. The script refuses to overwrite an existing file. It requires no training, network, or other local paths. The independent replay matched all stored budget results.
budget_analysis_spec.json records the analysis fixed before computing these new intervals, after previous study results were already known. This is post hoc specification, not preregistration.

VERIFICATION AND PROVENANCE
input_sha256.json identifies original input files relative to the release root. verification/ includes the archived-analysis replay checks and revision-analysis checks. These are computational checks, not statistical tests or evidence of new training.
manifest_sha256.json records hashes of the other files in this supplement. Manuscript figures and original statistical results were preserved.
The original release's ownership and file-level licences continue to apply to copied materials.

EXPERT REFERENCE EVALUATION
expert_evaluation/ contains the five-set fixed protocol, evaluation code, 450 episode records, per-set summaries, execution manifest, and record-verification report. See expert_evaluation/README.txt for reproduction and units. These new measurements are separate from the archived learned-policy experiments and do not alter their original estimates or intervals.

REPORTING CLARIFICATIONS
S1 Tables A and D report oracle_cache_calls_mean from E14A_summary.csv and E18_summary.csv: mean cumulative initial demonstration actions plus all candidate-pool actions through each budget. These counts are not total study-wide expert access or human annotation cost. Table E also displays the existing success interaction rows from E18_paired_effects.csv, defined as (SpeedCap minus RandomFilter at 240 epochs) minus the corresponding effect at 120 epochs. Their intervals are pointwise 95%, exploratory and unadjusted for multiplicity. No new estimates or intervals were calculated.
