# Revised supporting materials (v1.1.1)

S1_File.docx contains the complete results and statistical details, including Table I with the post hoc scripted-expert evaluation. S2_File.zip is the matching numerical supplement; S2/ is its byte-identical extracted content for browsing. The final minor-revision submission files were copied on 5 December 2026. S1 adds archived cached-action means and duration-effect contrasts and clarifies source provenance. S2 changes documentation and its manifest only; all numerical records and analysis code remain unchanged. The manuscript is an unpublished draft; this code-and-data release does not imply publication or acceptance.

## Expert reference evaluation

The unchanged scripted experts were evaluated after the original results were known on five fixed sets: Reacher E14 (100 scenes), the shared Reacher E16–E17 set (100), Reacher E18 (100), PointNav (50), and PointMass (100). Each of the 450 scenes was evaluated once. All episodes succeeded. Mean episode lengths were 19.52, 20.65, 21.20, 63.40 and 31.06 control steps, respectively, using all episodes as the denominator. The shared E16–E17 set is counted once. No training or tuning was performed. These are descriptive results without new confidence intervals or hypothesis tests. They do not measure expert label quality on all learner-visited states or establish a universal performance ceiling.

Records, protocol, evaluation code and saved-record verification are in S2/expert_evaluation/. The script is preserved as executed. Its automatic local-path discovery is specific to the authors' machine; use the explicit experiment-root option below. Original execution paths in manifests are provenance, not required locations. Verification independently recalculated summaries and checked the records; it did not independently rerun the full evaluation.

Using Python 3.12.14, NumPy 2.3.5 and MuJoCo 3.13.0, from the repository root:

```bash
python -B supplementary/S2/expert_evaluation/code/evaluate_expert_baselines.py --experiment-root experiment --check-only
python -B supplementary/S2/expert_evaluation/code/evaluate_expert_baselines.py --experiment-root experiment --out /path/to/new-expert-output
```

The output directory must not already exist. The original experiment tree is unchanged from v1.0.0. Runtime and source checks are enforced by the evaluation script.

## Revised numerical supplement

S2 also contains the revision's post hoc budget contrasts, paired matrices, deduplicated development summaries, loss checkpoints, and archived comparison tables. Its README documents units, analysis families and inference boundaries. To reproduce the budget analysis using Python and NumPy:

```bash
python supplementary/S2/reproduce_budget_analysis.py --out /path/to/new-budget-results.csv
```

Existing outputs are refused. Original estimates and intervals remain unchanged. The fixed v1.0.0 archive excludes the expanded supplement. Version 1.1.0 introduced it; v1.1.1 carries the reporting clarifications described above. The reference to a submission copy in S2 identifies this documentation revision relative to v1.1.0.

## Five-figure sequence

figures/ and figure_captions.txt use the revised manuscript's numbering. Fig 1 shows selected-to-pool speed and distance ratios; Fig 4 shows success across training durations. Their source-value CSV files are included. Fig 2, Fig 3 and Fig 5 retain the pixels of the three earlier figures (formerly Fig 1, Fig 2 and Fig 3). The historical figures and numbering under paper_analysis/ remain unchanged. Descriptive figure summaries do not replace paired effect intervals.

## Licensing

Code, including code inside S2_File.zip, uses MIT. Data, figures and documentation use CC BY 4.0. S2_File.zip is a mixed-license container, not an alternative license choice. See the root LICENSE files and provenance/license_scope.json. No third-party papers, review correspondence, private backups or authentication material are included.
