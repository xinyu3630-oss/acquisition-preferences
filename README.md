# Acquisition preferences reproducibility materials

This public release collects the experimental records, method code, analysis scripts and figures supporting the acquisition-preference study. It supports reanalysis of saved records. Full training has not been rerun as part of packaging.

## Directory guide

| Directory | Contents |
|---|---|
| `experiment/results/` | Formal cohort records, saved summaries, configurations and E15 validation banks. |
| `experiment/src/`, `experiment/scripts/`, `experiment/assets/` | Environment, policy, acquisition and supporting-experiment code; path-only adaptations are recorded. |
| `paper_analysis/e14_extension/` | Controlled Reacher runners and analysis code; historical hashes are retained. |
| `paper_analysis/outputs/` | Supplementary analyses, audit records and unchanged Fig 1–3 PNG/PDF files. |
| `analysis/` | New portable entry points for saved-record verification and figure generation. |
| `provenance/` | Original and public-file checksums, transformation records, table references, relative source mappings and CSV schemas. |
| `docs/` | Result map, data interpretation and adaptation notes. |
| `supplementary/` | Revised S1/S2, 450 expert episodes and evaluation code, revision analyses, and the current five-figure sequence. |

## Reproduce the saved-record checks

Use Python 3.12 with the analysis dependencies in `requirements-analysis.txt`. Install these in a separate environment, then run from any working directory:

```bash
python -m pip install -r /path/to/acquisition-preferences-public/requirements-analysis.txt
python /path/to/acquisition-preferences-public/run_checks.py --out /path/to/new-recomputed-directory
```

The output directory must be new and outside the package. Add `--skip-figures` for a numerical-only run. The analysis requires NumPy and pandas; plots additionally require Matplotlib. Training dependencies are separate and documented by the original experiment requirements and configuration versions. A fresh dependency installation was not tested during packaging.

The command checks copied-file integrity, recalculates Tables 1–4 and selected narrative values, checks Table 5 paired means and saved intervals, recomputes all archived paired-effect rows for E14/E16/E17/E18, reproduces first-round scalar summaries and seven post hoc sensitivity contrasts, and redraws Fig 1–3. Supporting-task bootstrap intervals in Table 5 are checked against archived outputs, not resampled by this entry point. Logs and a machine-readable validation report are written to the new directory.

Original figures are under `paper_analysis/outputs/six_page_layout_20261126/internal/figures/`: `performance` is Fig 1, `effects` is Fig 2 and `primary` is Fig 3. Regenerated images are separate; file-byte identity can depend on the plotting environment.

## Additional checked reconstruction entry points

The default command uses the supplied scalar excerpt and paired matrices. The following commands were also checked from the relocated package; each output path must be new and outside the package:

```bash
python /path/to/acquisition-preferences-public/paper_analysis/outputs/same_pool_diagnostic_20261126/analyze_same_pool.py --out /path/to/new-same-pool-output
python /path/to/acquisition-preferences-public/paper_analysis/outputs/key_analysis_20261126/internal/analyze_existing.py --out /path/to/new-sensitivity-output
```

They reconstruct the diagnostic summaries from included logs and the sensitivity results from included episode records. Full candidate/history vectors are not reconstructed.

## Scope and reuse

E14 has ten training seeds at 60 epochs. E16/E17 share three development seeds and include reused 120-epoch records. E18 has five new training seeds at 120 and 240 epochs, with new evaluation scenes. The E18 main confidence intervals cross zero; packaging introduces no new efficacy claim. See [the data dictionary](docs/DATA_DICTIONARY.md) and [result map](docs/RESULT_MAP.md) for exact selection and inference boundaries.

Top-level merged records are the primary analysis inputs. Per-job duplicates are omitted. E16's `epochs120` records are retained because the original E17 runner reads them; do not count them again. E15 is included only for the frozen validation banks and their configuration.

Full candidate/history vectors and E17 acquired arrays/checkpoints were not located. The loss values can be recalculated from saved logs; recomputing model predictions requires additional training or archived model inputs. Early supporting experiments have less complete source-version provenance than E14–E18.

Historical machine paths have been replaced with package-relative references, and one machine-local authoring-tool dependency has been removed. Scientific data and statistical settings are preserved. `provenance/public_transformations.json` records each changed source file and both hashes. Historical hashes inside configurations still identify the original versions. Training runners may require explicit project/input/output arguments and have not been validated by a new full training run.

## Licenses and attribution

Copyright holder / licensor: **Xinyu Wang**.

| Material | License |
|---|---|
| Project-owned Python code, simulation model source and software dependency specifications | [MIT](LICENSE-CODE) |
| Project-owned experimental records, data arrays, configuration/provenance records, figures and narrative documentation | [CC BY 4.0](LICENSE-DATA) |

The exact file assignment is in `provenance/license_scope.json`. Both licenses allow commercial reuse and modification under their respective terms. Existing third-party notices and external dependency licenses remain applicable. This repository does not relicense NumPy, pandas, Matplotlib, PyTorch, MuJoCo or other dependencies.

When sharing CC BY material, credit Xinyu Wang, link to the license, provide the source location and indicate modifications as required by the license. For code reuse, retain the copyright and MIT license notices. Please also cite the associated publication when available; this academic request does not add a license restriction. No publication DOI is assigned in this package.

## v1.1.0 additions

The revised supporting files and current five-figure sequence are in [supplementary/](supplementary/README.md). S2 includes the new post hoc budget analyses and the fixed-scene expert evaluation: 450 episodes across five sets, evaluated once per scene with no training or tuning. All five sets had 100% observed expert success. These descriptive reference measurements do not alter the original learned-policy estimates, confidence intervals or inference boundaries. The original default run_checks.py continues to validate the v1.0.0 analyses; supplementary/README.md gives the additional entry points.

## v1.1.1 reporting clarifications

S1 now includes archived cached-expert-action means for E14 and E18, three exploratory E18 training-duration effect contrasts with pointwise 95% intervals, and supporting-task source-provenance limits. S2 clarifies version documentation and updates its manifest; its numerical records and code are unchanged. No additional training or expert evaluation was performed. Original estimates, interval endpoints and all five figures are unchanged.

## Release status

Current release: [v1.1.1](https://github.com/xinyu3630-oss/acquisition-preferences/releases/tag/v1.1.1). Archived at [10.5281/zenodo.24858561](https://doi.org/10.5281/zenodo.24858561). The preceding v1.1.0 archive remains available at [10.5281/zenodo.24851308](https://doi.org/10.5281/zenodo.24851308); that DOI identifies the preceding supporting files. Citation metadata are in `CITATION.cff`; Zenodo metadata are in `.zenodo.json`. The Zenodo license category summarizes the separate licenses described above.

Repository: [https://github.com/xinyu3630-oss/acquisition-preferences](https://github.com/xinyu3630-oss/acquisition-preferences).

Code is licensed under MIT; data, figures and narrative documentation under CC BY 4.0, as specified above. The fixed v1.0.0 archive is available at [doi:10.5281/zenodo.24775089](https://doi.org/10.5281/zenodo.24775089). This DOI identifies v1.0.0 only; the supplementary files were introduced in v1.1.0 and clarified in v1.1.1. The documented missing-array/model boundaries still apply. Submission declarations remain separate.

Codex assisted with packaging, analysis entry points and documentation. Numerical outputs retain their source provenance and validation records. The manuscript's author-confirmed AI assistance statement remains separate.
