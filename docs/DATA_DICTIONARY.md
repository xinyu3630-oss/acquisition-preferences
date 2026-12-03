# Data organization and interpretation

`provenance/csv_schemas.json` records the exact columns of every included CSV. Files retain their original names and experimental cohort directories.

| File or field | Interpretation |
|---|---|
| `config.json` | Recorded seeds, budgets, training settings and, where saved, software versions and source hashes. |
| `episodes.csv` | One evaluation scene for a method, training seed and budget; duration cohorts also have `epochs`. `success` is a binary outcome. |
| `rows.csv` | Per-training-seed evaluation aggregates and budget audit records. The training seed field is commonly `seed`. |
| `selection_log.csv` | Selected-state records. `checkpoint` identifies the label checkpoint; several selected states can share a checkpoint. |
| `round_audit.csv` | Acquisition-round accounting, candidate-pool and retention diagnostics. |
| `summary.csv` | Means and sample standard deviations across training seeds, not confidence intervals. |
| `paired_analysis.csv`, `paired_effects.csv` | Saved paired estimates and bootstrap intervals; comparisons use the recorded reference/comparison direction. |
| `primary_comparisons.csv` | The two E18 main comparisons at budget 2000, with pointwise and two-comparison family intervals. |
| `learning_curves.csv` | Logged training and validation ensemble MSE by within-fit epoch; distinguish `epoch` from the total `epochs_per_fit`. |
| `first_round_selected_records.csv` | Derived first-round scalar excerpt. Round numbering is 1 in both the original logs and this excerpt. |
| `*_paired_matrix.npz` | Matrices used by the seven archived post hoc sensitivity comparisons. |

Success fractions are multiplied by 100 for percentages and percentage-point differences. Reacher `final_distance` is measured at termination, including early successful termination. Selection summaries first average within training seed, then across seeds. Novelty depends on the method-specific standardized space.

Table 5 reverses the E6 stored History-minus-Coverage contrast: both the mean sign and interval endpoint order change. The five-seed PointMass filtering cohort overlaps the ten-seed baseline cohort. E17 reuses the E16 120-epoch development results; these records are not additional independent samples.

`experiment/results/...e15.../validation_seed*.npz` contains the frozen validation banks used in the loss diagnostic. It is not the E17 acquired training dataset. Full candidate-state and history vectors and E17 model/training-array archives were not located; the included scalar logs support the stated descriptive diagnostics.
