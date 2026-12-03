# Public candidate validation

The cleaned candidate was copied to a new temporary directory and verified with a working directory outside the source project. All seven stages of `run_checks.py` passed. The original local archive and manuscript remain unchanged.

## Data and provenance preservation

The source ledger contains 198 files: 178 remain byte-identical to the local archive; 20 have documented transformations. Six configurations changed only provenance path strings/keys. Two CSVs changed only their source-path columns; all other cells remain text-identical. Script changes affect default paths, output locations, cache locations or delegation to portable equivalents. One machine-local authoring-tool dependency line was removed. Both original and public hashes are retained, while historical configuration hashes are unchanged.

## Computational verification

| Check | Result |
|---|---|
| Tables and selected narrative values | 106 checks passed. Tables 1–4 recalculated; Table 5 paired means recalculated and intervals checked against saved outputs. |
| Main-cohort statistics and provenance | 125 checks passed, including original code hashes, saved summaries, selection diagnostics and reused records. |
| Main paired-effect bootstrap rows | E14 42, E16 162, E17 162 and E18 162 rows recomputed; maximum absolute discrepancy from archived values below 1e-12. These are result rows, not independent samples. |
| Scalar-excerpt reconstruction | 240 seed-level metric rows and 180 paired differences reproduced. |
| Raw-log same-pool reconstruction | 692 diagnostic checks passed; all six regenerated CSVs matched the archived outputs within 1e-12, including the 8000 selected-state records. |
| Post hoc sensitivity | All seven contrasts reproduced; regeneration from episode-level data also matched the sensitivity table and 43 seed-level difference rows within 1e-12. |
| Figures | All three regenerated PNG files were byte-identical to the original figures. |
| Original local package | All existing package-manifest hashes still matched after public-version preparation. |

The default command reproduces the scalar excerpt; the additional raw-log and episode-level regeneration checks were run separately on the adapted historical entry points. Corresponding records are in `verification/`.

The tested environment was Python 3.12.14, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.11.2, using existing local libraries. A fresh dependency installation, full training and all supporting-task bootstrap scripts were not rerun. The main candidate commands do not require the original machine paths.

## Publication metadata checks

Text was scanned for personal filesystem prefixes, the known private contact addresses, common credential-token prefixes and private-key markers; no matches remained in the checked text files. Six PNG/PDF metadata records were inspected, and ten NPZ archives contained numeric arrays only. The 16 binary checks passed. These targeted checks document their scope and are not a guarantee against every possible form of sensitive information.

Candidate/history vectors and E17 model/training arrays that were not located remain unavailable. Loss checks aggregate saved logs. No missing data, model checkpoint, experiment or statistical result was created during preparation.
