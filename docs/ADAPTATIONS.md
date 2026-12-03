# Public release adaptations

This candidate derives from a preserved local archive. `provenance/original_files.json` records original and public checksums separately. `provenance/public_transformations.json` records changed source files without exposing personal filesystem locations. Historical hashes in experiment configurations retain their original meaning; they were not replaced with new release hashes.

Scientific records retain their original numbers, statistical settings and limitations. Configuration changes affect only provenance path strings or path keys. In two CSVs, only the `source` or `source_file` column changes; every other cell remains text-identical. All other CSVs, arrays, environment assets and original figures are byte-identical to the local archive.

The E15 diagnostic runner has a package-relative default project path. Its historical hash in the E15 configuration consequently differs from the public script hash; both are recorded. The E14/E16/E17/E18 code covered by the main statistical verifier remains unchanged and is checked against its original configured hashes.

Historical analysis entry points now resolve inputs from the package and require new external output directories. The legacy compact-figure and core-audit entry points delegate to their tested portable equivalents. Plot cache locations use the operating-system temporary directory. These transformations change paths and execution plumbing, not acquisition rules or statistical computations.

`analysis/reproduce_tables.py` recalculates Tables 1–4 and selected narrative values, and checks Table 5 paired means and archived intervals. `analysis/reproduce_main_statistics.py` recomputes all archived E14/E16/E17/E18 paired-effect rows and verifies summaries, source hashes and reused records. `analysis/plot_figures.py` retains the reviewed plotting expressions and layout. `run_checks.py` also invokes the scalar-excerpt and post hoc sensitivity reconstruction scripts.

The historical supporting-task scripts remain supplementary sources. Their path adaptation does not establish that each independent training or historical replay command has been rerun. In particular, the archived supporting audit's E10 default seed differs from the matched replay in `audit_bootstrap_followup.py`; use the documented seed provenance, not an unqualified claim that every legacy audit passes.

One local authoring-tool entry was removed from the historical dependency snapshot. All remaining version lines are preserved. Use `requirements-analysis.txt` for the validated analysis scope; a fresh environment installation and full training remain untested.
