# Supplementary File S1 · Detection retention and conveyor-belt imaging

This is the statistical and design analysis for the regular Article by Wang, Gordin and Varnavskiy. It starts from frozen detector outcomes. No images, detector weights, detector training or external downloads are needed for these analyses. The data tables use numerical annotation IDs. The initial detector experiment and the full image collection are outside this supplement.

## Reproduction

Unpack into a clean location, make a working copy and use Python 3.10 with the packages in requirements.txt. The recorded environment is results/versions.json. With the original project environment already active, run these commands from the unpacked directory.

- `python run.py` reproduces the statistics and figures using the supplied scene draws and paired GEE fits. It recomputes the nested fits from inputs/fit.csv.
- `python run.py --refit` also regenerates the 2000 paired annotation-cluster fits and replays the archived scene-copy fits. Allow time for 4000 GEE fits. Platform-specific differences are possible near nonconvergence. Keep the supplied reference copy for comparison.
- Run without Python's optimization flag. Assertions check the partition, archive agreement, optimization and error tolerances. The scripts write into results, figures and qa in that copy.

## Inputs

The source export is dataset-all v1, zdzdzdfive workspace, Roboflow Universe, exported 16 April 2025. Source record https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq/dataset/1 . The export credits “Provided by a Roboflow user” without naming an individual. The workspace identifies the source location. Export metadata lists Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/). Derived tables add grouping, visual class interpretation, controlled transformations, matched binary outcomes, predictions and anonymous annotation identifiers.

- partition.csv describes the fixed detector split. grid.csv contains 448 annotations by 28 conditions. condition_results.csv gives the original aggregate scores. id indexes an annotation. group indexes a scene group. y is the matched binary detection outcome. clean_detected marks success at the reference condition. q denotes effective pixels along motion. rho is blur_px/q. A row at zero additional blur is not necessarily an optically sharp observation.
- fit.csv contains 129 reference-detected primary annotations by 27 non-reference conditions. pred_M_geo and pred_M_min are archived grouped predictions for the two alternate scales. pred_M_parallel is a replay check, never a training feature. gee_primary_coefficients.csv and final_optima_SUPPORT_FIXED.csv are archived numerical benchmarks. Their labels describe marginal limits, not joint support.
- bootstrap_coefficients.csv contains the historical scene-copy series only. Every retained coefficient vector is finite. See replay.csv for solver status. The companion target_cluster_draws.csv records the same ordered draws, seed 42, with new cluster IDs for each target in each scene copy. The two unsuccessful fits remain in this file. Missing values mean undefined or inapplicable, not zero.

## Series and conventions

The primary series T (target in the tables) uses a working cluster per annotation within each scene copy. It retains the 1998 converged paired fits. The S comparison (archive) uses whole scene copies and keeps 2000 finite fits, including 20 limited by iteration count. Each pair uses the same scene draw. The converged-only S check is also included. Endpoint counts and the conditional speed percentiles in Table 6 refer to policy original. A design in margin.csv satisfies the nominal model and at least the required number of fitted scenarios. Where several settings achieve the same speed, the solver takes the smallest feasible log sampling extent, hence the widest field of view. The reported speeds use illustrative inputs.

To draw only Figure 1, run python code/framework.py from the extracted folder. The other figures use code/figures.py. The source distribution preserves all original table filenames to permit direct checksum comparisons. The workflow figure summarizes the procedures. The five quantitative figures use the saved data.

## Output guide

| Manuscript item | Source and interpretation |
|---|---|
| Figure 1 | code/framework.py exports the workflow as editable SVG, PDF and 600 dpi PNG. The layout is stored in qa/master_layout_manifest.json. |
| Table 1, Figure 2 | partition.csv, recall.csv, retention_grid.csv. Block annotations contribute only to all-class summaries. The 100% reference cell is deterministic. |
| Tables 2–3, Figure 3 | main_gee.csv, fit_audit.csv, inner_predictions.csv, outer_predictions.csv, calibrators.csv, metrics.csv, calibration_bins.csv and thresholds.csv. The group field is the original numeric identifier. Inner logits exclude both validation groups. AUC is unavailable for group 09. |
| Table 4, Figure 4 | switch_checks.csv, nominal.csv and figure3_curves.csv (historical filename for final Figure 4). Free omits the blur cap, original retains overlap and the cap, full adds complete visibility. Crossings before clipping can lie outside the data domain. Speed is m/s, Fmm is mm, rho is dimensionless. |
| Table 5, Figure 5 | joint.csv, group_range.csv, neighbourhoods.csv and margin_support.csv. trim means restriction to 8.775–622 pixels. Levels bracketing a design are counted separately. The same target may occur in multiple cells. |
| Table 6, Figure 6 | coefficients_summary.csv, all_designs.csv, design_summary.csv, active_counts.csv and composition.csv. The draw field is the original zero-based iteration, with gaps for failed paired fits. Empty domains remain explicit. Lower and upper refer to sampling. The estimates are sensitivity summaries. |
| Common setting and checks | fixed.csv evaluates the unchanged nominal point. margin.csv optimizes one point subject to the nominal bound and a minimum scenario count. fraction=0 is nominal. grid_verification.csv checks a separate search on 12,001 sampling points. Negative grid budgets imply infeasibility. converged_archive files repeat the analysis without 20 iteration-limited fits. verification.json summarizes numerical checks. |

The fitted records represent six scene groups. Scenario shares are not confidence levels or measured probabilities of device success. The length, exposure, frame rate and required overlap in code/design.py are illustrative. Do not set equipment speeds from these calculations alone.

## Software notes

The plotting code exports RGB PNG at 600 dpi, vector PDF and editable-text SVG. The code and analysis used OpenAI Codex (GPT-6) assistance. The figure-preparation workflow drew on Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A.M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. https://doi.org/10.48550/arXiv.2609.00065 . The plotted values are computed directly from the supplied tables and equations.
