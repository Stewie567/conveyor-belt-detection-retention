# Detection retention in conveyor-belt inspection

Research materials for *Modelling Detection Retention under Motion Blur for Speed and Field-of-View Optimization in Conveyor-Belt Inspection* by Jianfei Wang, Sergey A. Gordin and Kirill A. Varnavskiy.

[Submission release v1.0.0](https://github.com/Stewie567/conveyor-belt-detection-retention/releases/tag/v1.0.0) · [Dataset and attribution](data/ATTRIBUTION.md) · [Analysis file guide](analysis/SUPPLEMENT.md) · [Asset checksums](ASSETS.sha256)

## Research question

How do sampling, exposure displacement and frame coverage constrain belt speed for an existing detector? The response is the probability that an annotation detected in the reference image remains detected after a controlled transformation. Absolute recall uses a different denominator.

A fixed YOLO11n detector was evaluated under four sampling factors and seven blur lengths. A logistic generalized estimating equation (GEE) model connects retention to target sampling and displacement relative to target length. The design code compares a bounded Lambert W solution with numerical checks and searches for one speed and field of view across scene-resampled fits.

The examples are conditional on the camera inputs in the paper. In the held-out data, all 1932 predictions at or above 0.90 came from one scene group and 1439 detections were retained. An empirical share of fitted scenarios is not a confidence level or a measured equipment success probability. Do not use the illustrative speeds for equipment acceptance.

## Choose a reproduction path

| Goal | Entry point | Downloads |
|---|---|---|
| Check the frozen study without running models | `python tools/verify.py` | Tagged source only. Python standard library |
| Reproduce the paper statistics, optimization, checks and figures | `python tools/reproduce.py` | Tagged source and analysis environment |
| Replay the comparator forecasts and both sets of 2000 scene fits | `python tools/reproduce.py --refit --out work/full` | Same environment. No detector training |
| Repeat the image-level experiment | Follow the fixed-detector procedure below | Dataset, frozen checkpoint and detector environment |

Use a fresh checkout. Run commands from the repository root. Commands use Python 3.10 and a POSIX shell unless indicated. The study used 64-bit CPython 3.10.20 on Windows. Do not use Python's optimization flag because the analysis uses assertions.

```sh
git clone --branch v1.0.0 --depth 1 https://github.com/Stewie567/conveyor-belt-detection-retention.git
cd conveyor-belt-detection-retention
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python tools/verify.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and use `$env:PYTHONUTF8 = "1"` for UTF-8 console output. The verification command reads the release manifest, partition assignments, annotated outcomes, model population and paired draw IDs. It performs no training, inference, statistical fitting or plotting.

## Reproduce the analysis from recorded detections

```sh
python -m pip install -r analysis/requirements.txt
python -m pip check
python tools/reproduce.py
```

The wrapper copies the frozen analysis into a new directory under `work/`. Existing output directories are rejected. Supply a fresh path with `--out` for another run. Do not run `analysis/run.py` directly in the archival tree because it writes results next to its inputs.

1. `analysis/inputs/grid.csv` contains all 448 test annotations across 28 conditions. `tools/verify.py` joins it to `experiment/records/instance_results.csv` using the sorted image and annotation identifier. Sampling is scaled reference box height. Relative displacement is added blur divided by this sampling extent.
2. `analysis/inputs/fit.csv` retains the 129 reference matches in the three primary classes and excludes the reference condition. This yields 3483 repeated records from six scene groups. Grouped predictions for the alternate size definitions are archived. The primary regression clusters repeated measurements by annotation.
3. `calibrate.py` fits the primary GEE and nested, training-only recalibrations. The default run uses the archived paired coefficient records for scenario analysis. The optional command below first checks three grouped forecasts from `experiment/records/primary_fit_data.csv`, then replays the paired draws with seed 42. Each version of the GEE uses the original cluster definition. Failed and iteration-limited fits are retained in the audit records.
4. `design.py`, `support.py`, `check.py` and `convergence.py` compute the nominal, complete-view and common designs, count neighbouring observations and check feasibility and numerical errors. The program retains frozen coefficient and optimum tables as benchmarks.
5. `figures.py` produces Figures 2–6. `framework.py` produces Figure 1. The files in `work/analysis/figures/` are PNG, PDF and editable-text SVG. Arial is used for the diagram when available. Font substitution or different backends may change rendered file bytes.

```sh
python tools/reproduce.py --refit --out work/full
```

The two runs are alternatives. Compare new tables under the chosen output directory with [the 31 archived results](analysis/results/) and [the numerical check record](analysis/results/verification.json). The recorded environment is in [versions.json](analysis/results/versions.json). Floating-point and convergence differences can occur across numerical libraries. Inspect warnings before comparing summaries. The default rerun uses stored resampling results. Only the full run re-estimates the paired fits.

| Check | Expected reference value |
|---|---|
| Reference recall, all classes | 280/448 |
| Retention after the strongest degradation | 39/129 |
| Main GEE coefficients in intercept, log sampling, displacement order | 0.4678, 0.2819, −5.2470 |
| Speed at 80% retention, blur capped at 12 pixels | 0.5762 m/s |
| Speed at 90% retention, before and after the complete-view requirement | 0.1041 and 0.0623 m/s |
| Common design at 80% retention and 80% required coverage, annotation clusters | 0.3229 m/s, 1608/1998 usable fits |
| Independent grid comparison | 176 configurations |

## Image source and frozen split

The source is **dataset-all v1**, provided by a Roboflow user, workspace **zdzdzdfive**, [Roboflow Universe](https://universe.roboflow.com/zdzdzdfive/dataset-all-qtfpq/dataset/1). The export dated 16 April 2025 states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution, original wording and changes](data/ATTRIBUTION.md). The 2252 exported images and corresponding labels retain their original bytes. The study added a scene-disjoint assignment, grouping identifiers and interpretations of the four numerical classes. No images are required for the statistical reproduction path.

| Partition | Images | Scene groups | Annotations |
|---|---:|---:|---:|
| Train | 1489 | 2 | 4988 |
| Validation | 541 | 2 | 1084 |
| Test | 222 | 7 | 448 |

[split_per_image.csv](data/split_per_image.csv) records the full partition. Use `super_group_id` as the final scene grouping and `scene_group_id` as the earlier grouping. The source filenames are historical. Their prefixes do not define the split. The original [export YAML](data/source-export.yaml) is supplied for provenance only. Class codes 0–3 denote foreign object, material block, hole and crack. Blocks contribute to the all-class summaries. No validation image contained a hole.

## Fixed-detector reproduction

Download both assets from [v1.0.0](https://github.com/Stewie567/conveyor-belt-detection-retention/releases/tag/v1.0.0) into a new `assets/` directory. The links below give the individual files.

- [dataset-v1.0.0.zip](https://github.com/Stewie567/conveyor-belt-detection-retention/releases/download/v1.0.0/dataset-v1.0.0.zip) contains the images, YOLO labels, split map and attribution.
- [last.pt](https://github.com/Stewie567/conveyor-belt-detection-retention/releases/download/v1.0.0/last.pt) is the final-epoch checkpoint. Four path strings were made relative for distribution. The tensor storage bytes are unchanged. See [checkpoint hashes](experiment/checkpoint.json). Only load checkpoints from a trusted source after verification.

```sh
python tools/verify.py --assets assets
python -m zipfile -e assets/dataset-v1.0.0.zip .
python tools/verify.py --unpacked
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r experiment/requirements.txt
python -m pip check
```

The original detector environment used CUDA 12.8, PyTorch 2.10.0, torchvision 0.25.0, a local Ultralytics 8.4.50 installation and OpenCV 4.13.0. The public package pin matches the recorded version. For CPU use the official PyTorch CPU wheels and replace `--device 0` with `--device cpu`. Hardware and library differences can affect detections close to a threshold.

```sh
python experiment/02_clean_test_eval.py --weights assets/last.pt --device 0
python experiment/04_run_controlled_inference.py --weights assets/last.pt --device 0
python experiment/05_instance_matching.py --audit
python experiment/06_condition_summary.py
python tools/compare_detector.py
```

The experiment writes to `work/`. The comparison checks all 12,544 binary outcomes against [the recorded matches](experiment/records/instance_results.csv). To inspect the recorded orientation analysis or degradation samples separately, use `python experiment/10_motion_axis_survey.py` or `python experiment/03_generate_degradation.py`. The inference script applies the transformations in memory and does not need pre-generated images. It uses 640-pixel inputs, a 0.25 confidence threshold, 0.70 non-maximum suppression IoU and class-aware one-to-one matching at IoU ≥ 0.50. The statistical pipeline uses the archived outcomes. Inference reruns never replace them.

The historical training script and [training history](experiment/records/training_history.csv) document the origin of the detector. The model was initialized from YOLO11n and trained for 100 epochs at batch size 16 with seed 42. The training script expects an upstream pretrained file at `weights/yolo11n.pt`. Training is outside the reproduction path for this fixed-detector study. A newly trained model would be a different experimental input.

## Attribution and scope

The [source dataset notice](data/ATTRIBUTION.md) applies to images and labels. The detector depends on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/tree/v8.4.50). The checkpoint retains its [AGPL-3.0 notice](experiment/AGPL-3.0.txt). The corresponding detector scripts are supplied in [experiment](experiment/). Distribution changes include repository-relative paths, removal of internal development notes and release instructions. The underlying image license does not apply to the detector. No additional license is asserted for independently authored material here.

For replication, cite the study title, authors, this repository and the [v1.0.0 tag](https://github.com/Stewie567/conveyor-belt-detection-retention/tree/v1.0.0). Include the original dataset attribution when reusing the data. The [supplement guide](analysis/SUPPLEMENT.md) maps manuscript tables and figures to files and describes software assistance.
