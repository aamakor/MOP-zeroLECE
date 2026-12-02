# Source code guide

This directory contains the training, evaluation, analysis, and reporting code for
MOP-ZeroLECE. Most files are command-line entry points; a smaller set provides
models and shared utilities imported by those entry points.

Run commands from the repository root so that relative dataset, experiment, and
result paths resolve consistently:

```bash
python src/<script>.py --help
```

Install the project dependencies first with `python -m pip install -r
requirements.txt`. The raw datasets and large generated artifacts are not stored
in Git; see the [project README](../README.md), [dataset guide](../data/README.md),
and `downloads/manifest.json` before running an experiment.

## Main workflow

A full experiment normally follows this order:

1. Prepare a dataset with `prepare_lowlight_dataset.py` and, when useful, build a
   resized cache with `prepare_enhancement_cache.py`.
2. Train the Raw detector used by the detection-aware enhancement objective with
   `train_raw_detector.py`.
3. Train candidate Pareto enhancement representations with `enhancement_main.py`
   and screen their preference branches on validation data with
   `select_pareto_preferences.py`. Train the fixed-exposure controls with
   `multi_exposure.py`.
4. Export enhanced views with `extract_enhanced.py`.
5. Train and evaluate detector variants with `yolo_seed_runs.py`,
   `rtdetr_pipeline.py`, or `shared_detector_experiment.py`.
6. Train the validation-selected compact Pareto protocols with
   `train_compact_pareto_detectors.py` and evaluate their fixed inference views
   with `evaluate_selected_pareto_test.py`.
7. Run the final, seed-specific Pareto-versus-Exposure subset selection and
   held-out test evaluation with `evaluate_shared_detector_wbf_subsets.py`.
   Evaluate fusion alternatives with `wbf_ensemble.py` and
   `compare_fusion_methods.py`.
8. Create aggregate tables and figures with the reporting scripts described
   below.

Validation-guided selection and fusion-parameter tuning must use only the
validation split. Keep the test split inaccessible until views and thresholds
have been fixed.

## Training and orchestration

| File | Purpose |
|---|---|
| `main.py` | Runs the broad enhancement, YOLO, Pareto-analysis, and object-property workflow. |
| `main_yolo.py` | Prepares data, trains YOLO, and runs the associated analysis in one command. |
| `enhancement_main.py` | Trains the DCE-LE-CE enhancement model for Pareto preference vectors. |
| `train_raw_detector.py` | Trains the dataset-specific Raw-only YOLO11n used by the detection objective. |
| `multi_exposure.py` | Trains fixed-exposure enhancement controls and launches the matching YOLO comparisons. |
| `yolo_seed_runs.py` | Runs seeded Raw, Raw+Pareto, and Raw+Exposure YOLO experiments. |
| `rtdetr_pipeline.py` | Runs the corresponding seeded RT-DETR experiments. |
| `shared_detector_experiment.py` | Trains one detector on balanced Raw, Pareto, and Exposure inputs. |
| `architecture_ablation.py` | Trains and exports the LE-CE architecture and noise-awareness ablations. |

## Data and enhanced-image preparation

| File | Purpose |
|---|---|
| `prepare_lowlight_dataset.py` | Converts DARK FACE and LLVIP-visible into the expected project layout and writes split IDs. |
| `creatYoloData.py` | Converts source annotations and images into YOLO-format datasets and shared splits. |
| `prepare_enhancement_cache.py` | Builds a lossless 256x256 image cache for faster enhancement training. |
| `extract_enhanced.py` | Applies trained enhancement checkpoints and writes ready-to-use YOLO datasets. |
| `generate_external_baselines.py` | Generates aligned outputs from pretrained external low-light enhancement methods. |

## Representation selection and detection fusion

The two selection scripts serve different stages. `select_pareto_preferences.py`
implements the paper's Validation-Guided Pareto Representation Selection
(Algorithm 1) and produces the reported ExDark Y4, DARK FACE Y1, and
LLVIP-visible Y4 choices. It uses one frozen Raw-trained detector, records
preference metadata and marginal contributions, and never accesses the test
split.
`evaluate_shared_detector_wbf_subsets.py` is the validation-guided shared-detector
WBF subset experiment. It tests whether removing weak or redundant views allows
WBF to preserve more of Pareto's complementary detections. For every shared
detector seed, it searches Pareto and Exposure subsets independently, assigns
both methods the same validation-selected view budget, and evaluates each frozen
subset once on the held-out test split.

`train_compact_pareto_detectors.py` reads the frozen Algorithm 1 selections and
trains new detectors using balanced Raw+selected-representation schedules over
seeds 0, 1, and 2. `evaluate_selected_pareto_test.py` is used by that workflow
to evaluate each compact-trained detector once on the held-out test split with
the fixed selected view and WBF settings. Neither script repeats selection on
the test split.

| File | Purpose |
|---|---|
| `select_pareto_preferences.py` | Screens candidate Pareto preference branches with a frozen Raw-trained detector; caches validation predictions, evaluates Raw-plus-Pareto subsets, and selects the smallest near-optimal subset without test access. |
| `train_compact_pareto_detectors.py` | Trains three-seed compact detectors on the validation-selected balanced Raw+Y4, Raw+Y1, and Raw+Y4 schedules for ExDark, DARK FACE, and LLVIP-visible, respectively, and aggregates their held-out results. |
| `evaluate_selected_pareto_test.py` | Evaluates a fixed selected Pareto view with a supplied detector checkpoint and WBF settings; the compact-training workflow uses it for held-out test evaluation without reselection. |
| `validation_guided_view_selection.py` | Provides the cached per-view inference, WBF evaluation, and metric utilities used by the compact preference selector and held-out evaluator; it also retains the earlier shared-detector subset-selection entry point. |
| `evaluate_shared_detector_wbf_subsets.py` | Runs the controlled shared-detector WBF subset experiment across seeds; checks Pareto and Exposure view contributions, selects both methods at a common validation budget, and evaluates the fixed subsets once on test. |
| `wbf_ensemble.py` | Combines predictions with weighted boxes fusion, NMS, or Soft-NMS. |
| `compare_fusion_methods.py` | Compares direct Raw inference, NMS, Soft-NMS, and WBF on shared-detector validation predictions. |
| `sweep_wbf_hyperparameters.py` | Performs a validation-only sensitivity sweep over equal-weight WBF settings. |

## Evaluation and diagnostics

| File | Purpose |
|---|---|
| `evaluate_enhancement_quality.py` | Computes no-reference image-quality metrics for Raw, Pareto, Exposure, or ablation images. |
| `compare_external_quality.py` | Compares aligned enhancement methods with resumable image-quality evaluation. |
| `cross_method_exclusivity.py` | Measures complementary GT-object recovery by Pareto and Exposure views using a frozen Raw detector. |
| `pareto_analysis.py` | Measures individual-view detection, oracle-union recall, unique recoveries, and view overlap without fusion. |
| `check.py` | Describes properties of objects recovered by Raw and Pareto views. |
| `check_wbf.py` | Counts distinct ground-truth objects recovered by saved WBF predictions. |
| `analyze_shared_wbf_diagnostics.py` | Diagnoses oracle-to-WBF losses, confidence ranking, and localization. |
| `compare_exclusive_detection_quality.py` | Compares false positives and localization for Pareto-only and Exposure-only recoveries. |
| `quantify_seed_wbf_gap.py` | Matches WBF detections to complementarity object IDs and quantifies seed-level gaps. |

## Aggregation, tables, and figures

| File | Purpose |
|---|---|
| `generate_paper_tables.py` | Produces standardized cross-dataset CSV tables used by the paper. |
| `assemble_results_package.py` | Collects existing summaries into a compact paper-results package without retraining. |
| `summarize_seed_complementarity.py` | Aggregates Raw-only, Enhanced-only, Both, and Neither recovery counts across seeds. |
| `summarize_seed_wbf.py` | Aggregates WBF metrics across detector seeds. |
| `merge_quality_csv.py` | Merges complete or partial image-quality summary files by method. |
| `repair_quality_checkpoint.py` | Validates and deduplicates a completed quality-evaluation checkpoint without rescoring images. |
| `refresh_yolo11n_raw_baselines.py` | Re-evaluates direct YOLO11n Raw baselines and refreshes paper-facing tables. |
| `refresh_rtdetr_l_raw_baselines.py` | Re-evaluates direct RT-DETR-L Raw baselines and refreshes paper-facing tables. |
| `plot.py` | Plots Pareto losses and cross-dataset Pareto-versus-Exposure results. |
| `plot_quality_utility.py` | Creates per-view image-quality and detection figures for each dataset. |
| `plot_image_quality_and_complementarity.py` | Creates separate image-quality and shared-detector complementarity figures. |
| `plot_shared_complementarity.py` | Plots shared-detector object-recovery summaries. |
| `plot_wbf_sensitivity_heatmap.py` | Turns a WBF validation sweep into four publication-ready heat maps. |
| `plot_qualitative_recovery_example.py` | Reproduces Figure 4, the qualitative ExDark Raw/Pareto/Exposure object-recovery example. |

## Imported models and utilities

These files are normally imported by the command-line programs rather than run
directly.

| File | Purpose |
|---|---|
| `model.py` | Defines the production DCE-LE-CE enhancement network and weight initialization. |
| `ablation_model.py` | Defines isolated LE-CE variants used by architecture and noise ablations. |
| `detection_objective.py` | Provides the annotation-aware enhancement dataset and differentiable frozen-YOLO objective. |
| `detector_backend.py` | Centralizes Ultralytics detector construction and output-path conventions. |
| `dataset_config.py` | Loads dataset-specific class lists and related configuration. |
| `func.py` | Supplies multi-objective gradient and batch-processing helpers. |
| `utilr.py` | Trains Pareto preference solutions and records their validation objectives. |
| `current_preference_library.json` | Stores the current preference-vector library used by the enhancement workflow. |

## Outputs and reproducibility

Scripts write generated data under the configured dataset, experiment, or result
roots. Do not commit raw datasets, enhanced-image collections, model checkpoints,
or prediction caches. Compact tables and figures intended for the paper belong in
`results/`; large reproducibility artifacts belong in the external archives listed
in `downloads/manifest.json`.

Before a long run, inspect the selected script's `--help` output and confirm its
dataset root, split, architecture, checkpoint, seed, and output directory. Some
legacy scripts retain historical defaults, so explicit paths are safer when
reproducing experiments on a new machine.
