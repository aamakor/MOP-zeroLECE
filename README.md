# MOP-ZeroLECE

Code and compact reproducibility artifacts for detection-aware low-light enhancement with Pareto and fixed-exposure representations.

This repository supports the paper's reported experiments on ExDark, DARK FACE, and LLVIP-visible. Raw datasets, enhanced-image collections, model checkpoints, and prediction caches are intentionally stored outside Git because of their size and licensing constraints.

## What is included

- Enhancement, detection, fusion, validation-selection, ablation, and plotting code under [`src/`](src/README.md), with a guide to every source file.
- Consolidated tables and figures used in the paper under `results/`.
- Exact train/validation split identifiers under `data/splits/`.
- Dataset directory placeholders and preparation guidance.
- A download manifest for externally hosted checkpoints and generated artifacts.

## Paper artifacts

The main-paper image-diagnostic figure reports DARK FACE. Corresponding ExDark and LLVIP-visible panels are retained for the appendix. The following mapping covers Figures 3--4 and Tables 1--5; additional appendix tables are documented in [`results/README.md`](results/README.md).

| Paper item | Claim supported | Committed source artifact | Regeneration code |
|---|---|---|---|
| Figure 3 | Image diagnostics for Pareto and fixed-exposure representations; DARK FACE is used in the main paper | `results/paper/tables/image_quality_metrics.csv` | `src/plot_quality_utility.py`, `src/plot_image_quality_and_complementarity.py` |
| Figure 4 | Qualitative ExDark example comparing Raw, Pareto-family, and fixed-exposure-family object recovery | `results/paper/figures/figure4_qualitative_pareto_vs_exposure.png` | `src/plot_qualitative_recovery_example.py` |
| Table 1 | Object-level complementary recovery under the shared YOLO11n detector | `results/paper/tables/yolo11n/shared_detector_exclusivity.csv` | `src/generate_paper_tables.py`, `src/plot_shared_complementarity.py` |
| Table 2 | WBF retention, precision, recall, and false positives per image | `results/paper/tables/yolo11n/fusion_retention.csv` | `src/quantify_seed_wbf_gap.py`, `src/generate_paper_tables.py` |
| Table 3 | Validation-set comparison of WBF, NMS, and Soft-NMS | `results/fusion_comparison/*/fusion_comparison_summary.csv` | `src/compare_fusion_methods.py` |
| Table 4 | YOLO11n and RT-DETR-L downstream performance under method-specific and shared-detector protocols | `results/paper/tables/downstream_protocol_comparison.csv` | `src/generate_paper_tables.py` |
| Table 5 | LE-CE architecture ablation on ExDark | `results/architecture_ablation/` | `src/architecture_ablation.py`, `src/ablation_model.py` |
| Appendix Table 12 | Held-out performance of independently trained Raw-only, compact Pareto, and complete Pareto detector protocols | `results/validation_selection/table12_compact_downstream_comparison.csv` | `src/train_compact_pareto_detectors.py`, `src/evaluate_selected_pareto_test.py` |

The committed CSV files contain the unrounded values behind the manuscript. Figure and table regeneration does not require copying the original multi-gigabyte experiment tree into Git.

Figure 4 can be regenerated from the committed recovery records after supplying
the corresponding ExDark image, which is not redistributed because of dataset
licensing:

```bash
python src/plot_qualitative_recovery_example.py \
  --image-path /path/to/ExDark/Boat/2015_01326.png \
  --output results/paper/figures/figure4_qualitative_pareto_vs_exposure.png
```

The validation-guided Pareto representation selection was conducted by
`src/select_pareto_preferences.py` on the validation split without test-set
access. The script uses the frozen Raw-trained YOLO11n detector, evaluates
Raw-plus-Pareto subsets with fixed WBF settings, and applies the paper's
validation mAP50, representation-budget, tolerance, and false-positive
tie-breaking rule. With the paper configuration, it selected:

| Dataset | Selected view | Fusion views |
|---|---:|---|
| ExDark | `Y4` | Raw + Y4 |
| DARK FACE | `Y1` | Raw + Y1 |
| LLVIP-visible | `Y4` | Raw + Y4 |

The exact selection records are retained as
`results/validation_selection/<dataset>/selected_preference_subset.json`; the
accompanying subset-search, individual-view, and marginal-contribution CSV files
provide the remaining evidence for Algorithm 1. The separate
`src/evaluate_shared_detector_wbf_subsets.py` script runs the later controlled
shared-detector WBF subset experiment: it checks whether excluding weak or
redundant views improves Pareto fusion, with Exposure selected at the same view
budget. It is not the source of this Y4/Y1/Y4 table.

After selection, `src/train_compact_pareto_detectors.py` trains three-seed
compact detectors using balanced Raw+selected-representation schedules. The
selected configurations are Raw+Y4 for ExDark, Raw+Y1 for DARK FACE, and Raw+Y4
for LLVIP-visible. `src/evaluate_selected_pareto_test.py` then evaluates each
compact detector on the held-out test split using Raw plus its selected view and
fixed WBF settings. Table 12 combines those results with the existing Raw-only
and complete Raw+Y0--Y4 downstream protocols in
`results/validation_selection/table12_compact_downstream_comparison.csv`.
Compact summary, seed-level metrics, training arguments, training histories,
and test JSON records are retained under `results/validation_selection/`.
Prediction caches remain external because they are reproducible and
substantially larger than the reported metrics.

The full selection evidence is retained in `results/validation_selection/`, including individual-view scores, subset search, marginal contributions, and the selected preference metadata.

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For exact CUDA-enabled PyTorch installation, follow the PyTorch instructions matching the local CUDA runtime before installing the remaining requirements.

## Datasets

Download ExDark, DARK FACE, and LLVIP from their official providers. The raw images are not redistributed here. Follow [`data/README.md`](data/README.md), then place the data under:

```text
datasets/exdark/
datasets/dark_face/
datasets/llvip_visible/
```

The paper split counts are:

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| ExDark | 3,000 | 1,800 | 2,563 |
| DARK FACE | 3,187 | 1,913 | 900 |
| LLVIP-visible | 7,515 | 4,510 | 3,463 |

## External artifacts

The complete reproducibility archive collection is published on Zenodo:
**[MOP-zeroLECE archives (DOI: 10.5281/zenodo.24410324)](https://doi.org/10.5281/zenodo.24410324)**.
Large generated artifacts are described in `downloads/manifest.json`. They are
separated by purpose so users can download only what their reproduction level
requires:

| Archive | Contents | Needed for |
|---|---|---|
| `mop-zerolece-checkpoints.zip` | Pareto and exposure enhancement checkpoints, ExDark architecture-ablation checkpoints, and successful YOLO11n/RT-DETR-L `best.pt` detector weights | Inference from released models and checkpoint-based evaluation |
| `mop-zerolece-enhanced-images.zip` | Five Pareto and five fixed-exposure image views for ExDark, DARK FACE, and LLVIP-visible | Detector evaluation without rerunning enhancement |
| `mop-zerolece-prediction-cache.zip` | Saved detector predictions used by validation-guided selection | Optional selection/WBF analysis without repeating inference |
| `mop-zerolece-baseline-outputs.zip` | Zero-DCE, Zero-DCE++, EnlightenGAN, and Retinexformer outputs | Recomputing the external LLIE comparisons used by Tables 7 and 8 |
| `mop-zerolece-paper-results.zip` | Compact paper tables, figures, split IDs, and validation evidence | Offline inspection of the reported paper results |

The archive sources are recorded in `downloads/manifests/`. Create the upload-ready archives from the complete research tree with:

```bash
python downloads/create_zip_archives.py \
  /path/to/MOP_zeroLECE \
  /path/to/MOP-zeroLECE-archives
```

The script writes one Zip64 `.zip` file and one `.sha256` checksum per archive. The enhanced-image and baseline archives are large because image formats are already compressed. Keep the archives outside the Git repository.

The Zenodo DOI, SHA-256 checksum, and byte count for every archive are recorded
in `downloads/manifest.json`.

To download manually, obtain the desired archive from its published URL. To restore it, verify the checksum and extract at the repository root so the original relative paths are recreated.

```bash
python -m zipfile -e mop-zerolece-checkpoints.zip .
python -m zipfile -e mop-zerolece-enhanced-images.zip .
```

Always verify the published SHA-256 checksum before extraction:

```bash
sha256sum mop-zerolece-checkpoints.zip
```

Checkpoints are required for direct inference. Enhanced-image archives avoid rerunning enhancement. Prediction caches are optional and support WBF analysis without repeating detector inference.

## Reproduction levels

### 1. Inspect reported results

The compact aggregate CSV files required to inspect Figure 3 and Tables 1--13 are committed in `results/`. Reading these results does not require raw images or checkpoints.

### 2. Regenerate Figures and Tables 1--5

The principal reporting commands are exposed by the following scripts. Use `--help` to inspect dataset, architecture, seed, package, and output arguments before execution:

```bash
python src/generate_paper_tables.py --help
python src/plot_quality_utility.py --help
python src/plot_shared_complementarity.py --help
python src/plot_wbf_sensitivity_heatmap.py --help
python src/compare_fusion_methods.py --help
python src/architecture_ablation.py --help
```

For Figure 3, use DARK FACE for the main-paper panel and generate ExDark and LLVIP-visible counterparts for the appendix. Tables 1, 2, and 4 are formatted from the retained aggregate CSV files; Table 3 uses the three dataset-specific fusion summaries; Table 5 uses the retained ExDark architecture-ablation summaries.

### 3. Re-evaluate released outputs

Download the enhanced-image and checkpoint archives, prepare the official datasets, and use the evaluation and plotting entry points:

```bash
python src/evaluate_enhancement_quality.py --help
python src/compare_fusion_methods.py --help
python src/cross_method_exclusivity.py --help
```

### 4. Retrain the full pipeline

Prepare a dataset, train the Raw detector, train Pareto and fixed-exposure enhancement representations, run seeded detector experiments, and finally generate WBF and complementarity summaries. The principal entry points are:

```bash
python src/prepare_lowlight_dataset.py --help
python src/train_raw_detector.py --help
python src/enhancement_main.py --help
python src/yolo_seed_runs.py --help
python src/rtdetr_pipeline.py --help
python src/shared_detector_experiment.py --help
python src/evaluate_shared_detector_wbf_subsets.py --help
```

Run validation-guided selection only on the validation split. Test data must remain inaccessible until the representation subset and fusion settings have been fixed.

## Result interpretation

- `Raw` is the unenhanced input view.
- `Y0`--`Y4` are five Pareto enhancement representations.
- `E_0.35`--`E_0.65` are fixed-exposure control representations.
- Method-specific detectors are trained for one representation family.
- The shared detector is trained with Raw, Pareto, and exposure views.
- WBF combines predictions after detector inference; it does not combine images.
- Reported means and standard deviations use three detector seeds unless a retained artifact states otherwise.

## Reproducibility notes

- Aggregate CSV files store values before manuscript rounding.
- Random seeds, confidence thresholds, IoU thresholds, detector protocol, and split are recorded in retained artifacts.
- GPU, CUDA, and library-version differences can introduce small numerical differences.
- External LLIE baseline outputs are required to recompute Tables 7 and 8 from images.

## Citation and license

For the released checkpoints, generated images, prediction caches, baseline
outputs, and paper-result package, cite the Zenodo archive collection:
[10.5281/zenodo.24410324](https://doi.org/10.5281/zenodo.24410324).

Citation metadata and the software license will be added after the paper's final bibliographic information and the author's license choice are confirmed.

