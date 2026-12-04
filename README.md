# MOP-ZeroLECE

Code and reproducibility artifacts for *Preference-guided Pareto enhancement for complementary low-light object detection*.

MOP-ZeroLECE uses a detector-aware LE–CE enhancement architecture to produce
multiple Pareto representations of a low-light image. The representations are
used to train representation-aware detectors and can be combined at inference
to exploit complementary object detections. The primary configuration retains
the complete Pareto family; compact view selection is reported separately as an
optional efficiency experiment.

![Qualitative ExDark example: Raw recovers 5 of 13 objects, Pareto recovers 10, and fixed exposure recovers 7.](results/paper/figures/figure4_qualitative_pareto_vs_exposure.png)

The image above is the paper's qualitative ExDark example. Its source recovery
records and regeneration script are committed in
[`results/paper/figures/figure4_source/`](results/paper/figures/figure4_source/)
and [`src/plot_qualitative_recovery_example.py`](src/plot_qualitative_recovery_example.py).

## Three-stage framework

### 1. Generate detector-aware Pareto representations

A Raw-trained detector supplies the detection objective used during enhancement
optimization. The LE–CE network combines local illumination enhancement with
gated contrast enhancement. Its noise prior moderates aggressive updates in
locally unstable regions. Multiobjective preference optimization produces the
five representations `Y0`--`Y4` rather than forcing image quality and detection
utility into one fixed enhancement.

Principal entry points:

```bash
python src/train_raw_detector.py --help
python src/enhancement_main.py --help
python src/extract_enhanced.py --help
```

The production architecture is defined in `src/model.py`; its detector-aware
objective is defined in `src/detection_objective.py`.

### 2. Train a detector on the complete Pareto family

The primary downstream protocol trains a representation-aware detector using a
balanced Raw+`Y0`--`Y4` schedule. Each original training scene occupies one
slot per epoch, while its representation is varied across epochs. This retains
the full Pareto family without multiplying the number of training samples per
epoch.

```bash
python src/yolo_seed_runs.py --help
python src/rtdetr_pipeline.py --help
```

Validation-guided compact selection is an optional lower-cost configuration.
A frozen Raw-trained detector screens candidate views using only validation
data, after which new compact detectors are trained on Raw+`Y4` for ExDark,
Raw+`Y1` for DarkFace, and Raw+`Y4` for LLVIP. This reduces inference from six
detector passes to two. It does not replace the complete Pareto protocol:
Table XII shows that the compact configuration does not consistently match the
complete family's detection performance.

```bash
python src/select_pareto_preferences.py --help
python src/train_compact_pareto_detectors.py --help
```

### 3. Fuse predictions and measure complementarity

For the primary configuration, Raw and all five Pareto representations are
processed independently and their class-wise predictions are combined with
weighted boxes fusion (WBF). The analysis code separately measures recovered
objects, recovery beyond Raw, exclusive recovery, oracle coverage, and overlap
between views. Compact fusion follows the same procedure with Raw and its one
validation-selected representation.

```bash
python src/wbf_ensemble.py --help
python src/cross_method_exclusivity.py --help
python src/evaluate_shared_detector_wbf_subsets.py --help
```

## Installation

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the CUDA-enabled PyTorch build appropriate for the local CUDA runtime
before running detector training.

## Prepare the datasets

Download ExDark, DarkFace, and LLVIP from their official providers. Raw images
are not redistributed. Follow [`data/README.md`](data/README.md) and restore the
paper split identifiers under `data/splits/`.

Expected dataset roots are:

```text
datasets/exdark/
datasets/dark_face/
datasets/llvip_visible/
```

The paper uses 3,000/1,800/2,563 train/validation/test images for ExDark,
3,187/1,913/900 for DarkFace, and 7,515/4,510/3,463 for LLVIP-visible.

## Restore released artifacts

Large generated files are hosted on Zenodo because datasets, enhanced images,
checkpoints, and prediction caches do not belong in Git:
**[MOP-ZeroLECE archives (DOI: 10.5281/zenodo.24756498)](https://doi.org/10.5281/zenodo.24756498)**.

- `mop-zerolece-checkpoints.zip` restores enhancement and detector checkpoints.
- `mop-zerolece-enhanced-images.zip` restores the five Pareto and five
  fixed-exposure representations for each dataset.
- `mop-zerolece-prediction-cache.zip` supports selection and WBF analysis
  without repeating detector inference.
- `mop-zerolece-baseline-outputs.zip` restores the external LLIE baselines.
- `mop-zerolece-paper-results.zip` provides an offline copy of the compact
  tables, figures, split identifiers, and validation evidence.

Verify each archive against [`downloads/manifest.json`](downloads/manifest.json)
before extracting it at the repository root:

```bash
sha256sum mop-zerolece-checkpoints.zip
python -m zipfile -e mop-zerolece-checkpoints.zip .
```

## Reproduce the reported results

### Inspect without rerunning experiments

The unrounded aggregate values used in the manuscript are committed under
[`results/`](results/README.md). The detailed mapping for Figures 3--4 and
Tables I--XIII is kept in that directory rather than duplicated here.

### Regenerate tables and figures

```bash
python src/generate_paper_tables.py --help
python src/plot_quality_utility.py --help
python src/plot_shared_complementarity.py --help
python src/plot_wbf_sensitivity_heatmap.py --help
python src/plot_qualitative_recovery_example.py --help
```

### Re-evaluate released outputs

Restore the dataset, enhanced-image, and checkpoint archives, then use:

```bash
python src/evaluate_enhancement_quality.py --help
python src/evaluate_selected_pareto_test.py --help
python src/compare_fusion_methods.py --help
python src/cross_method_exclusivity.py --help
```

### Retrain from the beginning

Run the three stages in order, using the complete Raw+`Y0`--`Y4` protocol as
the main pipeline. Run compact selection only when reproducing the efficiency
experiment in Table XII. Fix all representation choices and fusion settings
using validation data before accessing the held-out test split. The source
guide documents every entry point and output:
[`src/README.md`](src/README.md).

## Repository layout

- `src/`: enhancement, detector training, selection, fusion, evaluation, and
  plotting code.
- `data/`: split identifiers and dataset preparation instructions.
- `results/`: compact paper-facing tables, figures, and seed-level evidence.
- `downloads/`: Zenodo archive manifest and archive-building utilities.

## Reproducibility notes

- Reported means and standard deviations use three detector-training seeds
  unless the retained artifact states otherwise.
- Validation-guided selection and fusion tuning use only the validation split.
- WBF combines detector predictions; it does not combine images.
- GPU, CUDA, and library-version differences can introduce small numerical
  differences.


## Citation

```
@article{Amakor2026,
  author = {Amakor,  Augustina C. and Peitz,  Sebastian},
  title = {Preference-guided Pareto enhancement for complementary low-light object detection},
  journal={arXiv preprint arXiv:2612.06155},
  year = {2026}
}
```
