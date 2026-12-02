# Paper result provenance

This directory contains only compact artifacts that directly support the paper.

| Paper item | Retained artifact |
|---|---|
| Figure 3 and appendix image-diagnostic figures | `paper/tables/image_quality_metrics.csv` and `paper/plots/image_quality/` |
| Figure 4 | `paper/figures/figure4_qualitative_pareto_vs_exposure.png`; its 13-object Pareto and Exposure recovery records are in `paper/figures/figure4_source/` |
| Table I | `paper/tables/yolo11n/shared_detector_exclusivity.csv` |
| Table II | `paper/tables/yolo11n/fusion_retention.csv` |
| Table III | `fusion_comparison/*/fusion_comparison_summary.csv` |
| Table IV | `paper/tables/downstream_protocol_comparison.csv` |
| Table V | `architecture_ablation/` |
| Table VI | `../data/splits/` and the documented split counts |
| Tables VII and VIII | `paper/tables/image_quality_metrics.csv` |
| Tables IX--XI | `paper/tables/yolo11n/view_diversity.csv` |
| Table XII: Test performance after validation-guided Pareto representation selection | `validation_selection/table12_compact_downstream_comparison.csv`; compact-only summaries and seed evidence are in `validation_selection/compact_trained_test_summary.csv`, `validation_selection/compact_trained_test_by_seed.csv`, and `validation_selection/compact_training/` |
| Table XIII | `noise_awareness_ablation/noise_awareness_ablation_summary.csv` and `noise_awareness_ablation/noise_awareness_ablation_runs.csv` |
| WBF sensitivity figure | `wbf_sensitivity/` |
| Validation-guided Pareto selection evidence | `validation_selection/` |
| Validation-selected shared-detector WBF comparison | `paper/tables/yolo11n/validation_selected_wbf.csv` |

The included CSV files retain unrounded values. Numbers shown in the manuscript are formatted from these values.

