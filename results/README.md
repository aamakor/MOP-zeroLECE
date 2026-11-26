# Paper result provenance

This directory contains only compact artifacts that directly support the paper.

| Paper item | Retained artifact |
|---|---|
| Figure 1 and appendix image-diagnostic figures | `paper/tables/image_quality_metrics.csv` and `paper/plots/image_quality/` |
| Table 1 | `paper/tables/yolo11n/shared_detector_exclusivity.csv` |
| Table 2 | `paper/tables/downstream_protocol_comparison.csv` |
| Table 3 | `fusion_comparison/*/fusion_comparison_summary.csv` |
| Table 4 | `paper/tables/yolo11n/fusion_retention.csv` |
| Table 5 | `architecture_ablation/` |
| Table 6 | `../data/splits/` and the documented split counts |
| Tables 7 and 8 | `paper/tables/image_quality_metrics.csv` |
| Tables 9--11 | `paper/tables/yolo11n/view_diversity.csv` |
| WBF sensitivity figure | `wbf_sensitivity/` |
| Validation-guided Pareto selection | `validation_selection/` |
| Held-out compact Pareto selection comparison | `validation_selection/compact_preference_selection_test.csv` and `validation_selection/<dataset>/held_out_test/selected_test_metrics.json` |
| Validation-selected shared-detector WBF comparison | `paper/tables/yolo11n/validation_selected_wbf.csv` |

The included CSV files retain unrounded values. Numbers shown in the manuscript are formatted from these values.

