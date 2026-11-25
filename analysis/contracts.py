"""Final analysis constants and frozen protocol definitions."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_SPLITS = ("calibration", "id_test", "shift_test")
TEST_SPLITS = ("id_test", "shift_test")
DIAGNOSIS_TO_LABEL = {"TD": 0, "ASD": 1}
DETECTION_SELECTIONS = (
    ("error", "id_test", "overall"),
    ("error", "shift_test", "overall"),
    ("shift", "id_test", "overall"),
    ("shift", "id_test", "TD"),
    ("shift", "id_test", "ASD"),
)
BOOTSTRAP_SPECS = (
    ("classification", "balanced_accuracy", "id_test", "overall"),
    ("classification", "roc_auc", "id_test", "overall"),
    ("classification", "balanced_accuracy", "shift_test", "overall"),
    ("classification", "roc_auc", "shift_test", "overall"),
    ("error", "error_auroc", "id_test", "overall"),
    ("error", "error_aupr", "id_test", "overall"),
    ("error", "error_auroc", "shift_test", "overall"),
    ("error", "error_aupr", "shift_test", "overall"),
    ("shift", "shift_auroc", "id_test", "overall"),
    ("shift", "shift_aupr", "id_test", "overall"),
    ("shift", "shift_auroc", "id_test", "TD"),
    ("shift", "shift_auroc", "id_test", "ASD"),
    ("calibration", "nll", "id_test", "overall"),
    ("calibration", "brier_binary", "id_test", "overall"),
    ("calibration", "ece", "id_test", "overall"),
    ("calibration", "calibrated_nll", "id_test", "overall"),
    ("calibration", "calibrated_brier_binary", "id_test", "overall"),
    ("calibration", "calibrated_ece", "id_test", "overall"),
    ("calibration", "nll", "shift_test", "overall"),
    ("calibration", "brier_binary", "shift_test", "overall"),
    ("calibration", "ece", "shift_test", "overall"),
    ("calibration", "calibrated_nll", "shift_test", "overall"),
    ("calibration", "calibrated_brier_binary", "shift_test", "overall"),
    ("calibration", "calibrated_ece", "shift_test", "overall"),
    ("selective", "full_coverage_risk", "id_test", "overall"),
    ("selective", "aurc_discrete", "id_test", "overall"),
    ("selective", "full_coverage_risk", "shift_test", "overall"),
    ("selective", "aurc_discrete", "shift_test", "overall"),
)
CLASSIFICATION_METRICS = (
    "balanced_accuracy", "roc_auc", "macro_f1", "sensitivity", "specificity",
)
ERROR_METRICS = ("error_auroc", "error_aupr", "error_rate")
SHIFT_METRICS = ("shift_auroc", "shift_aupr")
SELECTIVE_METRICS = ("full_coverage_risk", "aurc_discrete")
CALIBRATION_METRICS = ("nll", "brier_binary", "ece")
CALIBRATED_METRICS = ("nll", "brier_binary", "ece")
FROZEN_CONFIG_CHECKS = {
    ("version",): 1,
    ("class_order",): ["TD", "ASD"],
    ("classification", "positive_class"): "ASD",
    ("error_detection", "positive"): "incorrect",
    ("error_detection", "score"): "one_minus_msp",
    ("shift_detection", "positive"): "shift_test",
    ("shift_detection", "negative"): "id_test",
    ("shift_detection", "score"): "one_minus_msp",
    ("shift_detection", "subgroup_by_diagnosis"): True,
    ("calibration", "temperature_fit_split"): "calibration",
    ("calibration", "temperature_per_seed"): True,
    ("calibration", "ece_bins"): 5,
    ("calibration", "ece_strategy"): "quantile",
    ("uncertainty", "bootstrap_unit"): "participant",
    ("uncertainty", "bootstrap_resamples"): 2000,
    ("uncertainty", "bootstrap_seed"): 3102026,
}
