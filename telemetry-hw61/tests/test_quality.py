"""Data-тесты: quality gates останавливают конвейер на плохих данных."""
import pandas as pd
import pytest

from main import load_data, preprocess
from quality import QualityGateError, check_features, check_raw


@pytest.fixture
def raw(data_dir):
    return load_data(data_dir)


def test_clean_data_passes_raw_gate(raw, cfg):
    report = check_raw(raw, cfg["quality_gates"])
    assert report["rows"] == len(raw)
    assert report["null_node_id_share"] == 0


def test_schema_drift_stops_pipeline(raw, cfg):
    with pytest.raises(QualityGateError, match="сдвиг схемы"):
        check_raw(raw.drop(columns=["latency_ms"]), cfg["quality_gates"])


def test_too_many_missing_node_ids_stop_pipeline(raw, cfg):
    broken = raw.copy()
    broken.loc[broken.index[: len(broken) // 10], "node_id"] = None  # 10% > 5%
    with pytest.raises(QualityGateError, match="null_node_id_share"):
        check_raw(broken, cfg["quality_gates"])


def test_duplicates_above_threshold_stop_pipeline(raw, cfg):
    broken = pd.concat([raw, raw.head(len(raw) // 20)], ignore_index=True)  # ~5% дублей
    with pytest.raises(QualityGateError, match="duplicate_share"):
        check_raw(broken, cfg["quality_gates"])


def test_out_of_range_values_only_warn(raw, cfg):
    noisy = raw.copy()
    noisy.loc[noisy.index[: len(noisy) // 20], "load_pct"] = 250
    report = check_raw(noisy, cfg["quality_gates"])
    assert report["warnings"] == ["out_of_range_share"]


def test_feature_gate_passes_and_detects_duplicates(raw, cfg):
    parts, _ = preprocess(raw, cfg)
    report = check_features(parts, cfg["features"], cfg["quality_gates"])
    assert set(report) == {"train", "validation", "test"}
    parts["test"] = pd.concat([parts["test"], parts["test"].head(1)])
    with pytest.raises(QualityGateError, match="повторяются пары"):
        check_features(parts, cfg["features"], cfg["quality_gates"])


def test_feature_gate_detects_missing_feature(raw, cfg):
    parts, _ = preprocess(raw, cfg)
    parts["train"] = parts["train"].drop(columns=["load_mean"])
    with pytest.raises(QualityGateError, match="сдвиг схемы признаков"):
        check_features(parts, cfg["features"], cfg["quality_gates"])


def test_fully_empty_feature_stops_pipeline(raw, cfg):
    parts, _ = preprocess(raw, cfg)
    parts["validation"]["temp_mean"] = float("nan")
    with pytest.raises(QualityGateError, match="temp_mean"):
        check_features(parts, cfg["features"], cfg["quality_gates"])
