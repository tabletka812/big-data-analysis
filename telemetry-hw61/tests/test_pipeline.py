"""Интеграционные и регрессионные тесты: весь конвейер на синтетических данных."""
import hashlib
import json
import zipfile

import pandas as pd
import pytest

from main import main, run_pipeline
from quality import QualityGateError


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_pipeline_produces_artifacts(data_dir, cfg, tmp_path):
    out = tmp_path / "artifacts"
    metrics = run_pipeline(cfg, data_dir, out)
    with zipfile.ZipFile(out / "run.zip") as archive:
        assert sorted(archive.namelist()) == ["config.json", "features.json", "metrics.json",
                                              "model.joblib"]
        saved = json.loads(archive.read("metrics.json"))
    assert saved["model"] == "LogisticRegression"
    assert saved["quality"]["raw"]["rows"] > 0
    assert 0 <= metrics["threshold"] <= 1
    predictions = pd.read_csv(out / "predictions.csv")
    assert set(predictions["split"]) == {"validation", "test"}
    assert predictions["probability"].between(0, 1).all()
    assert len(predictions) == metrics["rows"]["validation"] + metrics["rows"]["test"]


def test_rerun_is_idempotent(data_dir, cfg, tmp_path):
    out = tmp_path / "artifacts"
    run_pipeline(cfg, data_dir, out)
    first = sha256(out / "run.zip"), sha256(out / "predictions.csv")
    run_pipeline(cfg, data_dir, out)
    assert (sha256(out / "run.zip"), sha256(out / "predictions.csv")) == first
    assert sorted(p.name for p in out.iterdir()) == ["predictions.csv", "run.zip"]


def test_failed_run_keeps_previous_result(data_dir, cfg, tmp_path):
    out = tmp_path / "artifacts"
    run_pipeline(cfg, data_dir, out)
    before = sha256(out / "run.zip")
    with pytest.raises(ValueError):
        run_pipeline(cfg, tmp_path / "missing", out)
    assert sha256(out / "run.zip") == before


def test_quality_gate_stops_before_training(tmp_path, cfg, records):
    from conftest import write_tdg

    for row in records[: len(records) // 5]:
        row["node_id"] = None
    data = write_tdg(tmp_path / "bad", records)
    with pytest.raises(QualityGateError):
        run_pipeline(cfg, data, tmp_path / "artifacts")
    assert not (tmp_path / "artifacts").exists()


def test_threshold_selected_from_grid(data_dir, cfg, tmp_path):
    """Регрессия: порог берётся из сетки конфига, события в test есть."""
    metrics = run_pipeline(cfg, data_dir, tmp_path / "artifacts")
    assert metrics["threshold"] in cfg["alerts"]["thresholds"]
    assert metrics["test"]["event_rate"] > 0


def test_error_mode_without_events_uses_dummy(data_dir, cfg, tmp_path, records):
    cfg["target"]["mode"] = "error"
    cfg["target"]["any_error_min"] = 0.99  # заставить правило квантиля → train без событий
    cfg["target"]["quantile"] = 1.0
    metrics = run_pipeline(cfg, data_dir, tmp_path / "artifacts")
    assert metrics["model"] == "DummyClassifier"


def test_cli_writes_features_parquet(data_dir, tmp_path):
    pytest.importorskip("pyarrow")
    features = tmp_path / "data" / "features.parquet"
    main(["--data-dir", str(data_dir), "--output-dir", str(tmp_path / "artifacts"),
          "--features-path", str(features), "--target", "warning_or_error", "--model", "logistic"])
    table = pd.read_parquet(features)
    assert set(table["split"]) == {"train", "validation", "test"}
    assert {"node_id", "hour_ts", "failure"} <= set(table.columns)
