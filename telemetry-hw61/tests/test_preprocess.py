"""Unit-тесты функций подготовки данных."""
import numpy as np
import pandas as pd
import pytest

from main import aggregate_hours, load_data, preprocess


def raw_frame(rows):
    base = {"level": "INFO", "load_pct": 50, "active_sessions": 10, "error_rate": 0.1,
            "latency_ms": 20, "temperature_c": 40}
    return pd.DataFrame([{**base, **row} for row in rows])


def test_aggregate_drops_duplicates_and_normalizes_node_id():
    raw = raw_frame([
        {"ts": "2025-10-01T10:05:00Z", "node_id": " node-1 "},
        {"ts": "2025-10-01T10:05:00Z", "node_id": " node-1 "},  # полный дубль
        {"ts": "2025-10-01T10:15:00Z", "node_id": "NODE-1", "level": "error"},
        {"ts": "2025-10-01T10:20:00Z", "node_id": "null"},  # пустой идентификатор
    ])
    hourly = aggregate_hours(raw)
    assert list(hourly.index.get_level_values("node_id")) == ["NODE-1"]
    assert hourly["records"].iloc[0] == 2
    assert hourly["errors"].iloc[0] == 1


def test_aggregate_masks_out_of_range_measurements():
    raw = raw_frame([
        {"ts": "2025-10-01T10:05:00Z", "node_id": "n1", "load_pct": 150, "latency_ms": -5},
        {"ts": "2025-10-01T10:10:00Z", "node_id": "n1", "load_pct": 40, "latency_ms": 30},
    ])
    hourly = aggregate_hours(raw)
    assert hourly["load_max"].iloc[0] == 40  # 150% отброшено
    assert hourly["latency_mean"].iloc[0] == 30  # отрицательная задержка отброшена


def test_aggregate_parses_day_first_timestamps():
    raw = raw_frame([
        {"ts": "2025-10-01T10:05:00Z", "node_id": "n1"},
        {"ts": "01.10.2025 10:40", "node_id": "n1"},  # тот же час в формате «день первым»
    ])
    hourly = aggregate_hours(raw)
    assert len(hourly) == 1
    assert hourly.index.get_level_values("hour_ts")[0] == pd.Timestamp("2025-10-01 10:00", tz="UTC")


def test_preprocess_builds_configured_features_and_time_split(data_dir, cfg):
    parts, target = preprocess(load_data(data_dir), cfg)
    assert set(parts) == {"train", "validation", "test"}
    for part in parts.values():
        assert set(cfg["features"]) <= set(part.columns)
        assert part["failure"].isin([0, 1]).all()
    # Метка train наблюдается до начала validation: нет утечки из будущего.
    assert parts["train"]["hour_ts"].max() + pd.Timedelta(hours=1) < parts["validation"]["hour_ts"].min()
    assert parts["validation"]["hour_ts"].max() < parts["test"]["hour_ts"].min()
    assert target["mode"] == "warning_or_error"


def test_label_comes_from_next_hour(cfg):
    hours = pd.date_range("2025-10-01", periods=30, freq="h", tz="UTC")
    rows = [{"ts": h.strftime("%Y-%m-%dT%H:%M:%SZ"), "node_id": "n1",
             "level": "WARN" if i == 5 else "INFO"} for i, h in enumerate(hours)]
    parts, _ = preprocess(raw_frame(rows), cfg)
    table = pd.concat(parts.values())
    positive = table.loc[table["failure"] == 1, "hour_ts"].tolist()
    assert positive == [hours[4]]  # WARN в 05:00 — событие для строки 04:00


def test_preprocess_rejects_unknown_target(data_dir, cfg):
    cfg["target"]["mode"] = "something"
    with pytest.raises(ValueError, match="режим цели"):
        preprocess(load_data(data_dir), cfg)


def test_load_data_reports_missing_fields(tmp_path):
    folder = tmp_path / "raw" / "telemetry" / "dt=2025-10-01"
    folder.mkdir(parents=True)
    (folder / "telemetry.jsonl").write_text('{"ts": "2025-10-01T00:00:00Z", "node_id": "n1"}\n')
    with pytest.raises(ValueError, match="отсутствуют поля"):
        load_data(tmp_path)


def test_load_data_fails_on_empty_folder(tmp_path):
    with pytest.raises(ValueError, match="не найдена телеметрия"):
        load_data(tmp_path)
