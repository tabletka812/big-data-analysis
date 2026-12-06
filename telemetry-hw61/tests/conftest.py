"""Синтетическая телеметрия в формате генератора tdg: тестам не нужен tdg_S.zip."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


@pytest.fixture(scope="session")
def base_config():
    return json.loads((PROJECT / "config.json").read_text(encoding="utf-8"))


@pytest.fixture
def cfg(base_config):
    """Быстрый режим: логистическая регрессия на предупреждениях."""
    config = copy.deepcopy(base_config)
    config["model"] = "logistic"
    config["target"]["mode"] = "warning_or_error"
    config["retry"] = {"attempts": 2, "base_delay": 0.0}
    return config


def make_records(nodes=12, days=6, per_hour=3, seed=0):
    """Записи по нескольким узлам: ~10% WARN, редкие ERROR, пара «грязных» строк."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-10-01", tz="UTC")
    rows = []
    for hour in range(days * 24):
        for node in range(nodes):
            if rng.random() < 0.05:  # пропуски в телеметрии, как в реальной поставке
                continue
            for k in range(per_hour):
                ts = start + pd.Timedelta(hours=hour, minutes=10 * k + node % 7)
                level = rng.choice(["INFO", "WARN", "ERROR"], p=[0.88, 0.10, 0.02])
                rows.append({
                    "ts": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "node_id": f"node-{node:03d}",
                    "level": str(level), "load_pct": round(float(rng.uniform(5, 95)), 2),
                    "active_sessions": int(rng.integers(0, 500)),
                    "error_rate": round(float(rng.uniform(0, 0.2)), 4),
                    "latency_ms": round(float(rng.gamma(2, 20)), 1),
                    "temperature_c": round(float(rng.normal(45, 5)), 1)})
    return rows


def write_tdg(root, rows):
    """Разложить записи по dt=…/telemetry.jsonl; последний день — в late_delivery."""
    frame = pd.DataFrame(rows)
    days = frame["ts"].str[:10]
    last = days.max()
    for day, part in frame.groupby(days):
        source = "late_delivery" if day == last else "raw"
        folder = root / source / "telemetry" / f"dt={day}"
        folder.mkdir(parents=True, exist_ok=True)
        part.to_json(folder / "telemetry.jsonl", orient="records", lines=True, force_ascii=False)
    return root


@pytest.fixture
def records():
    return make_records()


@pytest.fixture
def data_dir(tmp_path, records):
    return write_tdg(tmp_path / "out", records)
