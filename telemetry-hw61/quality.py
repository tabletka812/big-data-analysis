"""Quality gates: проверки входной телеметрии и итоговой таблицы признаков.

Нарушение жёсткого порога останавливает конвейер (QualityGateError).
Мягкие пороги только пишут предупреждение в журнал и в отчёт.
"""
import logging

import pandas as pd

LOG = logging.getLogger(__name__)
REQUIRED_RAW = ["ts", "node_id", "level", "load_pct", "active_sessions", "error_rate",
                "latency_ms", "temperature_c"]
RANGES = {"load_pct": (0, 100), "error_rate": (0, 1), "latency_ms": (0, None)}
MISSING_IDS = {"", "NONE", "NAN", "NULL"}


def parse_ts(values):
    """ISO-формат с годом в начале, остальные форматы курса — с днём в начале."""
    ts = pd.to_datetime(values, format="ISO8601", errors="coerce", utc=True)
    bad = ts.isna()
    if bad.any():
        ts.loc[bad] = pd.to_datetime(values.loc[bad], format="mixed", dayfirst=True,
                                     errors="coerce", utc=True)
    return ts


class QualityGateError(ValueError):
    """Данные не прошли обязательную проверку качества."""


def _share(mask):
    return float(mask.mean()) if len(mask) else 0.0


def _stop(message):
    LOG.error("Quality gate: %s", message)
    raise QualityGateError(message)


def check_raw(raw, gates):
    """Проверить сырые записи до очистки. Возвращает отчёт для metrics.json."""
    missing = sorted(set(REQUIRED_RAW) - set(raw.columns))
    if missing:
        _stop(f"сдвиг схемы: нет колонок {missing}")
    if raw.empty:
        _stop("во входных данных нет записей")

    node = raw["node_id"].astype("string").str.strip().str.upper()
    null_node = _share(node.isna() | node.isin(MISSING_IDS))
    bad_ts = _share(parse_ts(raw["ts"]).isna())
    duplicates = _share(raw.duplicated())
    out_of_range = 0
    for col, (low, high) in RANGES.items():
        value = pd.to_numeric(raw[col], errors="coerce")
        broken = value.lt(low) if low is not None else pd.Series(False, index=value.index)
        if high is not None:
            broken |= value.gt(high)
        out_of_range += int(broken.sum())
    anomalies = out_of_range / len(raw)

    report = {"rows": int(len(raw)), "null_node_id_share": round(null_node, 6),
              "bad_ts_share": round(bad_ts, 6), "duplicate_share": round(duplicates, 6),
              "out_of_range_share": round(anomalies, 6)}
    for key, limit in [("null_node_id_share", gates["max_null_node_share"]),
                       ("bad_ts_share", gates["max_bad_ts_share"]),
                       ("duplicate_share", gates["max_duplicate_share"])]:
        if report[key] > limit:
            _stop(f"{key} = {report[key]:.4f} больше порога {limit}")
    if anomalies > gates["warn_out_of_range_share"]:
        LOG.warning("Quality gate: доля значений вне диапазона %.4f больше %.4f",
                    anomalies, gates["warn_out_of_range_share"])
        report["warnings"] = ["out_of_range_share"]
    LOG.info("Quality gate (вход) пройден: %s", report)
    return report


def check_features(parts, features, gates):
    """Проверить таблицу признаков после preprocess."""
    report = {}
    for name, part in parts.items():
        missing = sorted(set(features + ["node_id", "hour_ts", "failure"]) - set(part.columns))
        if missing:
            _stop(f"{name}: сдвиг схемы признаков, нет {missing}")
        if part.duplicated(["node_id", "hour_ts"]).any():
            _stop(f"{name}: повторяются пары (node_id, hour_ts)")
        if not part["failure"].isin([0, 1]).all():
            _stop(f"{name}: метка failure не бинарная")
        nulls = part[features].isna().mean()
        worst = nulls.idxmax()
        # Полностью пустой признак модель не сможет использовать: это поломка, а не шум.
        if nulls[worst] > gates["max_feature_null_share"]:
            _stop(f"{name}: доля пропусков в {worst} = {nulls[worst]:.4f}")
        sparse = sorted(nulls.index[nulls > gates["warn_feature_null_share"]])
        if sparse:
            LOG.warning("Quality gate: %s, редко заполненные признаки %s", name, sparse)
        report[name] = {"rows": int(len(part)), "events": int(part["failure"].sum()),
                        "max_feature_null_share": round(float(nulls[worst]), 6),
                        "sparse_features": sparse}
    # Защита от утечки: периоды идут строго друг за другом.
    order = ["train", "validation", "test"]
    for left, right in zip(order, order[1:]):
        if parts[left]["hour_ts"].max() >= parts[right]["hour_ts"].min():
            _stop(f"периоды {left} и {right} пересекаются по времени")
    LOG.info("Quality gate (признаки) пройден: %s", report)
    return report
