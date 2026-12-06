"""Прогноз сбоя сетевого узла на следующий час (ДЗ 6.1–6.2)."""
import argparse
import io
import json
import logging
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quality import check_features, check_raw, parse_ts
from retry import retry

LOG = logging.getLogger(__name__)
HOUR = pd.Timedelta(hours=1)
NUMERIC = ["load_pct", "active_sessions", "error_rate", "latency_ms", "temperature_c"]


def read_jsonl(file):
    return pd.read_json(file, lines=True, convert_dates=False, dtype=False)


def load_data(data_dir, retry_cfg=None):
    """Прочитать обе поставки в стабильном порядке, сохранив поля для дедупликации.

    Чтение каждого файла обёрнуто в @retry: сбой сети или диска (OSError)
    повторяется с экспоненциальной задержкой, ошибки содержимого — нет.
    """
    read = retry(**(retry_cfg or {}))(read_jsonl)
    frames = []
    for source in ("raw", "late_delivery"):
        files = sorted((data_dir / source / "telemetry").glob("dt=*/telemetry.jsonl"))
        LOG.info("%s: %d файлов", source, len(files))
        for file in files:
            part = read(file)
            if part.empty:
                continue
            missing = {"ts", "node_id", "level", *NUMERIC} - set(part)
            if missing:
                raise ValueError(f"{file}: отсутствуют поля {sorted(missing)}")
            frames.append(part)
    if not frames:
        raise ValueError(f"В {data_dir} не найдена телеметрия с записями")
    return pd.concat(frames, ignore_index=True)


def aggregate_hours(raw):
    df = raw.drop_duplicates().copy()
    LOG.info("Строк во входе: %d, полных дублей: %d", len(raw), len(raw) - len(df))
    df["node_id"] = df["node_id"].astype("string").str.strip().str.upper()
    df = df.loc[df["node_id"].notna() & ~df["node_id"].isin(["", "NONE", "NAN", "NULL"])].copy()
    df["hour_ts"] = parse_ts(df["ts"]).dt.floor("h")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col, low, high in [("load_pct", 0, 100), ("error_rate", 0, 1)]:
        df[col] = df[col].where(df[col].between(low, high))
    df["latency_ms"] = df["latency_ms"].where(df["latency_ms"] >= 0)
    level = df["level"].astype("string").str.strip().str.lower()
    df["error"] = level.eq("error").fillna(False)
    df["warn"] = level.isin(["warn", "warning"])
    return df.groupby(["node_id", "hour_ts"], observed=True).agg(
        records=("level", "size"), errors=("error", "sum"), warn_share=("warn", "mean"),
        load_mean=("load_pct", "mean"), load_max=("load_pct", "max"),
        sessions_mean=("active_sessions", "mean"), err_rate_mean=("error_rate", "mean"),
        err_rate_max=("error_rate", "max"), latency_mean=("latency_ms", "mean"),
        latency_max=("latency_ms", "max"), temp_mean=("temperature_c", "mean"),
        temp_max=("temperature_c", "max"),
    )


def preprocess(raw, cfg):
    hourly = aggregate_hours(raw)
    hourly["error_share"] = hourly["errors"] / hourly["records"]
    mode = cfg["target"]["mode"]
    if mode not in {"error", "warning_or_error"}:
        raise ValueError(f"Неизвестный режим цели: {mode}")
    target_share = hourly["error_share"]
    if mode == "warning_or_error":
        target_share = target_share + hourly["warn_share"]
    # Совпадение по календарному часу сохраняет разрывы в телеметрии.
    nodes, hours = (hourly.index.get_level_values(k) for k in ("node_id", "hour_ts"))
    next_keys = pd.MultiIndex.from_arrays([nodes, hours + HOUR])
    known = hourly.index.get_indexer(next_keys)
    rows = hourly.loc[known >= 0].copy()
    rows["next_share"] = target_share.to_numpy()[known[known >= 0]]
    if rows.empty:
        raise ValueError("Нет двух последовательных наблюдаемых часов одного узла")
    nodes, hours = (rows.index.get_level_values(k) for k in ("node_id", "hour_ts"))
    prev = hourly.reindex(pd.MultiIndex.from_arrays([nodes, hours - HOUR]))
    prev2 = hourly["errors"].reindex(pd.MultiIndex.from_arrays([nodes, hours - 2 * HOUR]))
    rows["errors_prev1"] = prev["errors"].fillna(0).to_numpy()
    rows.loc[hours == hourly.index.get_level_values("hour_ts").min(), "errors_prev1"] = np.nan
    rows["errors_last3h"] = rows["errors"] + prev["errors"].fillna(0).to_numpy() + prev2.fillna(0).to_numpy()
    for metric in ("load", "latency"):
        rows[f"{metric}_diff"] = rows[f"{metric}_mean"] - prev[f"{metric}_mean"].to_numpy()
    rows["hour"], rows["dow"] = hours.hour, hours.dayofweek
    rows = rows.reset_index().sort_values(["hour_ts", "node_id"], ignore_index=True)
    time = rows["hour_ts"]
    train_part, valid_part = cfg["split"]["train"], cfg["split"]["validation"]
    if not (0 < train_part < train_part + valid_part < 1):
        raise ValueError("Доли train и validation должны оставлять непустой test")
    cuts = time.quantile([train_part, train_part + valid_part]).tolist()
    # Метка строки за t наблюдается в t+1. Пограничный час исключаем.
    train = rows.loc[time + HOUR < cuts[0]].copy()
    valid = rows.loc[(time >= cuts[0]) & (time + HOUR < cuts[1])].copy()
    test = rows.loc[time >= cuts[1]].copy()
    parts = {"train": train, "validation": valid, "test": test}
    if any(part.empty for part in parts.values()):
        raise ValueError("После хронологического разбиения одна из выборок пуста")
    rule = cfg["target"]
    frequency = float(train["next_share"].gt(0).mean())
    cutoff = 0.0
    if mode == "error" and not rule["any_error_min"] <= frequency <= rule["any_error_max"]:
        train_hours = hourly.index.get_level_values("hour_ts") < cuts[0]
        cutoff = float(hourly.loc[train_hours, "error_share"].quantile(rule["quantile"]))
    for name, part in parts.items():
        part["failure"] = part.pop("next_share").gt(cutoff).astype(int)
        LOG.info("%s: %d строк, %d сбоев", name, len(part), part["failure"].sum())
    return parts, {"mode": mode, "next_event_share_above": cutoff, "train_any_event_rate": frequency,
                   "validation_from": str(cuts[0]), "test_from": str(cuts[1])}


def train_model(train, cfg):
    cols, seed = cfg["features"], cfg["random_state"]
    y = train["failure"]
    if y.nunique() == 1:
        LOG.warning("На train только класс %d. Сохранится константный ориентир.", y.iloc[0])
        baseline = DummyClassifier(strategy="prior").fit(train[cols], y)
        return baseline, {"strategy": "prior", "observed_class": int(y.iloc[0])}
    if cfg["model"] == "logistic":
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(random_state=seed, **cfg["logistic"]))
        return model.fit(train[cols], y), cfg["logistic"]
    if cfg["model"] != "xgboost":
        raise ValueError(f"Неизвестная модель: {cfg['model']}")
    from xgboost import XGBClassifier

    settings = cfg["xgboost"]
    model = XGBClassifier(random_state=seed, scale_pos_weight=(y == 0).sum() / y.sum(),
                          **settings["fixed"])
    sample = train.tail(settings["max_search_rows"])
    # Соседние узлы одного часа остаются в одном фолде.
    times = sample["hour_ts"].drop_duplicates().to_numpy()
    folds = []
    for a, b in TimeSeriesSplit(n_splits=settings["folds"]).split(times):
        past = sample["hour_ts"].isin(times[a]) & (sample["hour_ts"] + HOUR < times[b[0]])
        future = sample["hour_ts"].isin(times[b])
        folds.append((np.flatnonzero(past), np.flatnonzero(future)))
    search = RandomizedSearchCV(model, settings["search"], n_iter=settings["n_iter"],
                                scoring="average_precision", cv=folds, random_state=seed,
                                refit=False, n_jobs=1, error_score="raise")
    search.fit(sample[cols], sample["failure"])
    model.set_params(**search.best_params_).fit(train[cols], y)
    return model, search.best_params_


def threshold_metrics(y, prob, threshold, days, cfg):
    alert = prob >= threshold
    tp = int((alert & (y == 1)).sum())
    fp = int((alert & (y == 0)).sum())
    fn = int((~alert & (y == 1)).sum())
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn,
            "tn": int((~alert & (y == 0)).sum()), "recall": tp / max(tp + fn, 1),
            "precision": tp / max(tp + fp, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "alerts_per_day": (tp + fp) / days, "cost": cfg["cost_fn"] * fn + cfg["cost_fp"] * fp}


def event_probability(model, frame):
    probabilities = model.predict_proba(frame)
    if 1 not in model.classes_:
        return np.zeros(len(frame))
    return probabilities[:, list(model.classes_).index(1)]


def evaluate(model, parts, cfg):
    valid, test = parts["validation"], parts["test"]
    settings = cfg["alerts"]
    def days(frame):
        span = frame["hour_ts"].max() - frame["hour_ts"].min()
        return max(span / pd.Timedelta(days=1), 1.0)

    prob = event_probability(model, valid[cfg["features"]])
    capacity = max(settings["min_daily_capacity"],
                   parts["train"]["node_id"].nunique() // settings["nodes_per_alert"])
    table = [threshold_metrics(valid["failure"], prob, t, days(valid), settings)
             for t in settings["thresholds"]]
    allowed = [r for r in table if r["recall"] >= settings["min_recall"] and r["alerts_per_day"] <= capacity]
    chosen = min(allowed or table, key=lambda r: (r["cost"], -r["threshold"]))
    prob = event_probability(model, test[cfg["features"]])
    y = test["failure"]
    metrics = threshold_metrics(y, prob, chosen["threshold"], days(test), settings)
    if not y.any():
        metrics["recall"] = None
    if metrics["tp"] + metrics["fp"] == 0:
        metrics["precision"] = None
    if metrics["tp"] + metrics["fp"] + metrics["fn"] == 0:
        metrics["f1"] = None
    metrics["average_precision"] = float(average_precision_score(y, prob)) if y.any() else None
    metrics["roc_auc"] = float(roc_auc_score(y, prob)) if y.nunique() == 2 else None
    metrics["event_rate"] = float(y.mean())
    return {"threshold": chosen["threshold"], "validation_constraints_met": bool(allowed),
            "daily_capacity": int(capacity), "validation": chosen, "test": metrics,
            "rows": {name: len(part) for name, part in parts.items()},
            "events": {name: int(part["failure"].sum()) for name, part in parts.items()}}


def atomic_write(target, write):
    """Записать файл во временный рядом и атомарно заменить target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False, suffix=target.suffix) as temp:
        path = Path(temp.name)
    try:
        write(path)
        os.replace(path, target)
    finally:
        path.unlink(missing_ok=True)


def save_results(folder, model, cfg, metrics):
    binary = io.BytesIO()
    joblib.dump(model, binary)
    entries = {"model.joblib": binary.getvalue()}
    for name, obj in [("config.json", cfg), ("metrics.json", metrics), ("features.json", cfg["features"])]:
        entries[name] = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False).encode()

    def write(path):
        with ZipFile(path, "w") as archive:
            for name, content in entries.items():
                archive.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
    atomic_write(folder / "run.zip", write)


def feature_table(parts, cfg):
    """Признаки и метка всех выборок одной таблицей — версионируется через DVC."""
    cols = ["node_id", "hour_ts", *cfg["features"], "failure"]
    return pd.concat([part[cols].assign(split=name) for name, part in parts.items()],
                     ignore_index=True)


def predictions_table(model, parts, cfg, threshold):
    """Прогнозы для validation и test — их загружает в БД сервис loader для BI."""
    frames = []
    for name in ("validation", "test"):
        part = parts[name]
        prob = event_probability(model, part[cfg["features"]])
        frames.append(pd.DataFrame({
            "node_id": part["node_id"].astype(str).to_numpy(),
            "hour_ts": part["hour_ts"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").to_numpy(),
            "split": name, "probability": np.round(prob, 6),
            "alert": (prob >= threshold).astype(int), "failure": part["failure"].to_numpy()}))
    return pd.concat(frames, ignore_index=True)


def log_mlflow(cfg, metrics, output_dir):
    """Записать run в MLflow, если библиотека установлена (необязательный шаг)."""
    settings = cfg.get("mlflow") or {}
    if not settings.get("enabled"):
        return
    try:
        import mlflow
    except ImportError:
        LOG.warning("MLflow включён в конфиге, но не установлен: pip install mlflow")
        return
    mlflow.set_tracking_uri(settings["tracking_uri"])
    mlflow.set_experiment(settings["experiment"])
    with mlflow.start_run(run_name=f"{cfg['target']['mode']}-{metrics['model']}"):
        mlflow.log_params({"model": metrics["model"], "target": cfg["target"]["mode"],
                           "threshold": metrics["threshold"], "seed": cfg["random_state"]})
        mlflow.log_metrics({k: v for k, v in metrics["test"].items()
                            if isinstance(v, (int, float)) and not isinstance(v, bool)})
        mlflow.log_artifact(str(output_dir / "run.zip"))


class Stage:
    """Замер длительности этапа для журнала (технический мониторинг)."""

    def __init__(self, name, timings):
        self.name, self.timings = name, timings

    def __enter__(self):
        LOG.info("Этап %s: старт", self.name)
        self.start = time.perf_counter()

    def __exit__(self, *exc):
        self.timings[self.name] = round(time.perf_counter() - self.start, 2)
        if exc[0] is None:
            LOG.info("Этап %s: %.2f с", self.name, self.timings[self.name])


def run_pipeline(cfg, data_dir, output_dir, features_path=None):
    """Единый сценарий: загрузка → проверки → признаки → обучение → оценка → артефакты."""
    gates, timings = cfg["quality_gates"], {}
    with Stage("load_data", timings):
        raw = load_data(data_dir, cfg.get("retry"))
    with Stage("quality_raw", timings):
        raw_report = check_raw(raw, gates)
    with Stage("preprocess", timings):
        parts, target = preprocess(raw, cfg)
        del raw
    with Stage("quality_features", timings):
        feature_report = check_features(parts, cfg["features"], gates)
    if features_path is not None:
        with Stage("save_features", timings):
            table = feature_table(parts, cfg)
            atomic_write(features_path, lambda path: table.to_parquet(path, index=False))
            LOG.info("Признаки: %s (%d строк)", features_path, len(table))
    with Stage("train_model", timings):
        model, params = train_model(parts["train"], cfg)
    with Stage("evaluate", timings):
        metrics = evaluate(model, parts, cfg)
    actual_model = (model.steps[-1][1] if hasattr(model, "steps") else model).__class__.__name__
    metrics.update(model=actual_model, requested_model=cfg["model"], parameters=params,
                   target=target, quality={"raw": raw_report, "features": feature_report})
    with Stage("save_results", timings):
        save_results(output_dir, model, cfg, metrics)
        predictions = predictions_table(model, parts, cfg, metrics["threshold"])
        atomic_write(output_dir / "predictions.csv",
                     lambda path: predictions.to_csv(path, index=False))
    log_mlflow(cfg, metrics, output_dir)
    LOG.info("Длительность этапов, с: %s", timings)
    LOG.info("Сохранено: %s. Порог: %.2f, AP: %s", output_dir / "run.zip",
             metrics["threshold"], metrics["test"]["average_precision"])
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--data-dir", type=Path, help="Папка out после распаковки tdg_S.zip")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--features-path", type=Path, help="Куда сохранить features.parquet")
    parser.add_argument("--no-features", action="store_true", help="Не сохранять features.parquet")
    parser.add_argument("--model", choices=["logistic", "xgboost"])
    parser.add_argument("--target", choices=["error", "warning_or_error"])
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    for key in ("data_dir", "output_dir", "model"):
        if getattr(args, key) is not None:
            cfg[key] = str(getattr(args, key))
    if args.target:
        cfg["target"]["mode"] = args.target
    base = args.config.resolve().parent
    data_dir = args.data_dir.resolve() if args.data_dir else base / cfg["data_dir"]
    output_dir = args.output_dir.resolve() if args.output_dir else base / cfg["output_dir"]
    features_path = None
    if not args.no_features:
        features_path = (args.features_path.resolve() if args.features_path
                         else base / cfg["features_path"])
    return run_pipeline(cfg, data_dir, output_dir, features_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(asctime)s %(message)s")
    try:
        main()
    except Exception:
        LOG.exception("Конвейер остановлен")
        raise SystemExit(1)
