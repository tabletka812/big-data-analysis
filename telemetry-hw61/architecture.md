# Архитектура решения

От источников телеметрии до сохранённой модели и BI-слоя. Картинка: [architecture.png](architecture.png), исходник схемы — блок Mermaid ниже (GitHub отрисовывает его сам).

![Архитектура](architecture.png)

```mermaid
flowchart LR
    subgraph SRC["Источники"]
        R["raw/telemetry<br/>87 дневных JSONL"]
        D["late_delivery/telemetry<br/>3 опоздавших файла"]
    end
    subgraph PIPE["Конвейер main.py · run_pipeline()"]
        L["load_data<br/>@retry 1→2→4 с"]
        Q1{{"Quality gate: вход<br/>схема · пустые node_id · ts · дубли"}}
        P["preprocess<br/>узел × час, 19 признаков,<br/>метка из часа t+1"]
        Q2{{"Quality gate: признаки<br/>схема · уникальность · утечка"}}
        T["train_model<br/>LogReg / XGBoost"]
        E["evaluate<br/>порог на validation,<br/>метрики на test"]
    end
    subgraph STORE["Артефакты и версии"]
        F[("data/features.parquet")]
        G[("Google Drive<br/>DVC remote")]
        A[("artifacts/run.zip<br/>модель · метрики · конфиг")]
        C[("predictions.csv")]
    end
    subgraph BI["Docker Compose"]
        LD["loader · psql"]
        DB[("PostgreSQL 16")]
        MB["Metabase<br/>:3000"]
    end
    R --> L
    D --> L
    L --> Q1 --> P --> Q2
    Q2 --> F
    F -. "dvc push" .-> G
    Q2 --> T --> E
    E --> A
    E --> C
    C --> LD --> DB --> MB
    Q1 -. "нарушение порога: стоп, exit 1" .-> X["журнал ошибок"]
    Q2 -.-> X
```

| Слой | Что происходит | Технологии |
|---|---|---|
| Источники | Дневные файлы генератора: обычные поставки `out/raw/telemetry` и опоздавшие `out/late_delivery/telemetry`. В контейнере корень данных — `/app/data/out` (только чтение). | JSONL |
| Сбор | `load_data` читает файлы в фиксированном порядке. Чтение каждого файла обёрнуто в `@retry`: ошибка ввода-вывода или сети повторяется через 1, 2, 4 с, ошибка содержимого — нет. | pandas, `retry.py` |
| Контроль качества | Два quality gate (`quality.py`). На входе: схема, доля пустых `node_id` ≤ 5%, нераспознанных `ts` ≤ 5%, полных дублей ≤ 1%; значения вне диапазона > 1% — предупреждение. После подготовки: схема 19 признаков, уникальность пары «узел × час», бинарная метка, полностью пустой признак, пересечение периодов train/validation/test. Нарушение останавливает конвейер с кодом 1 до обучения. | pandas |
| Обработка | `preprocess` агрегирует записи по узлу и часу, строит 19 признаков по часам t, t−1, t−2 и метку из часа t+1, делит данные хронологически 60/20/20. | pandas |
| Хранение признаков | Таблица признаков всех выборок сохраняется в `data/features.parquet` и версионируется DVC с remote на Google Drive. | Parquet, DVC |
| ML | `train_model` обучает логистическую регрессию или XGBoost (поиск гиперпараметров на временных фолдах). Если в train один класс — константный ориентир. `evaluate` выбирает порог на validation по цене ошибок и нагрузке на дежурных и считает метрики на test. | scikit-learn, XGBoost |
| Артефакты | `run.zip` (модель, метрики, конфиг, список признаков) и `predictions.csv` пишутся атомарно: сначала во временный файл, затем `os.replace`. Повторный запуск даёт байт-в-байт тот же результат. При включённом `mlflow.enabled` run записывается в MLflow (`sqlite:///mlflow.db`). | joblib, MLflow (опц.) |
| BI | В Docker Compose сервис `loader` загружает прогнозы в PostgreSQL и создаёт представления `alerts_daily` и `top_risk_nodes`. Metabase на порту 3000 строит по ним дашборд. | PostgreSQL 16, Metabase |
| CI/CD | GitHub Actions на каждый push: pytest с покрытием, сборка Docker-образа, проверка `docker-compose.yml`. | GitHub Actions, Docker |

## Обоснование стека и отечественные альтернативы

| Слой | Выбрано | Почему | Отечественная альтернатива |
|---|---|---|---|
| Обработка | pandas | Набор S — 1,85 млн записей, помещается в память одной машины; Spark дал бы накладные расходы без выигрыша | Arenadata Streaming / Spark (open-source) для полного объёма 45 000 узлов |
| Хранение | Parquet + PostgreSQL | Колоночный формат для признаков, реляционная БД для витрины прогнозов | ClickHouse, Greenplum (Arenadata DB) |
| BI | Metabase | Open-source, поднимается одним контейнером | Yandex DataLens, Visiology |
| Версии и ML | Git, DVC, MLflow | Открытые инструменты, воспроизводимость кода, данных и модели | MLflow (open-source), отечественные MLOps-платформы |
| Оркестрация | единый `run_pipeline()` + Docker Compose | Для учебного объёма достаточно одного сценария | Airflow (open-source): задачи load → quality → preprocess → train → evaluate → publish, ежечасный запуск |
