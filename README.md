# Прогноз сбоя сетевого узла по телеметрии

Итоговый проект по дисциплине «Аналитика больших данных» (РТК ИТ). Код находится в папке [`telemetry-hw61`](telemetry-hw61).

## Задача

Инженеры эксплуатации узнают о сбое сетевого узла уже после того, как он произошёл. Конвейер по телеметрии узла за текущий и два предыдущих часа оценивает вероятность события в следующем часе и выдаёт список узлов для проверки. Порог тревоги подбирается с учётом цены ошибок (пропуск в 10 раз дороже ложной тревоги) и числа тревог, которое дежурные успевают разобрать за сутки.

- Единица наблюдения: узел × час.
- Признаки: 19 агрегатов нагрузки, сессий, задержки, температуры и ошибок за часы t, t−1, t−2, а также час суток и день недели.
- Метка: в часе t+1 у того же узла есть ERROR (режим `error`) или WARN/WARNING/ERROR (режим `warning_or_error`).
- Разбиение: хронологическое, 60% train / 20% validation / 20% test, пограничные часы исключены, чтобы метка не заглядывала в следующий период.

## Данные

Учебный архив `tdg_S.zip`. После распаковки нужна папка `out`, где лежат `raw/telemetry/dt=…/telemetry.jsonl` (87 файлов) и `late_delivery/telemetry/dt=…/telemetry.jsonl` (3 файла). Всего 1 849 246 записей. Сырые данные в Git не хранятся. Таблица признаков `data/features.parquet` версионируется DVC.

## Структура

```
.github/workflows/ci.yml    CI: тесты и сборка образа на каждый push
telemetry-hw61/
  main.py                   единый сценарий run_pipeline(): load → quality → preprocess → train → evaluate
  quality.py                quality gates для входных данных и признаков
  retry.py                  декоратор @retry с экспоненциальной задержкой
  config.json               все параметры: признаки, доли выборок, модель, пороги, quality gates, retry
  tests/                    pytest: unit, data, интеграционные и регрессионные тесты
  Dockerfile                образ конвейера
  docker-compose.yml        pipeline + loader + db (PostgreSQL) + bi (Metabase)
  docker/load_predictions.sql   загрузка прогнозов в БД и представления для дашборда
  architecture.md / .png    архитектурная схема и обоснование стека
  refactoring_report.md     отчёт по рефакторингу из ноутбука (ДЗ 6.1)
```

## Установка и запуск

Проверенная версия Python — 3.14.

```bash
cd telemetry-hw61
python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
DATA_DIR="$HOME/Downloads/tdg_generator/out"

# Основной рабочий режим: прогноз предупреждения или ошибки, логистическая регрессия
python main.py --data-dir "$DATA_DIR" --target warning_or_error --model logistic \
  --output-dir artifacts/warnings

# Исходная постановка (только ERROR, XGBoost по конфигу)
python main.py --data-dir "$DATA_DIR"
```

Ключи командной строки: `--config`, `--data-dir`, `--output-dir`, `--features-path`, `--no-features`, `--model {logistic,xgboost}`, `--target {error,warning_or_error}`. На macOS для XGBoost может понадобиться `brew install libomp`.

## Артефакты

| Файл | Содержимое |
|---|---|
| `artifacts/…/run.zip` | `model.joblib`, `metrics.json` (модель, порог, TP/FP/FN/TN, Recall, Precision, F1, ROC-AUC, AP, отчёт quality gates), `config.json` запуска, `features.json` |
| `artifacts/…/predictions.csv` | Вероятность события, флаг тревоги и факт для каждой пары «узел × час» validation и test |
| `data/features.parquet` | 19 признаков, метка и выборка для всех 36 065 пар «узел × час» (версионируется DVC) |

Все файлы записываются атомарно: сначала во временный файл, затем `os.replace`. При ошибке предыдущий результат остаётся на месте.

## Результаты на наборе S

| Выборка | Пар «узел × час» | События `error` | События `warning_or_error` |
|---|---:|---:|---:|
| Train | 21 610 | 0 | 213 |
| Validation | 7 232 | 29 | 89 |
| Test | 7 223 | 0 | 63 |

- `error`: все 2 697 записей ERROR приходятся на 6 декабря 2025 года, в train нет ни одного события. Конвейер честно сохраняет константный ориентир `DummyClassifier` и отмечает это в метриках вместо того, чтобы «обучать» модель на одном классе.
- `warning_or_error`, логистическая регрессия: порог 0,40 выбран на validation. На test найдены 63 события из 63 (Recall = 1,0), но ценой 7 060 ложных тревог: Precision = 0,9%, ROC-AUC = 0,519, Average Precision = 0,0114 при доле событий 0,0087. Модель почти не отличается от случайной и для реальных оповещений не годится. Причина — в данных: у узла почти никогда нет телеметрии в соседнем часе (признаки `load_diff` и `latency_diff` пусты в 98% строк), поэтому история узла почти не видна модели.

## Надёжность

**Тесты.** 27 тестов pytest на синтетической телеметрии в формате генератора, реальные данные для них не нужны:

```bash
cd telemetry-hw61 && pytest --cov=. --cov-report=term-missing
```

| Уровень | Что проверяется |
|---|---|
| Unit | Дедупликация и нормализация `node_id`, отбрасывание измерений вне диапазона, разбор дат в двух форматах, метка из следующего часа, отсутствие утечки между выборками, `@retry` |
| Data | Срабатывание quality gates на сдвиг схемы, пустые `node_id`, дубли, пустой признак, дубли пар «узел × час» |
| Интеграционные | Полный `run_pipeline()` и CLI: состав `run.zip`, `predictions.csv`, `features.parquet` |
| Регрессионные и идемпотентность | Повторный запуск даёт тот же SHA-256 артефактов, неудачный запуск не портит предыдущий результат, quality gate останавливает конвейер до обучения |

**Quality gates** (`config.json → quality_gates`):

| Проверка | Порог | Действие |
|---|---|---|
| Сдвиг схемы входа или признаков | любой | Остановить |
| Доля пустых `node_id` | > 5% | Остановить |
| Доля нераспознанных `ts` | > 5% | Остановить |
| Доля полных дублей | > 1% | Остановить |
| Повтор пары «узел × час», не бинарная метка, пересечение периодов | любой | Остановить |
| Признак пуст во всех строках выборки | > 99,9% | Остановить |
| Значения вне диапазона (`load_pct` 0–100, `error_rate` 0–1, `latency_ms` ≥ 0) | > 1% | Предупредить |
| Признак заполнен менее чем в половине строк | > 50% пропусков | Предупредить |

На наборе S входной gate проходит без замечаний (0% пустых `node_id`, дублей и некорректных дат). Gate признаков предупреждает о `load_diff` и `latency_diff`.

**Retries.** Чтение каждого файла обёрнуто в `@retry(attempts=3, base_delay=1, factor=2)`: при ошибке сети или диска (`OSError`) пауза 1 → 2 с, после третьей неудачи конвейер останавливается с кодом 1. Ошибки содержимого (`ValueError`) не повторяются.

**Мониторинг.** Журнал содержит длительность каждого этапа, отчёт quality gates и итоговые метрики. Что отслеживать и что считать алертом:

| Метрика | Источник | Алерт |
|---|---|---|
| Длительность запуска и этапов | журнал `Длительность этапов` | весь запуск > 5 мин (сейчас ≈ 5 с на MacBook) |
| Срабатывание quality gate | код возврата 1, `metrics.json → quality` | любой стоп; предупреждение — в отчёт |
| Доля событий в test относительно train (data drift) | `metrics.json → events, rows` | изменение более чем в 2 раза |
| Recall и Average Precision на test (model drift) | `metrics.json → test` | Recall < 0,8 или AP ниже предыдущего запуска |
| Тревог в сутки | `metrics.json → test.alerts_per_day` | больше `daily_capacity` дежурных |

## Версионирование

| Объект | Инструмент |
|---|---|
| Код и конфигурация | Git, тег `v1.0` |
| Данные (`features.parquet`) | DVC, remote на Google Drive |
| Модель, метрики, параметры | `run.zip`; при `"mlflow": {"enabled": true}` — run в MLflow (`sqlite:///mlflow.db`, эксперимент `telemetry_6.2`) |
| Окружение | `requirements.txt`, Dockerfile |

### DVC

Команды выполняются из корня репозитория. Google блокирует общий OAuth-клиент DVC («This app is blocked»), поэтому нужен свой: в Google Cloud Console включите Google Drive API и создайте OAuth client ID типа Desktop app.

```bash
pip install dvc dvc-gdrive
python telemetry-hw61/main.py --data-dir "$DATA_DIR" --target warning_or_error \
  --model logistic --output-dir telemetry-hw61/artifacts/warnings   # создаёт data/features.parquet
dvc init
dvc add telemetry-hw61/data/features.parquet
dvc remote add -d gdrive gdrive://<ID папки на Google Drive>
dvc remote modify gdrive gdrive_client_id '<client id>'
dvc remote modify gdrive --local gdrive_client_secret '<client secret>'   # секрет не попадает в Git
git add .dvc .dvcignore telemetry-hw61/data/.gitignore telemetry-hw61/data/features.parquet.dvc
git commit -m "DVC: версия features.parquet"
dvc push
```

Получить данные на другой машине: `dvc pull`.

## Docker

Один контейнер:

```bash
cd telemetry-hw61
docker build -t telemetry-hw61 .
docker run --rm -v "$DATA_DIR:/app/data/out:ro" -v "$PWD/artifacts/docker:/app/artifacts" \
  telemetry-hw61 --target warning_or_error --model logistic
```

Всё решение целиком: конвейер, загрузка прогнозов в PostgreSQL и Metabase.

```bash
cd telemetry-hw61
cp .env.example .env        # укажите DATA_DIR и пароль БД
docker compose up --build
```

| Сервис | Что делает |
|---|---|
| `pipeline` | Запускает конвейер, пишет `run.zip`, `predictions.csv`, `features.parquet` в `artifacts/compose` |
| `db` | PostgreSQL 16, порт 5432 |
| `loader` | После успешного `pipeline` загружает прогнозы в таблицу `predictions`, создаёт представления `alerts_daily` и `top_risk_nodes` |
| `bi` | Metabase на http://localhost:3000. Подключение к БД: host `db`, база, пользователь `telemetry`, пароль из `.env` |

## CI/CD

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) на каждый push и pull request: установка зависимостей, `pytest` с покрытием, затем сборка Docker-образа, пробный запуск `--help` и проверка `docker-compose.yml`.

## Схема

[architecture.md](telemetry-hw61/architecture.md) — схема от источников до модели и BI, назначение слоёв и обоснование стека с отечественными альтернативами.

![Архитектура](telemetry-hw61/architecture.png)

## Ограничения и развитие

- На наборе S события редкие и сосредоточены в нескольких днях, поэтому качество модели низкое. Нужен больший период или полный набор с 45 000 узлов.
- Признаки истории почти пусты из-за разрывов телеметрии. Следующий шаг — окна по последним наблюдениям узла вместо календарных часов и признаки из CDR и обращений.
- Оркестрация: разбить `run_pipeline()` на задачи Airflow с ежечасным запуском и перезапуском только упавших шагов.
- Технический мониторинг: метрики длительности и quality gates в Prometheus и Grafana.
