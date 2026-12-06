# ДЗ 6.1 · Конвейер прогноза сетевых событий

> Это описание этапа ДЗ 6.1. Актуальная инструкция по проекту (тесты, DVC, Docker Compose, CI) — в [README в корне репозитория](../README.md).

По телеметрии одного узла за текущий и два предыдущих часа проект оценивает вероятность события в следующем часе. Основа — подготовка телеметрии из ДЗ6 и моделирование из ДЗ8 в `Big_data_analytics_hw1-9.ipynb`. Единица наблюдения — узел за час. Историю предыдущих домашних работ запускать не требуется.

## Данные

Нужен учебный архив `tdg_S.zip`. Распакуйте его и укажите папку `out`, внутри которой находятся `raw/telemetry/dt=…/telemetry.jsonl` и `late_delivery/telemetry/dt=…/telemetry.jsonl`. CDR и обращения в поддержку этому конвейеру не требуются. В примерах ниже переменная указывает на расположение распакованных данных на Mac автора.

## Установка и запуск

Откройте терминал в папке с `main.py`. Проверенная версия Python — 3.14.3.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
DATA_DIR="$HOME/Downloads/tdg_generator/out"
python main.py --data-dir "$DATA_DIR"
```

Без аргументов конвейер читает `data/out` рядом с `config.json`. Через `--config` можно указать другой конфиг. В журнале терминала видны число файлов и строк, распределение классов, этап обучения, порог и место сохранения результата.

| Режим | Что считается событием | Поведение на учебном наборе S |
|---|---|---|
| `error` (по умолчанию) | Ошибки уровня ERROR в следующем часе. Правило выбора границы доли ошибок перенесено из ДЗ8 и рассчитывается по обучающему периоду. | Все ERROR сосредоточены 6 декабря. В train только класс 0. Конвейер сохраняет постоянный прогноз 0 и явно отмечает в метриках `DummyClassifier`. |
| `warning_or_error` (дополнительная проверка) | Хотя бы одна запись WARN, WARNING или ERROR в следующем часе | В train есть оба класса. Приведённая ниже команда обучает логистическую регрессию с заполнением пропусков и масштабированием, как в ДЗ8. |

```bash
python main.py --data-dir "$DATA_DIR" --target warning_or_error \
  --model logistic --output-dir artifacts/warnings
```

В конфиге основной алгоритм — XGBoost. Если train содержит оба класса и выбран XGBoost, выполняется подбор гиперпараметров по средней точности (Average Precision) с тремя временными фолдами. На macOS для загрузки самой библиотеки XGBoost может потребоваться OpenMP (`brew install libomp`). В Docker зависимость установлена через `libgomp1`.

## Сборка и запуск в Docker

Включите Docker Desktop. Выполните команды из папки проекта. Первая команда запуска контейнера проверяет исходную постановку, вторая — весь путь с обучением логистической регрессии. Данные монтируются только для чтения, результаты сохраняются на компьютере.

```bash
DATA_DIR="$HOME/Downloads/tdg_generator/out"
mkdir -p artifacts/docker
docker build -t telemetry-hw61 .
docker run --rm -v "$DATA_DIR:/app/data/out:ro" \
  -v "$PWD/artifacts/docker:/app/artifacts" telemetry-hw61
docker run --rm -v "$DATA_DIR:/app/data/out:ro" \
  -v "$PWD/artifacts/docker:/app/artifacts" telemetry-hw61 \
  --target warning_or_error --model logistic --output-dir /app/artifacts/warnings
unzip -p artifacts/docker/run.zip metrics.json
unzip -p artifacts/docker/warnings/run.zip metrics.json
```

## Результаты и проверка

Каждый успешный запуск публикует один `run.zip` в выбранной папке. Оба архива от контрольного запуска на исходных данных включены в раздаточную копию проекта.

| Внутри run.zip | Содержимое |
|---|---|
| `model.joblib` | Обученная модель или константный ориентир. У логистической регрессии сюда же входят медианы и скалер. |
| `features.json` | Названия 19 признаков в порядке, используемом моделью. |
| `metrics.json` | Фактический алгоритм, определение события, границы выборок, количество событий, порог, ошибки и метрики. |
| `config.json` | Конфигурация этого запуска с учётом аргументов командной строки. |

Проверка повторного запуска рабочего примера в том же окружении:

```bash
shasum -a 256 artifacts/warnings/run.zip > /tmp/hw61-warnings.sha256
python main.py --data-dir "$DATA_DIR" --target warning_or_error \
  --model logistic --output-dir artifacts/warnings
shasum -a 256 -c /tmp/hw61-warnings.sha256
```

Схема этапов приведена в [architecture.md](architecture.md). Числа контрольного запуска и ограничения интерпретации — в [refactoring_report.md](refactoring_report.md).
