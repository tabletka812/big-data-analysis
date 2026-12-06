-- Загрузка прогнозов конвейера в PostgreSQL для BI. Повторный запуск перезаписывает таблицу.
\set ON_ERROR_STOP on
BEGIN;
CREATE TABLE IF NOT EXISTS predictions (
    node_id     text             NOT NULL,
    hour_ts     timestamptz      NOT NULL,
    split       text             NOT NULL,
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    alert       smallint         NOT NULL,
    failure     smallint         NOT NULL,
    PRIMARY KEY (node_id, hour_ts)
);
TRUNCATE predictions;
\copy predictions FROM '/artifacts/predictions.csv' WITH (FORMAT csv, HEADER true)

-- Готовые представления для дашборда Metabase.
CREATE OR REPLACE VIEW alerts_daily AS
SELECT date_trunc('day', hour_ts) AS day, split,
       count(*)                       AS node_hours,
       sum(alert)                     AS alerts,
       sum(failure)                   AS events,
       sum(alert * failure)           AS caught_events,
       round(avg(probability)::numeric, 4) AS avg_probability
FROM predictions GROUP BY 1, 2;

CREATE OR REPLACE VIEW top_risk_nodes AS
SELECT node_id, max(probability) AS max_probability, sum(alert) AS alerts, sum(failure) AS events
FROM predictions WHERE split = 'test'
GROUP BY node_id ORDER BY max_probability DESC LIMIT 100;
COMMIT;
SELECT count(*) AS loaded_rows FROM predictions;
