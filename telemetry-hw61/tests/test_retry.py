"""Повторные попытки: временный сбой не роняет конвейер, ошибка данных не повторяется."""
import pytest

import main
from retry import retry


def test_retry_recovers_with_exponential_delays():
    calls, pauses = [], []

    @retry(attempts=4, base_delay=1, factor=2, sleep=pauses.append)
    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("сеть недоступна")
        return "ok"

    assert flaky() == "ok"
    assert len(calls) == 3
    assert pauses == [1, 2]


def test_retry_gives_up_after_last_attempt():
    pauses = []

    @retry(attempts=3, base_delay=1, sleep=pauses.append)
    def broken():
        raise TimeoutError("таймаут")

    with pytest.raises(TimeoutError):
        broken()
    assert pauses == [1, 2]


def test_retry_does_not_repeat_data_errors():
    calls = []

    @retry(attempts=3, base_delay=0)
    def bad_data():
        calls.append(1)
        raise ValueError("битый JSON")

    with pytest.raises(ValueError):
        bad_data()
    assert len(calls) == 1


def test_load_data_survives_transient_read_error(data_dir, monkeypatch):
    original, failed = main.read_jsonl, []

    def unstable(file):
        if not failed:
            failed.append(file)
            raise OSError("сетевой диск недоступен")
        return original(file)

    monkeypatch.setattr(main, "read_jsonl", unstable)
    raw = main.load_data(data_dir, {"attempts": 2, "base_delay": 0})
    assert failed and len(raw) > 0
