"""Повторные попытки с экспоненциальной задержкой для нестабильных операций."""
import functools
import logging
import time

LOG = logging.getLogger(__name__)


def retry(attempts=3, base_delay=1.0, factor=2.0, exceptions=(OSError,), sleep=time.sleep):
    """Повторить вызов при временной ошибке: пауза 1 → 2 → 4 сек.

    Повторяются только ошибки ввода-вывода и сети (OSError, в т.ч. ConnectionError
    и TimeoutError). Ошибки в содержимом данных (ValueError) сразу пробрасываются:
    повтор их не исправит.
    """
    if attempts < 1:
        raise ValueError("attempts должно быть не меньше 1")

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            delay = base_delay
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == attempts:
                        LOG.error("%s: попытка %d/%d неудачна, сдаёмся: %s",
                                  func.__name__, attempt, attempts, exc)
                        raise
                    LOG.warning("%s: попытка %d/%d неудачна (%s), повтор через %.1f с",
                                func.__name__, attempt, attempts, exc, delay)
                    sleep(delay)
                    delay *= factor
        return wrapper
    return decorator
