"""Bounded retry utilities with exponential backoff, full jitter, and Retry-After support."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass


class PermanentAPIError(RuntimeError):
    """Non-retryable upstream failure (authentication, invalid request, model missing)."""


class AuthenticationAPIError(PermanentAPIError):
    """API credentials rejected (401/403)."""


class ModelUnavailableError(PermanentAPIError):
    """Configured Gemini model is missing or unsupported for the requested capability."""


class InvalidResponseError(RuntimeError):
    """Upstream returned malformed, unparseable, or schema-invalid output."""


class TransientAPIError(RuntimeError):
    """Retryable upstream error (rate limit 429, 5xx service error, timeout, network error)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        quota_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        self.quota_exhausted = quota_exhausted


@dataclass(frozen=True)
class RetryOutcome[T]:
    """Result container returning both value and retry telemetry."""

    value: T
    attempts: int
    retries: int


def compute_backoff_delay(
    *,
    retry_index: int,
    base_delay_seconds: float,
    max_delay_seconds: float,
    retry_after_seconds: float | None = None,
) -> float:
    """Compute bounded wait duration with full jitter, honoring Retry-After when supplied."""
    exp_cap = min(max_delay_seconds, base_delay_seconds * (2**retry_index))
    jittered = random.uniform(0.5 * exp_cap, exp_cap)  # noqa: S311
    if retry_after_seconds is not None and retry_after_seconds > 0:
        return min(max_delay_seconds, max(jittered, retry_after_seconds))
    return jittered


def execute_with_retry[T](
    operation: Callable[[int], T],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 1.5,
    max_delay_seconds: float = 30.0,
    logger: logging.Logger | None = None,
    operation_label: str = "api_call",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RetryOutcome[T]:
    """Execute operation(attempt_number) with bounded retries on TransientAPIError."""
    max_attempts = max(1, max_retries + 1)
    last_exc: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            result = operation(attempt)
            return RetryOutcome(value=result, attempts=attempt, retries=attempt - 1)
        except PermanentAPIError:
            raise
        except TransientAPIError as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            delay = compute_backoff_delay(
                retry_index=attempt - 1,
                base_delay_seconds=base_delay_seconds,
                max_delay_seconds=max_delay_seconds,
                retry_after_seconds=exc.retry_after_seconds,
            )
            if logger is not None:
                logger.warning(
                    "%s transient failure on attempt %d/%d (%s); retrying in %.2fs.",
                    operation_label,
                    attempt,
                    max_attempts,
                    exc,
                    delay,
                )
            sleep_fn(delay)

    assert last_exc is not None
    raise last_exc
