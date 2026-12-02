"""Deterministic Decimal currency normalization service with verified FX provider support."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Protocol

import httpx

from config import AppSettings
from schemas import CurrencyConversion, CurrencyConversionSource
from utils.file_io import atomic_write_json
from utils.retry import PermanentAPIError, TransientAPIError
from utils.url_safety import default_dns_resolver, safe_resolve_child, validate_public_url

_FRANKFURTER_ENDPOINT = "https://api.frankfurter.app/latest"


class ExchangeRateProviderProtocol(Protocol):
    """Protocol decoupling currency normalization from live HTTP exchange-rate endpoints."""

    provider_name: str

    def get_rate(self, base_currency: str, target_currency: str) -> tuple[Decimal, datetime]: ...


class InjectedFXRateProvider:
    """Deterministic FX rate lookup dictionary for testing or verified rate injection."""

    def __init__(
        self,
        rates: dict[tuple[str, str], Decimal],
        *,
        provider_name: str = "injected_verified_fx_table",
        observed_at_utc: datetime | None = None,
    ) -> None:
        self.provider_name = provider_name
        self._rates = {(b.upper(), t.upper()): Decimal(str(v)) for (b, t), v in rates.items()}
        self._ts = observed_at_utc or datetime.now(UTC)

    def get_rate(self, base_currency: str, target_currency: str) -> tuple[Decimal, datetime]:
        key = (base_currency.upper(), target_currency.upper())
        if key not in self._rates:
            raise KeyError(f"FX rate not available for {key[0]}->{key[1]}.")
        return self._rates[key], self._ts


class FrankfurterFXProvider:
    """Verified public ECB-backed exchange rate provider via api.frankfurter.app."""

    provider_name = "frankfurter_ecb_api"

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
    ) -> None:
        self._external_client = http_client
        self._dns_resolver = dns_resolver or default_dns_resolver

    def get_rate(self, base_currency: str, target_currency: str) -> tuple[Decimal, datetime]:
        base = base_currency.strip().upper()
        target = target_currency.strip().upper()
        url = f"{_FRANKFURTER_ENDPOINT}?from={base}&to={target}"
        validate_public_url(url, resolver_fn=self._dns_resolver)

        if self._external_client is not None:
            resp = self._external_client.get(url)
        else:
            with httpx.Client(timeout=httpx.Timeout(10.0), follow_redirects=False) as client:
                resp = client.get(url)

        if resp.status_code >= 400:
            raise TransientAPIError(
                f"FX provider HTTP {resp.status_code} for {base}->{target}.",
                status_code=resp.status_code,
            )
        payload = resp.json()
        rates = payload.get("rates", {})
        if target not in rates:
            raise PermanentAPIError(f"FX response missing rate for '{target}'.")
        rate_dec = Decimal(str(rates[target]))
        if rate_dec <= Decimal("0"):
            raise PermanentAPIError(f"Non-positive FX rate received: {rate_dec}")
        return rate_dec, datetime.now(UTC)


class CurrencyConversionService:
    """Handles deterministic Python Decimal FX conversion with caching and full provenance."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        rate_provider: ExchangeRateProviderProtocol | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._provider = rate_provider
        self._logger = logger or logging.getLogger("benzara.currency_conversion")
        self._cache_lock = threading.Lock()
        self._mem_cache: dict[tuple[str, str], tuple[Decimal, str, datetime]] = {}

    def convert(
        self,
        *,
        amount: Decimal,
        original_currency: str,
        target_currency: str | None = None,
        dry_run: bool = False,
    ) -> CurrencyConversion:
        """Convert amount using verified FX rate or identity rule; never guesses rates."""
        src_cur = original_currency.strip().upper()
        tgt_cur = (target_currency or self._settings.competitor_target_currency).strip().upper()
        now = datetime.now(UTC)

        if src_cur == tgt_cur:
            normalized = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return CurrencyConversion(
                original_amount=amount,
                original_currency=src_cur,
                target_currency=tgt_cur,
                conversion_rate=Decimal("1.000000"),
                normalized_amount=normalized,
                conversion_source=CurrencyConversionSource.IDENTITY,
                provider_name="identity",
                conversion_timestamp_utc=now,
                status="identity",
                schema_version=self._settings.competitor_schema_version,
            )

        provider = self._resolve_active_provider(dry_run=dry_run)
        if provider is None:
            return CurrencyConversion(
                original_amount=amount,
                original_currency=src_cur,
                target_currency=tgt_cur,
                conversion_rate=None,
                normalized_amount=None,
                conversion_source=CurrencyConversionSource.UNAVAILABLE,
                provider_name=None,
                conversion_timestamp_utc=None,
                status="failed_missing_rate",
                error=(
                    f"Currency conversion {src_cur}->{tgt_cur} skipped/unavailable "
                    "without verified FX rate."
                ),
                schema_version=self._settings.competitor_schema_version,
            )

        try:
            rate_dec, rate_ts, provider_name = self._get_or_fetch_rate(
                src_cur=src_cur,
                tgt_cur=tgt_cur,
                provider=provider,
            )
            normalized = (amount * rate_dec).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            source_enum = (
                CurrencyConversionSource.INJECTED_RATE_PROVIDER
                if isinstance(provider, InjectedFXRateProvider)
                else CurrencyConversionSource.LIVE_PROVIDER
            )
            return CurrencyConversion(
                original_amount=amount,
                original_currency=src_cur,
                target_currency=tgt_cur,
                conversion_rate=rate_dec.quantize(Decimal("0.000001"), rounding=ROUND_HALF_UP),
                normalized_amount=normalized,
                conversion_source=source_enum,
                provider_name=provider_name,
                conversion_timestamp_utc=rate_ts,
                status="converted",
                schema_version=self._settings.competitor_schema_version,
            )
        except Exception as exc:
            self._logger.warning("FX conversion %s->%s failed: %s", src_cur, tgt_cur, exc)
            return CurrencyConversion(
                original_amount=amount,
                original_currency=src_cur,
                target_currency=tgt_cur,
                conversion_rate=None,
                normalized_amount=None,
                conversion_source=CurrencyConversionSource.UNAVAILABLE,
                provider_name=getattr(provider, "provider_name", None),
                conversion_timestamp_utc=None,
                status="failed_missing_rate",
                error=str(exc),
                schema_version=self._settings.competitor_schema_version,
            )

    def _resolve_active_provider(self, *, dry_run: bool) -> ExchangeRateProviderProtocol | None:
        if self._provider is not None:
            return self._provider
        if dry_run or not self._settings.competitor_enable_live_fx:
            return None
        return FrankfurterFXProvider()

    def _get_or_fetch_rate(
        self,
        *,
        src_cur: str,
        tgt_cur: str,
        provider: ExchangeRateProviderProtocol,
    ) -> tuple[Decimal, datetime, str]:
        cache_key = (src_cur, tgt_cur)
        now = datetime.now(UTC)

        with self._cache_lock:
            mem = self._mem_cache.get(cache_key)
            if mem is not None:
                rate, pname, ts = mem
                if (
                    now - ts
                ).total_seconds() < self._settings.competitor_price_freshness_hours * 3600:
                    return rate, ts, pname

        fx_cache_dir = Path(self._settings.competitor_cache_dir) / "fx"
        cache_file = safe_resolve_child(fx_cache_dir, f"fx_{src_cur}_{tgt_cur}.json")
        if cache_file.is_file() and not isinstance(provider, InjectedFXRateProvider):
            try:
                raw = json.loads(cache_file.read_text(encoding="utf-8"))
                ts = datetime.fromisoformat(str(raw["timestamp_utc"]))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=UTC)
                if (
                    now - ts
                ).total_seconds() < self._settings.competitor_price_freshness_hours * 3600:
                    rate_dec = Decimal(str(raw["rate"]))
                    pname = str(raw["provider"])
                    with self._cache_lock:
                        self._mem_cache[cache_key] = (rate_dec, pname, ts)
                    return rate_dec, ts, pname
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                pass

        rate_dec, rate_ts = provider.get_rate(src_cur, tgt_cur)
        pname = provider.provider_name
        with self._cache_lock:
            self._mem_cache[cache_key] = (rate_dec, pname, rate_ts)
        if not isinstance(provider, InjectedFXRateProvider):
            atomic_write_json(
                cache_file,
                {
                    "base": src_cur,
                    "target": tgt_cur,
                    "rate": str(rate_dec),
                    "provider": pname,
                    "timestamp_utc": rate_ts.isoformat(),
                },
            )
        return rate_dec, rate_ts, pname
