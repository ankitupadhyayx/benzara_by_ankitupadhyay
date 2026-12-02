"""Safe, robots-aware, SSRF-protected webpage fetcher for competitor product verification."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx

from config import AppSettings
from schemas import CompetitorVerificationStatus
from utils.retry import PermanentAPIError, TransientAPIError, execute_with_retry
from utils.url_safety import (
    MAX_REDIRECT_HOPS,
    OversizedDownloadError,
    UnsafeURLError,
    default_dns_resolver,
    extract_domain,
    normalize_canonical_url,
    validate_public_url,
)

_USER_AGENT = "BenzaraCommerceAuditBot/1.0 (+https://example.org/compliance)"

_CHALLENGE_MARKERS: tuple[str, ...] = (
    "cf-browser-verification",
    "attention required! | cloudflare",
    "verify you are human",
    "g-recaptcha",
    "hcaptcha",
    "enable javascript and cookies to continue",
    "robot or human?",
    "access denied | blocked",
)

_ALLOWED_TEXT_MIME_PREFIXES: tuple[str, ...] = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
)


@dataclass(frozen=True)
class FetchedPageOutcome:
    """Result of fetching (or safely blocking/declining) a competitor URL."""

    candidate_id: str
    requested_url: str
    final_url: str | None
    canonical_url: str | None
    domain: str
    http_status_code: int | None
    access_status: str
    verification_hint: CompetitorVerificationStatus
    html_text: str | None
    retrieved_timestamp_utc: datetime
    last_modified_header: str | None = None
    error_reason: str | None = None


class CompetitorSourceService:
    """Fetches competitor webpages strictly respecting SSRF, redirects, robots.txt & rate limits."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._external_client = http_client
        self._dns_resolver = dns_resolver or default_dns_resolver
        self._sleep_fn = sleep_fn
        self._logger = logger or logging.getLogger("benzara.competitor_source")
        self._robots_cache: dict[str, RobotFileParser | None] = {}
        self._robots_lock = threading.Lock()
        self._domain_last_request: dict[str, float] = {}
        self._rate_lock = threading.Lock()

    def fetch_candidate_page(self, *, candidate_id: str, url: str) -> FetchedPageOutcome:
        """Safely validate, rate-limit, verify robots.txt, and fetch HTML from candidate URL."""
        now = datetime.now(UTC)
        clean_url = url.strip()
        domain = extract_domain(clean_url) or "unknown"

        try:
            validate_public_url(clean_url, resolver_fn=self._dns_resolver)
        except UnsafeURLError as exc:
            return FetchedPageOutcome(
                candidate_id=candidate_id,
                requested_url=clean_url,
                final_url=None,
                canonical_url=None,
                domain=domain,
                http_status_code=None,
                access_status="ssrf_blocked",
                verification_hint=CompetitorVerificationStatus.REJECTED,
                html_text=None,
                retrieved_timestamp_utc=now,
                error_reason=str(exc),
            )
        except TransientAPIError as exc:
            return FetchedPageOutcome(
                candidate_id=candidate_id,
                requested_url=clean_url,
                final_url=None,
                canonical_url=None,
                domain=domain,
                http_status_code=None,
                access_status="dns_error",
                verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                html_text=None,
                retrieved_timestamp_utc=now,
                error_reason=str(exc),
            )

        timeout = httpx.Timeout(
            connect=min(10.0, self._settings.competitor_page_timeout_seconds),
            read=self._settings.competitor_page_timeout_seconds,
            write=10.0,
            pool=10.0,
        )

        def _perform_attempt(_attempt: int) -> FetchedPageOutcome:
            if self._external_client is not None:
                return self._execute_safe_fetch(
                    client=self._external_client,
                    candidate_id=candidate_id,
                    start_url=clean_url,
                )
            with httpx.Client(
                timeout=timeout,
                follow_redirects=False,
                headers={"User-Agent": _USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
            ) as client:
                return self._execute_safe_fetch(
                    client=client,
                    candidate_id=candidate_id,
                    start_url=clean_url,
                )

        try:
            outcome = execute_with_retry(
                _perform_attempt,
                max_retries=min(2, self._settings.max_retries),
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=min(15.0, self._settings.retry_max_delay_seconds),
                logger=self._logger,
                operation_label=f"fetch_page[cand={candidate_id}, dom={domain}]",
                sleep_fn=self._sleep_fn,
            )
            return outcome.value
        except UnsafeURLError as exc:
            return FetchedPageOutcome(
                candidate_id=candidate_id,
                requested_url=clean_url,
                final_url=None,
                canonical_url=None,
                domain=domain,
                http_status_code=None,
                access_status="ssrf_blocked",
                verification_hint=CompetitorVerificationStatus.REJECTED,
                html_text=None,
                retrieved_timestamp_utc=datetime.now(UTC),
                error_reason=str(exc),
            )
        except (PermanentAPIError, TransientAPIError) as exc:
            return FetchedPageOutcome(
                candidate_id=candidate_id,
                requested_url=clean_url,
                final_url=None,
                canonical_url=None,
                domain=domain,
                http_status_code=None,
                access_status="fetch_failed",
                verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                html_text=None,
                retrieved_timestamp_utc=datetime.now(UTC),
                error_reason=str(exc),
            )

    def _execute_safe_fetch(
        self,
        *,
        client: httpx.Client,
        candidate_id: str,
        start_url: str,
    ) -> FetchedPageOutcome:
        current_url = start_url
        max_bytes = self._settings.competitor_max_page_bytes

        for _ in range(MAX_REDIRECT_HOPS + 1):
            validate_public_url(current_url, resolver_fn=self._dns_resolver)
            cur_domain = extract_domain(current_url)

            # Check robots.txt BEFORE hitting destination PDP (skip Google redirect hop only)
            is_google_redirect = "vertexaisearch.cloud.google.com" in cur_domain
            if self._settings.competitor_respect_robots_txt and not is_google_redirect:
                allowed = self._check_robots_allowed(client=client, url=current_url)
                if not allowed:
                    return FetchedPageOutcome(
                        candidate_id=candidate_id,
                        requested_url=start_url,
                        final_url=current_url,
                        canonical_url=normalize_canonical_url(current_url),
                        domain=cur_domain,
                        http_status_code=None,
                        access_status="robots_blocked",
                        verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                        html_text=None,
                        retrieved_timestamp_utc=datetime.now(UTC),
                        error_reason=f"Blocked politely by robots.txt policy on '{cur_domain}'.",
                    )

            self._throttle_domain(cur_domain)
            try:
                with client.stream("GET", current_url) as resp:
                    if 300 <= resp.status_code < 400:
                        loc = resp.headers.get("Location")
                        if not loc:
                            raise PermanentAPIError(
                                f"HTTP {resp.status_code} redirect missing Location header."
                            )
                        current_url = urljoin(current_url, loc.strip())
                        continue

                    now = datetime.now(UTC)
                    canon = normalize_canonical_url(current_url)
                    if resp.status_code in (502, 503, 504):
                        raise TransientAPIError(
                            f"Transient HTTP {resp.status_code} from '{cur_domain}'.",
                            status_code=resp.status_code,
                        )
                    if resp.status_code == 429:
                        return FetchedPageOutcome(
                            candidate_id=candidate_id,
                            requested_url=start_url,
                            final_url=current_url,
                            canonical_url=canon,
                            domain=cur_domain,
                            http_status_code=429,
                            access_status="rate_limited_429",
                            verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                            html_text=None,
                            retrieved_timestamp_utc=now,
                            error_reason=f"HTTP 429 rate limited by '{cur_domain}'.",
                        )
                    if resp.status_code in (401, 403):
                        return FetchedPageOutcome(
                            candidate_id=candidate_id,
                            requested_url=start_url,
                            final_url=current_url,
                            canonical_url=canon,
                            domain=cur_domain,
                            http_status_code=resp.status_code,
                            access_status=f"forbidden_{resp.status_code}",
                            verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                            html_text=None,
                            retrieved_timestamp_utc=now,
                            error_reason=(
                                f"Access restricted (HTTP {resp.status_code}) on '{cur_domain}'."
                            ),
                        )
                    if resp.status_code >= 400:
                        return FetchedPageOutcome(
                            candidate_id=candidate_id,
                            requested_url=start_url,
                            final_url=current_url,
                            canonical_url=canon,
                            domain=cur_domain,
                            http_status_code=resp.status_code,
                            access_status=f"http_{resp.status_code}",
                            verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                            html_text=None,
                            retrieved_timestamp_utc=now,
                            error_reason=f"HTTP {resp.status_code} retrieving '{canon}'.",
                        )

                    ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    if ctype and not any(ctype.startswith(p) for p in _ALLOWED_TEXT_MIME_PREFIXES):
                        return FetchedPageOutcome(
                            candidate_id=candidate_id,
                            requested_url=start_url,
                            final_url=current_url,
                            canonical_url=canon,
                            domain=cur_domain,
                            http_status_code=resp.status_code,
                            access_status="unsupported_content_type",
                            verification_hint=CompetitorVerificationStatus.REJECTED,
                            html_text=None,
                            retrieved_timestamp_utc=now,
                            error_reason=f"Non-HTML Content-Type '{ctype}'.",
                        )

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise OversizedDownloadError(
                                f"HTML response exceeded max page size cap ({max_bytes} bytes)."
                            )
                        chunks.append(chunk)
                    raw_html = b"".join(chunks).decode("utf-8", errors="replace")

                    lowered_preview = raw_html[:6000].lower()
                    if any(marker in lowered_preview for marker in _CHALLENGE_MARKERS):
                        return FetchedPageOutcome(
                            candidate_id=candidate_id,
                            requested_url=start_url,
                            final_url=current_url,
                            canonical_url=canon,
                            domain=cur_domain,
                            http_status_code=resp.status_code,
                            access_status="captcha_or_challenge",
                            verification_hint=CompetitorVerificationStatus.INACCESSIBLE,
                            html_text=None,
                            retrieved_timestamp_utc=now,
                            error_reason="Anti-bot/CAPTCHA gate detected; declining bypass.",
                        )

                    return FetchedPageOutcome(
                        candidate_id=candidate_id,
                        requested_url=start_url,
                        final_url=current_url,
                        canonical_url=canon,
                        domain=cur_domain,
                        http_status_code=resp.status_code,
                        access_status="ok",
                        verification_hint=CompetitorVerificationStatus.PARTIALLY_VERIFIED,
                        html_text=raw_html,
                        retrieved_timestamp_utc=now,
                        last_modified_header=resp.headers.get("Last-Modified"),
                    )
            except httpx.TimeoutException as exc:
                raise TransientAPIError(f"Timeout fetching '{cur_domain}': {exc}") from exc
            except httpx.TransportError as exc:
                raise TransientAPIError(f"Transport error fetching '{cur_domain}': {exc}") from exc

        raise PermanentAPIError(f"Exceeded {MAX_REDIRECT_HOPS} redirect hops from '{start_url}'.")

    def _throttle_domain(self, domain: str) -> None:
        delay = self._settings.competitor_domain_rate_limit_seconds
        if delay <= 0.0:
            return
        with self._rate_lock:
            last_ts = self._domain_last_request.get(domain)
            now_mono = time.monotonic()
            if last_ts is not None:
                wait_s = delay - (now_mono - last_ts)
                if wait_s > 0:
                    self._sleep_fn(wait_s)
            self._domain_last_request[domain] = time.monotonic()

    def _check_robots_allowed(self, *, client: httpx.Client, url: str) -> bool:
        parsed = urlparse(url)
        domain = extract_domain(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"

        with self._robots_lock:
            cached = self._robots_cache.get(domain, _MISSING_SENTINEL)
        if cached is not _MISSING_SENTINEL:
            if cached is None:
                return True
            return bool(cached.can_fetch("*", url))

        parser: RobotFileParser | None = None
        try:
            resp = client.get(robots_url)
            if resp.status_code == 200 and resp.text:
                rp = RobotFileParser()
                rp.parse(resp.text.splitlines())
                parser = rp
        except Exception:
            parser = None

        with self._robots_lock:
            self._robots_cache[domain] = parser
        return True if parser is None else bool(parser.can_fetch("*", url))


_MISSING_SENTINEL: object = object()
