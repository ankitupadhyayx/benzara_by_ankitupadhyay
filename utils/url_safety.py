"""Shared SSRF-safe URL validation, canonical normalization, and path-traversal utilities."""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from utils.retry import PermanentAPIError, TransientAPIError

_SAFE_SKU_RE = re.compile(r"[^A-Za-z0-9_-]+")
MAX_REDIRECT_HOPS = 5

_TRACKING_QUERY_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "gclid",
        "fbclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "ref",
        "ref_",
        "tag",
        "linkCode",
        "camp",
        "creative",
    }
)


class UnsafeURLError(PermanentAPIError):
    """Raised when a URL fails scheme validation or resolves to a private/loopback target."""


class OversizedDownloadError(PermanentAPIError):
    """Raised when a remote HTTP payload exceeds configured maximum byte limits."""


def sanitize_sku_for_path(sku: str) -> str:
    """Sanitize SKU string for safe directory naming without path traversal."""
    cleaned = sku.strip()
    if not cleaned:
        raise ValueError("SKU cannot be empty for path sanitization.")
    sanitized = _SAFE_SKU_RE.sub("_", cleaned).strip("._")
    if not sanitized or sanitized in {".", ".."}:
        raise ValueError(f"SKU '{sku}' produced an unsafe filesystem path segment.")
    return sanitized


def safe_resolve_child(base_dir: Path, *parts: str) -> Path:
    """Resolve child path under base_dir and reject any path-traversal escape."""
    base_resolved = base_dir.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ValueError(f"Unsafe path traversal detected: {candidate}")
    return candidate


def default_dns_resolver(hostname: str) -> list[str]:
    """Resolve public hostname to unique IPv4/IPv6 strings."""
    infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
    return list({str(info[4][0]) for info in infos if info[4]})


def is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if IP address targets private, loopback, link-local, or reserved ranges."""
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_url(
    url: str,
    *,
    resolver_fn: Callable[[str], list[str]] = default_dns_resolver,
) -> None:
    """Enforce http/https scheme, valid host, public IP resolution, and SSRF protections."""
    if any(ch.isspace() for ch in url):
        raise UnsafeURLError(f"URL contains whitespace: {url!r}")
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise UnsafeURLError(f"Unsupported URL scheme '{parsed.scheme}': only http/https allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise UnsafeURLError("URL is missing a hostname.")
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        raise UnsafeURLError(f"Blocked internal/localhost hostname '{host}'.")

    # Direct IP literal check
    try:
        ip_obj = ipaddress.ip_address(host)
        if is_disallowed_ip(ip_obj):
            raise UnsafeURLError(f"Blocked non-public IP address '{host}'.")
        return
    except ValueError:
        pass

    # DNS resolution check (prevents DNS-rebinding / private network SSRF)
    try:
        resolved_ips = resolver_fn(host)
    except OSError as exc:
        raise TransientAPIError(f"DNS lookup failed for '{host}': {exc}") from exc

    if not resolved_ips:
        raise UnsafeURLError(f"Hostname '{host}' resolved to zero addresses.")
    for ip_str in resolved_ips:
        try:
            ip_obj = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise UnsafeURLError(f"Invalid resolved IP '{ip_str}' for '{host}'.") from exc
        if is_disallowed_ip(ip_obj):
            raise UnsafeURLError(f"Hostname '{host}' resolved to non-public IP '{ip_str}'.")


def extract_domain(url: str) -> str:
    """Return lowercase domain without leading 'www.'."""
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if host.startswith("www."):
        return host[4:]
    return host


def normalize_canonical_url(url: str) -> str:
    """Normalize HTTP(S) URL canonically by stripping tracking params, fragments & default ports."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower() or "https"
    host = (parsed.hostname or "").strip().lower()
    port = parsed.port
    netloc = host
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{host}:{port}"

    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    filtered_q = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    ]
    filtered_q.sort()
    query_str = urlencode(filtered_q, doseq=True)
    return urlunparse((scheme, netloc, path, "", query_str, ""))
