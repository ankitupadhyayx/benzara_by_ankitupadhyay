"""Source product image acquisition, SSRF defense, Pillow validation, and hashing."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from config import AppSettings
from schemas import SourceImage, SourceImageStatus
from utils.file_io import atomic_write_bytes
from utils.retry import PermanentAPIError, TransientAPIError, execute_with_retry
from utils.url_safety import (
    MAX_REDIRECT_HOPS as _MAX_REDIRECT_HOPS,
)
from utils.url_safety import (
    OversizedDownloadError,
    UnsafeURLError,
    safe_resolve_child,
    sanitize_sku_for_path,
)
from utils.url_safety import (
    default_dns_resolver as _default_dns_resolver,
)
from utils.url_safety import (
    validate_public_url as _validate_public_url,
)

_SUPPORTED_FORMATS: dict[str, tuple[str, str]] = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
}
_ALLOWED_CONTENT_TYPES: frozenset[str] = frozenset(
    {"image/jpeg", "image/jpg", "image/png", "image/webp", "application/octet-stream"}
)


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a deterministic 64-bit difference perceptual hash (dHash) as hex."""
    gray = (
        ImageOps.exif_transpose(image)
        .convert("L")
        .resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    )
    get_pixels = getattr(gray, "get_flattened_data", gray.getdata)
    pixels = list(get_pixels())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            left = pixels[row_start + col]
            right = pixels[row_start + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:016x}"


def _detect_studio_background_and_fg_rgb(
    image: Image.Image,
) -> tuple[bool, tuple[int, int, int]]:
    """Inspect border pixels to detect clean studio backdrop and sample center foreground RGB."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb.size
    small = rgb.resize((64, 64), Image.Resampling.BILINEAR)
    px = small.load()
    border_vals: list[tuple[int, int, int]] = []
    for x in range(64):
        border_vals.append(px[x, 0])
        border_vals.append(px[x, 63])
    for y in range(64):
        border_vals.append(px[0, y])
        border_vals.append(px[63, y])

    bright_neutral = sum(
        1 for r, g, b in border_vals if min(r, g, b) >= 225 and (max(r, g, b) - min(r, g, b)) <= 22
    )
    studio_bg = (bright_neutral / len(border_vals)) >= 0.70

    # Sample foreground pixels excluding near-white background inside center 50% crop
    fg_r, fg_g, fg_b, fg_cnt = 0, 0, 0, 0
    for y in range(16, 48):
        for x in range(16, 48):
            r, g, b = px[x, y]
            if not (min(r, g, b) >= 240 and max(r, g, b) - min(r, g, b) <= 15):
                fg_r += r
                fg_g += g
                fg_b += b
                fg_cnt += 1
    if fg_cnt == 0:
        cx, cy = w // 2, h // 2
        center = rgb.getpixel((cx, cy))
        return studio_bg, (int(center[0]), int(center[1]), int(center[2]))
    return studio_bg, (fg_r // fg_cnt, fg_g // fg_cnt, fg_b // fg_cnt)


class SourceImageService:
    """Safely downloads, validates, hashes, and stores original source product photos."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
        dns_resolver: Callable[[str], list[str]] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._external_client = http_client
        self._dns_resolver = dns_resolver or _default_dns_resolver
        self._logger = logger or logging.getLogger("benzara.source_image")
        self._seen_phashes: dict[str, str] = {}

    def acquire(
        self,
        *,
        sku: str,
        image_url: str | None,
        source_root: Path | None = None,
    ) -> SourceImage:
        """Download, validate, hash, and persist original source image untouched."""
        now = datetime.now(UTC)
        sanitized_sku = sanitize_sku_for_path(sku)
        root_dir = source_root or (self._settings.image_output_root / "source")

        if image_url is None or not str(image_url).strip():
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=None,
                download_timestamp_utc=now,
                status=SourceImageStatus.MISSING_URL,
                error_reason="Source image URL is missing or blank.",
            )

        clean_url = str(image_url).strip()
        try:
            _validate_public_url(clean_url, resolver_fn=self._dns_resolver)
        except UnsafeURLError as exc:
            parsed_scheme = urlparse(clean_url).scheme.lower()
            status = (
                SourceImageStatus.INVALID_URL
                if parsed_scheme not in {"http", "https"} or not urlparse(clean_url).netloc
                else SourceImageStatus.BLOCKED_URL
            )
            self._logger.warning("Rejected URL for SKU '%s': %s", sku, exc)
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=clean_url,
                download_timestamp_utc=now,
                status=status,
                error_reason=str(exc),
            )
        except TransientAPIError as exc:
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=clean_url,
                download_timestamp_utc=now,
                status=SourceImageStatus.DOWNLOAD_FAILED,
                error_reason=str(exc),
            )

        try:
            raw_bytes, mime_type = self._download_with_retries(sku=sku, url=clean_url)
        except UnsafeURLError as exc:
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=clean_url,
                download_timestamp_utc=now,
                status=SourceImageStatus.BLOCKED_URL,
                error_reason=str(exc),
            )
        except (PermanentAPIError, TransientAPIError) as exc:
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=clean_url,
                download_timestamp_utc=now,
                status=SourceImageStatus.DOWNLOAD_FAILED,
                error_reason=str(exc),
            )

        # Validate image integrity via Pillow
        try:
            with Image.open(BytesIO(raw_bytes)) as probe:
                probe.verify()
            with Image.open(BytesIO(raw_bytes)) as img:
                img_format = (img.format or "").upper()
                if img_format not in _SUPPORTED_FORMATS:
                    raise ValueError(f"Unsupported image format: '{img_format or 'unknown'}'.")

                exif = img.getexif()
                orientation = int(exif.get(274, 1)) if exif else 1
                transposed = ImageOps.exif_transpose(img)
                width, height = transposed.size

                if (
                    width < self._settings.image_source_min_width
                    or height < self._settings.image_source_min_height
                ):
                    raise ValueError(
                        f"Image resolution {width}x{height} below minimum "
                        f"{self._settings.image_source_min_width}x"
                        f"{self._settings.image_source_min_height}."
                    )

                rgb_img = transposed.convert("RGB")
                extrema = rgb_img.getextrema()
                if all(lo == hi for lo, hi in extrema):
                    raise ValueError("Source image is blank/single solid color.")

                phash = compute_dhash(transposed)
                studio_bg, fg_rgb = _detect_studio_background_and_fg_rgb(transposed)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return SourceImage(
                sku=sku,
                sanitized_sku=sanitized_sku,
                source_url=clean_url,
                download_timestamp_utc=now,
                mime_type=mime_type,
                file_size_bytes=len(raw_bytes),
                status=SourceImageStatus.INVALID_IMAGE,
                error_reason=f"Image validation failed: {exc}",
            )

        expected_mime, ext = _SUPPORTED_FORMATS[img_format]
        resolved_mime = (
            expected_mime if mime_type in ("", "application/octet-stream") else mime_type
        )
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        dup_of = self._seen_phashes.get(phash)
        if dup_of is None:
            self._seen_phashes[phash] = sku
        elif dup_of != sku:
            self._logger.warning(
                "Source image perceptual hash duplicate detected: SKU '%s' matches '%s' (%s).",
                sku,
                dup_of,
                phash,
            )

        target_path = safe_resolve_child(root_dir, sanitized_sku, f"original.{ext}")
        atomic_write_bytes(target_path, raw_bytes)

        return SourceImage(
            sku=sku,
            sanitized_sku=sanitized_sku,
            source_url=clean_url,
            local_path=str(target_path),
            download_timestamp_utc=now,
            content_sha256=sha256,
            perceptual_hash=phash,
            duplicate_of_sku=dup_of if dup_of and dup_of != sku else None,
            mime_type=resolved_mime,
            image_format=img_format,
            width=width,
            height=height,
            file_size_bytes=len(raw_bytes),
            exif_orientation_normalized=(orientation != 1),
            studio_background_detected=studio_bg,
            dominant_foreground_rgb=fg_rgb,
            status=SourceImageStatus.DOWNLOADED,
        )

    def _download_with_retries(self, *, sku: str, url: str) -> tuple[bytes, str]:
        timeout = httpx.Timeout(
            connect=min(10.0, self._settings.image_download_timeout_seconds),
            read=self._settings.image_download_timeout_seconds,
            write=10.0,
            pool=10.0,
        )

        def _perform_fetch(_attempt: int) -> tuple[bytes, str]:
            if self._external_client is not None:
                return self._fetch_redirect_safe(self._external_client, url)
            with httpx.Client(timeout=timeout, follow_redirects=False) as client:
                return self._fetch_redirect_safe(client, url)

        outcome = execute_with_retry(
            _perform_fetch,
            max_retries=self._settings.image_max_retries,
            base_delay_seconds=self._settings.retry_base_delay_seconds,
            max_delay_seconds=self._settings.retry_max_delay_seconds,
            logger=self._logger,
            operation_label=f"source_image_download[sku={sku}]",
        )
        return outcome.value

    def _fetch_redirect_safe(self, client: httpx.Client, start_url: str) -> tuple[bytes, str]:
        current_url = start_url
        max_bytes = self._settings.image_max_download_bytes

        for _hop in range(_MAX_REDIRECT_HOPS + 1):
            try:
                with client.stream("GET", current_url, follow_redirects=False) as resp:
                    if resp.status_code in (301, 302, 303, 307, 308):
                        location = resp.headers.get("Location") or resp.headers.get("location")
                        if not location:
                            raise PermanentAPIError(
                                f"HTTP {resp.status_code} redirect missing Location header."
                            )
                        next_url = urljoin(current_url, location.strip())
                        _validate_public_url(next_url, resolver_fn=self._dns_resolver)
                        current_url = next_url
                        continue

                    if resp.status_code == 429 or resp.status_code >= 500:
                        retry_after_raw = resp.headers.get("Retry-After")
                        retry_after = None
                        if retry_after_raw:
                            try:
                                retry_after = float(retry_after_raw)
                            except ValueError:
                                pass
                        raise TransientAPIError(
                            f"HTTP {resp.status_code} downloading source image.",
                            status_code=resp.status_code,
                            retry_after_seconds=retry_after,
                        )
                    if resp.status_code >= 400:
                        raise PermanentAPIError(
                            f"HTTP {resp.status_code} downloading source image "
                            f"from '{current_url}'."
                        )

                    content_type = (
                        (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                    )
                    if content_type and content_type not in _ALLOWED_CONTENT_TYPES:
                        raise PermanentAPIError(
                            f"Unsupported MIME Content-Type '{content_type}' for image download."
                        )

                    content_len_hdr = resp.headers.get("Content-Length")
                    if content_len_hdr:
                        try:
                            if int(content_len_hdr) > max_bytes:
                                raise OversizedDownloadError(
                                    f"Content-Length {content_len_hdr} exceeds cap "
                                    f"{max_bytes} bytes."
                                )
                        except ValueError:
                            pass

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise OversizedDownloadError(
                                f"Downloaded bytes exceeded cap ({max_bytes} bytes)."
                            )
                        chunks.append(chunk)
                    return b"".join(chunks), content_type
            except httpx.TimeoutException as exc:
                raise TransientAPIError(f"Timeout downloading source image: {exc}") from exc
            except httpx.TransportError as exc:
                raise TransientAPIError(f"Transport error downloading source image: {exc}") from exc

        raise PermanentAPIError(f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}).")
