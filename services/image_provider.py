"""Provider-agnostic image generation interface and Cloudflare Workers AI adapter."""

from __future__ import annotations

import base64
import binascii
import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import httpx
from PIL import Image, ImageOps, UnidentifiedImageError

from config import AppSettings, ConfigurationError
from schemas import CompositionStrategy, ImageGenerationRequest
from utils.retry import (
    AuthenticationAPIError,
    InvalidResponseError,
    ModelUnavailableError,
    PermanentAPIError,
    TransientAPIError,
    execute_with_retry,
)

_IMAGE_FORMAT_TO_MIME: dict[str, str] = {
    "JPEG": "image/jpeg",
    "JPG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

_FLUX_MIN_DIM = 256
_FLUX_MAX_DIM = 1920


@dataclass(frozen=True)
class ImageGenerationPayload:
    """Generated lifestyle image binary payload paired with provider telemetry."""

    image_bytes: bytes
    mime_type: str
    request_id: str
    model_used: str
    attempts: int
    retries: int
    latency_ms: int
    usage_metadata: dict[str, int]
    estimated_cost_usd: Decimal | None
    provider_name: str = "cloudflare_workers_ai"
    estimated_neurons: Decimal | None = None
    composition_strategy: CompositionStrategy = CompositionStrategy.CLOUDFLARE_FLUX_IMAGE


class ImageGenerationServiceProtocol(Protocol):
    """Provider abstraction decoupling image agents/pipelines from concrete backends."""

    model_name: str

    def verify_model_availability(self) -> None: ...

    def generate_lifestyle_image(
        self,
        *,
        request: ImageGenerationRequest,
        source_image_path: Path,
    ) -> ImageGenerationPayload: ...


class QuotaBudgetExceededError(TransientAPIError):
    """Raised when configured per-run request or Neuron limits would be exceeded."""


class RunGenerationBudgetTracker:
    """Thread-safe counter and budget guard for Cloudflare Workers AI generation calls."""

    def __init__(
        self,
        *,
        max_images_per_run: int | None = None,
        max_neurons_per_run: Decimal | None = None,
    ) -> None:
        self._max_images = max_images_per_run
        self._max_neurons = max_neurons_per_run
        self._lock = threading.Lock()
        self.requests_dispatched: int = 0
        self.requests_succeeded: int = 0
        self.requests_failed: int = 0
        self.estimated_neurons_consumed: Decimal = Decimal("0.00")

    def reserve_attempt(self, *, next_call_neurons: Decimal) -> None:
        """Reserve budget before firing an upstream API call; fail cleanly if limit reached."""
        with self._lock:
            if self._max_images is not None and self.requests_dispatched >= self._max_images:
                raise QuotaBudgetExceededError(
                    f"Configured CLOUDFLARE_MAX_IMAGES_PER_RUN limit ({self._max_images}) reached; "
                    "stopping additional live image requests to preserve quota.",
                    status_code=429,
                    quota_exhausted=True,
                )
            if self._max_neurons is not None and (
                self.estimated_neurons_consumed + next_call_neurons > self._max_neurons
            ):
                raise QuotaBudgetExceededError(
                    f"Configured CLOUDFLARE_MAX_NEURONS_PER_RUN budget ({self._max_neurons}) "
                    f"would be exceeded (spent={self.estimated_neurons_consumed}, "
                    f"next_call={next_call_neurons}); skipping additional requests.",
                    status_code=429,
                    quota_exhausted=True,
                )
            self.requests_dispatched += 1
            self.estimated_neurons_consumed = (
                self.estimated_neurons_consumed + next_call_neurons
            ).quantize(Decimal("0.01"))

    def record_success(self) -> None:
        with self._lock:
            self.requests_succeeded += 1

    def record_failure(self) -> None:
        with self._lock:
            self.requests_failed += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests_dispatched": self.requests_dispatched,
                "requests_succeeded": self.requests_succeeded,
                "requests_failed": self.requests_failed,
                "estimated_neurons_consumed": str(self.estimated_neurons_consumed),
            }


def verify_decodable_image_bytes(
    raw_bytes: bytes,
    *,
    provider_label: str = "Cloudflare Workers AI",
) -> str:
    """Verify non-empty image bytes decode cleanly via Pillow and return canonical MIME type."""
    if len(raw_bytes) < 64:
        raise InvalidResponseError(
            f"{provider_label} returned an empty or undersized image payload ({len(raw_bytes)} B)."
        )
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
        with Image.open(BytesIO(raw_bytes)) as img:
            img.load()
            w, h = img.size
            fmt = (img.format or "PNG").upper()
            if w < 32 or h < 32:
                raise InvalidResponseError(
                    f"{provider_label} returned impossibly small image dimensions ({w}x{h})."
                )
    except InvalidResponseError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidResponseError(
            f"{provider_label} returned corrupted or undecodable image bytes: {exc}"
        ) from exc

    return _IMAGE_FORMAT_TO_MIME.get(fmt, "image/png")


def prepare_reference_image_jpeg(
    source_image_path: Path,
    *,
    max_dimension: int = 1024,
    jpeg_quality: int = 95,
) -> tuple[bytes, int, int]:
    """Load, EXIF-normalize, bound dimensions, and encode reference image as RGB JPEG."""
    if not source_image_path.is_file():
        raise FileNotFoundError(f"Source image file does not exist: {source_image_path}")

    try:
        with Image.open(source_image_path) as probe:
            probe.verify()
        with Image.open(source_image_path) as opened:
            opened.load()
            ref_rgb = ImageOps.exif_transpose(opened)
            if ref_rgb.mode in ("RGBA", "LA") or (
                ref_rgb.mode == "P" and "transparency" in ref_rgb.info
            ):
                rgba = ref_rgb.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                canvas.paste(rgba, mask=rgba.split()[3])
                ref_rgb = canvas
            else:
                ref_rgb = ref_rgb.convert("RGB")

            if max(ref_rgb.size) > max_dimension:
                ref_rgb = ref_rgb.copy()
                ref_rgb.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

            buf = BytesIO()
            ref_rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            return buf.getvalue(), ref_rgb.width, ref_rgb.height
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidResponseError(
            f"Reference source image '{source_image_path}' cannot be decoded cleanly: {exc}"
        ) from exc


def calculate_flux_neurons(
    settings: AppSettings,
    *,
    input_width: int,
    input_height: int,
    output_width: int,
    output_height: int,
) -> tuple[int, int, Decimal]:
    """Estimate documented Neurons consumed per 512x512 input/output tiles."""
    in_tiles = max(1, math.ceil(input_width / 512) * math.ceil(input_height / 512))
    out_tiles = max(1, math.ceil(output_width / 512) * math.ceil(output_height / 512))
    neurons = (
        Decimal(in_tiles) * settings.cloudflare_input_tile_neurons
        + Decimal(out_tiles) * settings.cloudflare_output_tile_neurons
    ).quantize(Decimal("0.01"))
    return in_tiles, out_tiles, neurons


def _clamp_flux_dimension(value: int) -> int:
    return max(_FLUX_MIN_DIM, min(_FLUX_MAX_DIM, int(value)))


def _parse_retry_after_header(headers: httpx.Headers) -> float | None:
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if not raw:
        return None
    try:
        parsed = float(raw.strip())
        if 0 < parsed <= 120.0:
            return parsed
    except ValueError:
        return None
    return None


def _extract_cf_error_summary(response: httpx.Response) -> tuple[str, list[int]]:
    codes: list[int] = []
    try:
        data = response.json()
        if isinstance(data, dict):
            errs = data.get("errors") or []
            parts: list[str] = []
            for err in errs:
                if isinstance(err, dict):
                    code = err.get("code")
                    msg = str(err.get("message") or "").strip()
                    if isinstance(code, int):
                        codes.append(code)
                    if msg:
                        parts.append(f"[{code}] {msg}" if code is not None else msg)
            if parts:
                return "; ".join(parts), codes
    except ValueError:
        pass
    text = (response.text or "").strip().replace("\n", " ")[:240]
    return text or f"HTTP {response.status_code}", codes


def classify_cloudflare_http_response(
    response: httpx.Response,
    *,
    model_name: str,
) -> Exception:
    """Classify non-200 Cloudflare REST responses into typed retry/permanent exceptions."""
    status = response.status_code
    summary, codes = _extract_cf_error_summary(response)
    lowered = summary.lower()
    retry_after = _parse_retry_after_header(response.headers)

    if status in (401, 403):
        return AuthenticationAPIError(
            f"Cloudflare Workers AI authentication failed (status={status}): {summary}"
        )
    if (
        status == 404
        or 6002 in codes
        or "no such model" in lowered
        or ("model" in lowered and "not found" in lowered)
    ):
        return ModelUnavailableError(
            f"Cloudflare Workers AI model '{model_name}' unavailable (status={status}): {summary}"
        )
    if status == 429:
        is_quota = any(
            tok in lowered
            for tok in ("daily", "neuron", "quota", "allocation", "free tier", "exhausted", "limit")
        )
        return TransientAPIError(
            f"Cloudflare Workers AI rate limit / quota response (status=429): {summary}",
            status_code=429,
            retry_after_seconds=retry_after,
            quota_exhausted=is_quota,
        )
    if status in (400, 413, 422):
        # Input/dimension/prompt errors on one SKU should fail only that SKU
        return InvalidResponseError(
            f"Cloudflare Workers AI rejected request payload (status={status}): {summary}"
        )
    if status >= 500 or status in (408, 425):
        return TransientAPIError(
            f"Cloudflare Workers AI upstream server error (status={status}): {summary}",
            status_code=status,
            retry_after_seconds=retry_after,
        )
    return TransientAPIError(
        f"Cloudflare Workers AI unexpected HTTP response (status={status}): {summary}",
        status_code=status,
        retry_after_seconds=retry_after,
    )


def build_flux_lifestyle_prompt(request: ImageGenerationRequest) -> str:
    """Construct concise, preservation-strict lifestyle prompt within FLUX token norms."""
    prompt_body = " ".join(request.prompt.split()).strip()
    neg_body = " ".join(request.negative_prompt.split()).strip()
    parts = [
        prompt_body,
        (
            "Preserve the exact furniture geometry, proportions, component count, original colors, "
            "and surface material finish from the reference image without substitution."
        ),
    ]
    if neg_body and neg_body.lower() not in prompt_body.lower():
        parts.append(f"Avoid: {neg_body}.")
    combined = " ".join(parts)
    # Guard against overly long multipart prompt strings while keeping essential details intact
    return combined[:2400]


def _decode_cloudflare_image_response(
    response: httpx.Response,
    *,
    model_name: str,
) -> tuple[bytes, str]:
    """Decode either JSON {result: {image: <b64>}} or raw image/* payload and verify via Pillow."""
    content_type = (response.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()

    if content_type.startswith("image/"):
        raw = bytes(response.content)
        detected_mime = verify_decodable_image_bytes(raw)
        return raw, detected_mime

    try:
        payload = response.json()
    except ValueError as exc:
        # Fallback: inspect if server sent valid image bytes without image/* header
        if len(response.content) >= 64:
            try:
                detected_mime = verify_decodable_image_bytes(bytes(response.content))
                return bytes(response.content), detected_mime
            except InvalidResponseError:
                pass
        raise InvalidResponseError(
            f"Cloudflare Workers AI non-JSON response (Content-Type={content_type!r}): {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise InvalidResponseError(
            "Cloudflare Workers AI returned unexpected JSON non-object body."
        )

    if payload.get("success") is False:
        err_summary, codes = _extract_cf_error_summary(response)
        if 6002 in codes or "not found" in err_summary.lower():
            raise ModelUnavailableError(
                f"Cloudflare Workers AI model '{model_name}' unavailable: {err_summary}"
            )
        raise InvalidResponseError(f"Cloudflare Workers AI returned success=false: {err_summary}")

    result_obj = payload.get("result")
    b64_str: str | None = None
    if isinstance(result_obj, dict) and isinstance(result_obj.get("image"), str):
        b64_str = result_obj["image"]
    elif isinstance(payload.get("image"), str):
        b64_str = payload["image"]

    if not b64_str or not b64_str.strip():
        raise InvalidResponseError(
            "Cloudflare Workers AI response JSON missing non-empty 'result.image' base64 string."
        )

    cleaned_b64 = b64_str.strip()
    if cleaned_b64.startswith("data:image/") and "," in cleaned_b64:
        cleaned_b64 = cleaned_b64.split(",", 1)[1].strip()

    try:
        decoded = base64.b64decode(cleaned_b64, validate=True)
    except (binascii.Error, ValueError):
        try:
            decoded = base64.b64decode(cleaned_b64)
        except (binascii.Error, ValueError) as exc:
            raise InvalidResponseError(
                f"Cloudflare Workers AI returned invalid base64 image data: {exc}"
            ) from exc

    detected_mime = verify_decodable_image_bytes(decoded)
    return decoded, detected_mime


class CloudflareWorkersAIImageProvider:
    """Official Cloudflare Workers AI REST API provider for reference-conditioned generation."""

    provider_name = "cloudflare_workers_ai"

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
        budget_tracker: RunGenerationBudgetTracker | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._external_client = http_client
        self._logger = logger or logging.getLogger("benzara.cloudflare_image")
        self._semaphore = threading.BoundedSemaphore(settings.image_max_concurrency)
        self._verify_lock = threading.Lock()
        self._model_verified = False

        settings.validate_live_execution(require_text_model=False, require_image_model=True)
        assert settings.cloudflare_account_id is not None
        assert settings.cloudflare_api_token is not None
        assert settings.cloudflare_image_model is not None

        self._account_id = quote(settings.cloudflare_account_id.strip(), safe="")
        self._token = settings.cloudflare_api_token.get_secret_value()
        self.model_name: str = settings.cloudflare_image_model.strip()
        self._base_url = settings.cloudflare_api_base_url.rstrip("/")

        self.budget_tracker = budget_tracker or RunGenerationBudgetTracker(
            max_images_per_run=settings.cloudflare_max_images_per_run,
            max_neurons_per_run=settings.cloudflare_max_neurons_per_run,
        )

        if not self._base_url.startswith("https://"):
            raise ConfigurationError(
                f"CLOUDFLARE_API_BASE_URL must use HTTPS, got: '{self._base_url}'."
            )

    @property
    def run_endpoint_url(self) -> str:
        """Return official Workers AI POST endpoint preserving '@cf/org/model' path segments."""
        encoded_model = quote(self.model_name, safe="@/-_.")
        return f"{self._base_url}/accounts/{self._account_id}/ai/run/{encoded_model}"

    @property
    def schema_endpoint_url(self) -> str:
        """Return official Workers AI GET model-schema endpoint."""
        return f"{self._base_url}/accounts/{self._account_id}/ai/models/schema"

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json",
        }

    def _build_client(self) -> tuple[httpx.Client, bool]:
        if self._external_client is not None:
            return self._external_client, False
        timeout = httpx.Timeout(
            connect=min(20.0, self._settings.image_gen_timeout_seconds),
            read=self._settings.image_gen_timeout_seconds,
            write=min(60.0, self._settings.image_gen_timeout_seconds),
            pool=10.0,
        )
        return httpx.Client(timeout=timeout), True

    def verify_model_availability(self) -> None:
        """Verify Cloudflare token validity and model availability via GET /ai/models/schema."""
        if not self._settings.verify_cloudflare_model_availability:
            self._model_verified = True
            return

        with self._verify_lock:
            if self._model_verified:
                return

            def _check_schema(_attempt: int) -> None:
                client, owns_client = self._build_client()
                try:
                    try:
                        resp = client.get(
                            self.schema_endpoint_url,
                            params={"model": self.model_name},
                            headers=self._auth_headers(),
                        )
                    except (TimeoutError, httpx.TimeoutException) as exc:
                        raise TransientAPIError(
                            f"Cloudflare schema check timed out: {exc}"
                        ) from exc
                    except (httpx.TransportError, ConnectionError, OSError) as exc:
                        raise TransientAPIError(
                            f"Cloudflare schema check network error: {exc}"
                        ) from exc

                    if resp.status_code != 200:
                        raise classify_cloudflare_http_response(resp, model_name=self.model_name)

                    try:
                        body = resp.json()
                    except ValueError as exc:
                        raise InvalidResponseError(
                            f"Cloudflare model schema endpoint returned non-JSON: {exc}"
                        ) from exc

                    if not isinstance(body, dict) or body.get("success") is not True:
                        raise ModelUnavailableError(
                            f"Cloudflare model '{self.model_name}' schema validation failed."
                        )
                finally:
                    if owns_client:
                        client.close()

            execute_with_retry(
                _check_schema,
                max_retries=self._settings.image_max_retries,
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=self._settings.retry_max_delay_seconds,
                logger=self._logger,
                operation_label=f"cloudflare.schema[{self.model_name}]",
            )
            self._model_verified = True
            self._logger.info(
                "Verified Cloudflare Workers AI credentials and model schema: '%s'.",
                self.model_name,
            )

    def generate_lifestyle_image(
        self,
        *,
        request: ImageGenerationRequest,
        source_image_path: Path,
    ) -> ImageGenerationPayload:
        """Generate/edit a lifestyle product photo via Cloudflare Workers AI multipart REST API."""
        self.verify_model_availability()

        ref_bytes, in_w, in_h = prepare_reference_image_jpeg(source_image_path)
        out_w = _clamp_flux_dimension(request.target_width)
        out_h = _clamp_flux_dimension(request.target_height)
        in_tiles, out_tiles, call_neurons = calculate_flux_neurons(
            self._settings,
            input_width=in_w,
            input_height=in_h,
            output_width=out_w,
            output_height=out_h,
        )

        prompt_text = build_flux_lifestyle_prompt(request)
        request_id = uuid.uuid4().hex[:12]
        started_perf = time.perf_counter()

        def _invoke_once(_attempt: int) -> tuple[bytes, str]:
            # Enforce configurable limits strictly before EVERY network attempt
            self.budget_tracker.reserve_attempt(next_call_neurons=call_neurons)

            multipart_fields: list[
                tuple[str, tuple[str | None, Any, str | None] | tuple[None, str]]
            ] = [
                ("prompt", (None, prompt_text)),
                ("width", (None, str(out_w))),
                ("height", (None, str(out_h))),
                ("input_image_0", (f"{request.sanitized_sku}_ref.jpg", ref_bytes, "image/jpeg")),
            ]
            if self._settings.cloudflare_image_guidance is not None:
                multipart_fields.append(
                    ("guidance", (None, str(self._settings.cloudflare_image_guidance)))
                )
            if self._settings.cloudflare_image_seed is not None:
                multipart_fields.append(("seed", (None, str(self._settings.cloudflare_image_seed))))

            with self._semaphore:
                client, owns_client = self._build_client()
                try:
                    try:
                        response = client.post(
                            self.run_endpoint_url,
                            headers=self._auth_headers(),
                            files=multipart_fields,
                        )
                    except (TimeoutError, httpx.TimeoutException) as exc:
                        self.budget_tracker.record_failure()
                        raise TransientAPIError(
                            f"Cloudflare Workers AI request timed out: {exc}"
                        ) from exc
                    except (httpx.TransportError, ConnectionError, OSError) as exc:
                        self.budget_tracker.record_failure()
                        raise TransientAPIError(
                            f"Cloudflare Workers AI network transport error: {exc}"
                        ) from exc
                    except Exception as exc:
                        self.budget_tracker.record_failure()
                        raise TransientAPIError(
                            f"Unexpected Cloudflare HTTP client error: {exc}"
                        ) from exc

                    if response.status_code != 200:
                        self.budget_tracker.record_failure()
                        raise classify_cloudflare_http_response(
                            response, model_name=self.model_name
                        )

                    try:
                        img_bytes, mime_type = _decode_cloudflare_image_response(
                            response, model_name=self.model_name
                        )
                    except (InvalidResponseError, PermanentAPIError):
                        self.budget_tracker.record_failure()
                        raise

                    self.budget_tracker.record_success()
                    return img_bytes, mime_type
                finally:
                    if owns_client:
                        client.close()

        op_label = (
            f"cloudflare_image[sku={request.sku}, var={request.variant_id.value}, req={request_id}]"
        )
        try:
            outcome = execute_with_retry(
                _invoke_once,
                max_retries=self._settings.image_max_retries,
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=self._settings.retry_max_delay_seconds,
                logger=self._logger,
                operation_label=op_label,
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started_perf) * 1000)
            self._logger.error(
                "Cloudflare image generation failed: request_id=%s sku=%s variant=%s "
                "model=%s latency_ms=%d error=%s",
                request_id,
                request.sku,
                request.variant_id.value,
                self.model_name,
                latency_ms,
                exc,
            )
            raise

        latency_ms = int((time.perf_counter() - started_perf) * 1000)
        img_bytes, mime_type = outcome.value
        total_neurons = (call_neurons * Decimal(outcome.attempts)).quantize(Decimal("0.01"))

        est_cost_usd: Decimal | None = None
        if self._settings.cloudflare_paid_usd_per_1k_neurons is not None:
            est_cost_usd = (
                (total_neurons / Decimal("1000"))
                * self._settings.cloudflare_paid_usd_per_1k_neurons
            ).quantize(Decimal("0.000001"))

        usage_meta = {
            "requests": outcome.attempts,
            "input_tiles": in_tiles * outcome.attempts,
            "output_tiles": out_tiles * outcome.attempts,
            "estimated_neurons_milli": int(total_neurons * 1000),
        }

        self._logger.info(
            "Cloudflare image generation succeeded: request_id=%s sku=%s variant=%s model=%s "
            "attempts=%d latency_ms=%d bytes=%d ref_dims=%dx%d req_dims=%dx%d "
            "est_neurons=%s run_total_neurons=%s",
            request_id,
            request.sku,
            request.variant_id.value,
            self.model_name,
            outcome.attempts,
            latency_ms,
            len(img_bytes),
            in_w,
            in_h,
            out_w,
            out_h,
            total_neurons,
            self.budget_tracker.estimated_neurons_consumed,
        )

        return ImageGenerationPayload(
            image_bytes=img_bytes,
            mime_type=mime_type,
            request_id=request_id,
            model_used=self.model_name,
            attempts=outcome.attempts,
            retries=outcome.retries,
            latency_ms=latency_ms,
            usage_metadata=usage_meta,
            estimated_cost_usd=est_cost_usd,
            provider_name=self.provider_name,
            estimated_neurons=total_neurons,
            composition_strategy=CompositionStrategy.CLOUDFLARE_FLUX_IMAGE,
        )
