"""Dedicated Gemini image generation/editing service built on google-genai SDK."""

from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image, ImageOps, UnidentifiedImageError

from config import AppSettings, ConfigurationError
from schemas import CompositionStrategy, ImageGenerationRequest
from services.gemini_service import _normalize_model_id, classify_gemini_exception
from services.image_provider import ImageGenerationPayload
from utils.retry import InvalidResponseError, ModelUnavailableError, execute_with_retry

_DEFAULT_LIFESTYLE_SYSTEM_PROMPT = (
    "Generate a photorealistic commercial lifestyle photograph featuring the EXACT product "
    "from the reference photograph. Preserve geometry, silhouette, proportions, component counts, "
    "materials, colors, and finishes strictly. Do not add text, logos, or watermarks."
)


def _is_image_capable_model(model_id: str, model_obj: Any) -> bool:
    """Verify a discovered model actually identifies as image-capable (never pure text-only)."""
    norm_id = _normalize_model_id(model_id).lower()
    display_name = str(getattr(model_obj, "display_name", "") or "").lower()
    supported_actions = [str(a) for a in (getattr(model_obj, "supported_actions", None) or [])]

    if "predict" in supported_actions:
        return True
    if any(token in norm_id for token in ("image", "imagen", "banana")):
        return True
    return any(token in display_name for token in ("image", "imagen", "nano banana"))


class GeminiImageService:
    """Production Gemini image-generation/editing wrapper with strict model verification."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        client: Any | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.gemini_image_service")
        self._semaphore = threading.BoundedSemaphore(settings.image_max_concurrency)
        self._model_verified = False
        self._verify_lock = threading.Lock()

        if not settings.gemini_image_model:
            raise ModelUnavailableError(
                "GEMINI_IMAGE_MODEL is not configured. Verify available image models via "
                "client.models.list() and set GEMINI_IMAGE_MODEL explicitly (never falls back "
                "to text model)."
            )
        self.model_name: str = settings.gemini_image_model

        if client is not None:
            self._client = client
        else:
            if not settings.has_api_key:
                raise ConfigurationError("GEMINI_API_KEY is required for GeminiImageService.")
            assert settings.gemini_api_key is not None
            self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

        sys_path = Path(prompt_dir) / "lifestyle_image_system.txt"
        self._system_prompt = (
            sys_path.read_text(encoding="utf-8")
            if sys_path.is_file()
            else _DEFAULT_LIFESTYLE_SYSTEM_PROMPT
        )

    def verify_model_availability(self) -> None:
        """Confirm via models.list() that GEMINI_IMAGE_MODEL exists and supports image output."""
        if not self._settings.verify_gemini_model_availability:
            self._model_verified = True
            return

        with self._verify_lock:
            if self._model_verified:
                return

            target = _normalize_model_id(self.model_name)

            def _check_models(_attempt: int) -> None:
                try:
                    models = list(self._client.models.list())
                except Exception as exc:
                    raise classify_gemini_exception(exc) from exc

                available_names: dict[str, Any] = {}
                for model_obj in models:
                    raw_name = getattr(model_obj, "name", "")
                    if raw_name:
                        available_names[_normalize_model_id(str(raw_name))] = model_obj

                if target not in available_names:
                    image_candidates = sorted(
                        mid
                        for mid, mobj in available_names.items()
                        if _is_image_capable_model(mid, mobj)
                    )[:10]
                    raise ModelUnavailableError(
                        f"Configured GEMINI_IMAGE_MODEL '{self.model_name}' was not found in "
                        f"accessible models. Image-capable candidates: {image_candidates}"
                    )

                matched = available_names[target]
                if not _is_image_capable_model(target, matched):
                    raise ModelUnavailableError(
                        f"Configured GEMINI_IMAGE_MODEL '{self.model_name}' is not an "
                        "image-capable model; refusing silent fallback to a text-only model."
                    )

                supported_actions = getattr(matched, "supported_actions", None)
                if supported_actions and not (
                    "generateContent" in supported_actions or "predict" in supported_actions
                ):
                    raise ModelUnavailableError(
                        f"Model '{self.model_name}' does not support image generation actions "
                        f"(supported_actions={list(supported_actions)})."
                    )

            execute_with_retry(
                _check_models,
                max_retries=self._settings.image_max_retries,
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=self._settings.retry_max_delay_seconds,
                logger=self._logger,
                operation_label=f"models.list[{self.model_name}]",
            )
            self._model_verified = True
            self._logger.info("Verified Gemini image model availability: '%s'.", self.model_name)

    def generate_lifestyle_image(
        self,
        *,
        request: ImageGenerationRequest,
        source_image_path: Path,
    ) -> ImageGenerationPayload:
        """Call Gemini image model conditioned on source product photograph and creative brief."""
        self.verify_model_availability()
        if not source_image_path.is_file():
            raise FileNotFoundError(f"Source image file does not exist: {source_image_path}")

        request_id = uuid.uuid4().hex[:12]
        timeout_ms = int(self._settings.image_gen_timeout_seconds * 1000)

        with Image.open(source_image_path) as opened:
            opened.load()
            source_rgb = ImageOps.exif_transpose(opened).convert("RGB")
            # Keep reference clear without oversending multi-megapixel inputs
            source_rgb.thumbnail((1536, 1536), Image.Resampling.LANCZOS)

        full_prompt = (
            f"{self._system_prompt.strip()}\n\n"
            f"TASK BRIEF:\n{request.prompt}\n\n"
            f"NEGATIVE CONSTRAINTS (STRICTLY AVOID): {request.negative_prompt}"
        )

        config = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio=request.aspect_ratio),
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

        started_perf = time.perf_counter()

        def _invoke_once(_attempt: int) -> tuple[bytes, str, dict[str, int]]:
            with self._semaphore:
                try:
                    response = self._client.models.generate_content(
                        model=self.model_name,
                        contents=[source_rgb, full_prompt],
                        config=config,
                    )
                except Exception as exc:
                    raise classify_gemini_exception(exc) from exc

            img_bytes, mime_type = self._extract_verified_image_bytes(response)
            usage = self._extract_token_usage(response)
            return img_bytes, mime_type, usage

        try:
            op_label = (
                f"generate_image[sku={request.sku}, "
                f"var={request.variant_id.value}, req={request_id}]"
            )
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
                "Gemini image generation failed: request_id=%s sku=%s variant=%s "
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
        img_bytes, mime_type, usage = outcome.value
        est_cost = (
            self._settings.gemini_image_cost_per_image.quantize(Decimal("0.000001"))
            if self._settings.gemini_image_cost_per_image is not None
            else None
        )

        self._logger.info(
            "Gemini image generation succeeded: request_id=%s sku=%s variant=%s model=%s "
            "attempts=%d latency_ms=%d bytes=%d total_tokens=%d",
            request_id,
            request.sku,
            request.variant_id.value,
            self.model_name,
            outcome.attempts,
            latency_ms,
            len(img_bytes),
            usage.get("total_tokens", 0),
        )

        return ImageGenerationPayload(
            image_bytes=img_bytes,
            mime_type=mime_type,
            request_id=request_id,
            model_used=self.model_name,
            attempts=outcome.attempts,
            retries=outcome.retries,
            latency_ms=latency_ms,
            usage_metadata=usage,
            estimated_cost_usd=est_cost,
            provider_name="gemini_legacy",
            composition_strategy=CompositionStrategy.GEMINI_EDIT_ONLY,
        )

    @staticmethod
    def _extract_verified_image_bytes(response: Any) -> tuple[bytes, str]:
        """Extract raw image bytes from google-genai response parts and verify with Pillow."""
        parts = list(getattr(response, "parts", None) or [])
        candidates = list(getattr(response, "candidates", None) or [])
        if not parts and candidates:
            content = getattr(candidates[0], "content", None)
            parts = list(getattr(content, "parts", None) or [])

        for part in parts:
            inline = getattr(part, "inline_data", None)
            if inline is not None:
                raw_data = getattr(inline, "data", None)
                mime_type = str(getattr(inline, "mime_type", None) or "image/png")
                img_bytes: bytes | None = None
                if isinstance(raw_data, (bytes, bytearray)):
                    img_bytes = bytes(raw_data)
                elif isinstance(raw_data, str) and raw_data.strip():
                    img_bytes = base64.b64decode(raw_data)

                if img_bytes:
                    GeminiImageService._verify_decodable_image(img_bytes)
                    return img_bytes, mime_type

            as_image_fn = getattr(part, "as_image", None)
            if callable(as_image_fn):
                try:
                    sdk_img = as_image_fn()
                except Exception:
                    sdk_img = None
                if sdk_img is not None:
                    img_bytes_attr = getattr(sdk_img, "image_bytes", None)
                    if isinstance(img_bytes_attr, (bytes, bytearray)) and len(img_bytes_attr) > 0:
                        raw_bytes = bytes(img_bytes_attr)
                        GeminiImageService._verify_decodable_image(raw_bytes)
                        return raw_bytes, str(getattr(sdk_img, "mime_type", None) or "image/png")
                    pil_obj = getattr(sdk_img, "_pil_image", None)
                    if isinstance(pil_obj, Image.Image):
                        buf = BytesIO()
                        pil_obj.save(buf, format="PNG")
                        raw_bytes = buf.getvalue()
                        GeminiImageService._verify_decodable_image(raw_bytes)
                        return raw_bytes, "image/png"

        finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None
        try:
            text_preview = str(getattr(response, "text", "") or "").strip()[:160]
        except ValueError as exc:
            text_preview = f"<blocked:{exc}>"[:160]
        raise InvalidResponseError(
            "Gemini image model did not return a valid inline image part "
            f"(finish_reason={finish_reason!r}, text_preview={text_preview!r})."
        )

    @staticmethod
    def _verify_decodable_image(raw_bytes: bytes) -> None:
        if len(raw_bytes) < 64:
            raise InvalidResponseError("Generated image payload is suspiciously small or empty.")
        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            raise InvalidResponseError(
                f"Gemini returned corrupted or undecodable image bytes: {exc}"
            ) from exc

    @staticmethod
    def _extract_token_usage(response: Any) -> dict[str, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tok = int(getattr(usage, "total_token_count", 0) or (prompt_tok + out_tok))
        return {
            "prompt_tokens": prompt_tok,
            "output_tokens": out_tok,
            "total_tokens": total_tok,
        }
