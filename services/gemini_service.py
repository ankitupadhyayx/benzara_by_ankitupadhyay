"""Google Gemini SDK adapter service with model verification, retries, and telemetry."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Protocol, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from config import AppSettings
from utils.retry import (
    AuthenticationAPIError,
    InvalidResponseError,
    ModelUnavailableError,
    PermanentAPIError,
    TransientAPIError,
    execute_with_retry,
)

TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class GeminiGenerationResult[TModel: BaseModel]:
    """Structured generation response accompanied by operational telemetry."""

    parsed: TModel
    request_id: str
    model_used: str
    attempts: int
    retries: int
    latency_ms: int
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: Decimal | None


@dataclass(frozen=True)
class SearchGroundingChunk:
    """Single source URL chunk returned verbatim in Gemini Google Search grounding_metadata."""

    uri: str
    title: str | None = None
    domain: str | None = None


@dataclass(frozen=True)
class GeminiSearchResult:
    """Google Search-grounded Gemini response containing raw prose and citation chunks."""

    text: str
    chunks: list[SearchGroundingChunk]
    web_search_queries: list[str]
    request_id: str
    model_used: str
    attempts: int
    retries: int
    latency_ms: int
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    estimated_cost_usd: Decimal | None


class TextGenerationServiceProtocol(Protocol):
    """Protocol decoupling business agents from the underlying Gemini SDK."""

    model_name: str

    @property
    def raw_client(self) -> Any:
        """Expose underlying configured google-genai Client for reuse across services."""
        return self._client

    def verify_model_availability(self) -> None: ...

    def generate_structured(
        self,
        *,
        sku: str,
        system_instruction: str,
        prompt: str | list[Any],
        response_schema: type[TModel],
        temperature: float | None = None,
    ) -> GeminiGenerationResult[TModel]: ...


class SearchGroundedServiceProtocol(Protocol):
    """Protocol decoupling competitor search discovery from Gemini Google Search SDK details."""

    def generate_search_grounded(
        self,
        *,
        sku: str,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = 0.1,
    ) -> GeminiSearchResult: ...


_RETRY_DELAY_MSG_RE = re.compile(
    r"(?i)(?:retryDelay['\"]?\s*:\s*['\"]?|Please retry in\s+)([\d.]+)s"
)


def _extract_retry_after_seconds(error: genai_errors.APIError) -> float | None:
    msg_lower = str(error).lower()
    if "limit: 0" in msg_lower:
        return None

    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        raw_val = headers.get("Retry-After") or headers.get("retry-after")
        if raw_val:
            try:
                parsed = float(raw_val)
                if 0 < parsed <= 120.0:
                    return parsed
            except (TypeError, ValueError):
                pass

    # Fallback: parse Google RPC RetryInfo.retryDelay (e.g., "59s") from response_json or details
    for container_attr in ("response_json", "details"):
        payload = getattr(error, container_attr, None)
        if not isinstance(payload, dict):
            continue
        detail_lists: list[Any] = []
        err_block = payload.get("error")
        if isinstance(err_block, dict) and isinstance(err_block.get("details"), list):
            detail_lists.extend(err_block["details"])
        if isinstance(payload.get("details"), list):
            detail_lists.extend(payload["details"])
        for entry in detail_lists:
            if isinstance(entry, dict) and "retryDelay" in entry:
                raw_delay = str(entry["retryDelay"]).strip().rstrip("sS")
                try:
                    parsed = float(raw_delay)
                    if 0 < parsed <= 120.0:
                        return parsed
                except (TypeError, ValueError):
                    pass

    match = _RETRY_DELAY_MSG_RE.search(str(error))
    if match:
        try:
            parsed = float(match.group(1))
            if 0 < parsed <= 120.0:
                return parsed
        except (TypeError, ValueError):
            pass
    return None


def _normalize_model_id(name: str) -> str:
    cleaned = name.strip()
    if cleaned.startswith("models/"):
        return cleaned[len("models/") :]
    return cleaned


def classify_gemini_exception(exc: Exception) -> Exception:
    """Classify google-genai / httpx exceptions into Permanent, Transient, or InvalidResponse."""
    if isinstance(
        exc,
        (PermanentAPIError, TransientAPIError, InvalidResponseError),
    ):
        return exc

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = str(exc)
        lowered = msg.lower()
        retry_after = _extract_retry_after_seconds(exc)

        if code in (401, 403) or "api key" in lowered or "permission" in lowered:
            return AuthenticationAPIError(f"Gemini authentication failed (code={code}): {msg}")
        if code == 404 or "not found" in lowered:
            return ModelUnavailableError(f"Gemini model unavailable (code={code}): {msg}")
        if code == 400 or code == 422:
            return PermanentAPIError(f"Invalid Gemini API request (code={code}): {msg}")
        if code == 429:
            is_quota = "quota" in lowered or "exhausted" in lowered
            return TransientAPIError(
                f"Gemini rate limit / quota response (code=429): {msg}",
                status_code=429,
                retry_after_seconds=retry_after,
                quota_exhausted=is_quota,
            )
        if code is not None and code >= 500:
            return TransientAPIError(
                f"Gemini service error (code={code}): {msg}",
                status_code=code,
                retry_after_seconds=retry_after,
            )
        return TransientAPIError(f"Gemini API error (code={code}): {msg}", status_code=code)

    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return TransientAPIError(f"Gemini request timed out: {exc}")

    if isinstance(exc, (httpx.TransportError, ConnectionError, OSError)):
        return TransientAPIError(f"Network transport error calling Gemini: {exc}")

    return TransientAPIError(f"Unexpected Gemini client error: {exc}")


class GeminiService:
    """Production Gemini API wrapper built on the official google-genai SDK."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        client: Any | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.gemini_service")
        self._semaphore = threading.BoundedSemaphore(settings.gemini_max_concurrency)
        self._model_verified = False
        self._verify_lock = threading.Lock()

        if client is not None:
            self._client = client
        else:
            settings.validate_live_execution(require_text_model=True, require_image_model=False)
            assert settings.gemini_api_key is not None
            self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())

        if not settings.gemini_text_model:
            raise ModelUnavailableError(
                "GEMINI_TEXT_MODEL is not configured. Verify available models via "
                "client.models.list() and set GEMINI_TEXT_MODEL."
            )
        self.model_name: str = settings.gemini_text_model

    @property
    def raw_client(self) -> Any:
        """Expose underlying configured google-genai Client for reuse across services."""
        return self._client

    def verify_model_availability(self) -> None:
        """Check via SDK models.list() that the configured model exists and supports generation."""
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
                    raise self._classify_exception(exc) from exc

                available_names: dict[str, Any] = {}
                for model_obj in models:
                    raw_name = getattr(model_obj, "name", "")
                    if raw_name:
                        available_names[_normalize_model_id(str(raw_name))] = model_obj

                if target not in available_names:
                    sample = sorted(available_names.keys())[:10]
                    raise ModelUnavailableError(
                        f"Configured GEMINI_TEXT_MODEL '{self.model_name}' was not found in "
                        f"accessible models. Sample accessible models: {sample}"
                    )

                matched = available_names[target]
                supported_actions = getattr(matched, "supported_actions", None)
                if supported_actions and "generateContent" not in supported_actions:
                    raise ModelUnavailableError(
                        f"Model '{self.model_name}' does not support 'generateContent' "
                        f"(supported_actions={list(supported_actions)})."
                    )

            execute_with_retry(
                _check_models,
                max_retries=self._settings.max_retries,
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=self._settings.retry_max_delay_seconds,
                logger=self._logger,
                operation_label=f"models.list[{self.model_name}]",
            )
            self._model_verified = True
            self._logger.info("Verified Gemini text model availability: '%s'.", self.model_name)

    def generate_structured(
        self,
        *,
        sku: str,
        system_instruction: str,
        prompt: str | list[Any],
        response_schema: type[TModel],
        temperature: float | None = None,
    ) -> GeminiGenerationResult[TModel]:
        """Generate structured Pydantic output from text or multimodal contents."""
        self.verify_model_availability()
        request_id = uuid.uuid4().hex[:12]
        effective_temp = self._settings.content_temperature if temperature is None else temperature
        timeout_ms = int(self._settings.text_timeout_seconds * 1000)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=effective_temp,
            response_mime_type="application/json",
            response_schema=response_schema,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

        started_perf = time.perf_counter()

        def _invoke_once(attempt: int) -> tuple[TModel, int, int, int]:
            with self._semaphore:
                try:
                    response = self._client.models.generate_content(
                        model=self.model_name,
                        contents=prompt,
                        config=config,
                    )
                except Exception as exc:
                    raise self._classify_exception(exc) from exc

            parsed = self._parse_structured_response(response, response_schema)
            prompt_tok, out_tok, total_tok = self._extract_token_usage(response)
            return parsed, prompt_tok, out_tok, total_tok

        try:
            outcome = execute_with_retry(
                _invoke_once,
                max_retries=self._settings.max_retries,
                base_delay_seconds=self._settings.retry_base_delay_seconds,
                max_delay_seconds=self._settings.retry_max_delay_seconds,
                logger=self._logger,
                operation_label=f"generate_content[sku={sku}, req={request_id}]",
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - started_perf) * 1000)
            self._logger.error(
                "Gemini request failed: request_id=%s sku=%s model=%s latency_ms=%d error=%s",
                request_id,
                sku,
                self.model_name,
                latency_ms,
                exc,
            )
            raise

        latency_ms = int((time.perf_counter() - started_perf) * 1000)
        parsed_obj, prompt_tokens, output_tokens, total_tokens = outcome.value
        est_cost = self._estimate_cost_usd(prompt_tokens, output_tokens)

        self._logger.info(
            "Gemini request succeeded: request_id=%s sku=%s model=%s attempts=%d "
            "latency_ms=%d prompt_tokens=%d output_tokens=%d total_tokens=%d est_cost_usd=%s",
            request_id,
            sku,
            self.model_name,
            outcome.attempts,
            latency_ms,
            prompt_tokens,
            output_tokens,
            total_tokens,
            str(est_cost) if est_cost is not None else "unconfigured",
        )

        return GeminiGenerationResult(
            parsed=parsed_obj,
            request_id=request_id,
            model_used=self.model_name,
            attempts=outcome.attempts,
            retries=outcome.retries,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=est_cost,
        )

    def generate_search_grounded(
        self,
        *,
        sku: str,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = 0.1,
    ) -> GeminiSearchResult:
        """Execute Google Search-grounded Gemini query and return citation chunks + prose."""
        self.verify_model_availability()
        search_model = self._settings.effective_search_model or self.model_name
        request_id = uuid.uuid4().hex[:12]
        effective_temp = 0.1 if temperature is None else temperature
        timeout_ms = int(self._settings.search_timeout_seconds * 1000)

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=effective_temp,
            tools=[types.Tool(google_search=types.GoogleSearch())],
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

        started_perf = time.perf_counter()

        def _invoke_search(
            _attempt: int,
        ) -> tuple[str, list[SearchGroundingChunk], list[str], int, int, int]:
            with self._semaphore:
                try:
                    response = self._client.models.generate_content(
                        model=search_model,
                        contents=prompt,
                        config=config,
                    )
                except Exception as exc:
                    raise self._classify_exception(exc) from exc

            raw_text = self._safe_extract_response_text(response)
            chunks, web_queries = self._extract_grounding_metadata(response)
            if not raw_text and not chunks:
                finish_reason = self._extract_finish_reason(response)
                raise InvalidResponseError(
                    f"Gemini search returned empty output (finish_reason={finish_reason!r})."
                )
            p_tok, o_tok, t_tok = self._extract_token_usage(response)
            return raw_text, chunks, web_queries, p_tok, o_tok, t_tok

        outcome = execute_with_retry(
            _invoke_search,
            max_retries=self._settings.max_retries,
            base_delay_seconds=self._settings.retry_base_delay_seconds,
            max_delay_seconds=self._settings.retry_max_delay_seconds,
            logger=self._logger,
            operation_label=f"google_search[sku={sku}, req={request_id}]",
        )

        latency_ms = int((time.perf_counter() - started_perf) * 1000)
        text_out, chunks, web_queries, p_tok, o_tok, t_tok = outcome.value
        est_cost = self._estimate_cost_usd(p_tok, o_tok)

        self._logger.info(
            "Gemini search-grounded request succeeded: request_id=%s sku=%s model=%s "
            "attempts=%d latency_ms=%d chunks=%d total_tokens=%d",
            request_id,
            sku,
            search_model,
            outcome.attempts,
            latency_ms,
            len(chunks),
            t_tok,
        )

        return GeminiSearchResult(
            text=text_out,
            chunks=chunks,
            web_search_queries=web_queries,
            request_id=request_id,
            model_used=search_model,
            attempts=outcome.attempts,
            retries=outcome.retries,
            latency_ms=latency_ms,
            prompt_tokens=p_tok,
            output_tokens=o_tok,
            total_tokens=t_tok,
            estimated_cost_usd=est_cost,
        )

    @staticmethod
    def _extract_grounding_metadata(
        response: Any,
    ) -> tuple[list[SearchGroundingChunk], list[str]]:
        chunks_out: list[SearchGroundingChunk] = []
        web_queries: list[str] = []
        candidates = list(getattr(response, "candidates", None) or [])
        if not candidates:
            return chunks_out, web_queries

        gm = getattr(candidates[0], "grounding_metadata", None)
        if gm is None:
            return chunks_out, web_queries

        web_queries = [str(q) for q in (getattr(gm, "web_search_queries", None) or []) if q]
        raw_chunks = list(getattr(gm, "grounding_chunks", None) or [])
        for entry in raw_chunks:
            web = getattr(entry, "web", None)
            if web is None:
                continue
            uri = str(getattr(web, "uri", None) or "").strip()
            if not uri.lower().startswith(("http://", "https://")):
                continue
            title = getattr(web, "title", None)
            domain = getattr(web, "domain", None)
            chunks_out.append(
                SearchGroundingChunk(
                    uri=uri,
                    title=str(title).strip() if title else None,
                    domain=str(domain).strip() if domain else None,
                )
            )
        return chunks_out, web_queries

    def _estimate_cost_usd(self, prompt_tokens: int, output_tokens: int) -> Decimal | None:
        in_rate = self._settings.gemini_input_cost_per_1m_tokens
        out_rate = self._settings.gemini_output_cost_per_1m_tokens
        if in_rate is None or out_rate is None:
            return None
        million = Decimal("1000000")
        cost = (Decimal(prompt_tokens) * in_rate / million) + (
            Decimal(output_tokens) * out_rate / million
        )
        return cost.quantize(Decimal("0.000001"))

    @staticmethod
    def _extract_token_usage(response: Any) -> tuple[int, int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return 0, 0, 0
        prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tok = int(getattr(usage, "total_token_count", 0) or (prompt_tok + out_tok))
        return prompt_tok, out_tok, total_tok

    @staticmethod
    def _extract_finish_reason(response: Any) -> Any:
        candidates = list(getattr(response, "candidates", None) or [])
        return getattr(candidates[0], "finish_reason", None) if candidates else None

    @classmethod
    def _safe_extract_response_text(cls, response: Any) -> str:
        """Read response.text safely, converting blocked-candidate ValueError cleanly."""
        try:
            raw_text = getattr(response, "text", None)
        except ValueError as exc:
            finish_reason = cls._extract_finish_reason(response)
            raise InvalidResponseError(
                f"Gemini response blocked or unreadable (finish_reason={finish_reason!r}): {exc}"
            ) from exc
        return raw_text.strip() if isinstance(raw_text, str) else ""

    @classmethod
    def _parse_structured_response(cls, response: Any, response_schema: type[TModel]) -> TModel:
        parsed_attr = getattr(response, "parsed", None)
        if parsed_attr is not None:
            if isinstance(parsed_attr, response_schema):
                return parsed_attr
            try:
                return response_schema.model_validate(parsed_attr)
            except ValidationError as exc:
                raise InvalidResponseError(
                    f"SDK parsed payload failed {response_schema.__name__} validation: {exc}"
                ) from exc

        cleaned_text = cls._safe_extract_response_text(response)
        if not cleaned_text:
            finish_reason = cls._extract_finish_reason(response)
            raise InvalidResponseError(
                f"Gemini returned an empty response payload (finish_reason={finish_reason!r})."
            )

        if cleaned_text.startswith("```"):
            lines = cleaned_text.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                cleaned_text = "\n".join(lines[1:-1]).strip()

        try:
            payload = json.loads(cleaned_text)
        except json.JSONDecodeError as exc:
            raise InvalidResponseError(f"Gemini returned invalid JSON: {exc}") from exc

        try:
            return response_schema.model_validate(payload)
        except ValidationError as exc:
            raise InvalidResponseError(
                f"JSON failed {response_schema.__name__} schema validation: {exc}"
            ) from exc

    @staticmethod
    def _classify_exception(exc: Exception) -> Exception:
        return classify_gemini_exception(exc)
