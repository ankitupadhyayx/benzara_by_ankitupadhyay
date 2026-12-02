"""Deterministic, hash-keyed content cache service with atomic writes."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from pydantic import ValidationError

from config import AppSettings
from schemas import ContentStatus, ProductContent, ProductContext, ReviewStatus
from utils.file_io import atomic_write_json

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class ContentCacheService:
    """Caches validated, approved ProductContent keyed by context, prompt, model, and schema."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        prompt_fingerprint: str = "",
        logger: logging.Logger | None = None,
    ) -> None:
        self._cache_dir = settings.content_cache_dir
        self._model_name = settings.gemini_text_model or ""
        self._prompt_version = settings.content_prompt_version
        self._schema_version = settings.content_schema_version
        self._prompt_fingerprint = prompt_fingerprint
        self._temperature = settings.content_temperature
        self._min_overall = str(settings.content_min_overall_quality_score)
        self._min_grounding = str(settings.content_min_grounding_score)
        self._logger = logger or logging.getLogger("benzara.content_cache")

        self.hits = 0
        self.misses = 0

    def build_cache_key(self, context: ProductContext) -> str:
        """Compute SHA-256 cache key across SKU, context, prompt, model, and schema."""
        payload = {
            "sku": context.sku,
            "context_hash": context.context_hash,
            "prompt_version": self._prompt_version,
            "prompt_fingerprint": self._prompt_fingerprint,
            "model_name": self._model_name,
            "schema_version": self._schema_version,
            "temperature": self._temperature,
            "min_overall_quality": self._min_overall,
            "min_grounding_quality": self._min_grounding,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _entry_path(self, sku: str, cache_key: str) -> Path:
        safe_sku = _SAFE_FILENAME_RE.sub("_", sku)
        return self._cache_dir / f"{safe_sku}_{cache_key[:16]}.json"

    def get(self, context: ProductContext) -> ProductContent | None:
        """Return cached approved ProductContent on cache hit, or None on miss/invalid entry."""
        key = self.build_cache_key(context)
        path = self._entry_path(context.sku, key)
        if not path.exists():
            self.misses += 1
            return None

        try:
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            if raw_obj.get("cache_key") != key:
                self.misses += 1
                return None
            content = ProductContent.model_validate(raw_obj["content"])
        except (OSError, json.JSONDecodeError, KeyError, ValidationError) as exc:
            self._logger.warning("Ignoring invalid cache entry '%s': %s", path.name, exc)
            self.misses += 1
            return None

        # Failed or unapproved content must never be served as valid approved cache
        if (
            content.status != ContentStatus.SUCCESS
            or content.review_status != ReviewStatus.APPROVED
        ):
            self.misses += 1
            return None

        self.hits += 1
        return content.model_copy(update={"cache_hit": True})

    def put(self, context: ProductContext, content: ProductContent) -> Path | None:
        """Persist only approved, successful ProductContent atomically to cache."""
        if (
            content.status != ContentStatus.SUCCESS
            or content.review_status != ReviewStatus.APPROVED
        ):
            return None

        key = self.build_cache_key(context)
        path = self._entry_path(context.sku, key)
        envelope = {
            "cache_key": key,
            "sku": context.sku,
            "model_name": self._model_name,
            "prompt_version": self._prompt_version,
            "schema_version": self._schema_version,
            "content": content.model_copy(update={"cache_hit": False}).model_dump(mode="json"),
        }
        atomic_write_json(path, envelope)
        return path
