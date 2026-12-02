"""M03 Product Content Generation Agent and deterministic ProductContextBuilder."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

from config import AppSettings
from schemas import (
    AssemblyRequired,
    AttemptDiagnostic,
    ClaimType,
    ContentQualityReport,
    ContentStatus,
    ContentValidationReport,
    KeyFeatureClaim,
    LLMProductContentOutput,
    ProductAttributes,
    ProductContent,
    ProductContext,
    ReviewStatus,
    SourceBullet,
    ValidationStatus,
    VendorProduct,
)
from services.content_cache_service import ContentCacheService
from services.content_quality_service import ContentQualityService
from services.content_validation_service import ContentValidationService
from services.gemini_service import TextGenerationServiceProtocol
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

_BULLET_ID_RE = re.compile(r"^Bullet\s+(\d+)$")
_SEAT_DIM_RE = re.compile(
    r"(Seat Height|Seat Depth|Seat Width|Seat Back Height|Arm Height)\s*:\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_SECONDARY_DIM_RE = re.compile(
    r"([A-Za-z][A-Za-z\s]+Dimension)\s*:\s*([0-9.]+\s*L\s*x\s*[0-9.]+\s*W\s*x\s*[0-9.]+\s*H[^,]*)",
    re.IGNORECASE,
)
_WEIGHT_CAP_RE = re.compile(
    r"Supports\s+(?:up\s+to\s+)?(\d+(?:\.\d+)?)\s*lbs?",
    re.IGNORECASE,
)


def load_prompt_assets(prompt_dir: Path | str = Path("prompts")) -> tuple[str, str, str]:
    """Load system/user prompt templates and return (system_prompt, user_template, sha256)."""
    base = Path(prompt_dir)
    sys_text = (base / "product_content_system.txt").read_text(encoding="utf-8")
    usr_text = (base / "product_content_user_template.txt").read_text(encoding="utf-8")
    fingerprint = hashlib.sha256(f"{sys_text}\n---\n{usr_text}".encode()).hexdigest()
    return sys_text, usr_text, fingerprint


class ProductContextBuilder:
    """Deterministically builds a traceable, JSON-serializable ProductContext from VendorProduct."""

    @staticmethod
    def build(product: VendorProduct) -> ProductContext:
        """Extract verified specifications while keeping package/product dims strictly separate."""
        bullets: list[SourceBullet] = []
        if product.raw_bullets:

            def _bullet_sort_key(item: tuple[str, str]) -> int:
                m = _BULLET_ID_RE.match(item[0])
                return int(m.group(1)) if m else 9999

            for col_name, raw_text in sorted(product.raw_bullets.items(), key=_bullet_sort_key):
                cleaned = raw_text.strip()
                if cleaned:
                    bullets.append(SourceBullet(bullet_id=col_name, text=cleaned))
        else:
            for idx, text in enumerate(product.cleaned_bullets, start=1):
                cleaned = text.strip()
                if cleaned:
                    bullets.append(SourceBullet(bullet_id=f"Bullet {idx}", text=cleaned))

        # Product name only if explicitly supplied in non-bullet unexpected columns
        product_name: str | None = None
        for key in ("Product Name", "Item Name", "Title"):
            raw_name = product.extra_columns.get(key)
            if isinstance(raw_name, str) and raw_name.strip():
                product_name = raw_name.strip()
                break

        # Extract explicit product dimensions (never from shipping_cartons!)
        product_dims_text: str | None = None
        explicit_weight: Decimal | None = None
        if product.product_dimensions:
            primary = product.product_dimensions[0]
            if (
                primary.length_in is not None
                and primary.width_in is not None
                and primary.height_in is not None
            ):
                product_dims_text = (
                    f"{primary.length_in:g}L x {primary.width_in:g}W x {primary.height_in:g}H in"
                )
            elif primary.dim_text:
                product_dims_text = primary.dim_text
            if primary.weight_lbs is not None:
                explicit_weight = Decimal(f"{primary.weight_lbs:g}")

        # Extract explicit seat/secondary piece dimensions & weight capacity from bullets
        seat_dims: dict[str, str] = {}
        additional_specs: dict[str, str] = {}
        weight_capacity: Decimal | None = None

        for bullet in bullets:
            for label, val in _SEAT_DIM_RE.findall(bullet.text):
                normalized_label = " ".join(w.capitalize() for w in label.split())
                seat_dims[normalized_label] = f"{val} in"

            for sec_label, sec_val in _SECONDARY_DIM_RE.findall(bullet.text):
                clean_lbl = " ".join(w.capitalize() for w in sec_label.split())
                additional_specs[clean_lbl] = f"{sec_val.strip()} in"

            cap_match = _WEIGHT_CAP_RE.search(bullet.text)
            if cap_match and weight_capacity is None:
                weight_capacity = Decimal(cap_match.group(1))

        evidence_ids: list[str] = ["SKU"]
        if product.masked_sku:
            evidence_ids.append("Masked SKU")
        if product.brand:
            evidence_ids.append("Brand")
        if product.vendor_name:
            evidence_ids.append("Vendor")
        if product.category:
            evidence_ids.append("Category")
        if product_name:
            evidence_ids.append("Product Name")
        if product.color:
            evidence_ids.append("Color")
        if product.material_used:
            evidence_ids.append("Material Used")
        if product.assembly_required != AssemblyRequired.UNKNOWN:
            evidence_ids.append("Assembly Required")
        if product_dims_text:
            evidence_ids.append("Product Dimensions")
        if seat_dims:
            evidence_ids.append("Seat Dimensions")
        if explicit_weight is not None:
            evidence_ids.append("Product Weight")
        evidence_ids.extend(additional_specs.keys())
        evidence_ids.extend(b.bullet_id for b in bullets)

        base_payload: dict[str, Any] = {
            "sku": product.sku,
            "masked_sku": product.masked_sku,
            "brand": product.brand,
            "vendor_name": product.vendor_name,
            "category": product.category,
            "product_name": product_name,
            "color": product.color,
            "material": product.material_used,
            "assembly_required": product.assembly_required,
            "bullets": [b.model_dump(mode="json") for b in bullets],
            "product_dimensions": [d.model_dump(mode="json") for d in product.product_dimensions],
            "product_dimensions_text": product_dims_text,
            "seat_dimensions": seat_dims,
            "explicit_weight_lbs": str(explicit_weight) if explicit_weight is not None else None,
            "weight_capacity_lbs": str(weight_capacity) if weight_capacity is not None else None,
            "shipping_cartons_excluded_from_product_dims": [
                c.model_dump(mode="json") for c in product.shipping_cartons
            ],
            "additional_specs": additional_specs,
            "available_evidence_ids": evidence_ids,
        }
        canonical = json.dumps(base_payload, sort_keys=True, separators=(",", ":"))
        context_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        return ProductContext(
            sku=product.sku,
            masked_sku=product.masked_sku,
            brand=product.brand,
            vendor_name=product.vendor_name,
            category=product.category,
            product_name=product_name,
            color=product.color,
            material=product.material_used,
            assembly_required=product.assembly_required,
            bullets=bullets,
            product_dimensions=product.product_dimensions,
            product_dimensions_text=product_dims_text,
            seat_dimensions=seat_dims,
            explicit_weight_lbs=explicit_weight,
            weight_capacity_lbs=weight_capacity,
            shipping_cartons_excluded_from_product_dims=product.shipping_cartons,
            additional_specs=additional_specs,
            available_evidence_ids=evidence_ids,
            context_hash=context_hash,
        )


class ProductContentAgent:
    """Gemini-powered M03 content generation agent with grounding validation & repair."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        llm_service: TextGenerationServiceProtocol,
        validation_service: ContentValidationService | None = None,
        quality_service: ContentQualityService | None = None,
        cache_service: ContentCacheService | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm_service
        self._validator = validation_service or ContentValidationService()
        self._quality = quality_service or ContentQualityService(settings)
        self._logger = logger or logging.getLogger("benzara.content_agent")
        self._system_prompt, self._user_template, prompt_fp = load_prompt_assets(prompt_dir)
        self._cache = cache_service or ContentCacheService(
            settings, prompt_fingerprint=prompt_fp, logger=self._logger
        )

    @property
    def cache_service(self) -> ContentCacheService:
        """Return active ContentCacheService for cache telemetry."""
        return self._cache

    def generate_for_product(
        self,
        product: VendorProduct,
        *,
        force_regenerate: bool = False,
    ) -> tuple[ProductContent, dict[str, int]]:
        """Generate, validate, score, and optionally repair content for one VendorProduct.

        Returns (ProductContent, call_telemetry) where call_telemetry tracks
        {'api_attempts': int, 'api_retries': int}.
        """
        context = ProductContextBuilder.build(product)
        return self.generate_from_context(
            context,
            masked_sku=product.masked_sku or product.sku,
            force_regenerate=force_regenerate,
        )

    def generate_from_context(
        self,
        context: ProductContext,
        *,
        masked_sku: str | None = None,
        force_regenerate: bool = False,
    ) -> tuple[ProductContent, dict[str, int]]:
        """Generate and validate content directly from a pre-built ProductContext."""
        started_perf = time.perf_counter()
        resolved_masked_sku = (masked_sku or context.masked_sku or context.sku).strip()

        if not force_regenerate:
            cached = self._cache.get(context)
            if cached is not None:
                self._logger.info("Cache hit for SKU '%s'.", context.sku)
                return cached, {"api_attempts": 0, "api_retries": 0}

        if not context.bullets:
            reason = "Source vendor product has zero populated bullet points."
            return (
                self._build_failed_or_review_empty(
                    context=context,
                    masked_sku=resolved_masked_sku,
                    status=ContentStatus.NEEDS_REVIEW,
                    review_reasons=[reason],
                    error_message=None,
                    latency_ms=int((time.perf_counter() - started_perf) * 1000),
                ),
                {"api_attempts": 0, "api_retries": 0},
            )

        max_repair_rounds = self._settings.content_max_repair_attempts
        total_rounds = 1 + max_repair_rounds
        attempt_history: list[AttemptDiagnostic] = []
        repair_errors: list[str] = []

        total_api_attempts = 0
        total_api_retries = 0
        cum_prompt_tokens = 0
        cum_output_tokens = 0
        cum_total_tokens = 0
        cum_cost: Decimal | None = None

        last_llm_output: LLMProductContentOutput | None = None
        last_val_report: ContentValidationReport | None = None
        last_quality_report: ContentQualityReport | None = None

        for round_idx in range(1, total_rounds + 1):
            prompt = self._build_user_prompt(context, repair_errors=repair_errors)
            round_start = time.perf_counter()

            try:
                gen_result = self._llm.generate_structured(
                    sku=context.sku,
                    system_instruction=self._system_prompt,
                    prompt=prompt,
                    response_schema=LLMProductContentOutput,
                )
            except PermanentAPIError as exc:
                self._logger.error(
                    "Permanent API error on SKU '%s' (round %d): %s",
                    context.sku,
                    round_idx,
                    exc,
                )
                attempt_history.append(
                    AttemptDiagnostic(
                        attempt_number=round_idx,
                        failure_category="permanent_api_error",
                        errors=[str(exc)],
                        latency_ms=int((time.perf_counter() - round_start) * 1000),
                    )
                )
                return (
                    self._build_failed_or_review_empty(
                        context=context,
                        masked_sku=resolved_masked_sku,
                        status=ContentStatus.FAILED,
                        review_reasons=[],
                        error_message=str(exc),
                        attempt_history=attempt_history,
                        latency_ms=int((time.perf_counter() - started_perf) * 1000),
                    ),
                    {"api_attempts": total_api_attempts + 1, "api_retries": total_api_retries},
                )
            except TransientAPIError as exc:
                total_api_attempts += 1 + self._settings.max_retries
                total_api_retries += self._settings.max_retries
                attempt_history.append(
                    AttemptDiagnostic(
                        attempt_number=round_idx,
                        failure_category="transient_api_exhausted",
                        errors=[str(exc)],
                        latency_ms=int((time.perf_counter() - round_start) * 1000),
                    )
                )
                return (
                    self._build_failed_or_review_empty(
                        context=context,
                        masked_sku=resolved_masked_sku,
                        status=ContentStatus.FAILED,
                        review_reasons=[],
                        error_message=str(exc),
                        attempt_history=attempt_history,
                        latency_ms=int((time.perf_counter() - started_perf) * 1000),
                    ),
                    {"api_attempts": total_api_attempts, "api_retries": total_api_retries},
                )
            except InvalidResponseError as exc:
                total_api_attempts += 1
                err_msg = str(exc)
                repair_errors = [f"Schema/JSON error: {err_msg}"]
                attempt_history.append(
                    AttemptDiagnostic(
                        attempt_number=round_idx,
                        failure_category="schema_or_json_failure",
                        errors=[err_msg],
                        latency_ms=int((time.perf_counter() - round_start) * 1000),
                    )
                )
                if round_idx < total_rounds:
                    continue
                return (
                    self._build_failed_or_review_empty(
                        context=context,
                        masked_sku=resolved_masked_sku,
                        status=ContentStatus.FAILED,
                        review_reasons=[],
                        error_message=err_msg,
                        attempt_history=attempt_history,
                        latency_ms=int((time.perf_counter() - started_perf) * 1000),
                    ),
                    {"api_attempts": total_api_attempts, "api_retries": total_api_retries},
                )

            # Accumulate SDK call metrics
            total_api_attempts += gen_result.attempts
            total_api_retries += gen_result.retries
            cum_prompt_tokens += gen_result.prompt_tokens
            cum_output_tokens += gen_result.output_tokens
            cum_total_tokens += gen_result.total_tokens
            if gen_result.estimated_cost_usd is not None:
                cum_cost = (cum_cost or Decimal("0")) + gen_result.estimated_cost_usd

            llm_out = gen_result.parsed
            val_report = self._validator.validate(context=context, output=llm_out)
            qual_report = self._quality.evaluate(
                context=context, output=llm_out, validation_report=val_report
            )

            last_llm_output = llm_out
            last_val_report = val_report
            last_quality_report = qual_report

            if qual_report.passed and val_report.grounding_passed:
                content = self._assemble_content(
                    context=context,
                    masked_sku=resolved_masked_sku,
                    llm_output=llm_out,
                    val_report=val_report,
                    qual_report=qual_report,
                    status=ContentStatus.SUCCESS,
                    review_status=ReviewStatus.APPROVED,
                    model_used=gen_result.model_used,
                    attempt_history=attempt_history,
                    latency_ms=int((time.perf_counter() - started_perf) * 1000),
                    token_usage={
                        "prompt_tokens": cum_prompt_tokens,
                        "output_tokens": cum_output_tokens,
                        "total_tokens": cum_total_tokens,
                    },
                    estimated_cost_usd=cum_cost,
                )
                self._cache.put(context, content)
                return content, {
                    "api_attempts": total_api_attempts,
                    "api_retries": total_api_retries,
                }

            # If model flags insufficient evidence without hallucinating, accept NEEDS_REVIEW
            if llm_out.insufficient_evidence and val_report.grounding_passed:
                reasons = qual_report.review_reasons or [
                    "Insufficient vendor evidence for 5 features."
                ]
                content = self._assemble_content(
                    context=context,
                    masked_sku=resolved_masked_sku,
                    llm_output=llm_out,
                    val_report=val_report,
                    qual_report=qual_report,
                    status=ContentStatus.NEEDS_REVIEW,
                    review_status=ReviewStatus.NEEDS_REVIEW,
                    review_reasons=reasons,
                    model_used=gen_result.model_used,
                    attempt_history=attempt_history,
                    latency_ms=int((time.perf_counter() - started_perf) * 1000),
                    token_usage={
                        "prompt_tokens": cum_prompt_tokens,
                        "output_tokens": cum_output_tokens,
                        "total_tokens": cum_total_tokens,
                    },
                    estimated_cost_usd=cum_cost,
                )
                return content, {
                    "api_attempts": total_api_attempts,
                    "api_retries": total_api_retries,
                }

            # Record failure details and prepare targeted repair instructions
            failure_cat = (
                "grounding_failure" if not val_report.grounding_passed else "quality_failure"
            )
            repair_errors = [
                *[f"[{i.code}] {i.message}" for i in val_report.issues if i.severity == "ERROR"],
                *qual_report.review_reasons,
            ]
            attempt_history.append(
                AttemptDiagnostic(
                    attempt_number=round_idx,
                    failure_category=failure_cat,
                    errors=list(dict.fromkeys(repair_errors)),
                    latency_ms=gen_result.latency_ms,
                )
            )
            if round_idx < total_rounds:
                self._logger.warning(
                    "SKU '%s' failed %s on round %d/%d; retrying with repair feedback.",
                    context.sku,
                    failure_cat,
                    round_idx,
                    total_rounds,
                )

        # Repair attempts exhausted — return NEEDS_REVIEW cleanly (never approved!)
        assert last_llm_output is not None
        assert last_val_report is not None
        assert last_quality_report is not None

        final_reasons = list(
            dict.fromkeys(
                [
                    *last_quality_report.review_reasons,
                    *[
                        f"[{i.code}] {i.message}"
                        for i in last_val_report.issues
                        if i.severity == "ERROR"
                    ],
                ]
            )
        ) or ["Failed validation/quality checks after maximum repair attempts."]

        content = self._assemble_content(
            context=context,
            masked_sku=resolved_masked_sku,
            llm_output=last_llm_output,
            val_report=last_val_report,
            qual_report=last_quality_report,
            status=ContentStatus.NEEDS_REVIEW,
            review_status=ReviewStatus.NEEDS_REVIEW,
            review_reasons=final_reasons,
            model_used=self._llm.model_name,
            attempt_history=attempt_history,
            latency_ms=int((time.perf_counter() - started_perf) * 1000),
            token_usage={
                "prompt_tokens": cum_prompt_tokens,
                "output_tokens": cum_output_tokens,
                "total_tokens": cum_total_tokens,
            },
            estimated_cost_usd=cum_cost,
        )
        return content, {
            "api_attempts": total_api_attempts,
            "api_retries": total_api_retries,
        }

    def _build_user_prompt(self, context: ProductContext, *, repair_errors: list[str]) -> str:
        ctx_dict = context.model_dump(mode="json")
        ctx_dict.pop("context_hash", None)
        ctx_json = json.dumps(ctx_dict, indent=2)

        repair_section = ""
        if repair_errors:
            bullet_lines = "\n".join(f"- {err}" for err in repair_errors)
            repair_section = (
                "\nCORRECTION REQUIRED FROM PREVIOUS ATTEMPT:\n"
                "Fix ALL of the following validation/grounding issues without inventing data:\n"
                f"{bullet_lines}\n"
            )

        return self._user_template.format(
            sku=context.sku,
            available_evidence_ids=json.dumps(context.available_evidence_ids),
            product_context_json=ctx_json,
            repair_section=repair_section,
        )

    @staticmethod
    def _assemble_content(
        *,
        context: ProductContext,
        masked_sku: str,
        llm_output: LLMProductContentOutput,
        val_report: ContentValidationReport,
        qual_report: ContentQualityReport,
        status: ContentStatus,
        review_status: ReviewStatus,
        model_used: str,
        attempt_history: list[AttemptDiagnostic],
        latency_ms: int,
        token_usage: dict[str, int],
        estimated_cost_usd: Decimal | None,
        review_reasons: list[str] | None = None,
    ) -> ProductContent:
        attrs_in = llm_output.attributes
        missing_fields: list[str] = []
        if not context.color:
            missing_fields.append("color")
        if not context.material:
            missing_fields.append("material")
        if context.assembly_required == AssemblyRequired.UNKNOWN:
            missing_fields.append("assembly_required")
        if not context.product_dimensions_text and not context.product_dimensions:
            missing_fields.append("product_dimensions")

        extra_attrs: dict[str, str | float | int | bool | None] = {
            item.name: item.value for item in attrs_in.additional_attributes
        }
        dims_summary = attrs_in.product_dimensions or context.product_dimensions_text or "Unknown"
        weight_num = (
            float(context.explicit_weight_lbs) if context.explicit_weight_lbs is not None else None
        )
        cap_num = (
            float(context.weight_capacity_lbs) if context.weight_capacity_lbs is not None else None
        )

        product_attrs = ProductAttributes(
            color=context.color or attrs_in.color or "Unknown",
            material=context.material or attrs_in.material or "Unknown",
            assembly_required=context.assembly_required,
            dimensions_summary=dims_summary,
            brand=context.brand,
            category=context.category,
            product_dimensions=attrs_in.product_dimensions or context.product_dimensions_text,
            seat_dimensions=attrs_in.seat_dimensions
            or (
                ", ".join(f"{k}: {v}" for k, v in context.seat_dimensions.items())
                if context.seat_dimensions
                else None
            ),
            weight=attrs_in.weight
            or (f"{context.explicit_weight_lbs:g} lbs" if context.explicit_weight_lbs else None),
            dimensions_by_piece=dict(context.seat_dimensions),
            weight_lbs=weight_num,
            weight_capacity_lbs=cap_num,
            style=attrs_in.style,
            collection_name=attrs_in.collection_name,
            additional_attributes=extra_attrs,
            missing_or_unknown_fields=missing_fields,
        )

        feature_claims = [
            KeyFeatureClaim(
                feature=item.feature.strip(),
                source_evidence=item.source_evidence,
                claim_type=ClaimType(item.claim_type),
            )
            for item in llm_output.key_features
        ]
        feature_strings = [item.feature for item in feature_claims]

        all_refs = list(
            dict.fromkeys(
                [
                    *llm_output.source_references,
                    *[ref for fc in feature_claims for ref in fc.source_evidence],
                ]
            )
        )

        warnings = [i.message for i in val_report.issues if i.severity == "WARNING"]

        return ProductContent(
            sku=context.sku,
            masked_sku=masked_sku,
            product_title=llm_output.product_title.strip(),
            product_description=llm_output.product_description.strip(),
            key_features=feature_strings,
            feature_claims=feature_claims,
            attributes=product_attrs,
            status=status,
            validation_status=val_report.validation_status,
            review_status=review_status,
            quality_score=qual_report.overall_score,
            review_reasons=review_reasons
            or ([] if status == ContentStatus.SUCCESS else qual_report.review_reasons),
            source_references=all_refs,
            quality_report=qual_report,
            validation_report=val_report,
            model_used=model_used,
            grounding_warnings=warnings,
            attempt_history=attempt_history,
            cache_hit=False,
            latency_ms=latency_ms,
            token_usage=token_usage,
            estimated_cost_usd=estimated_cost_usd,
        )

    @staticmethod
    def _build_failed_or_review_empty(
        *,
        context: ProductContext,
        masked_sku: str,
        status: ContentStatus,
        review_reasons: list[str],
        error_message: str | None,
        attempt_history: list[AttemptDiagnostic] | None = None,
        latency_ms: int = 0,
    ) -> ProductContent:
        attrs = ProductAttributes(
            color=context.color or "Unknown",
            material=context.material or "Unknown",
            assembly_required=context.assembly_required,
            dimensions_summary=context.product_dimensions_text or "Unknown",
            brand=context.brand,
            category=context.category,
            product_dimensions=context.product_dimensions_text,
            weight=(
                f"{context.explicit_weight_lbs:g} lbs" if context.explicit_weight_lbs else None
            ),
            dimensions_by_piece=dict(context.seat_dimensions),
            weight_lbs=(
                float(context.explicit_weight_lbs)
                if context.explicit_weight_lbs is not None
                else None
            ),
            weight_capacity_lbs=(
                float(context.weight_capacity_lbs)
                if context.weight_capacity_lbs is not None
                else None
            ),
        )
        return ProductContent(
            sku=context.sku,
            masked_sku=masked_sku,
            product_title="",
            product_description="",
            key_features=[],
            feature_claims=[],
            attributes=attrs,
            status=status,
            validation_status=ValidationStatus.FAILED,
            review_status=(
                ReviewStatus.REJECTED
                if status == ContentStatus.FAILED
                else ReviewStatus.NEEDS_REVIEW
            ),
            quality_score=Decimal("0.00"),
            review_reasons=review_reasons,
            error_message=error_message,
            attempt_history=attempt_history or [],
            latency_ms=latency_ms,
        )
