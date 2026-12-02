"""Product content generation schemas grounded strictly in vendor specifications."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from schemas.vendor import AssemblyRequired, DimensionSpec

_BANNED_PLACEHOLDERS: tuple[str, ...] = (
    "lorem ipsum",
    "tbd",
    "placeholder",
    "insert description",
    "insert title",
    "coming soon",
)


class ContentStatus(StrEnum):
    """Execution status for product content generation per SKU."""

    SUCCESS = "success"
    NEEDS_REVIEW = "needs_review"
    PARTIAL = "partial"
    FAILED = "failed"


class ValidationStatus(StrEnum):
    """Deterministic claim-level validation status."""

    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"


class ReviewStatus(StrEnum):
    """Merchandising approval readiness status."""

    APPROVED = "approved"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"


class ClaimType(StrEnum):
    """Taxonomy of factual claims inside generated product features."""

    FUNCTIONAL = "functional"
    MATERIAL = "material"
    DIMENSION = "dimension"
    DESIGN = "design"
    ASSEMBLY = "assembly"
    SAFETY = "safety"
    CAPACITY = "capacity"
    COLLECTION = "collection"


class SourceBullet(BaseModel):
    """Traceable vendor bullet entry preserving exact original source column ID."""

    model_config = ConfigDict(extra="forbid")

    bullet_id: str = Field(..., min_length=1, description="Original column name, e.g. 'Bullet 1'.")
    text: str = Field(..., min_length=1, description="Cleaned non-empty bullet text.")


class ProductContext(BaseModel):
    """Deterministic, JSON-serializable product context built exclusively from VendorProduct."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr = Field(..., description="Original SKU preserved strictly as string.")
    masked_sku: StrictStr | None = Field(default=None)
    brand: str | None = Field(default=None)
    vendor_name: str | None = Field(default=None)
    category: str | None = Field(default=None)
    product_name: str | None = Field(
        default=None, description="Explicit product name if present; null if absent."
    )
    color: str | None = Field(default=None)
    material: str | None = Field(default=None)
    assembly_required: AssemblyRequired = Field(default=AssemblyRequired.UNKNOWN)
    bullets: list[SourceBullet] = Field(default_factory=list)
    product_dimensions: list[DimensionSpec] = Field(default_factory=list)
    product_dimensions_text: str | None = Field(default=None)
    seat_dimensions: dict[str, str] = Field(default_factory=dict)
    explicit_weight_lbs: Decimal | None = Field(default=None, gt=Decimal("0"))
    weight_capacity_lbs: Decimal | None = Field(default=None, gt=Decimal("0"))
    shipping_cartons_excluded_from_product_dims: list[DimensionSpec] = Field(default_factory=list)
    additional_specs: dict[str, str] = Field(default_factory=dict)
    available_evidence_ids: list[str] = Field(default_factory=list)
    context_hash: str = Field(..., min_length=16)

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned


class KeyFeatureClaim(BaseModel):
    """Single evidence-grounded feature bullet with source provenance."""

    model_config = ConfigDict(extra="forbid")

    feature: str = Field(..., min_length=3)
    source_evidence: list[str] = Field(
        ...,
        min_length=1,
        description="Source bullet IDs or attribute names supporting this feature.",
    )
    claim_type: ClaimType


class ProductAttributes(BaseModel):
    """Structured marketplace listing attributes strictly grounded in VendorProduct."""

    model_config = ConfigDict(extra="forbid")

    # Mandatory fields — no fabricated defaults allowed; unknown must be stated explicitly.
    color: str = Field(..., min_length=1, description="Exact vendor color or 'Unknown'.")
    material: str = Field(
        ..., min_length=1, description="Normalized vendor materials or 'Unknown'."
    )
    assembly_required: AssemblyRequired = Field(
        ..., description="Verified assembly requirement ('Yes', 'No', or 'Unknown')."
    )
    dimensions_summary: str = Field(
        ..., min_length=1, description="Verified product dimensions or 'Unknown'."
    )

    # Optional structured fields (never fabricated if missing)
    brand: str | None = Field(default=None)
    category: str | None = Field(default=None)
    product_dimensions: str | None = Field(default=None)
    seat_dimensions: str | None = Field(default=None)
    weight: str | None = Field(default=None)
    dimensions_by_piece: dict[str, str] = Field(
        default_factory=dict,
        description="Secondary piece or seat dimensions verified from vendor bullets.",
    )
    weight_lbs: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    weight_capacity_lbs: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    style: str | None = Field(default=None)
    collection_name: str | None = Field(default=None)
    additional_features: list[str] = Field(default_factory=list)
    additional_attributes: dict[str, str | float | int | bool | None] = Field(default_factory=dict)
    missing_or_unknown_fields: list[str] = Field(default_factory=list)


# Clean Gemini response_schema-compatible models (no dict[str, Any] or extra="forbid" issues)
class LLMFeatureClaim(BaseModel):
    """Gemini structured output item representing one grounded key feature."""

    feature: str = Field(..., min_length=3)
    source_evidence: list[str] = Field(..., min_length=1)
    claim_type: ClaimType


class LLMAdditionalAttribute(BaseModel):
    """Structured key-value attribute pair compatible with Gemini response_schema."""

    name: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    source_evidence: str = Field(..., min_length=1)


class LLMAttributes(BaseModel):
    """Gemini structured output attributes block."""

    brand: str | None = None
    category: str | None = None
    color: str | None = None
    material: str | None = None
    assembly_required: bool | None = None
    product_dimensions: str | None = None
    seat_dimensions: str | None = None
    weight: str | None = None
    weight_capacity_lbs: float | None = None
    style: str | None = None
    collection_name: str | None = None
    additional_attributes: list[LLMAdditionalAttribute] = Field(default_factory=list)


class LLMProductContentOutput(BaseModel):
    """Strict Gemini structured JSON response schema for M03 content generation."""

    sku: str = Field(..., min_length=1)
    product_title: str = Field(default="")
    product_description: str = Field(default="")
    key_features: list[LLMFeatureClaim] = Field(default_factory=list)
    attributes: LLMAttributes
    source_references: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    evidence_gaps: list[str] = Field(default_factory=list)


class ClaimValidationIssue(BaseModel):
    """Deterministic claim/grounding validation diagnostic."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(..., min_length=1)
    severity: str = Field(..., pattern=r"^(INFO|WARNING|ERROR)$")
    field_name: str = Field(..., min_length=1)
    message: str = Field(..., min_length=3)
    offending_text: str | None = Field(default=None)


class ContentValidationReport(BaseModel):
    """Deterministic grounding and consistency report for one ProductContent output."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    validation_status: ValidationStatus
    grounding_passed: bool
    sku_consistent: bool
    attributes_consistent: bool
    evidence_references_valid: bool
    numeric_specs_consistent: bool
    duplicates_detected: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    issues: list[ClaimValidationIssue] = Field(default_factory=list)


class ContentQualityReport(BaseModel):
    """Transparent deterministic quality score report for one generated listing."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    title_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    description_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    feature_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    attribute_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    grounding_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    overall_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    passed: bool
    review_reasons: list[str] = Field(default_factory=list)
    scoring_formula: str = Field(..., min_length=5)
    thresholds: dict[str, Decimal] = Field(default_factory=dict)


class AttemptDiagnostic(BaseModel):
    """Diagnostic record of a prior generation/repair attempt (kept out of listing copy)."""

    model_config = ConfigDict(extra="forbid")

    attempt_number: int = Field(..., ge=1)
    failure_category: str = Field(..., min_length=1)
    errors: list[str] = Field(default_factory=list)
    latency_ms: int = Field(default=0, ge=0)


class ProductContent(BaseModel):
    """Generated marketplace-ready product content for one vendor SKU."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr = Field(..., description="Original vendor SKU preserved as string.")
    masked_sku: StrictStr = Field(..., description="Original Masked SKU preserved as string.")
    product_title: str = Field(default="", description="Marketplace-ready product title.")
    product_description: str = Field(default="", description="Complete product listing narrative.")
    key_features: list[str] = Field(
        default_factory=list,
        description="Exactly 5 key feature bullets when status is 'success'.",
    )
    feature_claims: list[KeyFeatureClaim] = Field(
        default_factory=list,
        description="Evidence-backed claim objects corresponding to key_features.",
    )
    attributes: ProductAttributes
    status: ContentStatus

    validation_status: ValidationStatus = Field(default=ValidationStatus.PENDING)
    review_status: ReviewStatus = Field(default=ReviewStatus.NEEDS_REVIEW)
    quality_score: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("100"))
    review_reasons: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    quality_report: ContentQualityReport | None = Field(default=None)
    validation_report: ContentValidationReport | None = Field(default=None)

    model_used: str | None = Field(default=None)
    grounding_warnings: list[str] = Field(default_factory=list)
    error_message: str | None = Field(default=None)
    attempt_history: list[AttemptDiagnostic] = Field(default_factory=list)
    cache_hit: bool = Field(default=False)
    latency_ms: int | None = Field(default=None, ge=0)
    token_usage: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))

    @field_validator("sku", "masked_sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned

    @model_validator(mode="after")
    def _validate_content_integrity(self) -> ProductContent:
        if self.status == ContentStatus.SUCCESS:
            title = self.product_title.strip()
            desc = self.product_description.strip()
            if not title or not desc:
                raise ValueError(
                    "product_title and product_description must be non-empty "
                    "when status is 'success'."
                )
            if len(self.key_features) != 5 or any(not item.strip() for item in self.key_features):
                raise ValueError(
                    "key_features must contain exactly 5 non-empty items when status is 'success'."
                )
            if title.endswith("...") or any(
                item.strip().endswith("...") for item in self.key_features
            ):
                raise ValueError("Truncated ellipsis ('...') is forbidden in marketplace copy.")
            texts_to_check = [title, desc, *self.key_features]
            for text in texts_to_check:
                lowered = text.lower()
                for banned in _BANNED_PLACEHOLDERS:
                    if banned in lowered:
                        raise ValueError(f"Placeholder text '{banned}' detected in generated copy.")
        elif self.status == ContentStatus.NEEDS_REVIEW and not self.review_reasons:
            raise ValueError(
                "review_reasons must be non-empty when content generation status is 'needs_review'."
            )
        elif self.status == ContentStatus.FAILED and not (
            self.error_message and self.error_message.strip()
        ):
            raise ValueError(
                "error_message is required when content generation status is 'failed'."
            )
        return self


class ContentPipelineReport(BaseModel):
    """Execution and operational summary for M03 ContentGenerationPipeline."""

    model_config = ConfigDict(extra="forbid")

    generated_at_utc: datetime
    model_used: str
    prompt_version: str
    schema_version: str
    total_skus_discovered: int = Field(..., ge=0)
    succeeded_count: int = Field(..., ge=0)
    needs_review_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    cache_hits: int = Field(..., ge=0)
    cache_misses: int = Field(..., ge=0)
    total_api_attempts: int = Field(..., ge=0)
    total_api_retries: int = Field(..., ge=0)
    total_prompt_tokens: int = Field(..., ge=0)
    total_output_tokens: int = Field(..., ge=0)
    total_tokens: int = Field(..., ge=0)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    total_duration_ms: int = Field(..., ge=0)
    exported_files: dict[str, str] = Field(default_factory=dict)
    sku_statuses: list[dict[str, str]] = Field(default_factory=list)
