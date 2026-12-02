"""Lifestyle image acquisition, analysis, creative direction, QA, and manifest schemas."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator


class ImageStatus(StrEnum):
    """Execution status for lifestyle image generation per SKU and per variant."""

    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


class SourceImageStatus(StrEnum):
    """Acquisition and validation outcome for source product photography."""

    DOWNLOADED = "downloaded"
    MISSING_URL = "missing_url"
    INVALID_URL = "invalid_url"
    BLOCKED_URL = "blocked_url"
    DOWNLOAD_FAILED = "download_failed"
    INVALID_IMAGE = "invalid_image"
    DUPLICATE_HASH = "duplicate_hash"


class ImageQAApprovalStatus(StrEnum):
    """Automated QA decision status for generated lifestyle variants."""

    APPROVED = "approved"
    NEEDS_REVIEW = "needs_review"
    REJECTED = "rejected"
    FAILED = "failed"


class VariantType(StrEnum):
    """Supported commercial photography lifestyle variants per SKU."""

    HERO_LIFESTYLE = "hero_lifestyle"
    DETAIL_LIFESTYLE = "detail_lifestyle"
    CONTEXTUAL_LIFESTYLE = "contextual_lifestyle"


class CompositionStrategy(StrEnum):
    """How the product was integrated into the lifestyle scene."""

    CLOUDFLARE_FLUX_IMAGE = "cloudflare_flux_image"
    GEMINI_EDIT_ONLY = "gemini_edit_only"
    DETERMINISTIC_COMPOSITE = "deterministic_composite_over_scene"
    FAILED = "failed"


class SourceImage(BaseModel):
    """Traceable record of a downloaded and validated source product image."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    sanitized_sku: str = Field(..., min_length=1)
    source_url: str | None = Field(default=None)
    local_path: str | None = Field(default=None)
    download_timestamp_utc: datetime
    content_sha256: str | None = Field(default=None)
    perceptual_hash: str | None = Field(default=None)
    duplicate_of_sku: str | None = Field(default=None)
    mime_type: str | None = Field(default=None)
    image_format: str | None = Field(default=None)
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    file_size_bytes: int | None = Field(default=None, ge=0)
    exif_orientation_normalized: bool = Field(default=False)
    studio_background_detected: bool | None = Field(default=None)
    dominant_foreground_rgb: tuple[int, int, int] | None = Field(default=None)
    status: SourceImageStatus
    error_reason: str | None = Field(default=None)
    schema_version: str = Field(default="v1.0.0")

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned


class VisualObservations(BaseModel):
    """Strictly visible photographic observations extracted from the source image."""

    # Omit extra="forbid" so Gemini response_schema accepts nested ImageAnalysisLLMOutput.
    product_type: str = Field(..., min_length=2)
    overall_silhouette: str = Field(..., min_length=3)
    shape_and_proportions: str = Field(..., min_length=3)
    visible_materials_and_textures: list[str] = Field(default_factory=list)
    dominant_colors: list[str] = Field(default_factory=list)
    surface_finish: str = Field(..., min_length=2)
    visible_component_count: str = Field(..., min_length=2)
    visible_construction_details: list[str] = Field(default_factory=list)
    distinctive_design_characteristics: list[str] = Field(default_factory=list)
    camera_angle: str = Field(..., min_length=2)
    product_orientation: str = Field(..., min_length=2)
    existing_background: str = Field(..., min_length=2)
    potential_image_quality_issues: list[str] = Field(default_factory=list)


class ImageAnalysisLLMOutput(BaseModel):
    """Gemini structured output schema for visual product analysis."""

    visible_observations: VisualObservations
    cannot_verify_visually: list[str] = Field(default_factory=list)


class ImageAnalysis(BaseModel):
    """Full source-image analysis preserving visible vs vendor vs unverifiable separation."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    source_image_hash: str | None = Field(default=None)
    visible_observations: VisualObservations
    vendor_verified_facts: dict[str, Any] = Field(default_factory=dict)
    cannot_verify_visually: list[str] = Field(default_factory=list)
    pixel_metrics: dict[str, Any] = Field(default_factory=dict)
    analysis_source: str = Field(..., min_length=3)
    analyzer_model: str | None = Field(default=None)
    analyzed_at_utc: datetime
    schema_version: str = Field(default="v1.0.0")


class CreativeVariantSpec(BaseModel):
    """Single distinct commercial photography variant concept within CreativeDirection."""

    # Omit extra="forbid" so Gemini response_schema accepts nested CreativeDirectionLLMOutput.
    variant_id: VariantType
    creative_concept: str = Field(..., min_length=5)
    scene_description: str = Field(..., min_length=10)
    camera_perspective: str = Field(..., min_length=3)
    composition: str = Field(..., min_length=5)
    lighting: str = Field(..., min_length=5)
    supporting_props: list[str] = Field(default_factory=list)
    prompt_focus: str = Field(..., min_length=5)
    negative_prompt: str = Field(..., min_length=5)


class CreativeDirectionLLMOutput(BaseModel):
    """Gemini structured output schema for product-tailored photography art direction."""

    product_category: str = Field(..., min_length=2)
    creative_concept: str = Field(..., min_length=5)
    scene_description: str = Field(..., min_length=10)
    interior_style: str = Field(..., min_length=3)
    environment: str = Field(..., min_length=5)
    composition: str = Field(..., min_length=5)
    camera_perspective: str = Field(..., min_length=3)
    lighting: str = Field(..., min_length=5)
    color_palette: list[str] = Field(default_factory=list)
    supporting_props: list[str] = Field(default_factory=list)
    background: str = Field(..., min_length=5)
    product_positioning: str = Field(..., min_length=5)
    visual_quality_requirements: list[str] = Field(default_factory=list)
    negative_prompt: str = Field(..., min_length=5)
    source_evidence: list[str] = Field(default_factory=list)
    variants: list[CreativeVariantSpec] = Field(default_factory=list)


class CreativeDirection(BaseModel):
    """Validated art direction blueprint for all lifestyle variants of one SKU."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    product_category: str = Field(..., min_length=2)
    creative_concept: str = Field(..., min_length=5)
    scene_description: str = Field(..., min_length=10)
    interior_style: str = Field(..., min_length=3)
    environment: str = Field(..., min_length=5)
    composition: str = Field(..., min_length=5)
    camera_perspective: str = Field(..., min_length=3)
    lighting: str = Field(..., min_length=5)
    color_palette: list[str] = Field(default_factory=list)
    supporting_props: list[str] = Field(default_factory=list)
    background: str = Field(..., min_length=5)
    product_positioning: str = Field(..., min_length=5)
    visual_quality_requirements: list[str] = Field(default_factory=list)
    negative_prompt: str = Field(..., min_length=5)
    source_evidence: list[str] = Field(default_factory=list)
    creative_direction_version: str = Field(default="v1.0.0")
    variants: list[CreativeVariantSpec] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class ImageGenerationRequest(BaseModel):
    """Immutable generation request envelope for a single SKU variant."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    sanitized_sku: str = Field(..., min_length=1)
    variant_id: VariantType
    source_image_path: str = Field(..., min_length=1)
    source_image_hash: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=10)
    negative_prompt: str = Field(..., min_length=5)
    aspect_ratio: str = Field(default="1:1")
    output_format: str = Field(default="JPEG")
    target_width: int = Field(default=1024, ge=64)
    target_height: int = Field(default=1024, ge=64)
    output_quality: int = Field(default=92, ge=1, le=100)
    model_name: str = Field(..., min_length=1)
    prompt_version: str = Field(default="v1.0.0")
    creative_direction_version: str = Field(default="v1.0.0")
    schema_version: str = Field(default="v1.0.0")


class VisionQALLMOutput(BaseModel):
    """Gemini vision-model QA review schema comparing source vs generated image."""

    product_clearly_visible: bool
    not_unintentionally_cropped: bool
    shape_and_proportions_match: bool
    color_and_material_match: bool
    component_count_match: bool
    background_and_lighting_realistic: bool
    free_of_artifacts_and_distortions: bool
    free_of_unwanted_text_or_watermarks: bool
    fidelity_score: int = Field(..., ge=0, le=100)
    visual_score: int = Field(..., ge=0, le=100)
    review_required: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ImageQualityReport(BaseModel):
    """Comprehensive technical, visual, and product-fidelity QA report per variant."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    variant_id: VariantType
    source_image_id: str = Field(..., min_length=1)
    technical_checks: dict[str, bool] = Field(default_factory=dict)
    visual_checks: dict[str, Any] = Field(default_factory=dict)
    product_fidelity_checks: dict[str, Any] = Field(default_factory=dict)
    quality_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    fidelity_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    review_required: bool
    approval_status: ImageQAApprovalStatus
    failure_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evaluation_method: str = Field(..., min_length=3)
    evaluator_model: str | None = Field(default=None)
    scoring_formula: str = Field(..., min_length=5)
    evaluated_at: datetime
    schema_version: str = Field(default="v1.0.0")


class ImageVariant(BaseModel):
    """Generated, post-processed, and QA-evaluated lifestyle variant asset."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    variant_id: VariantType
    creative_concept: str = Field(..., min_length=3)
    prompt_summary: str = Field(..., min_length=3)
    raw_generated_path: str | None = Field(default=None)
    output_path: str | None = Field(default=None)
    composition_strategy: CompositionStrategy = Field(
        default=CompositionStrategy.CLOUDFLARE_FLUX_IMAGE
    )
    model_used: str | None = Field(default=None)
    output_dimensions: tuple[int, int] | None = Field(default=None)
    image_format: str | None = Field(default=None)
    file_size_bytes: int | None = Field(default=None, ge=0)
    perceptual_hash: str | None = Field(default=None)
    attempt_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    usage_metadata: dict[str, int] = Field(default_factory=dict)
    estimated_neurons: Decimal | None = Field(default=None, ge=Decimal("0"))
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    cache_hit: bool = Field(default=False)
    status: ImageStatus
    qa_status: ImageQAApprovalStatus
    quality_score: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("100"))
    failure_reason: str | None = Field(default=None)
    generated_at_utc: datetime


class ImageManifestEntry(BaseModel):
    """End-to-end provenance manifest linking a generated variant back to its source image."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    original_source_url: str | None = Field(default=None)
    original_image_path: str | None = Field(default=None)
    original_image_hash: str | None = Field(default=None)
    generated_image_path: str | None = Field(default=None)
    variant_id: VariantType
    creative_concept: str
    generation_model: str | None = Field(default=None)
    prompt_version: str
    generation_timestamp: datetime
    output_dimensions: tuple[int, int] | None = Field(default=None)
    image_format: str | None = Field(default=None)
    file_size: int | None = Field(default=None, ge=0)
    quality_score: Decimal | None = Field(default=None, ge=Decimal("0"), le=Decimal("100"))
    approval_status: ImageQAApprovalStatus
    retry_count: int = Field(default=0, ge=0)
    failure_reason: str | None = Field(default=None)


class ImageGenerationResult(BaseModel):
    """Result contract for SKU-level source image download and lifestyle synthesis."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr = Field(..., description="Original vendor SKU preserved as string.")
    status: ImageStatus = Field(..., description="Final image generation status for this SKU.")

    source_image_url: str | None = Field(default=None)
    local_source_path: str | None = Field(default=None)
    generated_image_path: str | None = Field(default=None)
    model_used: str | None = Field(default=None)
    prompt_summary: str | None = Field(default=None)
    aspect_ratio: str | None = Field(default=None)
    output_dimensions: tuple[int, int] | None = Field(default=None)
    error_or_skip_reason: str | None = Field(default=None)
    execution_time_ms: int | None = Field(default=None, ge=0)

    # Phase 5 structured details (optional for Phase 0 backward compatibility)
    sanitized_sku: str | None = Field(default=None)
    source_image: SourceImage | None = Field(default=None)
    analysis: ImageAnalysis | None = Field(default=None)
    creative_direction: CreativeDirection | None = Field(default=None)
    variants: list[ImageVariant] = Field(default_factory=list)
    quality_reports: list[ImageQualityReport] = Field(default_factory=list)
    overall_approval_status: ImageQAApprovalStatus | None = Field(default=None)
    metadata_path: str | None = Field(default=None)
    quality_report_path: str | None = Field(default=None)
    schema_version: str = Field(default="v1.0.0")

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned

    @field_validator("source_image_url", mode="before")
    @classmethod
    def _normalize_optional_url(cls, value: str | None) -> str | None:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned if cleaned else None
        return value

    @model_validator(mode="after")
    def _validate_status_requirements(self) -> ImageGenerationResult:
        if self.status == ImageStatus.SUCCESS and not (
            self.generated_image_path and self.generated_image_path.strip()
        ):
            raise ValueError("generated_image_path is required when status is 'success'.")
        if self.status in (ImageStatus.FAILED, ImageStatus.SKIPPED) and not (
            self.error_or_skip_reason and self.error_or_skip_reason.strip()
        ):
            raise ValueError(
                "error_or_skip_reason must be provided when image status is 'failed' or 'skipped'."
            )
        return self


class ImagePipelineReport(BaseModel):
    """Execution, QA, manifest, and telemetry summary for the M04/Phase 5 image stage."""

    model_config = ConfigDict(extra="forbid")

    generated_at_utc: datetime
    dry_run: bool = False
    image_model_used: str | None = Field(default=None)
    analysis_model_used: str | None = Field(default=None)
    vendor_products_discovered: int = Field(..., ge=0)
    eligible_products: int = Field(..., ge=0)
    valid_source_images: int = Field(..., ge=0)
    source_image_failures: int = Field(..., ge=0)
    products_processed: int = Field(..., ge=0)
    products_skipped: int = Field(..., ge=0)
    products_failed: int = Field(..., ge=0)
    variants_generated: int = Field(..., ge=0)
    approved_count: int = Field(..., ge=0)
    needs_review_count: int = Field(..., ge=0)
    rejected_count: int = Field(..., ge=0)
    failed_count: int = Field(..., ge=0)
    avg_generation_time_ms: int = Field(..., ge=0)
    total_duration_ms: int = Field(..., ge=0)
    total_retries: int = Field(..., ge=0)
    cache_hits: int = Field(..., ge=0)
    cache_misses: int = Field(..., ge=0)
    usage_summary: dict[str, int] = Field(default_factory=dict)
    total_estimated_neurons: Decimal | None = Field(default=None, ge=Decimal("0"))
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    manifest: list[ImageManifestEntry] = Field(default_factory=list)
    exported_files: dict[str, str] = Field(default_factory=dict)
    schema_version: str = Field(default="v1.0.0")
