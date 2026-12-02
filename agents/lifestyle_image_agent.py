"""M04 Lifestyle Image Agent: creative direction, caching, generation, repair, and QA."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps
from pydantic import ValidationError

from config import AppSettings
from schemas import (
    CompositionStrategy,
    CreativeDirection,
    CreativeDirectionLLMOutput,
    CreativeVariantSpec,
    ImageAnalysis,
    ImageGenerationRequest,
    ImageGenerationResult,
    ImageManifestEntry,
    ImageQAApprovalStatus,
    ImageQualityReport,
    ImageStatus,
    ImageVariant,
    ProductContent,
    SourceImage,
    SourceImageStatus,
    VariantType,
    VendorProduct,
)
from services.gemini_service import TextGenerationServiceProtocol
from services.image_analysis_service import ImageAnalysisService
from services.image_composition_service import ImageCompositionService
from services.image_processing_service import ImageProcessingService
from services.image_provider import ImageGenerationServiceProtocol, QuotaBudgetExceededError
from services.image_quality_service import ImageQualityService
from services.source_image_service import (
    SourceImageService,
    safe_resolve_child,
    sanitize_sku_for_path,
)
from utils.file_io import atomic_write_bytes, atomic_write_json
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

_DEFAULT_USER_TEMPLATE = (
    'Generate a commercial lifestyle photograph for SKU "{sku}" ({variant_label}).\n'
    "Product Category: {product_category}\n"
    "Creative Concept: {creative_concept}\n"
    "Scene: {scene_description}\n"
    "Interior Style: {interior_style}\n"
    "Camera & Composition: {camera_perspective} | {composition}\n"
    "Lighting: {lighting}\n"
    "Color Palette: {color_palette}\n"
    "Supporting Props: {supporting_props}\n"
    "Background: {background}\n"
    "Product Positioning: {product_positioning}\n"
    "Locked Color: {locked_color}\n"
    "Locked Material: {locked_material}\n"
    "Locked Details: {locked_details}\n"
    "Quality Requirements: {visual_quality_requirements}\n"
    "Avoid: {negative_prompt}\n"
)

_SUPPORTED_GEMINI_ASPECTS: dict[str, float] = {
    "1:1": 1.0,
    "4:3": 4.0 / 3.0,
    "3:4": 3.0 / 4.0,
    "16:9": 16.0 / 9.0,
    "9:16": 9.0 / 16.0,
}

_FORMAT_EXTENSIONS: dict[str, str] = {
    "JPEG": "jpg",
    "JPG": "jpg",
    "PNG": "png",
    "WEBP": "webp",
}

_APPROVAL_RANK: dict[ImageQAApprovalStatus, int] = {
    ImageQAApprovalStatus.APPROVED: 4,
    ImageQAApprovalStatus.NEEDS_REVIEW: 3,
    ImageQAApprovalStatus.REJECTED: 2,
    ImageQAApprovalStatus.FAILED: 1,
}


def compute_target_aspect_ratio(width: int, height: int) -> str:
    """Map target width/height to the closest standard Gemini-supported aspect ratio string."""
    ratio = max(1, width) / max(1, height)
    g = math.gcd(max(1, width), max(1, height))
    exact = f"{width // g}:{height // g}"
    if exact in _SUPPORTED_GEMINI_ASPECTS:
        return exact
    return min(
        _SUPPORTED_GEMINI_ASPECTS.items(),
        key=lambda item: abs(item[1] - ratio),
    )[0]


def load_image_prompt_assets(prompt_dir: Path | str = Path("prompts")) -> tuple[str, str, str]:
    """Load lifestyle image system prompt and user template with a SHA-256 fingerprint."""
    base = Path(prompt_dir)
    sys_path = base / "lifestyle_image_system.txt"
    tpl_path = base / "lifestyle_image_user_template.txt"
    sys_text = sys_path.read_text(encoding="utf-8") if sys_path.is_file() else ""
    tpl_text = (
        tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else _DEFAULT_USER_TEMPLATE
    )
    fingerprint = hashlib.sha256(f"{sys_text}\n---\n{tpl_text}".encode()).hexdigest()
    return sys_text, tpl_text, fingerprint


def _classify_room_context(vendor: VendorProduct, content: ProductContent | None) -> dict[str, Any]:
    """Infer tailored interior styling profile deterministically from product semantics."""
    text = " ".join(
        filter(
            None,
            [
                vendor.category or "",
                vendor.brand or "",
                content.product_title if content else "",
                " ".join(vendor.cleaned_bullets),
            ],
        )
    ).lower()

    if any(
        k in text
        for k in ("bed", "dresser", "nightstand", "chest", "headboard", "vanity", "bedroom")
    ):
        return {
            "room": "bedroom",
            "style": "Warm Contemporary Bedroom Editorial",
            "environment": (
                "serene sunlit residential master bedroom with oak plank flooring "
                "and neutral plaster walls"
            ),
            "props": [
                "woven linen throw",
                "ceramic bedside table lamp",
                "framed minimalist botanical print",
            ],
            "palette": ["warm ivory", "muted taupe", "natural white oak", "soft charcoal accents"],
        }
    if any(
        k in text
        for k in ("dining", "buffet", "sideboard", "bar stool", "counter stool", "kitchen")
    ):
        return {
            "room": "dining",
            "style": "Architectural Dining & Entertaining Studio",
            "environment": (
                "bright transitional dining room with matte plaster backdrop "
                "and limestone or hardwood flooring"
            ),
            "props": [
                "stoneware sculptural vase",
                "linen runner in frame perimeter",
                "subtle pendant glow",
            ],
            "palette": ["warm alabaster", "greige stone", "aged bronze", "matte linen"],
        }
    if any(k in text for k in ("tv stand", "media", "fireplace", "entertainment", "console")):
        return {
            "room": "living_media",
            "style": "Modern Architectural Living Room",
            "environment": (
                "spacious sunlit modern living room with wide-plank hardwood flooring "
                "and clean plaster wall"
            ),
            "props": [
                "textured wool flatweave area rug edge",
                "matte ceramic vessel beside base",
                "framed canvas edge",
            ],
            "palette": ["soft chalk white", "warm walnut", "muted slate", "stone gray"],
        }
    if any(k in text for k in ("desk", "office chair", "bookcase", "study", "workspace")):
        return {
            "room": "office",
            "style": "Elevated Residential Home Study",
            "environment": (
                "bright refined residential home study with natural daylight window light "
                "and matte wall trim"
            ),
            "props": [
                "stacked hardcover architecture books",
                "matte brass task lamp",
                "woven jute rug edge",
            ],
            "palette": ["warm parchment", "slate blue-gray", "brushed brass", "walnut brown"],
        }
    if any(k in text for k in ("cabinet", "credenza", "storage chest")):
        return {
            "room": "contemporary_interior",
            "style": "Contemporary Architectural Interior",
            "environment": (
                "bright contemporary interior room with smooth plaster wall, natural oak floor, "
                "and soft architectural window light"
            ),
            "props": [
                "ceramic sculptural vessel nearby",
                "linen curtain edge in background",
                "subtle indoor greenery in corner",
            ],
            "palette": ["warm alabaster", "natural oak", "charcoal stone", "muted brass"],
        }
    if any(k in text for k in ("patio", "outdoor", "garden", "wicker")):
        return {
            "room": "outdoor",
            "style": "Architectural Covered Terrace",
            "environment": (
                "sunlit covered architectural stone patio with timber overhang "
                "and sculpted greenery in background"
            ),
            "props": [
                "terracotta planter in background",
                "outdoor woven pouf at distance",
                "olive branch shadows",
            ],
            "palette": ["travertine beige", "sage olive", "sunlit sandstone", "charcoal trim"],
        }
    if any(k in text for k in ("lamp", "wall art", "mirror", "vase", "decor", "sculpture", "tray")):
        return {
            "room": "accent_vignette",
            "style": "Curated Interior Design Vignette",
            "environment": (
                "refined sunlit interior console or credenza corner with crisp shadow depth "
                "and plaster wall"
            ),
            "props": [
                "natural linen drapery edge",
                "subtle marble tray at perimeter",
                "soft daylight shadow",
            ],
            "palette": ["warm cream", "honed travertine", "muted charcoal", "brushed gold"],
        }
    return {
        "room": "living_room",
        "style": "Contemporary Residential Living Room",
        "environment": (
            "inviting, naturally lit contemporary living room with warm hardwood floor "
            "and neutral wool rug"
        ),
        "props": [
            "sculptural floor plant in background corner",
            "linen drapery edge",
            "soft neutral throw blanket nearby",
        ],
        "palette": ["warm off-white", "natural oat linen", "muted bronze", "soft walnut"],
    }


def _build_default_variant_spec(
    *,
    variant_type: VariantType,
    vendor: VendorProduct,
    room_profile: dict[str, Any],
    base_negative: str,
) -> CreativeVariantSpec:
    cat = vendor.category or "furniture centerpiece"
    color_phrase = vendor.color or "authentic original finish"
    mat_phrase = vendor.material_used or "reference materials"

    if variant_type == VariantType.HERO_LIFESTYLE:
        return CreativeVariantSpec(
            variant_id=VariantType.HERO_LIFESTYLE,
            creative_concept=f"Editorial catalog hero shot highlighting {cat} silhouette and scale",
            scene_description=(
                f"Full unobstructed view of the {cat} staged cleanly as the centerpiece inside a "
                f"{room_profile['environment']}."
            ),
            camera_perspective=(
                "Eye-level commercial architectural hero framing matching source product angle"
            ),
            composition=(
                "Balanced rule-of-thirds hero framing with generous floor & breathing "
                "margin around entire item"
            ),
            lighting=(
                "Soft diffused morning window daylight from camera-left with grounded "
                "soft contact shadows"
            ),
            supporting_props=list(room_profile["props"]),
            prompt_focus=(
                f"Preserve full silhouette, exact {color_phrase} finish, and unaltered "
                "component layout"
            ),
            negative_prompt=base_negative,
        )
    if variant_type == VariantType.DETAIL_LIFESTYLE:
        return CreativeVariantSpec(
            variant_id=VariantType.DETAIL_LIFESTYLE,
            creative_concept=f"Material and craftsmanship editorial focus on {mat_phrase} details",
            scene_description=(
                f"Medium editorial three-quarter lifestyle framing showing the {cat} in context, "
                "emphasizing tactile surface textures, edges, stitching/joinery, and finish."
            ),
            camera_perspective=(
                "Slightly closer medium three-quarter commercial interior angle keeping "
                "full key structure intact"
            ),
            composition=(
                "Tighter architectural vignette with shallow depth of field in background "
                "room elements"
            ),
            lighting=(
                "Directional warm side daylight raking subtly across surface texture and "
                "hardware details"
            ),
            supporting_props=list(room_profile["props"][:2]),
            prompt_focus=(
                f"Render authentic {mat_phrase} grain/texture and exact hardware without "
                "inventing extra seams"
            ),
            negative_prompt=base_negative,
        )
    return CreativeVariantSpec(
        variant_id=VariantType.CONTEXTUAL_LIFESTYLE,
        creative_concept=f"Inhabited architectural perspective showcasing {cat} spatial proportion",
        scene_description=(
            f"Wider lived-in interior room view showing the {cat} anchored naturally within the "
            f"{room_profile['room'].replace('_', ' ')} layout with natural floor perspective."
        ),
        camera_perspective=(
            "Wide interior editorial three-quarter perspective with realistic room depth"
        ),
        composition=(
            "Contextual environmental framing showing neighboring room architecture without "
            "obscuring the product"
        ),
        lighting=(
            "Warm late-afternoon ambient interior glow balanced with clean neutral fill light"
        ),
        supporting_props=list(room_profile["props"]),
        prompt_focus=(
            "Demonstrate authentic real-room scale, height, and natural contact shadow "
            "without blocking details"
        ),
        negative_prompt=base_negative,
    )


@dataclass(frozen=True)
class ImageSKUExecution:
    """Complete per-SKU image generation output plus aggregated telemetry."""

    result: ImageGenerationResult
    manifest_entries: list[ImageManifestEntry] = field(default_factory=list)
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Decimal | None = None
    estimated_neurons: Decimal | None = None
    quota_exhausted_reason: str | None = None
    cache_hits: int = 0
    cache_misses: int = 0
    retries: int = 0


class LifestyleImageAgent:
    """Orchestrates acquisition, analysis, art direction, caching, generation, repair & QA."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        source_image_service: SourceImageService,
        image_analysis_service: ImageAnalysisService,
        image_generation_service: ImageGenerationServiceProtocol | None,
        image_processing_service: ImageProcessingService,
        image_quality_service: ImageQualityService,
        text_service: TextGenerationServiceProtocol | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._source_service = source_image_service
        self._analysis_service = image_analysis_service
        self._image_gen_service = image_generation_service
        self._processing_service = image_processing_service
        self._quality_service = image_quality_service
        self._text_service = text_service
        self._logger = logger or logging.getLogger("benzara.lifestyle_image_agent")

        _, self._user_template, self._prompt_fingerprint = load_image_prompt_assets(prompt_dir)
        self._cache_lock = threading.Lock()

    @property
    def image_model_name(self) -> str | None:
        """Return configured concrete image provider model ID when available."""
        return self._image_gen_service.model_name if self._image_gen_service else None

    def generate_for_product(
        self,
        vendor: VendorProduct,
        *,
        product_content: ProductContent | None = None,
        force_regenerate: bool = False,
        dry_run: bool = False,
        use_deterministic_composite: bool = False,
    ) -> ImageSKUExecution:
        """Execute full lifestyle image workflow for a single SKU with isolated boundaries."""
        started_perf = time.perf_counter()
        sanitized_sku = sanitize_sku_for_path(vendor.sku)
        ext = _FORMAT_EXTENSIONS[self._settings.image_output_format.upper()]
        target_aspect = compute_target_aspect_ratio(
            self._settings.image_target_width, self._settings.image_target_height
        )

        prompt_tok_total = 0
        out_tok_total = 0
        total_tok_total = 0
        cost_total = Decimal("0")
        has_cost = False
        neurons_total = Decimal("0")
        has_neurons = False
        cache_hits = 0
        cache_misses = 0
        retry_total = 0

        source_root = self._settings.image_output_root / "source"
        source_image = self._source_service.acquire(
            sku=vendor.sku,
            image_url=vendor.image_url,
            source_root=source_root,
        )

        # Handle missing/invalid/failed source image explicitly without aborting pipeline
        if source_image.status != SourceImageStatus.DOWNLOADED or not source_image.local_path:
            elapsed_ms = int((time.perf_counter() - started_perf) * 1000)
            is_skipped = source_image.status == SourceImageStatus.MISSING_URL
            sku_status = ImageStatus.SKIPPED if is_skipped else ImageStatus.FAILED
            res = ImageGenerationResult(
                sku=vendor.sku,
                sanitized_sku=sanitized_sku,
                status=sku_status,
                source_image_url=vendor.image_url,
                local_source_path=source_image.local_path,
                generated_image_path=None,
                error_or_skip_reason=source_image.error_reason
                or f"Source image acquisition returned '{source_image.status.value}'.",
                execution_time_ms=elapsed_ms,
                source_image=source_image,
                overall_approval_status=(None if is_skipped else ImageQAApprovalStatus.FAILED),
                schema_version=self._settings.image_schema_version,
            )
            manifest = (
                []
                if is_skipped
                else [
                    ImageManifestEntry(
                        sku=vendor.sku,
                        original_source_url=vendor.image_url,
                        original_image_path=source_image.local_path,
                        original_image_hash=source_image.content_sha256,
                        generated_image_path=None,
                        variant_id=VariantType.HERO_LIFESTYLE,
                        creative_concept="Source image acquisition failed before generation",
                        generation_model=None,
                        prompt_version=self._settings.image_prompt_version,
                        generation_timestamp=datetime.now(UTC),
                        approval_status=ImageQAApprovalStatus.FAILED,
                        retry_count=0,
                        failure_reason=res.error_or_skip_reason,
                    )
                ]
            )
            return ImageSKUExecution(result=res, manifest_entries=manifest)

        # Step 1: Visual + factual analysis
        analysis_exec = self._analysis_service.analyze(
            vendor=vendor,
            source_image=source_image,
            product_content=product_content,
            dry_run=dry_run,
        )
        prompt_tok_total += analysis_exec.prompt_tokens
        out_tok_total += analysis_exec.output_tokens
        total_tok_total += analysis_exec.total_tokens
        if analysis_exec.estimated_cost_usd is not None:
            cost_total += analysis_exec.estimated_cost_usd
            has_cost = True

        # Step 2: Creative direction blueprint (cached when non-force)
        creative_dir, dir_tokens = self._build_or_load_creative_direction(
            vendor=vendor,
            product_content=product_content,
            source_image=source_image,
            analysis=analysis_exec.analysis,
            force_regenerate=force_regenerate,
            dry_run=dry_run,
        )
        prompt_tok_total += dir_tokens["prompt_tokens"]
        out_tok_total += dir_tokens["output_tokens"]
        total_tok_total += dir_tokens["total_tokens"]
        if dir_tokens["estimated_cost_usd"] is not None:
            cost_total += dir_tokens["estimated_cost_usd"]
            has_cost = True

        # Step 3: Variant generation + post-processing + QA + selective repair
        lifestyle_sku_dir = safe_resolve_child(
            self._settings.image_output_root, "lifestyle", sanitized_sku
        )
        lifestyle_sku_dir.mkdir(parents=True, exist_ok=True)

        variant_specs = creative_dir.variants[: self._settings.image_variants_per_sku]
        variants: list[ImageVariant] = []
        quality_reports: list[ImageQualityReport] = []
        manifest_entries: list[ImageManifestEntry] = []
        quota_zero_reason: str | None = None

        for v_idx, v_spec in enumerate(variant_specs):
            out_path = safe_resolve_child(lifestyle_sku_dir, f"{v_spec.variant_id.value}.{ext}")
            req = self._build_variant_request(
                vendor=vendor,
                sanitized_sku=sanitized_sku,
                source_image=source_image,
                analysis=analysis_exec.analysis,
                direction=creative_dir,
                variant_spec=v_spec,
                aspect_ratio=target_aspect,
                dry_run=dry_run,
                use_deterministic_composite=use_deterministic_composite,
            )

            if quota_zero_reason is not None:
                fail_variant = ImageVariant(
                    sku=vendor.sku,
                    variant_id=v_spec.variant_id,
                    creative_concept=v_spec.creative_concept,
                    prompt_summary=req.prompt[:240],
                    composition_strategy=CompositionStrategy.FAILED,
                    model_used=(
                        self._image_gen_service.model_name if self._image_gen_service else None
                    ),
                    attempt_count=0,
                    retry_count=0,
                    status=ImageStatus.FAILED,
                    qa_status=ImageQAApprovalStatus.FAILED,
                    failure_reason=quota_zero_reason,
                    generated_at_utc=datetime.now(UTC),
                )
                fail_report = ImageQualityReport(
                    sku=vendor.sku,
                    variant_id=v_spec.variant_id,
                    source_image_id=source_image.content_sha256 or source_image.sanitized_sku,
                    technical_checks={"file_exists": False},
                    visual_checks={},
                    product_fidelity_checks={},
                    quality_score=Decimal("0.00"),
                    fidelity_score=Decimal("0.00"),
                    review_required=True,
                    approval_status=ImageQAApprovalStatus.FAILED,
                    failure_reasons=[quota_zero_reason],
                    warnings=[],
                    evaluation_method="generation_exception",
                    evaluator_model=None,
                    scoring_formula="skipped remaining variants after zero-quota API rejection",
                    evaluated_at=datetime.now(UTC),
                    schema_version=self._settings.image_schema_version,
                )
                variants.append(fail_variant)
                quality_reports.append(fail_report)
                manifest_entries.append(
                    ImageManifestEntry(
                        sku=vendor.sku,
                        original_source_url=source_image.source_url,
                        original_image_path=source_image.local_path,
                        original_image_hash=source_image.content_sha256,
                        generated_image_path=None,
                        variant_id=fail_variant.variant_id,
                        creative_concept=v_spec.creative_concept,
                        generation_model=fail_variant.model_used,
                        prompt_version=self._settings.image_prompt_version,
                        generation_timestamp=fail_variant.generated_at_utc,
                        output_dimensions=None,
                        image_format=None,
                        file_size=None,
                        quality_score=None,
                        approval_status=fail_variant.qa_status,
                        retry_count=0,
                        failure_reason=quota_zero_reason,
                    )
                )
                continue

            variant_out, qa_report, telemetry = self._run_single_variant(
                vendor=vendor,
                source_image=source_image,
                analysis=analysis_exec.analysis,
                variant_spec=v_spec,
                variant_index=v_idx,
                request=req,
                output_path=out_path,
                force_regenerate=force_regenerate,
                dry_run=dry_run,
                use_deterministic_composite=use_deterministic_composite,
            )

            if (
                variant_out.status == ImageStatus.FAILED
                and variant_out.failure_reason
                and (
                    telemetry.get("quota_exhausted")
                    or "limit: 0" in variant_out.failure_reason.lower()
                )
            ):
                quota_zero_reason = variant_out.failure_reason

            variants.append(variant_out)
            quality_reports.append(qa_report)

            prompt_tok_total += telemetry["prompt_tokens"]
            out_tok_total += telemetry["output_tokens"]
            total_tok_total += telemetry["total_tokens"]
            if telemetry["estimated_cost_usd"] is not None:
                cost_total += telemetry["estimated_cost_usd"]
                has_cost = True
            if telemetry.get("estimated_neurons") is not None:
                neurons_total += telemetry["estimated_neurons"]
                has_neurons = True
            cache_hits += telemetry["cache_hits"]
            cache_misses += telemetry["cache_misses"]
            retry_total += telemetry["retries"]

            manifest_entries.append(
                ImageManifestEntry(
                    sku=vendor.sku,
                    original_source_url=source_image.source_url,
                    original_image_path=source_image.local_path,
                    original_image_hash=source_image.content_sha256,
                    generated_image_path=variant_out.output_path,
                    variant_id=variant_out.variant_id,
                    creative_concept=v_spec.creative_concept,
                    generation_model=variant_out.model_used,
                    prompt_version=self._settings.image_prompt_version,
                    generation_timestamp=variant_out.generated_at_utc,
                    output_dimensions=variant_out.output_dimensions,
                    image_format=variant_out.image_format,
                    file_size=variant_out.file_size_bytes,
                    quality_score=variant_out.quality_score,
                    approval_status=variant_out.qa_status,
                    retry_count=variant_out.retry_count,
                    failure_reason=variant_out.failure_reason,
                )
            )

        sku_status, overall_approval, primary_path, sku_err = self._summarize_sku_outcome(variants)

        # Persist per-SKU structured metadata & quality report
        metadata_path = safe_resolve_child(lifestyle_sku_dir, "metadata.json")
        quality_report_path = safe_resolve_child(lifestyle_sku_dir, "quality_report.json")

        atomic_write_json(
            metadata_path,
            {
                "sku": vendor.sku,
                "sanitized_sku": sanitized_sku,
                "source_image": source_image.model_dump(mode="json"),
                "image_analysis": analysis_exec.analysis.model_dump(mode="json"),
                "creative_direction": creative_dir.model_dump(mode="json"),
                "variants": [v.model_dump(mode="json") for v in variants],
                "manifest_entries": [m.model_dump(mode="json") for m in manifest_entries],
                "overall_approval_status": overall_approval.value,
                "dry_run": dry_run,
            },
        )
        atomic_write_json(
            quality_report_path,
            {
                "sku": vendor.sku,
                "overall_approval_status": overall_approval.value,
                "reports": [qr.model_dump(mode="json") for qr in quality_reports],
            },
        )

        primary_dims = next(
            (v.output_dimensions for v in variants if v.output_path == primary_path),
            None,
        )
        elapsed_ms = int((time.perf_counter() - started_perf) * 1000)

        sku_result = ImageGenerationResult(
            sku=vendor.sku,
            sanitized_sku=sanitized_sku,
            status=sku_status,
            source_image_url=source_image.source_url,
            local_source_path=source_image.local_path,
            generated_image_path=primary_path,
            model_used=(
                "dry_run_composite"
                if dry_run
                else (self._image_gen_service.model_name if self._image_gen_service else None)
            ),
            prompt_summary=creative_dir.creative_concept[:240],
            aspect_ratio=target_aspect,
            output_dimensions=primary_dims,
            error_or_skip_reason=sku_err,
            execution_time_ms=elapsed_ms,
            source_image=source_image,
            analysis=analysis_exec.analysis,
            creative_direction=creative_dir,
            variants=variants,
            quality_reports=quality_reports,
            overall_approval_status=overall_approval,
            metadata_path=str(metadata_path),
            quality_report_path=str(quality_report_path),
            schema_version=self._settings.image_schema_version,
        )
        return ImageSKUExecution(
            result=sku_result,
            manifest_entries=manifest_entries,
            prompt_tokens=prompt_tok_total,
            output_tokens=out_tok_total,
            total_tokens=total_tok_total,
            estimated_cost_usd=cost_total.quantize(Decimal("0.000001")) if has_cost else None,
            estimated_neurons=neurons_total.quantize(Decimal("0.01")) if has_neurons else None,
            quota_exhausted_reason=quota_zero_reason,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            retries=retry_total,
        )

    def _build_or_load_creative_direction(
        self,
        *,
        vendor: VendorProduct,
        product_content: ProductContent | None,
        source_image: SourceImage,
        analysis: ImageAnalysis,
        force_regenerate: bool,
        dry_run: bool,
    ) -> tuple[CreativeDirection, dict[str, Any]]:
        tokens_info: dict[str, Any] = {
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": None,
        }
        sanitized_sku = source_image.sanitized_sku
        text_model = (
            "" if (dry_run or self._text_service is None) else self._text_service.model_name
        )
        dir_key_payload = {
            "sku": vendor.sku,
            "source_sha256": source_image.content_sha256,
            "direction_version": self._settings.image_creative_direction_version,
            "schema_version": self._settings.image_schema_version,
            "text_model": text_model,
            "dry_run": dry_run,
            "variants_count": self._settings.image_variants_per_sku,
        }
        dir_hash = hashlib.sha256(
            json.dumps(dir_key_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        cache_path = safe_resolve_child(
            self._settings.image_cache_dir, f"direction_{sanitized_sku}_{dir_hash[:16]}.json"
        )

        if not force_regenerate and cache_path.is_file():
            with self._cache_lock:
                try:
                    raw = json.loads(cache_path.read_text(encoding="utf-8"))
                    if raw.get("dir_hash") == dir_hash:
                        loaded = CreativeDirection.model_validate(raw["direction"])
                        return loaded, tokens_info
                except (OSError, json.JSONDecodeError, KeyError, ValidationError):
                    pass

        room_profile = _classify_room_context(vendor, product_content)
        locked_color = (
            vendor.color
            or ", ".join(analysis.visible_observations.dominant_colors)
            or "reference finish"
        )
        locked_material = (
            vendor.material_used
            or ", ".join(analysis.visible_observations.visible_materials_and_textures)
            or "authentic surface materials"
        )
        base_negative = (
            "no distorted geometry, no extra legs or drawers, no missing components, "
            "no altered color, no text overlays, no price badges, no watermarks, "
            "no heavy props overlapping product"
        )

        target_variant_order = [
            VariantType.HERO_LIFESTYLE,
            VariantType.DETAIL_LIFESTYLE,
            VariantType.CONTEXTUAL_LIFESTYLE,
        ][: self._settings.image_variants_per_sku]

        llm_direction: CreativeDirectionLLMOutput | None = None
        if not dry_run and self._text_service is not None:
            try:
                dir_sys = (
                    "You are a Senior E-Commerce Creative Director specializing in commercial "
                    "furniture and home decor lifestyle photography. Produce bespoke, physically "
                    "grounded scene art direction tailored to the product and its visible form."
                )
                variant_names = ", ".join(v.value for v in target_variant_order)
                dir_prompt = (
                    f"Design commercial lifestyle creative direction with "
                    f"{len(target_variant_order)} variants ({variant_names}) for "
                    f"SKU '{vendor.sku}'.\n\n"
                    f"VISIBLE OBSERVATIONS:\n"
                    f"{analysis.visible_observations.model_dump_json(indent=2)}\n\n"
                    f"VERIFIED VENDOR FACTS:\n"
                    f"{json.dumps(analysis.vendor_verified_facts, indent=2)}\n\n"
                    "Requirements:\n"
                    "- Each variant must use a distinct camera framing/lighting setup.\n"
                    "- Respect exact product color, material, and construction.\n"
                    "- Keep supporting props tasteful and separate from overlapping product."
                )
                res = self._text_service.generate_structured(
                    sku=vendor.sku,
                    system_instruction=dir_sys,
                    prompt=dir_prompt,
                    response_schema=CreativeDirectionLLMOutput,
                    temperature=0.35,
                )
                llm_direction = res.parsed
                tokens_info = {
                    "prompt_tokens": res.prompt_tokens,
                    "output_tokens": res.output_tokens,
                    "total_tokens": res.total_tokens,
                    "estimated_cost_usd": res.estimated_cost_usd,
                }
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                self._logger.warning(
                    "Creative direction LLM call failed for SKU '%s'; using deterministic "
                    "blueprint: %s",
                    vendor.sku,
                    exc,
                )

        if llm_direction is not None:
            variants_by_id = {v.variant_id: v for v in llm_direction.variants}
            normalized_variants = [
                variants_by_id.get(vt)
                or _build_default_variant_spec(
                    variant_type=vt,
                    vendor=vendor,
                    room_profile=room_profile,
                    base_negative=base_negative,
                )
                for vt in target_variant_order
            ]
            direction = CreativeDirection(
                sku=vendor.sku,
                product_category=llm_direction.product_category,
                creative_concept=llm_direction.creative_concept,
                scene_description=llm_direction.scene_description,
                interior_style=llm_direction.interior_style,
                environment=llm_direction.environment,
                composition=llm_direction.composition,
                camera_perspective=llm_direction.camera_perspective,
                lighting=llm_direction.lighting,
                color_palette=llm_direction.color_palette or list(room_profile["palette"]),
                supporting_props=llm_direction.supporting_props or list(room_profile["props"]),
                background=llm_direction.background,
                product_positioning=llm_direction.product_positioning,
                visual_quality_requirements=llm_direction.visual_quality_requirements
                or [
                    "photorealistic shadow grounding",
                    "exact product color and material preservation",
                    "sharp architectural clarity",
                ],
                negative_prompt=llm_direction.negative_prompt or base_negative,
                source_evidence=llm_direction.source_evidence
                or [f"vendor:{vendor.category or 'item'}", f"color:{locked_color}"],
                creative_direction_version=self._settings.image_creative_direction_version,
                variants=normalized_variants,
                schema_version=self._settings.image_schema_version,
            )
        else:
            default_variants = [
                _build_default_variant_spec(
                    variant_type=vt,
                    vendor=vendor,
                    room_profile=room_profile,
                    base_negative=base_negative,
                )
                for vt in target_variant_order
            ]
            cat_label = vendor.category or vendor.sku
            direction = CreativeDirection(
                sku=vendor.sku,
                product_category=vendor.category or analysis.visible_observations.product_type,
                creative_concept=f"{room_profile['style']} showcasing {cat_label}",
                scene_description=(
                    f"Place the exact photographed {vendor.category or 'product'} inside a "
                    f"{room_profile['environment']} tailored to {locked_color} and "
                    f"{locked_material}."
                ),
                interior_style=room_profile["style"],
                environment=room_profile["environment"],
                composition="Balanced editorial commercial composition keeping full product clear",
                camera_perspective=analysis.visible_observations.camera_angle,
                lighting=(
                    "Soft directional natural daylight casting realistic floor contact shadows"
                ),
                color_palette=list(room_profile["palette"]),
                supporting_props=list(room_profile["props"]),
                background="Neutral textured interior wall with subtle natural room depth",
                product_positioning=(
                    "Anchored upright on floor/surface as unmistakable primary focal piece"
                ),
                visual_quality_requirements=[
                    "exact geometry and component preservation",
                    "authentic surface finish and color fidelity",
                    "physically grounded contact shadows",
                ],
                negative_prompt=base_negative,
                source_evidence=[
                    f"vendor_category:{vendor.category or 'unknown'}",
                    f"locked_color:{locked_color}",
                    f"locked_material:{locked_material}",
                ],
                creative_direction_version=self._settings.image_creative_direction_version,
                variants=default_variants,
                schema_version=self._settings.image_schema_version,
            )

        with self._cache_lock:
            atomic_write_json(
                cache_path,
                {"dir_hash": dir_hash, "direction": direction.model_dump(mode="json")},
            )
        return direction, tokens_info

    def _build_variant_request(
        self,
        *,
        vendor: VendorProduct,
        sanitized_sku: str,
        source_image: SourceImage,
        analysis: ImageAnalysis,
        direction: CreativeDirection,
        variant_spec: CreativeVariantSpec,
        aspect_ratio: str,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> ImageGenerationRequest:
        locked_color = (
            vendor.color
            or ", ".join(analysis.visible_observations.dominant_colors)
            or "reference finish"
        )
        locked_material = (
            vendor.material_used
            or ", ".join(analysis.visible_observations.visible_materials_and_textures)
            or "reference material finish"
        )
        locked_details = (
            "; ".join(
                [
                    analysis.visible_observations.overall_silhouette,
                    analysis.visible_observations.visible_component_count,
                    *analysis.visible_observations.visible_construction_details[:3],
                    *analysis.visible_observations.distinctive_design_characteristics[:3],
                ]
            )
            or "preserve full reference construction and silhouette"
        )

        rendered_prompt = self._user_template.format(
            sku=vendor.sku,
            variant_label=f"{variant_spec.variant_id.value} — {variant_spec.creative_concept}",
            product_category=direction.product_category,
            creative_concept=variant_spec.creative_concept,
            scene_description=variant_spec.scene_description,
            interior_style=direction.interior_style,
            camera_perspective=variant_spec.camera_perspective,
            composition=variant_spec.composition,
            lighting=variant_spec.lighting,
            color_palette=", ".join(direction.color_palette) or "balanced neutrals",
            supporting_props=", ".join(variant_spec.supporting_props or direction.supporting_props)
            or "minimal props",
            background=direction.background,
            product_positioning=direction.product_positioning,
            locked_color=locked_color,
            locked_material=locked_material,
            locked_details=locked_details,
            visual_quality_requirements="; ".join(direction.visual_quality_requirements)
            or "editorial sharpness",
            negative_prompt=variant_spec.negative_prompt or direction.negative_prompt,
        )

        model_tag = (
            "dry_run_composite"
            if dry_run
            else (
                "deterministic_composite"
                if use_deterministic_composite
                else (
                    self._image_gen_service.model_name
                    if self._image_gen_service
                    else "unconfigured"
                )
            )
        )
        return ImageGenerationRequest(
            sku=vendor.sku,
            sanitized_sku=sanitized_sku,
            variant_id=variant_spec.variant_id,
            source_image_path=str(source_image.local_path),
            source_image_hash=source_image.content_sha256 or source_image.sanitized_sku,
            prompt=rendered_prompt,
            negative_prompt=f"{direction.negative_prompt}; {variant_spec.negative_prompt}",
            aspect_ratio=aspect_ratio,
            output_format=self._settings.image_output_format,
            target_width=self._settings.image_target_width,
            target_height=self._settings.image_target_height,
            output_quality=self._settings.image_output_quality,
            model_name=model_tag,
            prompt_version=self._settings.image_prompt_version,
            creative_direction_version=self._settings.image_creative_direction_version,
            schema_version=self._settings.image_schema_version,
        )

    def _build_variant_cache_key(
        self,
        *,
        request: ImageGenerationRequest,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> str:
        payload = {
            "sku": request.sku,
            "variant_id": request.variant_id.value,
            "source_image_hash": request.source_image_hash,
            "prompt_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
            "negative_sha256": hashlib.sha256(request.negative_prompt.encode("utf-8")).hexdigest(),
            "prompt_fingerprint": self._prompt_fingerprint,
            "prompt_version": request.prompt_version,
            "creative_direction_version": request.creative_direction_version,
            "schema_version": request.schema_version,
            "model_name": request.model_name,
            "aspect_ratio": request.aspect_ratio,
            "output_format": request.output_format,
            "target_width": request.target_width,
            "target_height": request.target_height,
            "output_quality": request.output_quality,
            "dry_run": dry_run,
            "use_deterministic_composite": use_deterministic_composite,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _try_load_cached_variant(
        self,
        *,
        request: ImageGenerationRequest,
        output_path: Path,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> tuple[ImageVariant, ImageQualityReport] | None:
        key = self._build_variant_cache_key(
            request=request,
            dry_run=dry_run,
            use_deterministic_composite=use_deterministic_composite,
        )
        ext = _FORMAT_EXTENSIONS[request.output_format.upper()]
        meta_path = safe_resolve_child(
            self._settings.image_cache_dir,
            f"var_{request.sanitized_sku}_{request.variant_id.value}_{key[:16]}.json",
        )
        blob_path = safe_resolve_child(
            self._settings.image_cache_dir,
            f"blob_{request.sanitized_sku}_{request.variant_id.value}_{key[:16]}.{ext}",
        )
        if not meta_path.is_file() or not blob_path.is_file():
            return None

        with self._cache_lock:
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if raw.get("cache_key") != key:
                    return None
                variant = ImageVariant.model_validate(raw["variant"])
                qr = ImageQualityReport.model_validate(raw["quality_report"])
                if variant.status != ImageStatus.SUCCESS:
                    return None
                if not dry_run and not use_deterministic_composite:
                    if qr.approval_status not in (
                        ImageQAApprovalStatus.APPROVED,
                        ImageQAApprovalStatus.NEEDS_REVIEW,
                    ):
                        return None
                blob_bytes = blob_path.read_bytes()
            except (OSError, json.JSONDecodeError, KeyError, ValidationError):
                return None

        atomic_write_bytes(output_path, blob_bytes)
        hydrated_variant = variant.model_copy(
            update={
                "output_path": str(output_path),
                "cache_hit": True,
                "attempt_count": 0,
                "retry_count": 0,
                "latency_ms": 0,
                "usage_metadata": {},
                "estimated_cost_usd": None,
            }
        )
        return hydrated_variant, qr

    def _store_cached_variant(
        self,
        *,
        request: ImageGenerationRequest,
        variant: ImageVariant,
        quality_report: ImageQualityReport,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> None:
        if variant.status != ImageStatus.SUCCESS or not variant.output_path:
            return
        if not dry_run and not use_deterministic_composite:
            if quality_report.approval_status not in (
                ImageQAApprovalStatus.APPROVED,
                ImageQAApprovalStatus.NEEDS_REVIEW,
            ):
                return
        out_file = Path(variant.output_path)
        if not out_file.is_file():
            return

        key = self._build_variant_cache_key(
            request=request,
            dry_run=dry_run,
            use_deterministic_composite=use_deterministic_composite,
        )
        ext = _FORMAT_EXTENSIONS[request.output_format.upper()]
        meta_path = safe_resolve_child(
            self._settings.image_cache_dir,
            f"var_{request.sanitized_sku}_{request.variant_id.value}_{key[:16]}.json",
        )
        blob_path = safe_resolve_child(
            self._settings.image_cache_dir,
            f"blob_{request.sanitized_sku}_{request.variant_id.value}_{key[:16]}.{ext}",
        )
        blob_bytes = out_file.read_bytes()
        with self._cache_lock:
            atomic_write_bytes(blob_path, blob_bytes)
            atomic_write_json(
                meta_path,
                {
                    "cache_key": key,
                    "variant": variant.model_dump(mode="json"),
                    "quality_report": quality_report.model_dump(mode="json"),
                },
            )

    def _run_single_variant(
        self,
        *,
        vendor: VendorProduct,
        source_image: SourceImage,
        analysis: ImageAnalysis,
        variant_spec: CreativeVariantSpec,
        variant_index: int,
        request: ImageGenerationRequest,
        output_path: Path,
        force_regenerate: bool,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> tuple[ImageVariant, ImageQualityReport, dict[str, Any]]:
        telemetry: dict[str, Any] = {
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "estimated_cost_usd": None,
            "estimated_neurons": None,
            "quota_exhausted": False,
            "cache_hits": 0,
            "cache_misses": 0,
            "retries": 0,
        }

        if not force_regenerate:
            cached = self._try_load_cached_variant(
                request=request,
                output_path=output_path,
                dry_run=dry_run,
                use_deterministic_composite=use_deterministic_composite,
            )
            if cached is not None:
                c_variant, c_report = cached
                telemetry["cache_hits"] = 1
                self._logger.info(
                    "Image cache hit for SKU '%s' variant '%s'.",
                    vendor.sku,
                    request.variant_id.value,
                )
                return c_variant, c_report, telemetry

        telemetry["cache_misses"] = 1
        max_attempts = (
            1
            if (dry_run or use_deterministic_composite)
            else 1 + self._settings.image_max_repair_attempts
        )

        best_candidate: tuple[ImageVariant, ImageQualityReport, bytes | None] | None = None
        cost_acc = Decimal("0")
        has_cost = False
        neurons_acc = Decimal("0")
        has_neurons = False
        current_request = request

        for attempt_idx in range(1, max_attempts + 1):
            tmp_out = output_path.with_name(f".candidate_{attempt_idx}_{output_path.name}")
            try:
                (
                    raw_bytes,
                    strategy,
                    model_used,
                    api_retries,
                    gen_latency_ms,
                    gen_usage,
                    gen_cost,
                    gen_neurons,
                ) = self._synthesize_raw_variant_bytes(
                    request=current_request,
                    source_image=source_image,
                    variant_index=variant_index,
                    dry_run=dry_run,
                    use_deterministic_composite=use_deterministic_composite,
                )
                telemetry["prompt_tokens"] += gen_usage.get("prompt_tokens", 0)
                telemetry["output_tokens"] += gen_usage.get("output_tokens", 0)
                telemetry["total_tokens"] += gen_usage.get("total_tokens", 0)
                telemetry["retries"] += api_retries
                if gen_cost is not None:
                    cost_acc += gen_cost
                    has_cost = True
                if gen_neurons is not None:
                    neurons_acc += gen_neurons
                    has_neurons = True

                _, out_dims, fmt_str, size_bytes = self._processing_service.process_and_export(
                    image_bytes=raw_bytes,
                    request=current_request,
                    output_path=tmp_out,
                    apply_sharpening=True,
                )

                qa_exec = self._quality_service.evaluate(
                    vendor=vendor,
                    source_image=source_image,
                    request=current_request,
                    generated_path=tmp_out,
                    composition_strategy=strategy,
                    analysis=analysis,
                    dry_run=dry_run,
                )
                telemetry["prompt_tokens"] += qa_exec.prompt_tokens
                telemetry["output_tokens"] += qa_exec.output_tokens
                telemetry["total_tokens"] += qa_exec.total_tokens
                if qa_exec.estimated_cost_usd is not None:
                    cost_acc += qa_exec.estimated_cost_usd
                    has_cost = True

                report = qa_exec.report
                variant_model = ImageVariant(
                    sku=vendor.sku,
                    variant_id=variant_spec.variant_id,
                    creative_concept=variant_spec.creative_concept,
                    prompt_summary=current_request.prompt[:240],
                    raw_generated_path=None,
                    output_path=str(output_path),
                    composition_strategy=strategy,
                    model_used=model_used,
                    output_dimensions=out_dims,
                    image_format=fmt_str,
                    file_size_bytes=size_bytes,
                    perceptual_hash=qa_exec.generated_phash,
                    attempt_count=attempt_idx,
                    retry_count=(attempt_idx - 1) + api_retries,
                    latency_ms=gen_latency_ms,
                    usage_metadata=gen_usage,
                    estimated_neurons=gen_neurons,
                    estimated_cost_usd=gen_cost,
                    cache_hit=False,
                    status=ImageStatus.SUCCESS,
                    qa_status=report.approval_status,
                    quality_score=report.quality_score,
                    failure_reason="; ".join(report.failure_reasons) or None,
                    generated_at_utc=datetime.now(UTC),
                )

                tmp_bytes = tmp_out.read_bytes()
                if best_candidate is None or self._is_better_candidate(
                    variant_model, report, best_candidate[0], best_candidate[1]
                ):
                    best_candidate = (variant_model, report, tmp_bytes)

                if report.approval_status == ImageQAApprovalStatus.APPROVED:
                    break

                if attempt_idx < max_attempts:
                    telemetry["retries"] += 1
                    critique = "; ".join(report.failure_reasons or report.warnings) or (
                        "Preserve exact product silhouette, color, material, and component count."
                    )
                    current_request = current_request.model_copy(
                        update={
                            "prompt": (
                                f"{request.prompt}\n\n"
                                f"REPAIR CRITIQUE (FIX STRICTLY IN THIS REGENERATION): {critique}"
                            )
                        }
                    )
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError, OSError) as exc:
                err_msg = str(exc)
                self._logger.warning(
                    "Variant generation attempt %d failed for SKU '%s' (%s): %s",
                    attempt_idx,
                    vendor.sku,
                    variant_spec.variant_id.value,
                    err_msg,
                )
                fail_report = ImageQualityReport(
                    sku=vendor.sku,
                    variant_id=variant_spec.variant_id,
                    source_image_id=source_image.content_sha256 or source_image.sanitized_sku,
                    technical_checks={"file_exists": False},
                    visual_checks={},
                    product_fidelity_checks={},
                    quality_score=Decimal("0.00"),
                    fidelity_score=Decimal("0.00"),
                    review_required=True,
                    approval_status=ImageQAApprovalStatus.FAILED,
                    failure_reasons=[err_msg],
                    warnings=[],
                    evaluation_method="generation_exception",
                    evaluator_model=None,
                    scoring_formula="generation aborted before output creation",
                    evaluated_at=datetime.now(UTC),
                    schema_version=self._settings.image_schema_version,
                )
                fail_variant = ImageVariant(
                    sku=vendor.sku,
                    variant_id=variant_spec.variant_id,
                    creative_concept=variant_spec.creative_concept,
                    prompt_summary=current_request.prompt[:240],
                    composition_strategy=CompositionStrategy.FAILED,
                    model_used=(
                        self._image_gen_service.model_name if self._image_gen_service else None
                    ),
                    attempt_count=attempt_idx,
                    retry_count=attempt_idx - 1,
                    status=ImageStatus.FAILED,
                    qa_status=ImageQAApprovalStatus.FAILED,
                    failure_reason=err_msg,
                    generated_at_utc=datetime.now(UTC),
                )
                if best_candidate is None:
                    best_candidate = (fail_variant, fail_report, None)
                if isinstance(exc, (QuotaBudgetExceededError, TransientAPIError)) and (
                    getattr(exc, "quota_exhausted", False) or "limit: 0" in err_msg.lower()
                ):
                    telemetry["quota_exhausted"] = True
                    break
                if attempt_idx < max_attempts:
                    telemetry["retries"] += 1
            finally:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)

        assert best_candidate is not None
        final_variant, final_report, best_bytes = best_candidate
        if best_bytes is not None:
            atomic_write_bytes(output_path, best_bytes)
            final_variant = final_variant.model_copy(update={"output_path": str(output_path)})
            self._store_cached_variant(
                request=request,
                variant=final_variant,
                quality_report=final_report,
                dry_run=dry_run,
                use_deterministic_composite=use_deterministic_composite,
            )

        if has_cost:
            telemetry["estimated_cost_usd"] = cost_acc.quantize(Decimal("0.000001"))
        if has_neurons:
            telemetry["estimated_neurons"] = neurons_acc.quantize(Decimal("0.01"))

        return final_variant, final_report, telemetry

    def _synthesize_raw_variant_bytes(
        self,
        *,
        request: ImageGenerationRequest,
        source_image: SourceImage,
        variant_index: int,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> tuple[
        bytes,
        CompositionStrategy,
        str,
        int,
        int,
        dict[str, int],
        Decimal | None,
        Decimal | None,
    ]:
        assert source_image.local_path is not None
        if dry_run or use_deterministic_composite:
            started = time.perf_counter()
            scales = (0.68, 0.78, 0.58)
            anchors = (0.84, 0.88, 0.82)
            scale = scales[min(variant_index, len(scales) - 1)]
            anchor = anchors[min(variant_index, len(anchors) - 1)]
            with Image.open(source_image.local_path) as s_img:
                src_rgb = ImageOps.exif_transpose(s_img).convert("RGB")
                backdrop = ImageCompositionService.build_neutral_interior_backdrop(
                    width=request.target_width,
                    height=request.target_height,
                )
                comp_bytes, _ = ImageCompositionService.composite_over_scene(
                    source_image=src_rgb,
                    background_scene=backdrop,
                    scale_ratio=scale,
                    vertical_anchor=anchor,
                )
            latency_ms = int((time.perf_counter() - started) * 1000)
            tag = "dry_run_composite" if dry_run else "deterministic_composite"
            return (
                comp_bytes,
                CompositionStrategy.DETERMINISTIC_COMPOSITE,
                tag,
                0,
                latency_ms,
                {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                None,
                None,
            )

        if self._image_gen_service is None:
            raise RuntimeError(
                "An ImageGenerationServiceProtocol provider (Cloudflare Workers AI) is required "
                "for non-dry-run live image generation."
            )

        payload = self._image_gen_service.generate_lifestyle_image(
            request=request,
            source_image_path=Path(source_image.local_path),
        )
        return (
            payload.image_bytes,
            getattr(payload, "composition_strategy", CompositionStrategy.CLOUDFLARE_FLUX_IMAGE),
            payload.model_used,
            payload.retries,
            payload.latency_ms,
            payload.usage_metadata,
            payload.estimated_cost_usd,
            getattr(payload, "estimated_neurons", None),
        )

    @staticmethod
    def _is_better_candidate(
        new_var: ImageVariant,
        new_qr: ImageQualityReport,
        old_var: ImageVariant,
        old_qr: ImageQualityReport,
    ) -> bool:
        new_key = (
            1 if new_var.status == ImageStatus.SUCCESS else 0,
            _APPROVAL_RANK[new_qr.approval_status],
            float(new_qr.fidelity_score),
            float(new_qr.quality_score),
        )
        old_key = (
            1 if old_var.status == ImageStatus.SUCCESS else 0,
            _APPROVAL_RANK[old_qr.approval_status],
            float(old_qr.fidelity_score),
            float(old_qr.quality_score),
        )
        return new_key > old_key

    @staticmethod
    def _summarize_sku_outcome(
        variants: list[ImageVariant],
    ) -> tuple[ImageStatus, ImageQAApprovalStatus, str | None, str | None]:
        succeeded = [v for v in variants if v.status == ImageStatus.SUCCESS and v.output_path]
        if not succeeded:
            reasons = "; ".join(v.failure_reason for v in variants if v.failure_reason)
            return (
                ImageStatus.FAILED,
                ImageQAApprovalStatus.FAILED,
                None,
                reasons or "All lifestyle variants failed to generate.",
            )

        hero = next(
            (v for v in succeeded if v.variant_id == VariantType.HERO_LIFESTYLE),
            succeeded[0],
        )
        qa_statuses = [v.qa_status for v in variants]
        if all(st == ImageQAApprovalStatus.APPROVED for st in qa_statuses):
            overall = ImageQAApprovalStatus.APPROVED
        elif all(st == ImageQAApprovalStatus.REJECTED for st in qa_statuses):
            overall = ImageQAApprovalStatus.REJECTED
        elif any(st == ImageQAApprovalStatus.REJECTED for st in qa_statuses) and not any(
            st == ImageQAApprovalStatus.APPROVED for st in qa_statuses
        ):
            overall = ImageQAApprovalStatus.REJECTED
        else:
            overall = ImageQAApprovalStatus.NEEDS_REVIEW

        return ImageStatus.SUCCESS, overall, hero.output_path, None
