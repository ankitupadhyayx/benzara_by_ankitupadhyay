"""Source product visual analysis service separating visual observations from vendor facts."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat

from config import AppSettings
from schemas import (
    ImageAnalysis,
    ImageAnalysisLLMOutput,
    ProductContent,
    SourceImage,
    VendorProduct,
    VisualObservations,
)
from services.gemini_service import TextGenerationServiceProtocol
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

_DEFAULT_ANALYSIS_SYSTEM_PROMPT = (
    "You are a Senior Commercial Furniture Photographer and Visual Quality Inspector. "
    "Strictly separate what is directly visible in the photograph from hidden/internal specs "
    "or unshown details that belong in cannot_verify_visually."
)

_HIDDEN_SPEC_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("pocket coil", "Internal pocket coil seating springs cannot be verified visually."),
    ("spring", "Internal cushion spring suspension cannot be verified visually."),
    ("solid wood", "Core interior frame wood species cannot be verified visually."),
    ("plywood", "Internal plywood/MDF sub-frame construction cannot be verified visually."),
    ("weight capacity", "Maximum load/weight capacity rating cannot be verified visually."),
    ("supports up to", "Stated weight limit specification cannot be verified visually."),
    ("watt", "Electrical wattage or internal heater output cannot be verified visually."),
    ("remote", "Included remote control or internal receiver cannot be verified unless depicted."),
    ("usb", "Concealed USB port ratings cannot be verified visually unless clearly zoomed."),
    ("assembly", "Internal hardware kit contents inside shipping cartons cannot be verified."),
)


def _describe_rgb_tone(rgb: tuple[int, int, int] | None) -> str:
    """Classify a sampled foreground RGB color into an objective visual tone description."""
    if rgb is None:
        return "unspecified neutral pixel tone"
    r, g, b = rgb
    brightness = (r + g + b) / 3.0
    spread = max(rgb) - min(rgb)
    hex_code = f"#{r:02X}{g:02X}{b:02X}"

    if spread <= 22:
        if brightness < 55:
            label = "deep charcoal/black tone"
        elif brightness < 120:
            label = "dark gray tone"
        elif brightness < 190:
            label = "medium neutral gray tone"
        elif brightness < 232:
            label = "light beige/gray tone"
        else:
            label = "off-white/cream tone"
    elif r >= g and r >= b:
        if brightness < 110 and g > 35:
            label = "dark brown/espresso tone"
        elif brightness >= 170 and g >= 145:
            label = "warm tan/gold tone"
        elif r - b > 45 and g < 110:
            label = "warm cognac/terracotta tone"
        else:
            label = "warm wood/taupe tone"
    elif b >= r and b >= g:
        label = "navy/blue tone" if brightness < 120 else "slate/steel blue tone"
    else:
        label = "olive/sage green tone"

    return f"{label} ({hex_code})"


def compute_source_pixel_metrics(source_image: SourceImage) -> dict[str, Any]:
    """Extract objective image pixel statistics from the saved source file."""
    if not source_image.local_path:
        return {}
    path = Path(source_image.local_path)
    if not path.is_file():
        return {}

    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        w, h = rgb.size
        gray = rgb.convert("L")
        stat_gray = ImageStat.Stat(gray)
        stat_rgb = ImageStat.Stat(rgb)
        aspect = round(w / max(1, h), 3)
        return {
            "width": w,
            "height": h,
            "aspect_ratio": aspect,
            "mean_brightness": round(float(stat_gray.mean[0]), 2),
            "brightness_stddev": round(float(stat_gray.stddev[0]), 2),
            "channel_means": [round(float(v), 2) for v in stat_rgb.mean],
            "studio_background_detected": source_image.studio_background_detected,
            "dominant_foreground_rgb": (
                list(source_image.dominant_foreground_rgb)
                if source_image.dominant_foreground_rgb is not None
                else None
            ),
        }


def build_vendor_verified_facts(
    vendor: VendorProduct,
    product_content: ProductContent | None = None,
) -> dict[str, Any]:
    """Assemble factual spreadsheet/listing attributes separately from pixel observations."""
    dims = [
        {
            "slot": d.slot_index,
            "length_in": d.length_in,
            "width_in": d.width_in,
            "height_in": d.height_in,
            "weight_lbs": d.weight_lbs,
            "dim_text": d.dim_text,
        }
        for d in vendor.product_dimensions
    ]
    facts: dict[str, Any] = {
        "sku": vendor.sku,
        "brand": vendor.brand,
        "category": vendor.category,
        "color": vendor.color,
        "material_used": vendor.material_used,
        "assembly_required": vendor.assembly_required.value,
        "cleaned_bullets": list(vendor.cleaned_bullets),
        "product_dimensions": dims,
    }
    if product_content is not None:
        facts["approved_title"] = product_content.product_title
        facts["approved_key_features"] = list(product_content.key_features)
    return facts


@dataclass(frozen=True)
class ImageAnalysisExecution:
    """Analysis result bundled with optional LLM vision token telemetry."""

    analysis: ImageAnalysis
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Decimal | None = None


class ImageAnalysisService:
    """Analyzes validated source photography via Gemini vision + deterministic pixel checks."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        text_service: TextGenerationServiceProtocol | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._text_service = text_service
        self._logger = logger or logging.getLogger("benzara.image_analysis")
        prompt_path = Path(prompt_dir) / "image_analysis_system.txt"
        self._system_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.is_file()
            else _DEFAULT_ANALYSIS_SYSTEM_PROMPT
        )

    def analyze(
        self,
        *,
        vendor: VendorProduct,
        source_image: SourceImage,
        product_content: ProductContent | None = None,
        dry_run: bool = False,
    ) -> ImageAnalysisExecution:
        """Build a grounded ImageAnalysis preserving visible vs vendor vs unverifiable facts."""
        pixel_metrics = compute_source_pixel_metrics(source_image)
        vendor_facts = build_vendor_verified_facts(vendor, product_content)
        unverifiable = self._infer_unverifiable_specs(vendor)

        can_call_vision = (
            not dry_run
            and self._settings.image_enable_vision_analysis
            and self._text_service is not None
            and source_image.local_path is not None
            and Path(source_image.local_path).is_file()
        )

        if can_call_vision:
            assert self._text_service is not None
            assert source_image.local_path is not None
            try:
                return self._analyze_with_vision(
                    vendor=vendor,
                    source_image=source_image,
                    vendor_facts=vendor_facts,
                    pixel_metrics=pixel_metrics,
                    baseline_unverifiable=unverifiable,
                )
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                self._logger.warning(
                    "Vision analysis failed for SKU '%s'; falling back to deterministic "
                    "pixel analysis: %s",
                    vendor.sku,
                    exc,
                )

        deterministic_obs = self._build_deterministic_visual_observations(
            vendor=vendor,
            source_image=source_image,
            pixel_metrics=pixel_metrics,
        )
        analysis = ImageAnalysis(
            sku=vendor.sku,
            source_image_hash=source_image.content_sha256,
            visible_observations=deterministic_obs,
            vendor_verified_facts=vendor_facts,
            cannot_verify_visually=unverifiable,
            pixel_metrics=pixel_metrics,
            analysis_source="deterministic_pillow",
            analyzer_model=None,
            analyzed_at_utc=datetime.now(UTC),
            schema_version=self._settings.image_schema_version,
        )
        return ImageAnalysisExecution(analysis=analysis)

    def _analyze_with_vision(
        self,
        *,
        vendor: VendorProduct,
        source_image: SourceImage,
        vendor_facts: dict[str, Any],
        pixel_metrics: dict[str, Any],
        baseline_unverifiable: list[str],
    ) -> ImageAnalysisExecution:
        assert self._text_service is not None
        assert source_image.local_path is not None

        prompt_text = (
            f"Analyze the attached studio photograph for SKU '{vendor.sku}'.\n"
            "Return strictly structured visual observations matching ImageAnalysisLLMOutput.\n"
            "Do NOT claim internal springs, core frame wood, weight capacity, or unshown "
            "dimensions as directly observed in the photo — list those under "
            "`cannot_verify_visually`.\n\n"
            f"PIXEL METRICS OBSERVED: {json.dumps(pixel_metrics)}\n"
            f"VENDOR VERIFIED FACTS (for context, keep distinct from pure visual claims):\n"
            f"{json.dumps(vendor_facts, indent=2)}"
        )

        with Image.open(source_image.local_path) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
            rgb_img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            gen_result = self._text_service.generate_structured(
                sku=vendor.sku,
                system_instruction=self._system_prompt,
                prompt=[rgb_img, prompt_text],
                response_schema=ImageAnalysisLLMOutput,
                temperature=0.1,
            )

        merged_unverifiable = list(
            dict.fromkeys([*gen_result.parsed.cannot_verify_visually, *baseline_unverifiable])
        )
        analysis = ImageAnalysis(
            sku=vendor.sku,
            source_image_hash=source_image.content_sha256,
            visible_observations=gen_result.parsed.visible_observations,
            vendor_verified_facts=vendor_facts,
            cannot_verify_visually=merged_unverifiable,
            pixel_metrics=pixel_metrics,
            analysis_source="gemini_vision",
            analyzer_model=gen_result.model_used,
            analyzed_at_utc=datetime.now(UTC),
            schema_version=self._settings.image_schema_version,
        )
        return ImageAnalysisExecution(
            analysis=analysis,
            prompt_tokens=gen_result.prompt_tokens,
            output_tokens=gen_result.output_tokens,
            total_tokens=gen_result.total_tokens,
            estimated_cost_usd=gen_result.estimated_cost_usd,
        )

    @staticmethod
    def _infer_unverifiable_specs(vendor: VendorProduct) -> list[str]:
        corpus = " ".join(vendor.cleaned_bullets).lower()
        found = [desc for kw, desc in _HIDDEN_SPEC_KEYWORDS if kw in corpus]
        found.append(
            "Unshown rear/underside finishing panels cannot be verified from a single angle."
        )
        return list(dict.fromkeys(found))

    @staticmethod
    def _build_deterministic_visual_observations(
        *,
        vendor: VendorProduct,
        source_image: SourceImage,
        pixel_metrics: dict[str, Any],
    ) -> VisualObservations:
        aspect = float(pixel_metrics.get("aspect_ratio", 1.0) or 1.0)
        if aspect > 1.25:
            silhouette = "wide horizontal furniture silhouette"
        elif aspect < 0.8:
            silhouette = "tall vertical furniture silhouette"
        else:
            silhouette = "balanced medium-aspect studio silhouette"

        w = source_image.width or pixel_metrics.get("width") or 0
        h = source_image.height or pixel_metrics.get("height") or 0
        mean_bright = float(pixel_metrics.get("mean_brightness", 128.0) or 128.0)
        std_bright = float(pixel_metrics.get("brightness_stddev", 40.0) or 40.0)

        fg_tone = _describe_rgb_tone(source_image.dominant_foreground_rgb)
        finish = (
            "smooth low-glare studio finish"
            if std_bright < 55
            else "moderate tonal contrast with subtle sheen"
        )
        bg_desc = (
            "clean neutral/white studio backdrop"
            if source_image.studio_background_detected
            else "textured or pre-staged interior backdrop"
        )

        issues: list[str] = []
        if w and h and min(w, h) < 512:
            issues.append(f"Low source resolution ({w}x{h}px) may limit fine texture extraction.")
        if source_image.studio_background_detected is False:
            issues.append(
                "Non-studio background detected; careful edge/lighting blending required."
            )

        return VisualObservations(
            product_type=vendor.category or "home furniture item",
            overall_silhouette=silhouette,
            shape_and_proportions=f"{w}x{h}px source frame with aspect ratio {aspect:.2f}",
            visible_materials_and_textures=[f"observed surface tone {fg_tone}"],
            dominant_colors=[fg_tone],
            surface_finish=finish,
            visible_component_count="primary photographed unit/ensemble visible in source frame",
            visible_construction_details=[
                f"mean image luminance={mean_bright:.1f}, tonal stddev={std_bright:.1f}"
            ],
            distinctive_design_characteristics=[
                "preserve exact source frame silhouette, component layout, and tonal balance"
            ],
            camera_angle="front-three-quarter catalog product angle",
            product_orientation="upright studio catalog framing",
            existing_background=bg_desc,
            potential_image_quality_issues=issues,
        )
