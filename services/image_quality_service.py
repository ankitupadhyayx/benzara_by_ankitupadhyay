"""Automated technical, visual, and product-fidelity QA service for generated lifestyle images."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

from config import AppSettings
from schemas import (
    CompositionStrategy,
    ImageAnalysis,
    ImageGenerationRequest,
    ImageQAApprovalStatus,
    ImageQualityReport,
    SourceImage,
    VendorProduct,
    VisionQALLMOutput,
)
from services.gemini_service import TextGenerationServiceProtocol
from services.source_image_service import compute_dhash
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

IMAGE_QUALITY_SCORING_FORMULA = (
    "quality_score = 0.25*technical_score + 0.30*visual_score + 0.45*fidelity_score; "
    "critical technical, artifact/text, or product-fidelity failures block APPROVED."
)

_DEFAULT_QA_SYSTEM_PROMPT = (
    "You are a Principal Commercial Photography Retoucher and E-Commerce Image QA Auditor. "
    "Compare Image 2 (generated lifestyle) strictly against Image 1 (original source photograph) "
    "and flag any drift in shape, component count, color, material, cropping, distortion, or text."
)


def _hamming_distance_hex(hex_a: str | None, hex_b: str | None) -> int | None:
    if not hex_a or not hex_b or len(hex_a) != len(hex_b):
        return None
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except ValueError:
        return None


def _parse_aspect_ratio(aspect: str) -> float | None:
    if ":" not in aspect:
        return None
    left, right = aspect.split(":", 1)
    try:
        w = float(left)
        h = float(right)
        return (w / h) if w > 0 and h > 0 else None
    except ValueError:
        return None


@dataclass(frozen=True)
class ImageQAExecution:
    """ImageQualityReport paired with optional Vision QA token telemetry."""

    report: ImageQualityReport
    generated_phash: str | None = None
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: Decimal | None = None


class ImageQualityService:
    """Multi-layer automated QA engine ensuring product fidelity and visual readiness."""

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
        self._logger = logger or logging.getLogger("benzara.image_quality")
        prompt_path = Path(prompt_dir) / "image_quality_review_system.txt"
        self._qa_system_prompt = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.is_file()
            else _DEFAULT_QA_SYSTEM_PROMPT
        )

    def evaluate(
        self,
        *,
        vendor: VendorProduct,
        source_image: SourceImage,
        request: ImageGenerationRequest,
        generated_path: Path,
        composition_strategy: CompositionStrategy,
        analysis: ImageAnalysis | None = None,
        dry_run: bool = False,
    ) -> ImageQAExecution:
        """Run technical, pixel visual, and product fidelity QA checks."""
        failure_reasons: list[str] = []
        warnings: list[str] = []

        tech_checks, tech_score, gen_phash, pixel_visual, pixel_fidelity, critical_tech_fail = (
            self._run_deterministic_pillow_checks(
                source_image=source_image,
                request=request,
                generated_path=generated_path,
                failure_reasons=failure_reasons,
                warnings=warnings,
            )
        )

        # If file isn't even readable/decodable, fail fast without invoking Vision QA
        if not tech_checks.get("decodable", False):
            now = datetime.now(UTC)
            report = ImageQualityReport(
                sku=vendor.sku,
                variant_id=request.variant_id,
                source_image_id=source_image.content_sha256 or source_image.sanitized_sku,
                technical_checks=tech_checks,
                visual_checks=pixel_visual,
                product_fidelity_checks=pixel_fidelity,
                quality_score=Decimal("0.00"),
                fidelity_score=Decimal("0.00"),
                review_required=True,
                approval_status=ImageQAApprovalStatus.FAILED,
                failure_reasons=failure_reasons or ["Generated image unreadable or missing."],
                warnings=warnings,
                evaluation_method="deterministic_pillow",
                evaluator_model=None,
                scoring_formula=IMAGE_QUALITY_SCORING_FORMULA,
                evaluated_at=now,
                schema_version=self._settings.image_schema_version,
            )
            return ImageQAExecution(report=report, generated_phash=gen_phash)

        det_visual_score = float(pixel_visual.get("deterministic_visual_score", 85.0))
        det_fidelity_score = float(pixel_fidelity.get("deterministic_fidelity_score", 85.0))

        vision_output: VisionQALLMOutput | None = None
        eval_method = "deterministic_pillow"
        evaluator_model: str | None = None
        p_tok = o_tok = t_tok = 0
        est_cost: Decimal | None = None
        vision_transient_fallback = False

        can_vision_qa = (
            not dry_run
            and self._settings.image_enable_vision_qa
            and self._text_service is not None
            and source_image.local_path is not None
            and Path(source_image.local_path).is_file()
        )

        if can_vision_qa:
            assert self._text_service is not None
            assert source_image.local_path is not None
            try:
                v_res = self._run_vision_qa(
                    vendor=vendor,
                    source_image_path=Path(source_image.local_path),
                    generated_path=generated_path,
                    request=request,
                    analysis=analysis,
                )
                vision_output = v_res.parsed
                eval_method = "deterministic_plus_gemini_vision"
                evaluator_model = v_res.model_used
                p_tok = v_res.prompt_tokens
                o_tok = v_res.output_tokens
                t_tok = v_res.total_tokens
                est_cost = v_res.estimated_cost_usd
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                vision_transient_fallback = True
                warnings.append(
                    f"Vision fidelity review failed cleanly ({exc}); flagged for manual inspection."
                )
                self._logger.warning(
                    "Vision QA unavailable for SKU '%s' variant '%s': %s",
                    vendor.sku,
                    request.variant_id.value,
                    exc,
                )

        # Combine scores conservatively
        visual_score = det_visual_score
        fidelity_score = det_fidelity_score
        critical_fidelity_fail = bool(pixel_fidelity.get("critical_fidelity_fail", False))

        if composition_strategy == CompositionStrategy.DETERMINISTIC_COMPOSITE:
            # Foreground pixels preserved 1:1; lighting/integration warrants manual visual review
            pixel_fidelity["exact_foreground_cutout_preserved"] = True
            fidelity_score = max(fidelity_score, 90.0)
            visual_score = min(visual_score, 78.0)
            warnings.append(
                "Generated via deterministic composite fallback; verify shadow and edge blending."
            )

        if vision_output is not None:
            pixel_visual["vision_background_and_lighting_realistic"] = (
                vision_output.background_and_lighting_realistic
            )
            pixel_visual["vision_free_of_artifacts_and_distortions"] = (
                vision_output.free_of_artifacts_and_distortions
            )
            pixel_visual["vision_free_of_unwanted_text_or_watermarks"] = (
                vision_output.free_of_unwanted_text_or_watermarks
            )
            pixel_visual["vision_visual_score"] = vision_output.visual_score

            pixel_fidelity["vision_product_clearly_visible"] = vision_output.product_clearly_visible
            pixel_fidelity["vision_not_unintentionally_cropped"] = (
                vision_output.not_unintentionally_cropped
            )
            pixel_fidelity["vision_shape_and_proportions_match"] = (
                vision_output.shape_and_proportions_match
            )
            pixel_fidelity["vision_color_and_material_match"] = (
                vision_output.color_and_material_match
            )
            pixel_fidelity["vision_component_count_match"] = vision_output.component_count_match
            pixel_fidelity["vision_fidelity_score"] = vision_output.fidelity_score

            # Never inflate weak vision scores with naive pixel scores: take weighted min/blend
            visual_score = min(det_visual_score, float(vision_output.visual_score))
            fidelity_score = min(det_fidelity_score, float(vision_output.fidelity_score))

            no_watermark = vision_output.free_of_unwanted_text_or_watermarks
            vision_fidelity_booleans = {
                "product_clearly_visible": vision_output.product_clearly_visible,
                "not_unintentionally_cropped": vision_output.not_unintentionally_cropped,
                "shape_and_proportions_match": vision_output.shape_and_proportions_match,
                "color_and_material_match": vision_output.color_and_material_match,
                "component_count_match": vision_output.component_count_match,
                "free_of_unwanted_text_or_watermarks": no_watermark,
            }
            for check_name, passed in vision_fidelity_booleans.items():
                if not passed:
                    critical_fidelity_fail = True
                    failure_reasons.append(f"Vision fidelity check failed: {check_name}=False.")

            if not vision_output.background_and_lighting_realistic:
                warnings.append("Vision QA flagged unrealistic background/lighting integration.")
            if not vision_output.free_of_artifacts_and_distortions:
                failure_reasons.append("Vision QA detected visual artifacts or scene distortions.")
                visual_score = min(visual_score, 62.0)

            failure_reasons.extend(vision_output.failure_reasons)
            warnings.extend(vision_output.warnings)

        # Deduplicate messages while preserving order
        failure_reasons = list(dict.fromkeys(r for r in failure_reasons if r))
        warnings = list(dict.fromkeys(w for w in warnings if w))

        overall_float = 0.25 * tech_score + 0.30 * visual_score + 0.45 * fidelity_score
        # Critical gate: cap quality score below approval threshold if fidelity fails critically
        min_fidelity_float = float(self._settings.image_min_fidelity_score)
        min_overall_float = float(self._settings.image_min_overall_quality_score)

        if critical_fidelity_fail:
            fidelity_score = min(fidelity_score, max(0.0, min_fidelity_float - 10.0))
            overall_float = min(overall_float, max(0.0, min_overall_float - 6.0))

        quality_dec = Decimal(f"{max(0.0, min(100.0, overall_float)):.2f}")
        fidelity_dec = Decimal(f"{max(0.0, min(100.0, fidelity_score)):.2f}")

        approval_status, review_required = self._decide_approval_status(
            critical_tech_fail=critical_tech_fail,
            critical_fidelity_fail=critical_fidelity_fail,
            quality_score=quality_dec,
            fidelity_score=fidelity_dec,
            vision_review_flagged=bool(vision_output and vision_output.review_required),
            vision_transient_fallback=vision_transient_fallback,
            dry_run=dry_run,
            composition_strategy=composition_strategy,
        )

        report = ImageQualityReport(
            sku=vendor.sku,
            variant_id=request.variant_id,
            source_image_id=source_image.content_sha256 or source_image.sanitized_sku,
            technical_checks=tech_checks,
            visual_checks=pixel_visual,
            product_fidelity_checks=pixel_fidelity,
            quality_score=quality_dec,
            fidelity_score=fidelity_dec,
            review_required=review_required,
            approval_status=approval_status,
            failure_reasons=failure_reasons,
            warnings=warnings,
            evaluation_method=eval_method,
            evaluator_model=evaluator_model,
            scoring_formula=IMAGE_QUALITY_SCORING_FORMULA,
            evaluated_at=datetime.now(UTC),
            schema_version=self._settings.image_schema_version,
        )
        return ImageQAExecution(
            report=report,
            generated_phash=gen_phash,
            prompt_tokens=p_tok,
            output_tokens=o_tok,
            total_tokens=t_tok,
            estimated_cost_usd=est_cost,
        )

    def _run_deterministic_pillow_checks(
        self,
        *,
        source_image: SourceImage,
        request: ImageGenerationRequest,
        generated_path: Path,
        failure_reasons: list[str],
        warnings: list[str],
    ) -> tuple[dict[str, bool], float, str | None, dict[str, Any], dict[str, Any], bool]:
        file_exists = generated_path.is_file()
        file_size = generated_path.stat().st_size if file_exists else 0
        non_empty = file_size > 0
        tech_checks: dict[str, bool] = {
            "file_exists": file_exists,
            "non_empty": non_empty,
            "decodable": False,
            "dimensions_within_bounds": False,
            "format_matches": False,
            "not_pure_blank_or_uniform": False,
            "not_exact_source_copy": False,
            "aspect_ratio_valid": False,
        }

        if not file_exists or not non_empty:
            failure_reasons.append(f"Generated image file missing or empty: {generated_path}")
            return tech_checks, 0.0, None, {}, {}, True

        raw_bytes = generated_path.read_bytes()
        gen_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        try:
            with Image.open(generated_path) as opened:
                opened.load()
                actual_format = (opened.format or "").upper()
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
        except (UnidentifiedImageError, OSError, SyntaxError) as exc:
            failure_reasons.append(f"Generated image failed Pillow decoding: {exc}")
            return tech_checks, 0.0, None, {}, {}, True

        tech_checks["decodable"] = True
        w, h = rgb.size
        gen_phash = compute_dhash(rgb)

        tech_checks["dimensions_within_bounds"] = (
            w >= self._settings.image_min_width and h >= self._settings.image_min_height
        )
        if not tech_checks["dimensions_within_bounds"]:
            min_w = self._settings.image_min_width
            min_h = self._settings.image_min_height
            failure_reasons.append(f"Output dimensions {w}x{h} below minimum {min_w}x{min_h}.")

        expected_fmt = request.output_format.upper()
        accepted_fmts = {"JPEG", "JPG"} if expected_fmt == "JPEG" else {expected_fmt}
        tech_checks["format_matches"] = actual_format in accepted_fmts
        if not tech_checks["format_matches"]:
            failure_reasons.append(
                f"Output format '{actual_format}' does not match expected '{expected_fmt}'."
            )

        gray = rgb.convert("L")
        stat_gray = ImageStat.Stat(gray)
        mean_bright = float(stat_gray.mean[0])
        contrast_std = float(stat_gray.stddev[0])
        tech_checks["not_pure_blank_or_uniform"] = contrast_std >= 8.0
        if not tech_checks["not_pure_blank_or_uniform"]:
            failure_reasons.append(
                f"Generated image appears nearly blank/uniform (contrast={contrast_std:.2f})."
            )

        phash_dist = _hamming_distance_hex(gen_phash, source_image.perceptual_hash)
        same_sha = bool(source_image.content_sha256 and gen_sha256 == source_image.content_sha256)
        near_identical_echo = phash_dist is not None and phash_dist <= 1 and same_sha
        tech_checks["not_exact_source_copy"] = not (same_sha or (phash_dist == 0))
        if not tech_checks["not_exact_source_copy"] or near_identical_echo:
            failure_reasons.append(
                "Generated output is identical to the unmodified source image "
                "instead of a lifestyle scene."
            )

        actual_aspect = w / max(1, h)
        target_aspect = _parse_aspect_ratio(request.aspect_ratio)
        if target_aspect is not None:
            rel_diff = abs(actual_aspect - target_aspect) / target_aspect
            tech_checks["aspect_ratio_valid"] = rel_diff <= 0.12
        else:
            tech_checks["aspect_ratio_valid"] = 0.45 <= actual_aspect <= 2.2
        if not tech_checks["aspect_ratio_valid"]:
            warnings.append(
                f"Output aspect ratio {actual_aspect:.2f} deviates from "
                f"requested '{request.aspect_ratio}'."
            )

        critical_tech_fail = any(
            not tech_checks[key]
            for key in (
                "file_exists",
                "non_empty",
                "decodable",
                "dimensions_within_bounds",
                "format_matches",
                "not_pure_blank_or_uniform",
                "not_exact_source_copy",
            )
        )

        passed_tech = sum(1 for v in tech_checks.values() if v)
        tech_score = (passed_tech / len(tech_checks)) * 100.0

        # Layer 2 deterministic pixel visuals
        sample = rgb.resize((96, 96), Image.Resampling.BILINEAR)
        get_sample_px = getattr(sample, "get_flattened_data", sample.getdata)
        sample_px = list(get_sample_px())
        total_px = max(1, len(sample_px))
        clipped_px = sum(
            1
            for r, g, b in sample_px
            if (r <= 3 and g <= 3 and b <= 3) or (r >= 253 and g >= 253 and b >= 253)
        )
        clipping_ratio = clipped_px / total_px

        oversat_px = 0
        for r, g, b in sample_px:
            mx, mn = max(r, g, b), min(r, g, b)
            sat = (mx - mn) / mx if mx > 0 else 0.0
            if sat > 0.90 and mx > 90:
                oversat_px += 1
        oversaturation_ratio = oversat_px / total_px

        edges = gray.resize((256, 256), Image.Resampling.BILINEAR).filter(ImageFilter.FIND_EDGES)
        edge_mean = float(ImageStat.Stat(edges).mean[0])

        visual_score = 92.0
        if mean_bright < 32.0 or mean_bright > 235.0:
            visual_score -= 18.0
            warnings.append(f"Extreme scene brightness detected (mean={mean_bright:.1f}).")
        if contrast_std < 18.0:
            visual_score -= 18.0
            warnings.append(f"Low scene contrast detected (stddev={contrast_std:.1f}).")
        if clipping_ratio > 0.45:
            visual_score -= 15.0
            warnings.append(f"Excessive highlight/shadow clipping ({clipping_ratio:.1%}).")
        if oversaturation_ratio > 0.35:
            visual_score -= 16.0
            warnings.append(f"Excessive oversaturation/color cast ({oversaturation_ratio:.1%}).")
        if edge_mean < 6.0:
            visual_score -= 20.0
            warnings.append(
                f"Generated image appears overly soft or blurry (edge_mean={edge_mean:.2f})."
            )

        visual_checks: dict[str, Any] = {
            "mean_brightness": round(mean_bright, 2),
            "contrast_stddev": round(contrast_std, 2),
            "clipping_ratio": round(clipping_ratio, 4),
            "oversaturation_ratio": round(oversaturation_ratio, 4),
            "edge_sharpness_mean": round(edge_mean, 2),
            "deterministic_visual_score": round(max(0.0, visual_score), 2),
        }

        # Layer 3 deterministic fidelity proxies
        cw, ch = rgb.size
        center_crop = rgb.crop((cw // 5, ch // 5, (4 * cw) // 5, (4 * ch) // 5))
        center_edges = float(
            ImageStat.Stat(
                center_crop.convert("L").resize((128, 128)).filter(ImageFilter.FIND_EDGES)
            ).mean[0]
        )
        foreground_present = center_edges >= 5.0

        min_fg_dist: float | None = None
        color_plausible = True
        if source_image.dominant_foreground_rgb is not None:
            sr, sg, sb = source_image.dominant_foreground_rgb
            small_c = center_crop.resize((12, 12), Image.Resampling.BILINEAR)
            get_center_px = getattr(small_c, "get_flattened_data", small_c.getdata)
            distances = [
                math.sqrt((r - sr) ** 2 + (g - sg) ** 2 + (b - sb) ** 2)
                for r, g, b in get_center_px()
            ]
            min_fg_dist = round(min(distances), 2) if distances else None
            if min_fg_dist is not None and min_fg_dist > 125.0:
                color_plausible = False
                fg_rgb = source_image.dominant_foreground_rgb
                failure_reasons.append(
                    f"Foreground color appears to have drifted significantly from "
                    f"source RGB {fg_rgb} (min_dist={min_fg_dist:.1f})."
                )

        det_fidelity = 88.0
        crit_fid = False
        if not foreground_present:
            det_fidelity -= 40.0
            crit_fid = True
            failure_reasons.append(
                "Central subject edge detail missing; product may not be visible."
            )
        if not color_plausible:
            det_fidelity -= 30.0
            crit_fid = True

        fidelity_checks: dict[str, Any] = {
            "foreground_edge_mean": round(center_edges, 2),
            "foreground_present": foreground_present,
            "min_center_fg_rgb_distance": min_fg_dist,
            "color_match_plausible": color_plausible,
            "phash_distance_from_source": phash_dist,
            "deterministic_fidelity_score": round(max(0.0, det_fidelity), 2),
            "critical_fidelity_fail": crit_fid,
        }

        return (
            tech_checks,
            tech_score,
            gen_phash,
            visual_checks,
            fidelity_checks,
            critical_tech_fail,
        )

    def _run_vision_qa(
        self,
        *,
        vendor: VendorProduct,
        source_image_path: Path,
        generated_path: Path,
        request: ImageGenerationRequest,
        analysis: ImageAnalysis | None,
    ) -> Any:
        assert self._text_service is not None

        obs_summary = (
            analysis.visible_observations.model_dump()
            if analysis is not None
            else {
                "category": vendor.category,
                "color": vendor.color,
                "material": vendor.material_used,
            }
        )
        qa_prompt = (
            f"Compare Image 1 (ORIGINAL SOURCE) against Image 2 "
            f"(GENERATED {request.variant_id.value}) for SKU '{vendor.sku}'.\n"
            f"Verified Vendor Color: {vendor.color or 'unspecified'}\n"
            f"Verified Vendor Material: {vendor.material_used or 'unspecified'}\n"
            f"Expected Source Observations: {json.dumps(obs_summary)}"
        )

        with Image.open(source_image_path) as s_img, Image.open(generated_path) as g_img:
            s_rgb = ImageOps.exif_transpose(s_img).convert("RGB")
            s_rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            g_rgb = ImageOps.exif_transpose(g_img).convert("RGB")
            g_rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
            return self._text_service.generate_structured(
                sku=vendor.sku,
                system_instruction=self._qa_system_prompt,
                prompt=[s_rgb, g_rgb, qa_prompt],
                response_schema=VisionQALLMOutput,
                temperature=0.0,
            )

    def _decide_approval_status(
        self,
        *,
        critical_tech_fail: bool,
        critical_fidelity_fail: bool,
        quality_score: Decimal,
        fidelity_score: Decimal,
        vision_review_flagged: bool,
        vision_transient_fallback: bool,
        dry_run: bool,
        composition_strategy: CompositionStrategy,
    ) -> tuple[ImageQAApprovalStatus, bool]:
        min_overall = self._settings.image_min_overall_quality_score
        min_fidelity = self._settings.image_min_fidelity_score

        if critical_tech_fail:
            return ImageQAApprovalStatus.REJECTED, True

        if critical_fidelity_fail or fidelity_score < min_fidelity:
            # Never APPROVED when fidelity fails; severe failures are REJECTED
            if fidelity_score < Decimal("60") or critical_fidelity_fail:
                return ImageQAApprovalStatus.REJECTED, True
            return ImageQAApprovalStatus.NEEDS_REVIEW, True

        if quality_score < Decimal("55"):
            return ImageQAApprovalStatus.REJECTED, True

        if (
            quality_score < min_overall
            or vision_review_flagged
            or vision_transient_fallback
            or dry_run
            or composition_strategy == CompositionStrategy.DETERMINISTIC_COMPOSITE
        ):
            return ImageQAApprovalStatus.NEEDS_REVIEW, True

        return ImageQAApprovalStatus.APPROVED, False
