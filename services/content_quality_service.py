"""Deterministic content quality evaluation engine for generated marketplace copy."""

from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal

from config import AppSettings
from schemas import (
    AssemblyRequired,
    ContentQualityReport,
    ContentValidationReport,
    LLMProductContentOutput,
    ProductContext,
)

QUALITY_SCORING_FORMULA = (
    "overall_score = 0.20*title_score + 0.25*description_score + 0.25*feature_score "
    "+ 0.15*attribute_score + 0.15*grounding_score; "
    "passed = (overall_score >= min_overall) AND (grounding_score >= min_grounding) "
    "AND grounding_passed AND (feature_count == 5) AND (not insufficient_evidence)"
)

_PLACEHOLDERS: tuple[str, ...] = (
    "lorem ipsum",
    "tbd",
    "placeholder",
    "insert description",
    "insert title",
    "coming soon",
    "n/a",
)

_WORD_RE = re.compile(r"[a-z0-9]+")


def _clamp_decimal(val: int | float | Decimal) -> Decimal:
    d = Decimal(str(val))
    if d < Decimal("0"):
        return Decimal("0")
    if d > Decimal("100"):
        return Decimal("100")
    return d.quantize(Decimal("0.01"))


class ContentQualityService:
    """Deterministic scoring and automatic approval gate for generated product listings."""

    def __init__(self, settings: AppSettings) -> None:
        self._min_overall = settings.content_min_overall_quality_score
        self._min_grounding = settings.content_min_grounding_score

    def evaluate(
        self,
        *,
        context: ProductContext,
        output: LLMProductContentOutput,
        validation_report: ContentValidationReport,
    ) -> ContentQualityReport:
        """Score title, description, features, attributes, and grounding deterministically."""
        review_reasons: list[str] = []

        title_score = self._score_title(context, output, validation_report, review_reasons)
        description_score = self._score_description(
            context, output, validation_report, review_reasons
        )
        feature_score = self._score_features(output, validation_report, review_reasons)
        attribute_score = self._score_attributes(context, output, validation_report, review_reasons)
        grounding_score = self._score_grounding(validation_report, review_reasons)

        overall_score = (
            Decimal("0.20") * title_score
            + Decimal("0.25") * description_score
            + Decimal("0.25") * feature_score
            + Decimal("0.15") * attribute_score
            + Decimal("0.15") * grounding_score
        ).quantize(Decimal("0.01"))

        if output.insufficient_evidence:
            gap_msg = (
                "; ".join(output.evidence_gaps)
                if output.evidence_gaps
                else "insufficient source bullets"
            )
            review_reasons.append(f"Insufficient vendor evidence to support 5 features: {gap_msg}")

        # Grounding failure MUST block automatic approval regardless of numerical overall score.
        passed = (
            overall_score >= self._min_overall
            and grounding_score >= self._min_grounding
            and validation_report.grounding_passed
            and len(output.key_features) == 5
            and not output.insufficient_evidence
            and not validation_report.duplicates_detected
        )

        if not passed and not review_reasons:
            review_reasons.append(
                f"Overall quality score ({overall_score}) below threshold ({self._min_overall})."
            )

        return ContentQualityReport(
            sku=context.sku,
            title_score=title_score,
            description_score=description_score,
            feature_score=feature_score,
            attribute_score=attribute_score,
            grounding_score=grounding_score,
            overall_score=overall_score,
            passed=passed,
            review_reasons=list(dict.fromkeys(review_reasons)),
            scoring_formula=QUALITY_SCORING_FORMULA,
            thresholds={
                "min_overall_score": self._min_overall,
                "min_grounding_score": self._min_grounding,
            },
        )

    @staticmethod
    def _score_title(
        context: ProductContext,
        output: LLMProductContentOutput,
        validation_report: ContentValidationReport,
        review_reasons: list[str],
    ) -> Decimal:
        title = output.product_title.strip()
        if not title:
            review_reasons.append("Title is empty.")
            return Decimal("0.00")

        score = 100
        lowered = title.lower()
        words = _WORD_RE.findall(lowered)

        if len(title) < 15 or len(words) < 3:
            score -= 25
            review_reasons.append("Title is too brief to clearly identify the product.")
        elif len(title) > 180:
            score -= 15
            review_reasons.append(
                "Title exceeds recommended marketplace readability length (180 chars)."
            )

        if context.brand and context.brand.lower() not in lowered:
            score -= 10

        # Keyword stuffing heuristic: any non-trivial word repeated > 2 times
        counts = Counter(w for w in words if len(w) > 3)
        if any(cnt > 2 for cnt in counts.values()):
            score -= 25
            review_reasons.append("Possible keyword stuffing detected in title.")

        if title.endswith("...") or any(p in lowered for p in _PLACEHOLDERS):
            score -= 40
            review_reasons.append("Title contains placeholder or truncated text.")

        title_errors = [
            i
            for i in validation_report.issues
            if i.field_name == "product_title" and i.severity == "ERROR"
        ]
        if title_errors:
            score -= 40

        return _clamp_decimal(score)

    @staticmethod
    def _score_description(
        context: ProductContext,
        output: LLMProductContentOutput,
        validation_report: ContentValidationReport,
        review_reasons: list[str],
    ) -> Decimal:
        desc = output.product_description.strip()
        if not desc:
            review_reasons.append("Product description is empty.")
            return Decimal("0.00")

        score = 100
        lowered = desc.lower()
        words = _WORD_RE.findall(lowered)

        if len(words) < 20:
            score -= 25
            review_reasons.append("Product description is overly short (<20 words).")

        if desc[-1] not in ".!?":
            score -= 15
            review_reasons.append(
                "Product description does not end with complete sentence punctuation."
            )

        if "..." in desc or any(p in lowered for p in _PLACEHOLDERS):
            score -= 40
            review_reasons.append("Product description contains placeholder or truncated text.")

        # Check mechanical copy-paste of feature bullets
        if output.key_features:
            exact_hits = sum(1 for f in output.key_features if f.feature.strip().lower() in lowered)
            if exact_hits >= 3:
                score -= 20
                review_reasons.append("Description repeats feature bullets mechanically.")

        if context.material:
            mat_tokens = {t for t in _WORD_RE.findall(context.material.lower()) if len(t) > 2}
            if mat_tokens and not (mat_tokens & set(words)):
                score -= 10

        desc_errors = [
            i
            for i in validation_report.issues
            if i.field_name == "product_description" and i.severity == "ERROR"
        ]
        if desc_errors:
            score -= 40

        return _clamp_decimal(score)

    @staticmethod
    def _score_features(
        output: LLMProductContentOutput,
        validation_report: ContentValidationReport,
        review_reasons: list[str],
    ) -> Decimal:
        features = output.key_features
        if not features:
            review_reasons.append("No key features generated.")
            return Decimal("0.00")

        score = 100
        if len(features) != 5:
            score -= 30
            review_reasons.append(f"Expected exactly 5 key features, got {len(features)}.")

        if validation_report.duplicates_detected:
            score -= 30
            review_reasons.append("Duplicate or near-duplicate key features detected.")

        for idx, item in enumerate(features):
            text = item.feature.strip()
            lowered = text.lower()
            if len(text) < 10:
                score -= 15
            if text.endswith("...") or any(p in lowered for p in _PLACEHOLDERS):
                score -= 25
                review_reasons.append(f"Feature {idx + 1} contains placeholder or truncated text.")

        feat_errors = [
            i
            for i in validation_report.issues
            if i.field_name.startswith("key_features") and i.severity == "ERROR"
        ]
        if feat_errors:
            score -= min(60, 20 * len(feat_errors))

        return _clamp_decimal(score)

    @staticmethod
    def _score_attributes(
        context: ProductContext,
        output: LLMProductContentOutput,
        validation_report: ContentValidationReport,
        review_reasons: list[str],
    ) -> Decimal:
        score = 100
        attrs = output.attributes

        if not validation_report.attributes_consistent:
            score -= 50
            review_reasons.append("Structured attributes inconsistent with verified source data.")

        # Verify populated expected attributes weren't dropped silently
        if context.color and not attrs.color:
            score -= 15
        if context.material and not attrs.material:
            score -= 15
        if (
            context.assembly_required != AssemblyRequired.UNKNOWN
            and attrs.assembly_required is None
        ):
            score -= 15

        return _clamp_decimal(score)

    @staticmethod
    def _score_grounding(
        validation_report: ContentValidationReport,
        review_reasons: list[str],
    ) -> Decimal:
        error_count = sum(1 for i in validation_report.issues if i.severity == "ERROR")
        warning_count = sum(1 for i in validation_report.issues if i.severity == "WARNING")
        score = 100 - (35 * error_count) - (10 * warning_count)

        if not validation_report.grounding_passed:
            for issue in validation_report.issues:
                if issue.severity == "ERROR":
                    review_reasons.append(f"[{issue.code}] {issue.message}")

        return _clamp_decimal(score)
