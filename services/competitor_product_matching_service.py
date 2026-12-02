"""M05 Step 8: Category-weighted product comparability scoring with critical mismatch gates."""

from __future__ import annotations

import logging
import re
from decimal import Decimal

from config import AppSettings
from schemas import (
    ComparabilityClassification,
    CompetitorProduct,
    CompetitorProductMatch,
    CompetitorResearchProfile,
    CompetitorVerificationStatus,
    ConfidenceLevel,
)
from services.gemini_service import TextGenerationServiceProtocol

_CATEGORY_WEIGHT_PROFILES: dict[str, dict[str, Decimal]] = {
    "seating": {
        "product_type_use": Decimal("0.30"),
        "material_construction": Decimal("0.20"),
        "dimensions_physical": Decimal("0.20"),
        "functional_features": Decimal("0.20"),
        "style_appearance": Decimal("0.05"),
        "commercial_other": Decimal("0.05"),
    },
    "storage_furniture": {
        "product_type_use": Decimal("0.30"),
        "material_construction": Decimal("0.15"),
        "dimensions_physical": Decimal("0.25"),
        "functional_features": Decimal("0.15"),
        "style_appearance": Decimal("0.10"),
        "commercial_other": Decimal("0.05"),
    },
    "tables_sets": {
        "product_type_use": Decimal("0.30"),
        "material_construction": Decimal("0.20"),
        "dimensions_physical": Decimal("0.25"),
        "functional_features": Decimal("0.10"),
        "style_appearance": Decimal("0.10"),
        "commercial_other": Decimal("0.05"),
    },
    "default": {
        "product_type_use": Decimal("0.30"),
        "material_construction": Decimal("0.20"),
        "dimensions_physical": Decimal("0.20"),
        "functional_features": Decimal("0.15"),
        "style_appearance": Decimal("0.10"),
        "commercial_other": Decimal("0.05"),
    },
}

_SEATING_TYPES = {"power_recliner", "sofa_chaise", "dining_chair"}
_STORAGE_MEDIA_TYPES = {"dresser_chest", "sideboard_buffet", "tv_stand", "fireplace_tv_stand"}
_TABLE_TYPES = {"coffee_table", "coffee_table_set", "dining_table"}

_COMPATIBLE_TYPE_PAIRS: set[frozenset[str]] = {
    frozenset({"tv_stand", "fireplace_tv_stand"}),
    frozenset({"coffee_table", "coffee_table_set"}),  # still checked for bundle critical gate!
    frozenset({"sideboard_buffet", "tv_stand"}),
}

_ACCESSORY_OR_NON_FURNITURE_TERMS: tuple[str, ...] = (
    "slipcover",
    "sofa cover",
    "chair cover",
    "replacement remote",
    "power adapter",
    "pillow cover",
    "throw pillow",
    "cleaning kit",
    "heater insert only",
)


def _select_weight_profile(product_type: str) -> tuple[str, dict[str, Decimal]]:
    if product_type in _SEATING_TYPES:
        return "seating", _CATEGORY_WEIGHT_PROFILES["seating"]
    if product_type in _STORAGE_MEDIA_TYPES:
        return "storage_furniture", _CATEGORY_WEIGHT_PROFILES["storage_furniture"]
    if product_type in _TABLE_TYPES:
        return "tables_sets", _CATEGORY_WEIGHT_PROFILES["tables_sets"]
    return "default", _CATEGORY_WEIGHT_PROFILES["default"]


def _tokenize_words(text: str | None) -> set[str]:
    if not text:
        return set()
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}


class CompetitorProductMatchingService:
    """Evaluates whether a verified competitor PDP is genuinely comparable to a Benzara SKU."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        text_service: TextGenerationServiceProtocol | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._text_service = text_service
        self._logger = logger or logging.getLogger("benzara.competitor_matching")

    def evaluate_match(
        self,
        *,
        profile: CompetitorResearchProfile,
        candidate_product: CompetitorProduct,
    ) -> CompetitorProductMatch:
        """Compute category-weighted similarity score + strict critical mismatch hard gates."""
        prof_name, weights = _select_weight_profile(profile.product_type)

        matching: list[str] = []
        mismatching: list[str] = []
        critical_mismatches: list[str] = []
        missing_info: list[str] = []
        evidence_refs = list(
            dict.fromkeys(
                [str(candidate_product.canonical_url), *candidate_product.source_references]
            )
        )

        lowered_title = candidate_product.title.lower()
        if any(term in lowered_title for term in _ACCESSORY_OR_NON_FURNITURE_TERMS):
            critical_mismatches.append(
                f"Candidate '{candidate_product.title}' appears to be an accessory/"
                "cover/part rather than full furniture."
            )

        # A. Product identity & intended use (30%)
        ref_type = profile.product_type
        cand_type = candidate_product.product_type
        if cand_type == ref_type:
            type_score = Decimal("100")
            matching.append(f"product_type:{ref_type}")
        elif frozenset({ref_type, cand_type}) in _COMPATIBLE_TYPE_PAIRS:
            type_score = Decimal("70")
            matching.append(f"related_type:{ref_type}~{cand_type}")
        elif cand_type == "unknown":
            # Keyword fallback before declaring mismatch
            ref_words = _tokenize_words(ref_type.replace("_", " "))
            cand_words = _tokenize_words(candidate_product.title)
            overlap = ref_words & cand_words
            if overlap:
                type_score = Decimal("65")
                missing_info.append("candidate_product_type_unstructured")
            else:
                type_score = Decimal("10")
                critical_mismatches.append(f"Candidate type could not be matched to '{ref_type}'.")
        else:
            type_score = Decimal("0")
            critical_mismatches.append(
                f"Critical product-type mismatch: Benzara '{ref_type}' vs competitor '{cand_type}'."
            )

        # Bundle vs single-item critical guard
        if candidate_product.is_bundle_or_set is not None and (
            candidate_product.is_bundle_or_set != profile.is_bundle_or_set
        ):
            critical_mismatches.append(
                f"Bundle/set mismatch: Benzara is_bundle={profile.is_bundle_or_set} "
                f"(components={profile.component_count}) vs competitor "
                f"is_bundle={candidate_product.is_bundle_or_set}."
            )

        # B1. Material & construction (15%-20%)
        ref_mat_tokens = _tokenize_words(profile.material)
        cand_mat_tokens = _tokenize_words(candidate_product.material) | (
            _tokenize_words(candidate_product.title)
            & {"leather", "corduroy", "velvet", "wood", "marble", "metal", "glass", "mdf"}
        )
        if not candidate_product.material and not cand_mat_tokens:
            mat_score = Decimal("45")
            missing_info.append("candidate_material")
        else:
            overlap_mat = ref_mat_tokens & cand_mat_tokens
            union_mat = ref_mat_tokens | cand_mat_tokens
            ratio_mat = (len(overlap_mat) / len(union_mat)) if union_mat else 0.0
            mat_score = Decimal(f"{min(100.0, max(20.0, ratio_mat * 140.0)):.2f}")
            if overlap_mat:
                matching.append(f"materials:{sorted(overlap_mat)}")
            else:
                mismatching.append(
                    f"material_difference:ref='{profile.material}' "
                    f"vs cand='{candidate_product.material}'"
                )

        # B2. Dimensions & physical attributes (20%-25%)
        dim_score = Decimal("50")
        if profile.length_in and candidate_product.length_in:
            lo = min(profile.length_in, candidate_product.length_in)
            hi = max(profile.length_in, candidate_product.length_in)
            rel_diff = (hi - lo) / lo if lo > 0 else 1.0
            if rel_diff <= 0.12:
                dim_score = Decimal("95")
                matching.append(
                    f"length_within_12pct:{profile.length_in}vs{candidate_product.length_in}"
                )
            elif rel_diff <= 0.25:
                dim_score = Decimal("75")
                matching.append(
                    f"length_within_25pct:{profile.length_in}vs{candidate_product.length_in}"
                )
            elif rel_diff <= 0.50:
                dim_score = Decimal("40")
                mismatching.append(
                    f"dimension_variance:{profile.length_in}in vs {candidate_product.length_in}in"
                )
            else:
                dim_score = Decimal("10")
                critical_mismatches.append(
                    f"Major scale mismatch: Benzara {profile.length_in}in vs "
                    f"competitor {candidate_product.length_in}in."
                )
        else:
            missing_info.append("comparable_numeric_dimensions")

        # C. Functional features (10%-20%)
        ref_feats = {f.lower() for f in profile.distinguishing_characteristics}
        cand_corpus = f"{candidate_product.title} {' '.join(candidate_product.features)}".lower()
        if not ref_feats:
            feat_score = Decimal("75")
        else:
            matched_feats = [
                feat
                for feat in sorted(ref_feats)
                if any(tok in cand_corpus for tok in feat.split() if len(tok) > 2)
            ]
            pct = (len(matched_feats) / len(ref_feats)) * 100.0
            feat_score = Decimal(f"{pct:.2f}")
            if matched_feats:
                matching.append(f"features:{matched_feats}")
            missing_feats = sorted(ref_feats - set(matched_feats))
            if missing_feats:
                mismatching.append(f"unmatched_features:{missing_feats[:4]}")

        # D1. Style & appearance / Color (5%-10%)
        ref_col_tokens = _tokenize_words(profile.color)
        cand_col_tokens = _tokenize_words(candidate_product.color) | (
            _tokenize_words(candidate_product.title)
            & {"black", "white", "gray", "brown", "walnut", "espresso", "oak", "gold", "silver"}
        )
        if cand_col_tokens and ref_col_tokens:
            if ref_col_tokens & cand_col_tokens:
                style_score = Decimal("90")
                matching.append(f"color_tone:{sorted(ref_col_tokens & cand_col_tokens)}")
            else:
                style_score = Decimal("45")
                mismatching.append(
                    f"color_variant:{profile.color} vs {candidate_product.color or cand_col_tokens}"
                )
        else:
            style_score = Decimal("60")
            missing_info.append("explicit_color_match")

        # D2. Commercial context (new vs used, retailer tier, self-listing exclusion)
        comm_score = Decimal("90")
        if candidate_product.condition != "new":
            comm_score = Decimal("0")
            critical_mismatches.append(
                f"Non-new product condition '{candidate_product.condition}' "
                "incompatible with new retail comparison."
            )
        elif candidate_product.is_self_brand_listing:
            matching.append("self_brand_official_sku_listing")

        dim_scores = {
            "product_type_use": type_score,
            "material_construction": mat_score,
            "dimensions_physical": dim_score,
            "functional_features": feat_score,
            "style_appearance": style_score,
            "commercial_other": comm_score,
        }
        weighted = sum(weights[k] * dim_scores[k] for k in weights)
        match_score = weighted.quantize(Decimal("0.01"))

        # Classification & hard gates
        verified_ok = candidate_product.verification_status in (
            CompetitorVerificationStatus.VERIFIED,
            CompetitorVerificationStatus.PARTIALLY_VERIFIED,
        )

        if not verified_ok:
            classification = ComparabilityClassification.NOT_COMPARABLE
            eligible = False
            explanation = (
                f"Excluded from primary comparison because source verification status is "
                f"'{candidate_product.verification_status.value}'."
            )
        elif critical_mismatches:
            # Never allow critical mismatch (wrong category, bundle mismatch,
            # used item, >50% size diff) into primary benchmark
            if any(
                "Critical product-type" in m or "Non-new" in m or "accessory" in m
                for m in critical_mismatches
            ):
                classification = ComparabilityClassification.NOT_COMPARABLE
            else:
                classification = ComparabilityClassification.RELATED_PRODUCT
            eligible = False
            explanation = (
                f"Downgraded despite numeric score {match_score} due to critical mismatch: "
                + "; ".join(critical_mismatches)
            )
        elif candidate_product.is_self_brand_listing:
            classification = ComparabilityClassification.DIRECT_COMPARABLE
            # Self-listing is checked for Benzara price derivation, NOT external competitor count.
            eligible = False
            explanation = (
                f"Matched official/self-brand listing (score={match_score}); "
                "excluded from external competitor count."
            )
        elif match_score >= self._settings.competitor_direct_match_min_score and len(matching) >= 2:
            classification = ComparabilityClassification.DIRECT_COMPARABLE
            eligible = True
            explanation = (
                f"Direct comparable ({prof_name} score={match_score}) supported by matching "
                f"{', '.join(matching[:4])}."
            )
        elif match_score >= self._settings.competitor_close_match_min_score:
            classification = ComparabilityClassification.CLOSE_COMPARABLE
            eligible = len(missing_info) <= 2 or type_score >= Decimal("65")
            explanation = (
                f"Close comparable ({prof_name} score={match_score}); verified product type aligns "
                f"with minor differences ({'; '.join(mismatching[:2]) or 'none critical'})."
            )
        elif match_score >= Decimal("40"):
            classification = ComparabilityClassification.RELATED_PRODUCT
            eligible = False
            explanation = (
                f"Related product only (score={match_score}); "
                "excluded from primary price benchmark."
            )
        else:
            classification = ComparabilityClassification.NOT_COMPARABLE
            eligible = False
            explanation = (
                f"Not comparable (score={match_score}); excluded from primary price benchmark."
            )

        conf = self._compute_confidence(
            verified_status=candidate_product.verification_status,
            missing_count=len(missing_info),
            classification=classification,
        )

        return CompetitorProductMatch(
            sku=profile.sku,
            candidate_id=candidate_product.candidate_id,
            canonical_url=candidate_product.canonical_url,
            match_score=match_score,
            classification=classification,
            weights_profile_name=prof_name,
            weights_used=weights,
            dimension_scores=dim_scores,
            critical_mismatches=critical_mismatches,
            matching_attributes=matching,
            mismatching_attributes=mismatching,
            missing_information=missing_info,
            evidence_references=evidence_refs,
            confidence_level=conf,
            explanation=explanation,
            eligible_for_primary_comparison=eligible,
            verification_status=candidate_product.verification_status,
            retrieved_timestamp_utc=candidate_product.retrieved_timestamp_utc,
            warnings=list(missing_info),
            schema_version=self._settings.competitor_schema_version,
        )

    @staticmethod
    def _compute_confidence(
        *,
        verified_status: CompetitorVerificationStatus,
        missing_count: int,
        classification: ComparabilityClassification,
    ) -> ConfidenceLevel:
        if verified_status != CompetitorVerificationStatus.VERIFIED:
            return ConfidenceLevel.LOW
        if classification == ComparabilityClassification.NOT_COMPARABLE:
            return ConfidenceLevel.HIGH
        if missing_count == 0:
            return ConfidenceLevel.HIGH
        if missing_count <= 2:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW
