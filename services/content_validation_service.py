"""Deterministic claim-level evidence grounding and consistency validation service."""

from __future__ import annotations

import re
from collections.abc import Iterable

from schemas import (
    AssemblyRequired,
    ClaimValidationIssue,
    ContentValidationReport,
    LLMProductContentOutput,
    ProductContext,
    ValidationStatus,
)

# Claims that must NEVER appear unless explicitly evidenced in source bullets/attributes.
_RESTRICTED_UNSUPPORTED_CLAIMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("waterproof", ("waterproof",)),
    ("water-resistant", ("water-resistant", "water resistant")),
    ("stain-resistant", ("stain-resistant", "stain resistant")),
    ("scratch-resistant", ("scratch-resistant", "scratch resistant")),
    ("fireproof", ("fireproof", "fire-proof")),
    ("flame-retardant", ("flame-retardant", "flame retardant")),
    ("solid wood", ("solid wood",)),
    ("warranty", ("warranty",)),
    ("lifetime guarantee", ("lifetime guarantee",)),
    ("certified", ("certified", "certification", "ul listed", "etl listed", "fsc", "greenguard")),
    ("hypoallergenic", ("hypoallergenic",)),
    ("non-toxic", ("non-toxic", "nontoxic")),
    ("tool-free assembly", ("tool-free", "no tools required")),
)

_PROMO_SUPERLATIVES: tuple[str, ...] = (
    "world-class",
    "best-in-class",
    "unmatched",
    "unbeatable",
    "elevate your home",
    "must-have",
    "number one",
    "#1",
)

_DIM_SEP_RE = re.compile(r"(?<=\d)[xX](?=\d)")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?=(?:\s|$|[,;.)\"'\-]|(?:lbs?|in|cm|mm|kg|L|W|H)\b))"
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
}
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
        "your",
    }
)


def _tokenize_content(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1}


def _extract_numbers(text: str, *, include_words: bool = False) -> set[str]:
    """Extract normalized numeric strings (e.g. '41.0'->'41', '41L'->'41', '300lbs'->'300')."""
    normalized_text = _DIM_SEP_RE.sub(" x ", text)
    out: set[str] = set()
    for match in _NUMBER_RE.findall(normalized_text):
        val = float(match)
        if val.is_integer():
            out.add(str(int(val)))
        else:
            out.add(f"{val:g}")
    if include_words:
        for tok in _WORD_RE.findall(text.lower()):
            if tok in _NUMBER_WORDS:
                out.add(_NUMBER_WORDS[tok])
    return out


class ContentValidationService:
    """Deterministic claim-level evidence grounding and consistency validator."""

    def validate(
        self,
        *,
        context: ProductContext,
        output: LLMProductContentOutput,
    ) -> ContentValidationReport:
        """Validate generated content strictly against the source ProductContext."""
        issues: list[ClaimValidationIssue] = []
        unsupported_claims: list[str] = []

        # Build canonical source lookup maps
        evidence_text_map = self._build_evidence_map(context)
        full_source_text = " ".join(evidence_text_map.values()).lower()
        allowed_numbers = self._collect_allowed_numbers(context, full_source_text)
        shipping_only_numbers = self._collect_shipping_only_numbers(context, allowed_numbers)

        # 1. SKU consistency
        sku_consistent = output.sku.strip() == context.sku
        if not sku_consistent:
            issues.append(
                ClaimValidationIssue(
                    code="sku_mismatch",
                    severity="ERROR",
                    field_name="sku",
                    message=f"Output SKU '{output.sku}' does not match source '{context.sku}'.",
                    offending_text=output.sku,
                )
            )

        # 2. Attribute consistency
        attributes_consistent = self._check_attributes(
            context=context,
            output=output,
            shipping_only_numbers=shipping_only_numbers,
            issues=issues,
        )

        # 3. Source reference validation & claim-to-evidence alignment
        evidence_references_valid = self._check_evidence_references(
            context=context,
            output=output,
            evidence_text_map=evidence_text_map,
            issues=issues,
            unsupported_claims=unsupported_claims,
        )

        # 4. Duplicate feature detection
        duplicates_detected = self._check_duplicate_features(output=output, issues=issues)

        # 5. Unsupported lexical claim & promotional superlative detection
        self._check_unsupported_lexicon(
            output=output,
            full_source_text=full_source_text,
            context=context,
            issues=issues,
            unsupported_claims=unsupported_claims,
        )

        # 6. Numeric specification consistency
        numeric_specs_consistent = self._check_numeric_consistency(
            output=output,
            allowed_numbers=allowed_numbers,
            shipping_only_numbers=shipping_only_numbers,
            issues=issues,
            unsupported_claims=unsupported_claims,
        )

        # 7. Insufficient evidence check
        if output.insufficient_evidence or len(output.key_features) != 5:
            issues.append(
                ClaimValidationIssue(
                    code="insufficient_or_incomplete_features",
                    severity="WARNING" if output.insufficient_evidence else "ERROR",
                    field_name="key_features",
                    message=(
                        f"Expected 5 supported key features, got {len(output.key_features)} "
                        f"(insufficient_evidence={output.insufficient_evidence})."
                    ),
                )
            )

        has_errors = any(issue.severity == "ERROR" for issue in issues)
        grounding_passed = (
            not has_errors
            and sku_consistent
            and attributes_consistent
            and evidence_references_valid
            and numeric_specs_consistent
            and not unsupported_claims
        )
        validation_status = ValidationStatus.PASSED if grounding_passed else ValidationStatus.FAILED

        return ContentValidationReport(
            sku=context.sku,
            validation_status=validation_status,
            grounding_passed=grounding_passed,
            sku_consistent=sku_consistent,
            attributes_consistent=attributes_consistent,
            evidence_references_valid=evidence_references_valid,
            numeric_specs_consistent=numeric_specs_consistent,
            duplicates_detected=duplicates_detected,
            unsupported_claims=unsupported_claims,
            issues=issues,
        )

    @staticmethod
    def _build_evidence_map(context: ProductContext) -> dict[str, str]:
        mapping: dict[str, str] = {"SKU": context.sku}
        if context.masked_sku:
            mapping["Masked SKU"] = context.masked_sku
        if context.brand:
            mapping["Brand"] = context.brand
        if context.vendor_name:
            mapping["Vendor"] = context.vendor_name
        if context.category:
            mapping["Category"] = context.category
        if context.product_name:
            mapping["Product Name"] = context.product_name
        if context.color:
            mapping["Color"] = context.color
        if context.material:
            mapping["Material Used"] = context.material
        if context.assembly_required != AssemblyRequired.UNKNOWN:
            mapping["Assembly Required"] = f"Assembly Required: {context.assembly_required.value}"
        if context.product_dimensions_text:
            mapping["Product Dimensions"] = context.product_dimensions_text
        if context.seat_dimensions:
            mapping["Seat Dimensions"] = " ".join(
                f"{k} {v}" for k, v in context.seat_dimensions.items()
            )
        if context.explicit_weight_lbs is not None:
            mapping["Product Weight"] = f"{context.explicit_weight_lbs} lbs"
        for k, v in context.additional_specs.items():
            mapping[k] = v
        for bullet in context.bullets:
            mapping[bullet.bullet_id] = bullet.text
        return mapping

    @staticmethod
    def _collect_allowed_numbers(context: ProductContext, full_source_text: str) -> set[str]:
        nums = _extract_numbers(full_source_text, include_words=True)
        for dim in context.product_dimensions:
            for val in (dim.weight_lbs, dim.length_in, dim.width_in, dim.height_in):
                if val is not None:
                    nums.update(_extract_numbers(str(val)))
            if dim.dim_text:
                nums.update(_extract_numbers(dim.dim_text))
        if context.explicit_weight_lbs is not None:
            nums.update(_extract_numbers(str(context.explicit_weight_lbs)))
        if context.weight_capacity_lbs is not None:
            nums.update(_extract_numbers(str(context.weight_capacity_lbs)))
        return nums

    @staticmethod
    def _collect_shipping_only_numbers(
        context: ProductContext, allowed_numbers: set[str]
    ) -> set[str]:
        ship_nums: set[str] = set()
        for carton in context.shipping_cartons_excluded_from_product_dims:
            for val in (carton.weight_lbs, carton.length_in, carton.width_in, carton.height_in):
                if val is not None:
                    ship_nums.update(_extract_numbers(str(val)))
        return ship_nums - allowed_numbers

    @staticmethod
    def _check_attributes(
        *,
        context: ProductContext,
        output: LLMProductContentOutput,
        shipping_only_numbers: set[str],
        issues: list[ClaimValidationIssue],
    ) -> bool:
        ok = True
        attrs = output.attributes

        # Brand check
        if context.brand is None and attrs.brand:
            ok = False
            issues.append(
                ClaimValidationIssue(
                    code="invented_brand",
                    severity="ERROR",
                    field_name="attributes.brand",
                    message="Brand was populated even though source brand is missing.",
                    offending_text=attrs.brand,
                )
            )
        elif context.brand and attrs.brand and attrs.brand.strip().lower() != context.brand.lower():
            ok = False
            issues.append(
                ClaimValidationIssue(
                    code="brand_mismatch",
                    severity="ERROR",
                    field_name="attributes.brand",
                    message=f"Attribute brand '{attrs.brand}' mismatches '{context.brand}'.",
                    offending_text=attrs.brand,
                )
            )

        # Color check
        if context.color is None and attrs.color and attrs.color.strip().lower() != "unknown":
            ok = False
            issues.append(
                ClaimValidationIssue(
                    code="invented_color",
                    severity="ERROR",
                    field_name="attributes.color",
                    message="Color was populated even though source color is missing.",
                    offending_text=attrs.color,
                )
            )

        # Assembly check
        expected_asm: bool | None = None
        if context.assembly_required == AssemblyRequired.YES:
            expected_asm = True
        elif context.assembly_required == AssemblyRequired.NO:
            expected_asm = False

        if expected_asm is not None and attrs.assembly_required is not None:
            if attrs.assembly_required != expected_asm:
                ok = False
                issues.append(
                    ClaimValidationIssue(
                        code="assembly_mismatch",
                        severity="ERROR",
                        field_name="attributes.assembly_required",
                        message=(
                            f"assembly_required={attrs.assembly_required} contradicts "
                            f"source '{context.assembly_required.value}'."
                        ),
                    )
                )
        elif expected_asm is None and attrs.assembly_required is not None:
            ok = False
            issues.append(
                ClaimValidationIssue(
                    code="invented_assembly_flag",
                    severity="ERROR",
                    field_name="attributes.assembly_required",
                    message="assembly_required must remain null when source assembly is Unknown.",
                )
            )

        # Dimensions: forbid missing dimension invention & package dimension confusion
        if not context.product_dimensions and not context.product_dimensions_text:
            if attrs.product_dimensions and attrs.product_dimensions.strip().lower() != "unknown":
                ok = False
                issues.append(
                    ClaimValidationIssue(
                        code="invented_product_dimensions",
                        severity="ERROR",
                        field_name="attributes.product_dimensions",
                        message=(
                            "Product dimensions supplied when source product dimensions "
                            "are missing."
                        ),
                        offending_text=attrs.product_dimensions,
                    )
                )

        if attrs.product_dimensions and shipping_only_numbers:
            attr_nums = _extract_numbers(attrs.product_dimensions)
            leaked = attr_nums & shipping_only_numbers
            if leaked:
                ok = False
                issues.append(
                    ClaimValidationIssue(
                        code="shipping_dimension_confusion",
                        severity="ERROR",
                        field_name="attributes.product_dimensions",
                        message=(
                            f"Shipping carton measurement(s) {sorted(leaked)} leaked into "
                            "attributes.product_dimensions."
                        ),
                        offending_text=attrs.product_dimensions,
                    )
                )

        if context.weight_capacity_lbs is None and attrs.weight_capacity_lbs is not None:
            ok = False
            issues.append(
                ClaimValidationIssue(
                    code="invented_weight_capacity",
                    severity="ERROR",
                    field_name="attributes.weight_capacity_lbs",
                    message="weight_capacity_lbs invented without source capacity specification.",
                    offending_text=str(attrs.weight_capacity_lbs),
                )
            )

        return ok

    @staticmethod
    def _check_evidence_references(
        *,
        context: ProductContext,
        output: LLMProductContentOutput,
        evidence_text_map: dict[str, str],
        issues: list[ClaimValidationIssue],
        unsupported_claims: list[str],
    ) -> bool:
        valid_ids = set(context.available_evidence_ids) | set(evidence_text_map.keys())
        all_ok = True

        for ref in output.source_references:
            if ref not in valid_ids:
                all_ok = False
                issues.append(
                    ClaimValidationIssue(
                        code="invalid_source_reference",
                        severity="ERROR",
                        field_name="source_references",
                        message=f"Unknown source reference '{ref}' not found in ProductContext.",
                        offending_text=ref,
                    )
                )

        for idx, feat in enumerate(output.key_features):
            if not feat.source_evidence:
                all_ok = False
                unsupported_claims.append(feat.feature)
                issues.append(
                    ClaimValidationIssue(
                        code="missing_feature_evidence",
                        severity="ERROR",
                        field_name=f"key_features[{idx}]",
                        message="Key feature has no source_evidence citations.",
                        offending_text=feat.feature,
                    )
                )
                continue

            missing_refs = [ref for ref in feat.source_evidence if ref not in valid_ids]
            if missing_refs:
                all_ok = False
                unsupported_claims.append(feat.feature)
                issues.append(
                    ClaimValidationIssue(
                        code="nonexistent_feature_evidence",
                        severity="ERROR",
                        field_name=f"key_features[{idx}].source_evidence",
                        message=f"Cited invalid source reference(s): {missing_refs}.",
                        offending_text=feat.feature,
                    )
                )
                continue

            # Lexical/numeric grounding check against the SPECIFIC cited evidence IDs
            cited_text = " ".join(evidence_text_map[ref] for ref in feat.source_evidence)
            feat_tokens = _tokenize_content(feat.feature)
            cited_tokens = _tokenize_content(cited_text)
            feat_nums = _extract_numbers(feat.feature)
            cited_nums = _extract_numbers(cited_text, include_words=True)

            # Check numeric consistency with cited evidence directly
            missing_nums_in_cited = feat_nums - cited_nums
            if missing_nums_in_cited:
                all_ok = False
                unsupported_claims.append(feat.feature)
                issues.append(
                    ClaimValidationIssue(
                        code="feature_number_not_in_cited_evidence",
                        severity="ERROR",
                        field_name=f"key_features[{idx}]",
                        message=(
                            f"Feature cites {feat.source_evidence} but numbers "
                            f"{sorted(missing_nums_in_cited)} are absent from cited evidence."
                        ),
                        offending_text=feat.feature,
                    )
                )
            elif feat_tokens and not (feat_tokens & cited_tokens):
                # Zero meaningful lexical overlap between claim and its cited bullet
                all_ok = False
                unsupported_claims.append(feat.feature)
                issues.append(
                    ClaimValidationIssue(
                        code="feature_evidence_mismatch",
                        severity="ERROR",
                        field_name=f"key_features[{idx}]",
                        message=(
                            f"Feature '{feat.feature}' shares no meaningful terms with cited "
                            f"source {feat.source_evidence}."
                        ),
                        offending_text=feat.feature,
                    )
                )

        return all_ok

    @staticmethod
    def _check_duplicate_features(
        *, output: LLMProductContentOutput, issues: list[ClaimValidationIssue]
    ) -> bool:
        duplicates = False
        token_sets: list[tuple[int, str, set[str]]] = []
        for idx, item in enumerate(output.key_features):
            tokens = _tokenize_content(item.feature)
            for prev_idx, prev_text, prev_tokens in token_sets:
                norm_cur = item.feature.strip().lower()
                norm_prev = prev_text.strip().lower()
                if norm_cur == norm_prev:
                    duplicates = True
                    issues.append(
                        ClaimValidationIssue(
                            code="duplicate_feature_text",
                            severity="ERROR",
                            field_name=f"key_features[{idx}]",
                            message=f"Feature {idx + 1} duplicates feature {prev_idx + 1}.",
                            offending_text=item.feature,
                        )
                    )
                    break
                if tokens and prev_tokens:
                    union = len(tokens | prev_tokens)
                    jaccard = len(tokens & prev_tokens) / union if union else 0.0
                    if jaccard >= 0.75:
                        duplicates = True
                        issues.append(
                            ClaimValidationIssue(
                                code="near_duplicate_feature",
                                severity="ERROR",
                                field_name=f"key_features[{idx}]",
                                message=(
                                    f"Feature {idx + 1} overlaps heavily (Jaccard={jaccard:.2f}) "
                                    f"with feature {prev_idx + 1}."
                                ),
                                offending_text=item.feature,
                            )
                        )
                        break
            token_sets.append((idx, item.feature, tokens))
        return duplicates

    @staticmethod
    def _check_unsupported_lexicon(
        *,
        output: LLMProductContentOutput,
        full_source_text: str,
        context: ProductContext,
        issues: list[ClaimValidationIssue],
        unsupported_claims: list[str],
    ) -> None:
        all_texts: list[tuple[str, str]] = [
            ("product_title", output.product_title),
            ("product_description", output.product_description),
            *[(f"key_features[{i}]", f.feature) for i, f in enumerate(output.key_features)],
        ]

        for field_name, text in all_texts:
            lowered = text.lower()
            for label, triggers in _RESTRICTED_UNSUPPORTED_CLAIMS:
                if any(trig in lowered for trig in triggers):
                    # Verify whether any trigger appears explicitly in the source text
                    if not any(trig in full_source_text for trig in triggers):
                        unsupported_claims.append(f"{field_name}: {label}")
                        issues.append(
                            ClaimValidationIssue(
                                code="unsupported_restricted_claim",
                                severity="ERROR",
                                field_name=field_name,
                                message=(
                                    f"Unsupported '{label}' claim detected without vendor evidence."
                                ),
                                offending_text=text,
                            )
                        )

            # Weight limit claim check when source has no weight_capacity_lbs
            if context.weight_capacity_lbs is None and any(
                phrase in lowered
                for phrase in ("weight limit", "weight capacity", "supports up to")
            ):
                if not any(
                    phrase in full_source_text
                    for phrase in ("supports", "weight capacity", "weight limit", "lbs")
                ):
                    unsupported_claims.append(f"{field_name}: weight_capacity")
                    issues.append(
                        ClaimValidationIssue(
                            code="unsupported_weight_capacity_claim",
                            severity="ERROR",
                            field_name=field_name,
                            message="Weight capacity claim appears without source support.",
                            offending_text=text,
                        )
                    )

            for superlative in _PROMO_SUPERLATIVES:
                if superlative in lowered and superlative not in full_source_text:
                    issues.append(
                        ClaimValidationIssue(
                            code="unsupported_superlative",
                            severity="WARNING",
                            field_name=field_name,
                            message=f"Unsupported promotional phrase '{superlative}' detected.",
                            offending_text=text,
                        )
                    )

    @staticmethod
    def _check_numeric_consistency(
        *,
        output: LLMProductContentOutput,
        allowed_numbers: set[str],
        shipping_only_numbers: set[str],
        issues: list[ClaimValidationIssue],
        unsupported_claims: list[str],
    ) -> bool:
        ok = True
        fields_to_scan: Iterable[tuple[str, str]] = [
            ("product_title", output.product_title),
            ("product_description", output.product_description),
            *[(f"key_features[{i}]", f.feature) for i, f in enumerate(output.key_features)],
            ("attributes.product_dimensions", output.attributes.product_dimensions or ""),
            ("attributes.seat_dimensions", output.attributes.seat_dimensions or ""),
            ("attributes.weight", output.attributes.weight or ""),
        ]

        for field_name, text in fields_to_scan:
            if not text:
                continue
            nums = _extract_numbers(text)
            ungrounded = nums - allowed_numbers
            if ungrounded:
                ok = False
                leaked_ship = ungrounded & shipping_only_numbers
                if leaked_ship:
                    msg = f"Shipping carton number(s) {sorted(leaked_ship)} used in '{field_name}'."
                    code = "shipping_number_used_as_product_spec"
                else:
                    msg = (
                        f"Numeric specification(s) {sorted(ungrounded)} in '{field_name}' "
                        "do not appear in source vendor data."
                    )
                    code = "ungrounded_numeric_specification"
                unsupported_claims.append(f"{field_name}: {sorted(ungrounded)}")
                issues.append(
                    ClaimValidationIssue(
                        code=code,
                        severity="ERROR",
                        field_name=field_name,
                        message=msg,
                        offending_text=text,
                    )
                )
        return ok
