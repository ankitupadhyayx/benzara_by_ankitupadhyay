"""M05 Steps 10-13: Deterministic price benchmarking, insights, and data-quality reporting."""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from config import AppSettings
from schemas import (
    ComparabilityClassification,
    CompetitorCandidate,
    CompetitorDataQualityReport,
    CompetitorInsight,
    CompetitorPriceComparison,
    CompetitorPriceObservation,
    CompetitorProduct,
    CompetitorProductMatch,
    CompetitorQualityIssue,
    CompetitorResearchProfile,
    CompetitorSource,
    CompetitorVerificationStatus,
    ConfidenceLevel,
    InsightStatementType,
    LLMInsightsOutput,
    PriceDerivationMethod,
    PriceStatus,
)
from services.currency_conversion_service import CurrencyConversionService
from services.gemini_service import TextGenerationServiceProtocol
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

_FORBIDDEN_SUPERLATIVE_RE = re.compile(
    r"\b(?:best[- ]selling|market\s+leader|highest\s+quality|most\s+popular|"
    r"customers\s+prefer|better\s+durability|#1\s+seller)\b",
    re.IGNORECASE,
)

_PRICE_FORMULA_EXPLANATION = (
    "median_comparable_price = exact median of fresh, verified, DIRECT_COMPARABLE or "
    "CLOSE_COMPARABLE external prices normalized to target currency via Python Decimal; "
    "absolute_price_difference = benzara_verified_price - median_comparable_price; "
    "percentage_price_difference = ((benzara_verified_price - median_comparable_price) / "
    "median_comparable_price) * 100."
)
_SIGN_CONVENTION = (
    "Positive difference (>0) indicates Benzara is priced ABOVE competitor median; "
    "negative difference (<0) indicates Benzara is priced BELOW competitor median."
)


def _decimal_median(sorted_vals: list[Decimal]) -> Decimal:
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return sorted_vals[mid].quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    avg = (sorted_vals[mid - 1] + sorted_vals[mid]) / Decimal("2")
    return avg.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _decimal_mean(vals: list[Decimal]) -> Decimal:
    avg = sum(vals, Decimal("0")) / Decimal(len(vals))
    return avg.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class CompetitorAnalysisService:
    """Computes Decimal market benchmarks, data-quality audits & evidence-backed insights."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        currency_service: CurrencyConversionService,
        text_service: TextGenerationServiceProtocol | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._currency_service = currency_service
        self._text_service = text_service
        self._logger = logger or logging.getLogger("benzara.competitor_analysis")
        ins_path = Path(prompt_dir) / "competitor_analysis_system.txt"
        self._insights_system_prompt = (
            ins_path.read_text(encoding="utf-8")
            if ins_path.is_file()
            else (
                "Generate evidence-grounded competitive positioning insights separated into "
                "OBSERVED_FACT, INFERENCE, and RECOMMENDATION. Cite exact source references."
            )
        )

    def normalize_observations(
        self,
        observations: list[CompetitorPriceObservation],
        *,
        dry_run: bool = False,
    ) -> list[CompetitorPriceObservation]:
        """Convert verified observation prices to target currency using Decimal."""
        normalized_list: list[CompetitorPriceObservation] = []
        target_cur = self._settings.competitor_target_currency

        for obs in observations:
            if obs.numeric_price is None or not obs.currency:
                normalized_list.append(obs)
                continue

            conv = self._currency_service.convert(
                amount=obs.numeric_price,
                original_currency=obs.currency,
                target_currency=target_cur,
                dry_run=dry_run,
            )
            norm_price = conv.normalized_amount
            eligible = obs.eligible_for_primary_comparison and (norm_price is not None)
            excl_reason = obs.exclusion_reason
            warnings = list(obs.warnings)
            if obs.eligible_for_primary_comparison and norm_price is None:
                excl_reason = (
                    conv.error or f"Missing verified FX rate for {obs.currency}->{target_cur}."
                )
                warnings.append(excl_reason)

            normalized_list.append(
                obs.model_copy(
                    update={
                        "currency_normalization": conv,
                        "normalized_price_usd": norm_price,
                        "eligible_for_primary_comparison": eligible,
                        "exclusion_reason": excl_reason,
                        "warnings": warnings,
                    }
                )
            )
        return normalized_list

    def compute_price_comparison(
        self,
        *,
        profile: CompetitorResearchProfile,
        candidates: list[CompetitorCandidate],
        sources: list[CompetitorSource],
        matches: list[CompetitorProductMatch],
        observations: list[CompetitorPriceObservation],
        products: list[CompetitorProduct],
        verified_benzara_price: Decimal | None = None,
        verified_benzara_url: str | None = None,
    ) -> CompetitorPriceComparison:
        """Compute market price summary from verified, comparable, fresh prices."""
        now = datetime.now(UTC)
        target_cur = self._settings.competitor_target_currency
        prod_map = {p.candidate_id: p for p in products}
        match_map = {m.candidate_id: m for m in matches}

        verified_ext_sources = sum(
            1
            for s in sources
            if s.verification_status
            in (
                CompetitorVerificationStatus.VERIFIED,
                CompetitorVerificationStatus.PARTIALLY_VERIFIED,
            )
            and not (
                prod_map.get(s.candidate_id) and prod_map[s.candidate_id].is_self_brand_listing
            )
        )

        direct_cnt = sum(
            1
            for m in matches
            if m.classification == ComparabilityClassification.DIRECT_COMPARABLE
            and not (
                prod_map.get(m.candidate_id) and prod_map[m.candidate_id].is_self_brand_listing
            )
        )
        close_cnt = sum(
            1
            for m in matches
            if m.classification == ComparabilityClassification.CLOSE_COMPARABLE
            and not (
                prod_map.get(m.candidate_id) and prod_map[m.candidate_id].is_self_brand_listing
            )
        )

        # Look for an independently verified fresh self-brand listing if caller didn't supply one
        self_obs = next(
            (
                o
                for o in observations
                if (prod_map.get(o.candidate_id) and prod_map[o.candidate_id].is_self_brand_listing)
                and o.normalized_price_usd is not None
                and o.freshness_status == "fresh"
                and o.price_status
                in (
                    PriceStatus.VERIFIED_CURRENT,
                    PriceStatus.VERIFIED_SALE_PRICE,
                    PriceStatus.VERIFIED_LIST_PRICE,
                )
            ),
            None,
        )

        benzara_price = verified_benzara_price or (
            self_obs.normalized_price_usd if self_obs else None
        )
        benzara_url = verified_benzara_url or (str(self_obs.canonical_url) if self_obs else None)

        eligible_obs = [
            o
            for o in observations
            if o.eligible_for_primary_comparison
            and o.normalized_price_usd is not None
            and not (
                prod_map.get(o.candidate_id) and prod_map[o.candidate_id].is_self_brand_listing
            )
            and (
                match_map.get(o.candidate_id) is None
                or match_map[o.candidate_id].classification
                in (
                    ComparabilityClassification.DIRECT_COMPARABLE,
                    ComparabilityClassification.CLOSE_COMPARABLE,
                )
            )
        ]

        excluded_cnt = sum(
            1
            for o in observations
            if o not in eligible_obs
            and not (
                prod_map.get(o.candidate_id) and prod_map[o.candidate_id].is_self_brand_listing
            )
        )

        eligible_prices = sorted(
            o.normalized_price_usd for o in eligible_obs if o.normalized_price_usd is not None
        )
        sample_n = len(eligible_prices)

        min_p = eligible_prices[0] if sample_n >= 1 else None
        max_p = eligible_prices[-1] if sample_n >= 1 else None
        med_p = _decimal_median(eligible_prices) if sample_n >= 1 else None
        mean_p = _decimal_mean(eligible_prices) if sample_n >= 1 else None
        spread = (
            (max_p - min_p).quantize(Decimal("0.01"))
            if (min_p is not None and max_p is not None)
            else None
        )

        if benzara_price is not None:
            derivation_method = PriceDerivationMethod.EXTERNAL_BRAND_LISTING_VERIFIED
            derivation_notes = (
                f"Independently verified public Benzara SKU retail observation from {benzara_url}."
            )
            benzara_status = PriceStatus.VERIFIED_CURRENT
        else:
            derivation_method = PriceDerivationMethod.UNAVAILABLE
            derivation_notes = (
                "Benzara product selling price is unavailable: vendor data has no price column, "
                "sales data shares 0 SKUs with partner invoice values only, and shipping carrier "
                "benchmarks are never substituted as Benzara selling prices."
            )
            benzara_status = PriceStatus.PRICE_UNAVAILABLE

        abs_diff: Decimal | None = None
        pct_diff: Decimal | None = None
        rel_pos: str | None = None
        sufficient = sample_n >= 2

        if benzara_price is not None and med_p is not None and med_p > Decimal("0"):
            abs_diff = (benzara_price - med_p).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            pct_diff = ((abs_diff / med_p) * Decimal("100")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            if pct_diff > Decimal("2.00"):
                rel_pos = "above_market_median"
            elif pct_diff < Decimal("-2.00"):
                rel_pos = "below_market_median"
            else:
                rel_pos = "at_market_median"

        if sample_n >= 4:
            sample_conf = ConfidenceLevel.HIGH
        elif sample_n >= 2:
            sample_conf = ConfidenceLevel.MEDIUM
        elif sample_n == 1:
            sample_conf = ConfidenceLevel.LOW
        else:
            sample_conf = ConfidenceLevel.INSUFFICIENT

        tax_ship_flags: list[str] = []
        if any(o.shipping_charge is not None for o in eligible_obs) and any(
            o.shipping_charge is None for o in eligible_obs
        ):
            tax_ship_flags.append(
                "Mixed shipping disclosure across comparable offers; primary comparison uses "
                "item selling price excluding unverified shipping."
            )
        if any(o.tax_included is None for o in eligible_obs):
            tax_ship_flags.append(
                "Tax inclusion varies or is unstated on retail pages "
                "(assumed pre-tax base price unless stated)."
            )

        warnings: list[str] = []
        if not sufficient:
            warnings.append(
                f"Insufficient comparable verified sample (n={sample_n} < 2); benchmark "
                "statistics withheld or marked low-confidence."
            )
        if verified_ext_sources == 0 and len(candidates) > 0:
            warnings.append("Discovered candidates failed verification or remained inaccessible.")

        src_refs = list(dict.fromkeys(str(o.canonical_url) for o in eligible_obs))
        if benzara_url:
            src_refs.append(benzara_url)

        ver_status = (
            CompetitorVerificationStatus.VERIFIED
            if sufficient
            else (
                CompetitorVerificationStatus.PARTIALLY_VERIFIED
                if sample_n == 1 or verified_ext_sources > 0
                else CompetitorVerificationStatus.UNVERIFIED
            )
        )

        return CompetitorPriceComparison(
            sku=profile.sku,
            target_currency=target_cur,
            discovered_competitors_count=sum(1 for c in candidates if not c.is_self_brand_listing),
            verified_competitors_count=verified_ext_sources,
            direct_comparable_count=direct_cnt,
            close_comparable_count=close_cnt,
            comparable_verified_prices_count=sample_n,
            excluded_records_count=excluded_cnt,
            min_comparable_price=min_p,
            max_comparable_price=max_p,
            median_comparable_price=med_p,
            mean_comparable_price=mean_p,
            price_spread=spread,
            benzara_verified_price=benzara_price,
            benzara_price_source_url=benzara_url,  # type: ignore[arg-type]
            benzara_price_status=benzara_status,
            price_derivation_method=derivation_method,
            price_derivation_notes=derivation_notes,
            absolute_price_difference=abs_diff,
            percentage_price_difference=pct_diff,
            relative_price_position=rel_pos,
            formula_explanation=_PRICE_FORMULA_EXPLANATION,
            sign_convention=_SIGN_CONVENTION,
            sample_confidence=sample_conf,
            sufficient_sample_for_benchmark=sufficient,
            tax_or_shipping_flags=tax_ship_flags,
            source_references=src_refs or ["none"],
            retrieved_timestamp_utc=now,
            verification_status=ver_status,
            warnings=warnings,
            schema_version=self._settings.competitor_schema_version,
        )

    def synthesize_insights(
        self,
        *,
        profile: CompetitorResearchProfile,
        comparison: CompetitorPriceComparison,
        matches: list[CompetitorProductMatch],
        observations: list[CompetitorPriceObservation],
        products: list[CompetitorProduct],
        dry_run: bool = False,
    ) -> tuple[list[CompetitorInsight], dict[str, int], Decimal | None]:
        """Generate grounded, non-speculative insights clearly separating facts/inferences/recs."""
        now = datetime.now(UTC)
        insights: list[CompetitorInsight] = []
        n = comparison.comparable_verified_prices_count
        sample_refs = comparison.source_references[:4] or [f"vendor:{profile.sku}"]

        # 1. Pricing observation fact (honest for both rich & sparse samples)
        if (
            comparison.sufficient_sample_for_benchmark
            and comparison.median_comparable_price is not None
        ):
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_1",
                    statement_type=InsightStatementType.OBSERVED_FACT,
                    category="market_price_benchmark",
                    title="Verified Comparable Market Pricing Range",
                    statement=(
                        f"Across {n} verified comparable competitor listings, normalized "
                        f"market selling prices span {comparison.min_comparable_price}–"
                        f"{comparison.max_comparable_price} {comparison.target_currency} "
                        f"with median {comparison.median_comparable_price} "
                        f"and mean {comparison.mean_comparable_price}."
                    ),
                    source_references=sample_refs,
                    retrieved_timestamp_utc=now,
                    verification_status=comparison.verification_status,
                    confidence=comparison.sample_confidence,
                    sample_size=n,
                    schema_version=self._settings.competitor_schema_version,
                )
            )
        else:
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_1",
                    statement_type=InsightStatementType.OBSERVED_FACT,
                    category="research_gap",
                    title="Insufficient Verified Comparable Pricing Sample",
                    statement=(
                        f"Only {n} fresh verified comparable competitor price(s) were available "
                        f"for {profile.product_type}; market benchmark percentiles cannot be "
                        "reliably established."
                    ),
                    source_references=sample_refs,
                    retrieved_timestamp_utc=now,
                    verification_status=comparison.verification_status,
                    confidence=ConfidenceLevel.LOW if n == 1 else ConfidenceLevel.INSUFFICIENT,
                    sample_size=n,
                    warnings=["Market conclusions withheld due to sample size < 2."],
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        # 2. Benzara reference price transparency fact
        if comparison.benzara_verified_price is None:
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_2",
                    statement_type=InsightStatementType.OBSERVED_FACT,
                    category="reference_price_provenance",
                    title="Benzara Retail Selling Price Unavailable",
                    statement=(
                        "No verified Benzara selling price exists in the vendor sheet or live "
                        f"brand listings for {profile.sku}; absolute and percentage price gaps "
                        "are left null rather than inferred from partner shipping invoices."
                    ),
                    source_references=[f"vendor:{profile.sku}", "rules:phase6_price_provenance"],
                    retrieved_timestamp_utc=now,
                    verification_status=CompetitorVerificationStatus.VERIFIED,
                    confidence=ConfidenceLevel.HIGH,
                    sample_size=n,
                    schema_version=self._settings.competitor_schema_version,
                )
            )
        elif comparison.absolute_price_difference is not None:
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_2",
                    statement_type=InsightStatementType.OBSERVED_FACT,
                    category="price_positioning",
                    title="Verified Benzara vs. Market Median Price Position",
                    statement=(
                        f"Verified Benzara retail price ({comparison.benzara_verified_price} "
                        f"{comparison.target_currency}) sits "
                        f"{comparison.relative_price_position} at "
                        f"{comparison.absolute_price_difference} "
                        f"({comparison.percentage_price_difference}%) relative to comparable "
                        f"competitor median ({comparison.median_comparable_price}, n={n})."
                    ),
                    source_references=sample_refs,
                    retrieved_timestamp_utc=now,
                    verification_status=CompetitorVerificationStatus.VERIFIED,
                    confidence=comparison.sample_confidence,
                    sample_size=n,
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        # 3. Attribute / differentiation comparison across matched products
        eligible_matches = [m for m in matches if m.eligible_for_primary_comparison]
        if eligible_matches:
            all_missing = sorted({miss for m in eligible_matches for miss in m.missing_information})
            all_matching = sorted(
                {attr for m in eligible_matches for attr in m.matching_attributes}
            )
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_3",
                    statement_type=InsightStatementType.INFERENCE,
                    category="comparability_and_gaps",
                    title="Observed Spec Alignment and Competitor Listing Gaps",
                    statement=(
                        "Matched peers align on "
                        f"{', '.join(all_matching[:4]) or 'core furniture type'}; "
                        "recurring specification omissions in peer listings include "
                        f"{', '.join(all_missing[:3]) or 'none identified'}."
                    ),
                    source_references=[str(m.canonical_url) for m in eligible_matches[:3]],
                    retrieved_timestamp_utc=now,
                    verification_status=CompetitorVerificationStatus.VERIFIED,
                    confidence=comparison.sample_confidence,
                    sample_size=len(eligible_matches),
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        # 4. Recommendation ONLY when n >= 2
        if (
            comparison.sufficient_sample_for_benchmark
            and comparison.median_comparable_price is not None
        ):
            insights.append(
                CompetitorInsight(
                    sku=profile.sku,
                    insight_id=f"INS_{profile.sku}_4",
                    statement_type=InsightStatementType.RECOMMENDATION,
                    category="merchandising_action",
                    title=(
                        "Verify Variant-Level Pricing and Confirm Benzara MSRP "
                        "Before Margin Setting"
                    ),
                    statement=(
                        "Benchmark future retail promotions around the verified market median "
                        f"({comparison.median_comparable_price} {comparison.target_currency}, "
                        f"n={n}) once internal Benzara MSRP and target margin thresholds "
                        "are confirmed."
                    ),
                    source_references=sample_refs,
                    retrieved_timestamp_utc=now,
                    verification_status=comparison.verification_status,
                    confidence=comparison.sample_confidence,
                    sample_size=n,
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        tokens = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cost: Decimal | None = None

        can_llm = (
            not dry_run
            and self._settings.competitor_enable_llm_insights
            and self._text_service is not None
            and len(eligible_matches) >= 1
        )
        if can_llm and self._text_service is not None:
            try:
                allowed_refs = {
                    *sample_refs,
                    *(str(m.canonical_url) for m in eligible_matches),
                    *(str(o.canonical_url) for o in observations),
                    f"vendor:{profile.sku}",
                }
                prompt = (
                    "Synthesize 1–2 concise grounded competitive insights for "
                    f"SKU '{profile.sku}'.\n"
                    f"ALLOWED EVIDENCE REFERENCES: {sorted(allowed_refs)}\n\n"
                    f"PROFILE:\n{profile.model_dump_json(indent=2)}\n\n"
                    f"COMPARISON STATS:\n{comparison.model_dump_json(indent=2)}\n\n"
                    f"MATCHED PEERS:\n{[m.model_dump(mode='json') for m in eligible_matches]}"
                )
                res = self._text_service.generate_structured(
                    sku=profile.sku,
                    system_instruction=self._insights_system_prompt,
                    prompt=prompt,
                    response_schema=LLMInsightsOutput,
                    temperature=0.1,
                )
                tokens["prompt_tokens"] = res.prompt_tokens
                tokens["output_tokens"] = res.output_tokens
                tokens["total_tokens"] = res.total_tokens
                cost = res.estimated_cost_usd

                for idx, draft in enumerate(res.parsed.insights[:2], start=len(insights) + 1):
                    if _FORBIDDEN_SUPERLATIVE_RE.search(draft.statement):
                        continue
                    if (
                        draft.statement_type == InsightStatementType.RECOMMENDATION
                        and not comparison.sufficient_sample_for_benchmark
                    ):
                        continue
                    grounded_refs = [r for r in draft.evidence_references if r in allowed_refs]
                    if not grounded_refs:
                        continue
                    insights.append(
                        CompetitorInsight(
                            sku=profile.sku,
                            insight_id=f"INS_{profile.sku}_{idx}",
                            statement_type=draft.statement_type,
                            category=draft.category,
                            title=draft.title,
                            statement=draft.statement,
                            source_references=grounded_refs,
                            retrieved_timestamp_utc=now,
                            verification_status=comparison.verification_status,
                            confidence=comparison.sample_confidence,
                            sample_size=n,
                            schema_version=self._settings.competitor_schema_version,
                        )
                    )
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                self._logger.warning("LLM insight synthesis failed for '%s': %s", profile.sku, exc)

        return insights, tokens, cost

    def build_data_quality_report(
        self,
        *,
        sku: str,
        candidates: list[CompetitorCandidate],
        sources: list[CompetitorSource],
        matches: list[CompetitorProductMatch],
        observations: list[CompetitorPriceObservation],
        duplicate_count: int,
    ) -> CompetitorDataQualityReport:
        """Retain and audit every ambiguous, stale, inaccessible, or non-comparable record."""
        issues: list[CompetitorQualityIssue] = []
        inacc = unv = ambig = stale = cur_mis = var_amb = non_comp = missing_url = 0

        for src in sources:
            if src.verification_status == CompetitorVerificationStatus.INACCESSIBLE:
                inacc += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="inaccessible_source",
                        candidate_id=src.candidate_id,
                        source_url=str(src.source_url),
                        reason=src.verification_notes,
                        retained_status=src.verification_status.value,
                    )
                )
            elif src.verification_status in (
                CompetitorVerificationStatus.UNVERIFIED,
                CompetitorVerificationStatus.REJECTED,
            ):
                unv += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="unverified_or_rejected_source",
                        candidate_id=src.candidate_id,
                        source_url=str(src.source_url),
                        reason=src.verification_notes,
                        retained_status=src.verification_status.value,
                    )
                )

        for m in matches:
            if m.classification in (
                ComparabilityClassification.NOT_COMPARABLE,
                ComparabilityClassification.RELATED_PRODUCT,
            ):
                non_comp += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="non_comparable_product",
                        candidate_id=m.candidate_id,
                        source_url=str(m.canonical_url),
                        reason=m.explanation,
                        retained_status=m.classification.value,
                    )
                )

        for o in observations:
            if o.price_status == PriceStatus.PRICE_AMBIGUOUS:
                ambig += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="ambiguous_price",
                        candidate_id=o.candidate_id,
                        source_url=str(o.canonical_url),
                        reason=o.exclusion_reason or "Ambiguous price signal",
                        retained_status=o.price_status.value,
                    )
                )
            elif o.price_status == PriceStatus.VARIANT_DEPENDENT:
                var_amb += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="variant_ambiguity",
                        candidate_id=o.candidate_id,
                        source_url=str(o.canonical_url),
                        reason=o.exclusion_reason or "Multi-variant price range",
                        retained_status=o.price_status.value,
                    )
                )
            if o.price_status == PriceStatus.PRICE_OUTDATED or o.freshness_status == "stale":
                stale += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="stale_price",
                        candidate_id=o.candidate_id,
                        source_url=str(o.canonical_url),
                        reason="Price observation exceeded configured freshness TTL.",
                        retained_status=PriceStatus.PRICE_OUTDATED.value,
                    )
                )
            if (
                o.currency_normalization is not None
                and o.currency_normalization.status == "failed_missing_rate"
            ):
                cur_mis += 1
                issues.append(
                    CompetitorQualityIssue(
                        sku=sku,
                        issue_type="currency_mismatch",
                        candidate_id=o.candidate_id,
                        source_url=str(o.canonical_url),
                        reason=o.currency_normalization.error or "Currency conversion unavailable",
                        retained_status="EXCLUDED_FX_UNAVAILABLE",
                    )
                )

        return CompetitorDataQualityReport(
            sku=sku,
            missing_urls_count=missing_url,
            inaccessible_sources_count=inacc,
            unverified_products_count=unv,
            ambiguous_prices_count=ambig,
            stale_prices_count=stale,
            currency_mismatches_count=cur_mis,
            variant_ambiguity_count=var_amb,
            non_comparable_products_count=non_comp,
            duplicate_candidates_count=duplicate_count,
            conflicting_source_info_count=0,
            issues=issues,
            retrieved_timestamp_utc=datetime.now(UTC),
            schema_version=self._settings.competitor_schema_version,
        )
