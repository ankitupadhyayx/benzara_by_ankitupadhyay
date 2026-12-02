"""M05 Competitor Research Agent orchestrating discovery, verification, pricing & insights."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config import AppSettings
from schemas import (
    CompetitorCandidate,
    CompetitorListing,
    CompetitorPriceObservation,
    CompetitorProduct,
    CompetitorProductMatch,
    CompetitorResearchReport,
    CompetitorResult,
    CompetitorSearchQuery,
    CompetitorSource,
    CompetitorStatus,
    CompetitorVerificationStatus,
    PriceStatus,
    ProductContent,
    VendorProduct,
)
from services.competitor_analysis_service import CompetitorAnalysisService
from services.competitor_price_service import CompetitorPriceService
from services.competitor_product_matching_service import CompetitorProductMatchingService
from services.competitor_search_service import CompetitorSearchService
from services.competitor_source_service import CompetitorSourceService
from services.competitor_verification_service import (
    CompetitorVerificationService,
    VerifiedPageBundle,
)
from utils.file_io import atomic_write_json
from utils.url_safety import safe_resolve_child, sanitize_sku_for_path


class CompetitorResearchAgent:
    """Executes source-grounded competitor research & pricing intelligence per SKU."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        search_service: CompetitorSearchService,
        source_service: CompetitorSourceService,
        verification_service: CompetitorVerificationService,
        matching_service: CompetitorProductMatchingService,
        price_service: CompetitorPriceService,
        analysis_service: CompetitorAnalysisService,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._search = search_service
        self._source = source_service
        self._verify = verification_service
        self._match = matching_service
        self._price = price_service
        self._analysis = analysis_service
        self._logger = logger or logging.getLogger("benzara.competitor_agent")
        self._cache_lock = threading.Lock()

    def research_product(
        self,
        vendor: VendorProduct,
        *,
        product_content: ProductContent | None = None,
        max_candidates: int | None = None,
        force_refresh: bool = False,
        dry_run: bool = False,
        verified_benzara_price: Decimal | None = None,
        verified_benzara_url: str | None = None,
    ) -> CompetitorResearchReport:
        """Execute full grounded competitor research workflow for one Benzara SKU."""
        started = time.perf_counter()
        sanitized_sku = sanitize_sku_for_path(vendor.sku)
        eff_max_cands = max_candidates or self._settings.competitor_max_candidates_per_sku
        sku_out_dir = safe_resolve_child(self._settings.competitor_output_root, sanitized_sku)
        sku_out_dir.mkdir(parents=True, exist_ok=True)

        cache_hits = 0
        cache_misses = 0
        retries = 0
        prompt_tok = 0
        out_tok = 0
        total_tok = 0
        cost_acc = Decimal("0")
        has_cost = False
        warnings: list[str] = []
        errors: list[str] = []

        # Stage A & B: Research profile + grounded queries (always runs even in dry-run)
        profile = self._search.build_research_profile(vendor, product_content=product_content)
        queries, q_tok, q_cost = self._search.generate_search_queries(profile, dry_run=dry_run)
        prompt_tok += q_tok["prompt_tokens"]
        out_tok += q_tok["output_tokens"]
        total_tok += q_tok["total_tokens"]
        if q_cost is not None:
            cost_acc += q_cost
            has_cost = True

        # Stage C: Discovery + Deduplication (with search cache)
        candidates: list[CompetitorCandidate] = []
        dup_count = 0
        if not dry_run:
            search_cache_hit, cached_cands, cached_dups = self._try_load_search_cache(
                sku=vendor.sku,
                sanitized_sku=sanitized_sku,
                queries=queries,
                max_candidates=eff_max_cands,
                force_refresh=force_refresh,
            )
            if search_cache_hit and cached_cands is not None:
                candidates = cached_cands
                dup_count = cached_dups
                cache_hits += 1
            else:
                cache_misses += 1
                candidates, disc_tel = self._search.discover_candidates(
                    profile=profile,
                    queries=queries,
                    max_candidates=eff_max_cands,
                    dry_run=dry_run,
                )
                dup_count = int(disc_tel.get("duplicate_candidates_count", 0))
                prompt_tok += int(disc_tel.get("prompt_tokens", 0))
                out_tok += int(disc_tel.get("output_tokens", 0))
                total_tok += int(disc_tel.get("total_tokens", 0))
                retries += int(disc_tel.get("retries", 0))
                warnings.extend(disc_tel.get("warnings", []))
                if disc_tel.get("estimated_cost_usd") is not None:
                    cost_acc += Decimal(str(disc_tel["estimated_cost_usd"]))
                    has_cost = True
                if candidates:
                    self._save_search_cache(
                        sku=vendor.sku,
                        sanitized_sku=sanitized_sku,
                        queries=queries,
                        max_candidates=eff_max_cands,
                        candidates=candidates,
                        dup_count=dup_count,
                    )

        # Stage D & E: Page Verification, Product Matching & Price Extraction
        sources: list[CompetitorSource] = []
        products: list[CompetitorProduct] = []
        matches: list[CompetitorProductMatch] = []
        raw_observations: list[CompetitorPriceObservation] = []

        verify_limit = self._settings.competitor_max_pages_to_verify_per_sku
        for idx, cand in enumerate(candidates):
            if cand.is_rejected_non_pdp or idx >= verify_limit:
                fetched = None
                bundle = self._verify.verify_from_page(candidate=cand, fetched=fetched)
                sources.append(bundle.source)
                raw_observations.append(
                    self._price.extract_price_observation(
                        source=bundle.source,
                        product=None,
                        match=None,
                        raw_price_signals={},
                    )
                )
                continue

            bundle, page_cache_hit = self._fetch_and_verify_with_cache(
                candidate=cand,
                force_refresh=force_refresh,
            )
            if page_cache_hit:
                cache_hits += 1
            else:
                cache_misses += 1

            sources.append(bundle.source)
            match_obj: CompetitorProductMatch | None = None
            if bundle.product is not None:
                products.append(bundle.product)
                match_obj = self._match.evaluate_match(
                    profile=profile,
                    candidate_product=bundle.product,
                )
                matches.append(match_obj)

            obs = self._price.extract_price_observation(
                source=bundle.source,
                product=bundle.product,
                match=match_obj,
                raw_price_signals=bundle.raw_price_signals,
            )
            raw_observations.append(obs)

        # Stage F: Currency Normalization, Price Comparison, Insights & Quality Report
        normalized_obs = self._analysis.normalize_observations(raw_observations, dry_run=dry_run)
        price_obs_path = safe_resolve_child(sku_out_dir, "price_observations.json")
        historical_and_current = self._merge_historical_observations(
            history_path=price_obs_path,
            new_observations=normalized_obs,
        )

        # Update candidates with actual verification status after page verification
        source_by_cand = {s.candidate_id: s for s in sources}
        updated_candidates = [
            cand.model_copy(
                update={
                    "canonical_url": source_by_cand[cand.candidate_id].canonical_url
                    or cand.canonical_url,
                    "verification_status": source_by_cand[cand.candidate_id].verification_status,
                    "confidence": source_by_cand[cand.candidate_id].confidence,
                }
            )
            if cand.candidate_id in source_by_cand
            else cand
            for cand in candidates
        ]

        comparison = self._analysis.compute_price_comparison(
            profile=profile,
            candidates=updated_candidates,
            sources=sources,
            matches=matches,
            observations=normalized_obs,
            products=products,
            verified_benzara_price=verified_benzara_price,
            verified_benzara_url=verified_benzara_url,
        )

        insights, ins_tok, ins_cost = self._analysis.synthesize_insights(
            profile=profile,
            comparison=comparison,
            matches=matches,
            observations=normalized_obs,
            products=products,
            dry_run=dry_run,
        )
        prompt_tok += ins_tok["prompt_tokens"]
        out_tok += ins_tok["output_tokens"]
        total_tok += ins_tok["total_tokens"]
        if ins_cost is not None:
            cost_acc += ins_cost
            has_cost = True

        data_quality = self._analysis.build_data_quality_report(
            sku=vendor.sku,
            candidates=updated_candidates,
            sources=sources,
            matches=matches,
            observations=historical_and_current,
            duplicate_count=dup_count,
        )

        sku_status, status_reason = self._resolve_sku_status(
            dry_run=dry_run,
            candidates=updated_candidates,
            sources=sources,
            comparison=comparison,
            warnings=warnings,
        )
        if status_reason and sku_status in (CompetitorStatus.FAILED, CompetitorStatus.SKIPPED):
            errors.append(
                status_reason
            ) if sku_status == CompetitorStatus.FAILED else warnings.append(status_reason)

        manifest = [
            {
                "candidate_id": s.candidate_id,
                "source_url": str(s.source_url),
                "canonical_url": str(s.canonical_url) if s.canonical_url else None,
                "website_domain": s.website_domain,
                "retailer_name": s.retailer_name,
                "verification_status": s.verification_status.value,
                "access_status": s.access_status,
                "retrieved_timestamp_utc": s.page_retrieval_timestamp_utc.isoformat(),
                "identity_evidence": s.product_identity_evidence,
                "price_evidence": s.price_evidence,
            }
            for s in sources
        ]

        legacy_res = self._build_legacy_result(
            sku=vendor.sku,
            queries=queries,
            comparison=comparison,
            observations=normalized_obs,
            products=products,
            matches=matches,
            insights=insights,
            sku_status=sku_status,
            status_reason=status_reason,
        )

        duration_ms = int((time.perf_counter() - started) * 1000)

        # Persist all 8 authoritative per-SKU JSON deliverables atomically
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "research_profile.json"),
            profile.model_dump(mode="json"),
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "search_queries.json"),
            [q.model_dump(mode="json") for q in queries],
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "discovered_candidates.json"),
            [c.model_dump(mode="json") for c in updated_candidates],
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "verified_competitors.json"),
            {
                "sku": vendor.sku,
                "sources": [s.model_dump(mode="json") for s in sources],
                "competitor_products": [p.model_dump(mode="json") for p in products],
                "product_matches": [m.model_dump(mode="json") for m in matches],
            },
        )
        atomic_write_json(
            price_obs_path,
            [o.model_dump(mode="json") for o in historical_and_current],
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "price_comparison.json"),
            comparison.model_dump(mode="json"),
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "competitive_insights.json"),
            [i.model_dump(mode="json") for i in insights],
        )
        atomic_write_json(
            safe_resolve_child(sku_out_dir, "source_manifest.json"),
            manifest,
        )

        return CompetitorResearchReport(
            sku=vendor.sku,
            research_profile=profile,
            search_queries=queries,
            discovered_candidates=updated_candidates,
            sources=sources,
            competitor_products=products,
            product_matches=matches,
            price_observations=normalized_obs,
            price_comparison=comparison,
            competitive_insights=insights,
            data_quality=data_quality,
            source_manifest=manifest,
            status=sku_status,
            legacy_competitor_result=legacy_res,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            retries=retries,
            usage_metadata={
                "prompt_tokens": prompt_tok,
                "output_tokens": out_tok,
                "total_tokens": total_tok,
            },
            estimated_cost_usd=cost_acc.quantize(Decimal("0.000001")) if has_cost else None,
            duration_ms=duration_ms,
            retrieved_timestamp_utc=datetime.now(UTC),
            verification_status=comparison.verification_status,
            confidence=comparison.sample_confidence,
            warnings=list(dict.fromkeys([*profile.warnings, *comparison.warnings, *warnings])),
            errors=errors,
            schema_version=self._settings.competitor_schema_version,
        )

    def _search_cache_key(
        self,
        *,
        sku: str,
        queries: list[CompetitorSearchQuery],
        max_candidates: int,
    ) -> str:
        payload = {
            "sku": sku,
            "queries": [q.query_text for q in queries],
            "max_candidates": max_candidates,
            "prompt_version": self._settings.competitor_prompt_version,
            "matching_version": self._settings.competitor_matching_version,
            "schema_version": self._settings.competitor_schema_version,
            "search_model": self._settings.effective_search_model or "",
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _try_load_search_cache(
        self,
        *,
        sku: str,
        sanitized_sku: str,
        queries: list[CompetitorSearchQuery],
        max_candidates: int,
        force_refresh: bool,
    ) -> tuple[bool, list[CompetitorCandidate] | None, int]:
        if force_refresh:
            return False, None, 0
        key = self._search_cache_key(sku=sku, queries=queries, max_candidates=max_candidates)
        path = safe_resolve_child(
            self._settings.competitor_cache_dir, "search", f"{sanitized_sku}_{key[:16]}.json"
        )
        if not path.is_file():
            return False, None, 0
        with self._cache_lock:
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if raw.get("cache_key") != key:
                    return False, None, 0
                cands = [CompetitorCandidate.model_validate(item) for item in raw["candidates"]]
                if not cands:
                    return False, None, 0
                return True, cands, int(raw.get("dup_count", 0))
            except (OSError, json.JSONDecodeError, KeyError, ValidationError):
                return False, None, 0

    def _save_search_cache(
        self,
        *,
        sku: str,
        sanitized_sku: str,
        queries: list[CompetitorSearchQuery],
        max_candidates: int,
        candidates: list[CompetitorCandidate],
        dup_count: int,
    ) -> None:
        if not candidates:
            return
        key = self._search_cache_key(sku=sku, queries=queries, max_candidates=max_candidates)
        path = safe_resolve_child(
            self._settings.competitor_cache_dir, "search", f"{sanitized_sku}_{key[:16]}.json"
        )
        with self._cache_lock:
            atomic_write_json(
                path,
                {
                    "cache_key": key,
                    "dup_count": dup_count,
                    "candidates": [c.model_dump(mode="json") for c in candidates],
                },
            )

    def _fetch_and_verify_with_cache(
        self,
        *,
        candidate: CompetitorCandidate,
        force_refresh: bool,
    ) -> tuple[VerifiedPageBundle, bool]:
        url_key = hashlib.sha256(
            f"{candidate.canonical_url}|{self._settings.competitor_extraction_version}".encode()
        ).hexdigest()
        cache_path = safe_resolve_child(
            self._settings.competitor_cache_dir, "sources", f"src_{url_key[:20]}.json"
        )

        # Serve cached verified page ONLY when not force_refresh AND within price freshness TTL
        if not force_refresh and cache_path.is_file():
            with self._cache_lock:
                try:
                    raw = json.loads(cache_path.read_text(encoding="utf-8"))
                    src = CompetitorSource.model_validate(raw["source"])
                    if src.verification_status in (
                        CompetitorVerificationStatus.VERIFIED,
                        CompetitorVerificationStatus.PARTIALLY_VERIFIED,
                    ):
                        age_h = (
                            datetime.now(UTC) - src.page_retrieval_timestamp_utc
                        ).total_seconds() / 3600.0
                        if age_h <= float(self._settings.competitor_price_freshness_hours):
                            prod = (
                                CompetitorProduct.model_validate(raw["product"])
                                if raw.get("product")
                                else None
                            )
                            return (
                                VerifiedPageBundle(
                                    source=src,
                                    product=prod,
                                    raw_price_signals=dict(raw.get("raw_price_signals") or {}),
                                ),
                                True,
                            )
                except (OSError, json.JSONDecodeError, KeyError, ValidationError):
                    pass

        fetched = self._source.fetch_candidate_page(
            candidate_id=candidate.candidate_id,
            url=str(candidate.source_url),
        )
        bundle = self._verify.verify_from_page(candidate=candidate, fetched=fetched)

        # Never cache failed, inaccessible, rejected, or unverified responses as verified!
        if (
            bundle.source.verification_status
            in (
                CompetitorVerificationStatus.VERIFIED,
                CompetitorVerificationStatus.PARTIALLY_VERIFIED,
            )
            and bundle.product is not None
        ):
            with self._cache_lock:
                atomic_write_json(
                    cache_path,
                    {
                        "source": bundle.source.model_dump(mode="json"),
                        "product": bundle.product.model_dump(mode="json"),
                        "raw_price_signals": {
                            "jsonld_offers": bundle.raw_price_signals.get("jsonld_offers", []),
                            "meta": bundle.raw_price_signals.get("meta", {}),
                            "visible_text": bundle.raw_price_signals.get("visible_text", ""),
                            "variant_options": bundle.raw_price_signals.get("variant_options", []),
                            "availability": bundle.raw_price_signals.get("availability"),
                        },
                    },
                )
        return bundle, False

    def _merge_historical_observations(
        self,
        *,
        history_path: Path,
        new_observations: list[CompetitorPriceObservation],
    ) -> list[CompetitorPriceObservation]:
        """Preserve previous historical observations cleanly, tagging expired entries stale."""
        prior: list[CompetitorPriceObservation] = []
        if history_path.is_file():
            try:
                raw_items = json.loads(history_path.read_text(encoding="utf-8"))
                now = datetime.now(UTC)
                for item in raw_items:
                    obs = CompetitorPriceObservation.model_validate(item)
                    age_h = (now - obs.observation_timestamp_utc).total_seconds() / 3600.0
                    is_stale = age_h > float(self._settings.competitor_price_freshness_hours)
                    if is_stale and obs.numeric_price is not None:
                        obs = obs.model_copy(
                            update={
                                "freshness_status": "stale",
                                "price_status": PriceStatus.PRICE_OUTDATED,
                                "eligible_for_primary_comparison": False,
                                "exclusion_reason": (
                                    "Historical price observation retained for audit trail; "
                                    "excluded from current pricing benchmark."
                                ),
                            }
                        )
                    prior.append(obs)
            except (OSError, json.JSONDecodeError, ValidationError):
                prior = []

        seen_ids = {o.observation_id for o in prior}
        merged = list(prior)
        for obs in new_observations:
            if obs.observation_id not in seen_ids:
                merged.append(obs)
                seen_ids.add(obs.observation_id)
        return merged

    @staticmethod
    def _resolve_sku_status(
        *,
        dry_run: bool,
        candidates: list[CompetitorCandidate],
        sources: list[CompetitorSource],
        comparison: Any,
        warnings: list[str],
    ) -> tuple[CompetitorStatus, str | None]:
        if dry_run:
            return (
                CompetitorStatus.SKIPPED,
                "Dry-run mode: generated research profile and search queries offline.",
            )
        if comparison.comparable_verified_prices_count >= 1:
            if comparison.sufficient_sample_for_benchmark:
                return CompetitorStatus.SUCCESS, None
            return (
                CompetitorStatus.PARTIAL,
                "Only 1 verified comparable competitor price found (benchmark requires >= 2).",
            )
        if any(
            s.verification_status
            in (
                CompetitorVerificationStatus.VERIFIED,
                CompetitorVerificationStatus.PARTIALLY_VERIFIED,
            )
            for s in sources
        ):
            return (
                CompetitorStatus.PARTIAL,
                "Competitor listing identity verified, but no comparable verified price extracted.",
            )
        reason = (
            warnings[0]
            if warnings
            else (
                "No verifiable competitor product listings retrieved or all sources inaccessible."
                if candidates
                else "Search discovery returned zero grounded candidate URLs."
            )
        )
        return CompetitorStatus.FAILED, reason

    @staticmethod
    def _build_legacy_result(
        *,
        sku: str,
        queries: list[CompetitorSearchQuery],
        comparison: Any,
        observations: list[CompetitorPriceObservation],
        products: list[CompetitorProduct],
        matches: list[CompetitorProductMatch],
        insights: list[Any],
        sku_status: CompetitorStatus,
        status_reason: str | None,
    ) -> CompetitorResult:
        prod_map = {p.candidate_id: p for p in products}
        match_map = {m.candidate_id: m for m in matches}
        listings: list[CompetitorListing] = []
        primary_insight = insights[0].statement if insights else "Verified competitor observation."

        for obs in observations:
            if (
                not obs.eligible_for_primary_comparison
                or obs.normalized_price_usd is None
                or obs.currency is None
            ):
                continue
            prod = prod_map.get(obs.candidate_id)
            m = match_map.get(obs.candidate_id)
            diff_abs: float | None = None
            diff_pct: float | None = None
            if comparison.benzara_verified_price is not None:
                delta = obs.normalized_price_usd - comparison.benzara_verified_price
                diff_abs = float(delta)
                diff_pct = float(
                    (delta / comparison.benzara_verified_price * Decimal("100")).quantize(
                        Decimal("0.01")
                    )
                )
            listings.append(
                CompetitorListing(
                    competitor_product=(prod.title if prod else obs.retailer_name)[:200],
                    marketplace_or_website=obs.retailer_name,
                    competitor_price=float(obs.normalized_price_usd),
                    currency=comparison.target_currency,
                    source_url=obs.canonical_url,
                    collected_at_utc=obs.observation_timestamp_utc,
                    collection_method="gemini_search_plus_pdp_verification",
                    price_difference_abs=diff_abs,
                    price_difference_pct=diff_pct,
                    competitive_insight=(m.explanation if m else primary_insight)[:300],
                )
            )

        effective_status = sku_status
        if effective_status == CompetitorStatus.SUCCESS and not listings:
            effective_status = CompetitorStatus.PARTIAL

        return CompetitorResult(
            sku=sku,
            price_derivation_method=comparison.price_derivation_method,
            price_derivation_notes=comparison.price_derivation_notes,
            competitors=listings,
            status=effective_status,
            our_reference_price=(
                float(comparison.benzara_verified_price)
                if comparison.benzara_verified_price is not None
                else None
            ),
            reference_source_url=comparison.benzara_price_source_url,
            search_queries_used=[q.query_text for q in queries],
            error_or_skip_reason=(
                status_reason
                if effective_status in (CompetitorStatus.FAILED, CompetitorStatus.SKIPPED)
                else None
            ),
        )
