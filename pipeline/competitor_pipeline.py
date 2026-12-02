"""M05 Competitor Research Pipeline: SKU filtering, concurrency, historical audit & reporting."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd

from agents.competitor_research_agent import CompetitorResearchAgent
from config import AppSettings, ConfigurationError
from schemas import (
    ComparabilityClassification,
    CompetitorPipelineReport,
    CompetitorResearchReport,
    CompetitorStatus,
    CompetitorVerificationStatus,
    PriceStatus,
    ProductContent,
    VendorDataset,
    VendorProduct,
)
from utils.file_io import atomic_write_json, atomic_write_text
from utils.retry import PermanentAPIError


@dataclass
class CompetitorPipelineBundle:
    """In-memory bundle containing per-SKU competitor reports and global pipeline summary."""

    reports: list[CompetitorResearchReport]
    summary: CompetitorPipelineReport


class CompetitorResearchPipeline:
    """Orchestrates bounded-concurrency competitor discovery, verification, pricing & reporting."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        agent: CompetitorResearchAgent,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._agent = agent
        self._logger = logger or logging.getLogger("benzara.competitor_pipeline")

    def run(
        self,
        vendor_dataset: VendorDataset,
        *,
        content_by_sku: dict[str, ProductContent] | None = None,
        sku_filter: list[str] | None = None,
        limit: int | None = None,
        max_candidates: int | None = None,
        force_refresh: bool = False,
        dry_run: bool = False,
        max_concurrency: int | None = None,
        verified_prices_by_sku: dict[str, tuple[Decimal, str | None]] | None = None,
    ) -> CompetitorPipelineBundle:
        """Execute competitor research dynamically across selected vendor SKUs."""
        started = time.perf_counter()
        self._settings.ensure_directories()

        all_products = list(vendor_dataset.valid_records)
        selected = self._select_products(
            all_products,
            sku_filter=sku_filter,
            limit=limit if limit is not None else self._settings.competitor_limit,
        )

        eff_workers = max(1, max_concurrency or self._settings.competitor_max_concurrency)
        content_lookup = content_by_sku or {}
        verified_lookup = verified_prices_by_sku or {}

        self._logger.info(
            "Starting M05 competitor pipeline: discovered=%d selected=%d dry_run=%s workers=%d",
            len(all_products),
            len(selected),
            dry_run,
            eff_workers,
        )

        reports_by_idx: dict[int, CompetitorResearchReport] = {}
        if eff_workers == 1 or len(selected) <= 1:
            for idx, prod in enumerate(selected):
                v_price_pair = verified_lookup.get(prod.sku)
                reports_by_idx[idx] = self._process_with_boundary(
                    product=prod,
                    content=content_lookup.get(prod.sku),
                    max_candidates=max_candidates,
                    force_refresh=force_refresh,
                    dry_run=dry_run,
                    verified_benzara_price=v_price_pair[0] if v_price_pair else None,
                    verified_benzara_url=v_price_pair[1] if v_price_pair else None,
                )
        else:
            with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                futs = {
                    pool.submit(
                        self._process_with_boundary,
                        product=prod,
                        content=content_lookup.get(prod.sku),
                        max_candidates=max_candidates,
                        force_refresh=force_refresh,
                        dry_run=dry_run,
                        verified_benzara_price=(
                            verified_lookup[prod.sku][0] if prod.sku in verified_lookup else None
                        ),
                        verified_benzara_url=(
                            verified_lookup[prod.sku][1] if prod.sku in verified_lookup else None
                        ),
                    ): idx
                    for idx, prod in enumerate(selected)
                }
                for fut in as_completed(futs):
                    idx = futs[fut]
                    reports_by_idx[idx] = fut.result()

        ordered_reports = [reports_by_idx[i] for i in range(len(selected))]
        total_ms = int((time.perf_counter() - started) * 1000)

        p_tok = sum(r.usage_metadata.get("prompt_tokens", 0) for r in ordered_reports)
        o_tok = sum(r.usage_metadata.get("output_tokens", 0) for r in ordered_reports)
        t_tok = sum(r.usage_metadata.get("total_tokens", 0) for r in ordered_reports)
        costs = [r.estimated_cost_usd for r in ordered_reports if r.estimated_cost_usd is not None]
        est_cost = sum(costs, Decimal("0")).quantize(Decimal("0.000001")) if costs else None

        total_queries = sum(len(r.search_queries) for r in ordered_reports)
        total_unique_cands = sum(len(r.discovered_candidates) for r in ordered_reports)
        total_dups = sum(r.data_quality.duplicate_candidates_count for r in ordered_reports)
        total_verified = sum(
            1
            for r in ordered_reports
            for s in r.sources
            if s.verification_status
            in (
                CompetitorVerificationStatus.VERIFIED,
                CompetitorVerificationStatus.PARTIALLY_VERIFIED,
            )
        )
        total_direct = sum(
            1
            for r in ordered_reports
            for m in r.product_matches
            if m.classification == ComparabilityClassification.DIRECT_COMPARABLE
        )
        total_close = sum(
            1
            for r in ordered_reports
            for m in r.product_matches
            if m.classification == ComparabilityClassification.CLOSE_COMPARABLE
        )
        total_verified_prices = sum(
            1
            for r in ordered_reports
            for o in r.price_observations
            if o.price_status
            in (
                PriceStatus.VERIFIED_CURRENT,
                PriceStatus.VERIFIED_SALE_PRICE,
                PriceStatus.VERIFIED_LIST_PRICE,
            )
            and o.numeric_price is not None
        )
        total_unavail_ambig = sum(
            1
            for r in ordered_reports
            for o in r.price_observations
            if o.price_status
            in (
                PriceStatus.PRICE_UNAVAILABLE,
                PriceStatus.PRICE_AMBIGUOUS,
                PriceStatus.VARIANT_DEPENDENT,
            )
        )
        total_stale = sum(
            1
            for r in ordered_reports
            for o in r.price_observations
            if o.price_status == PriceStatus.PRICE_OUTDATED or o.freshness_status == "stale"
        )

        provider_name = (
            "dry_run"
            if dry_run
            else next(
                (
                    c.discovery_provider
                    for r in ordered_reports
                    for c in r.discovered_candidates
                    if c.discovery_provider
                ),
                "gemini_google_search_grounding",
            )
        )

        summary = CompetitorPipelineReport(
            generated_at_utc=datetime.now(UTC),
            dry_run=dry_run,
            discovery_provider=provider_name,
            freshness_ttl_hours=self._settings.competitor_price_freshness_hours,
            skus_discovered=len(all_products),
            eligible_skus=len(selected),
            skus_succeeded=sum(1 for r in ordered_reports if r.status == CompetitorStatus.SUCCESS),
            skus_partial=sum(1 for r in ordered_reports if r.status == CompetitorStatus.PARTIAL),
            skus_skipped=sum(1 for r in ordered_reports if r.status == CompetitorStatus.SKIPPED),
            skus_failed=sum(1 for r in ordered_reports if r.status == CompetitorStatus.FAILED),
            total_queries_generated=total_queries,
            total_candidates_discovered=total_unique_cands + total_dups,
            total_unique_candidates=total_unique_cands,
            total_verified_products=total_verified,
            total_direct_comparables=total_direct,
            total_close_comparables=total_close,
            total_verified_prices=total_verified_prices,
            total_unavailable_or_ambiguous_prices=total_unavail_ambig,
            total_stale_prices=total_stale,
            cache_hits=sum(r.cache_hits for r in ordered_reports),
            cache_misses=sum(r.cache_misses for r in ordered_reports),
            total_retries=sum(r.retries for r in ordered_reports),
            total_duration_ms=total_ms,
            usage_summary={
                "prompt_tokens": p_tok,
                "output_tokens": o_tok,
                "total_tokens": t_tok,
            },
            estimated_cost_usd=est_cost,
            schema_version=self._settings.competitor_schema_version,
        )
        return CompetitorPipelineBundle(reports=ordered_reports, summary=summary)

    def _process_with_boundary(
        self,
        *,
        product: VendorProduct,
        content: ProductContent | None,
        max_candidates: int | None,
        force_refresh: bool,
        dry_run: bool,
        verified_benzara_price: Decimal | None,
        verified_benzara_url: str | None,
    ) -> CompetitorResearchReport:
        try:
            return self._agent.research_product(
                product,
                product_content=content,
                max_candidates=max_candidates,
                force_refresh=force_refresh,
                dry_run=dry_run,
                verified_benzara_price=verified_benzara_price,
                verified_benzara_url=verified_benzara_url,
            )
        except PermanentAPIError:
            raise
        except Exception as exc:
            self._logger.exception(
                "Unhandled competitor boundary error for SKU '%s': %s", product.sku, exc
            )
            profile = self._agent._search.build_research_profile(product, product_content=content)
            queries, _, _ = self._agent._search.generate_search_queries(profile, dry_run=True)
            empty_comp = self._agent._analysis.compute_price_comparison(
                profile=profile,
                candidates=[],
                sources=[],
                matches=[],
                observations=[],
                products=[],
            )
            empty_dq = self._agent._analysis.build_data_quality_report(
                sku=product.sku,
                candidates=[],
                sources=[],
                matches=[],
                observations=[],
                duplicate_count=0,
            )
            return CompetitorResearchReport(
                sku=product.sku,
                research_profile=profile,
                search_queries=queries,
                price_comparison=empty_comp,
                data_quality=empty_dq,
                status=CompetitorStatus.FAILED,
                retrieved_timestamp_utc=datetime.now(UTC),
                verification_status=CompetitorVerificationStatus.UNVERIFIED,
                confidence=empty_comp.sample_confidence,
                errors=[f"Unhandled SKU error: {exc}"],
                schema_version=self._settings.competitor_schema_version,
            )

    @staticmethod
    def _select_products(
        products: list[VendorProduct],
        *,
        sku_filter: list[str] | None,
        limit: int | None,
    ) -> list[VendorProduct]:
        selected = products
        if sku_filter:
            requested = [s.strip() for s in sku_filter if s.strip()]
            requested_set = set(requested)
            available = {p.sku for p in products}
            missing = [s for s in requested if s not in available]
            if missing:
                raise ConfigurationError(
                    f"Requested --sku values not found in vendor dataset: {missing}."
                )
            selected = [p for p in products if p.sku in requested_set]
        if limit is not None:
            selected = selected[:limit]
        return selected

    def export_reports(
        self,
        bundle: CompetitorPipelineBundle,
        *,
        output_root: Path | str | None = None,
    ) -> dict[str, Path]:
        """Atomically export master JSON, summary JSON, quality JSON, CSV, and Markdown report."""
        root = (
            Path(output_root) if output_root is not None else self._settings.competitor_output_root
        )
        root.mkdir(parents=True, exist_ok=True)

        master_json = root / "competitor_master.json"
        summary_json = root / "competitor_research_summary.json"
        quality_json = root / "competitor_data_quality_report.json"
        csv_path = root / "competitor_research_report.csv"
        md_path = root / "competitor_research_report.md"

        exported_map = {
            "competitor_master_json": str(master_json),
            "competitor_research_summary_json": str(summary_json),
            "competitor_data_quality_report_json": str(quality_json),
            "competitor_research_report_csv": str(csv_path),
            "competitor_research_report_md": str(md_path),
        }
        updated_summary = bundle.summary.model_copy(update={"exported_files": exported_map})
        bundle.summary = updated_summary

        atomic_write_json(
            master_json,
            {
                "summary": updated_summary.model_dump(mode="json"),
                "skus": [r.model_dump(mode="json") for r in bundle.reports],
            },
        )
        atomic_write_json(summary_json, updated_summary.model_dump(mode="json"))
        atomic_write_json(
            quality_json,
            {
                "generated_at_utc": updated_summary.generated_at_utc.isoformat(),
                "per_sku_quality": [r.data_quality.model_dump(mode="json") for r in bundle.reports],
            },
        )

        # Authoritative flattened CSV preserving observation-level provenance
        rows: list[dict[str, object]] = []
        for rep in bundle.reports:
            comp = rep.price_comparison
            if not rep.price_observations:
                rows.append(
                    {
                        "sku": rep.sku,
                        "product_type": rep.research_profile.product_type,
                        "sku_status": rep.status.value,
                        "comparable_verified_prices": comp.comparable_verified_prices_count,
                        "market_median_usd": (
                            str(comp.median_comparable_price)
                            if comp.median_comparable_price is not None
                            else ""
                        ),
                        "benzara_verified_price_usd": (
                            str(comp.benzara_verified_price)
                            if comp.benzara_verified_price is not None
                            else ""
                        ),
                        "competitor_retailer": "",
                        "competitor_url": "",
                        "verification_status": rep.verification_status.value,
                        "comparability_classification": "",
                        "match_score": "",
                        "original_displayed_price": "",
                        "original_currency": "",
                        "normalized_price_usd": "",
                        "price_status": comp.benzara_price_status.value,
                        "freshness_status": "",
                        "eligible_for_benchmark": False,
                        "exclusion_reason": "; ".join(rep.warnings) or "; ".join(rep.errors),
                    }
                )
                continue

            match_by_cid = {m.candidate_id: m for m in rep.product_matches}
            for obs in rep.price_observations:
                m = match_by_cid.get(obs.candidate_id)
                rows.append(
                    {
                        "sku": rep.sku,
                        "product_type": rep.research_profile.product_type,
                        "sku_status": rep.status.value,
                        "comparable_verified_prices": comp.comparable_verified_prices_count,
                        "market_median_usd": (
                            str(comp.median_comparable_price)
                            if comp.median_comparable_price is not None
                            else ""
                        ),
                        "benzara_verified_price_usd": (
                            str(comp.benzara_verified_price)
                            if comp.benzara_verified_price is not None
                            else ""
                        ),
                        "competitor_retailer": obs.retailer_name,
                        "competitor_url": str(obs.canonical_url),
                        "verification_status": obs.verification_status.value,
                        "comparability_classification": (
                            m.classification.value if m else "NOT_COMPARABLE"
                        ),
                        "match_score": str(m.match_score) if m else "",
                        "original_displayed_price": obs.original_displayed_price or "",
                        "original_currency": obs.currency or "",
                        "normalized_price_usd": (
                            str(obs.normalized_price_usd)
                            if obs.normalized_price_usd is not None
                            else ""
                        ),
                        "price_status": obs.price_status.value,
                        "freshness_status": obs.freshness_status,
                        "eligible_for_benchmark": obs.eligible_for_primary_comparison,
                        "exclusion_reason": obs.exclusion_reason or "",
                    }
                )

        df = pd.DataFrame(rows)
        atomic_write_text(csv_path, df.to_csv(index=False))
        atomic_write_text(md_path, self._render_markdown(bundle))

        return {
            "competitor_master_json": master_json,
            "competitor_research_summary_json": summary_json,
            "competitor_data_quality_report_json": quality_json,
            "competitor_research_report_csv": csv_path,
            "competitor_research_report_md": md_path,
        }

    @staticmethod
    def _render_markdown(bundle: CompetitorPipelineBundle) -> str:
        s = bundle.summary
        mode_lbl = (
            "Dry Run (Profiles & Queries Only)"
            if s.dry_run
            else f"Live Discovery ({s.discovery_provider})"
        )
        queries_txt = (
            f"{s.total_queries_generated} / {s.total_unique_candidates} "
            f"/ {s.total_verified_products}"
        )
        prices_txt = (
            f"{s.total_verified_prices} "
            f"(Unavailable/Ambiguous: {s.total_unavailable_or_ambiguous_prices}, "
            f"Stale: {s.total_stale_prices})"
        )
        lines = [
            "# M05 Competitor Research & Price Intelligence Report",
            "",
            f"- **Generated (UTC):** {s.generated_at_utc.isoformat()}",
            f"- **Mode:** {mode_lbl}",
            f"- **Freshness TTL:** {s.freshness_ttl_hours} hours",
            f"- **Eligible SKUs Processed:** {s.eligible_skus} / {s.skus_discovered}",
            f"- **SKU Outcomes (Success / Partial / Skipped / Failed):** "
            f"{s.skus_succeeded} / {s.skus_partial} / {s.skus_skipped} / {s.skus_failed}",
            f"- **Queries / Unique Candidates / Verified Pages:** {queries_txt}",
            f"- **Comparable Verified Prices:** {prices_txt}",
            f"- **Cache Hits / Misses:** {s.cache_hits} / {s.cache_misses}",
            "",
            "## Per-SKU Benchmark Summary",
            "",
            "| SKU | Type | Status | Comparable N | Market Median | Benzara | Confidence |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
        for rep in bundle.reports:
            c = rep.price_comparison
            med_s = (
                f"{c.median_comparable_price} {c.target_currency}"
                if c.median_comparable_price
                else "N/A"
            )
            bz_s = (
                f"{c.benzara_verified_price} {c.target_currency}"
                if c.benzara_verified_price
                else "UNAVAILABLE"
            )
            row = (
                f"| `{rep.sku}` | `{rep.research_profile.product_type}` | "
                f"`{rep.status.value}` | {c.comparable_verified_prices_count} | "
                f"{med_s} | {bz_s} | `{c.sample_confidence.value}` |"
            )
            lines.append(row)
        lines.append("")
        return "\n".join(lines)
