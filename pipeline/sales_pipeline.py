"""M06 + M07 Sales Analytics Pipeline: input discovery, caching, execution & exports."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from agents.sales_analytics_agent import SalesAgentExecutionBundle, SalesAnalyticsAgent
from config import AppSettings
from pipeline.ingestion import ExcelIngestionService
from pipeline.validation import DataValidationService
from schemas import (
    SalesAnalyticsReport,
    SalesPipelineReport,
    SKUAnalytics,
)
from utils.file_io import atomic_write_json, atomic_write_text


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest streaming file chunks without modifying the source file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while chunk := fh.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class SalesPipelineBundle:
    """Complete execution bundle and summary report for the sales analytics stage."""

    execution: SalesAgentExecutionBundle
    pipeline_report: SalesPipelineReport
    cache_hit: bool


class SalesAnalyticsPipeline:
    """Reproducible pipeline loading sales data, running M06/M07, caching & exporting artifacts."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        agent: SalesAnalyticsAgent | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.sales_pipeline")
        self._agent = agent or SalesAnalyticsAgent(settings, logger=self._logger)

    def load_sales_source(
        self,
        *,
        input_workbook: Path,
        parquet_path: Path | None = None,
        data_profile_path: Path | None = None,
    ) -> tuple[pd.DataFrame, str, int]:
        """Load sales data from pre-validated Parquet or ingest read-only from workbook."""
        resolved_wb = input_workbook.expanduser().resolve()
        wb_hash = compute_file_sha256(resolved_wb)

        overlap_count = 0
        if data_profile_path and data_profile_path.is_file():
            try:
                prof_raw = json.loads(data_profile_path.read_text(encoding="utf-8"))
                overlap_count = int(prof_raw.get("cross_sheet_sku_overlap_count", 0))
            except Exception:
                overlap_count = 0

        if parquet_path and parquet_path.is_file():
            self._logger.info("Loading pre-cleaned sales data from '%s'.", parquet_path)
            df = pd.read_parquet(parquet_path)
            return df, wb_hash, overlap_count

        self._logger.info(
            "Pre-cleaned sales Parquet missing; running read-only M01+M02 ingestion on '%s'.",
            resolved_wb.name,
        )
        with ExcelIngestionService(logger=self._logger) as ing:
            raw_bundle = ing.load_workbook(resolved_wb).get_ingestion_result()
        val_svc = DataValidationService(logger=self._logger)
        val_bundle = val_svc.validate_and_clean(raw_bundle)
        val_svc.export_ingestion_outputs(val_bundle, self._settings.output_dir)
        return (
            val_bundle.cleaned_sales_df,
            wb_hash,
            val_bundle.ingestion_result.cross_sheet_sku_overlap_count,
        )

    def _build_cache_key(
        self,
        *,
        input_hash: str,
        start_date: date | None,
        end_date: date | None,
        sku_filter: list[str] | None,
        top_n: int,
    ) -> str:
        payload = {
            "input_hash": input_hash,
            "start_date": start_date.isoformat() if start_date else None,
            "end_date": end_date.isoformat() if end_date else None,
            "sku_filter": sorted(set(sku_filter)) if sku_filter else [],
            "top_n": top_n,
            "analytics_version": self._settings.sales_analytics_version,
            "metric_version": self._settings.sales_metric_definition_version,
            "schema_version": self._settings.sales_schema_version,
            "llm_enabled": self._settings.sales_enable_llm_insights,
            "insights_model": self._settings.effective_insights_model or "",
            "currency_override": self._settings.sales_currency_override,
            "status_overrides": self._settings.sales_status_mapping_overrides,
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def run_dataframe(
        self,
        raw_df: pd.DataFrame,
        *,
        input_file: str,
        input_file_hash_sha256: str,
        cross_sheet_sku_overlap_count: int = 0,
        start_date: date | None = None,
        end_date: date | None = None,
        sku_filter: list[str] | None = None,
        top_n: int | None = None,
        force_recompute: bool = False,
        dry_run: bool = False,
        output_root: Path | None = None,
    ) -> SalesPipelineBundle:
        """Execute M06+M07 on a DataFrame with optional cache reuse and report generation."""
        resolved_root = output_root or self._settings.sales_output_root
        k = top_n or self._settings.sales_default_top_n
        cache_key = self._build_cache_key(
            input_hash=input_file_hash_sha256,
            start_date=start_date,
            end_date=end_date,
            sku_filter=sku_filter,
            top_n=k,
        )
        cache_path = self._settings.sales_cache_dir / f"sales_{cache_key[:16]}.json"

        # Check cache ONLY for non-dry-run when force_recompute is False
        if not dry_run and not force_recompute and cache_path.is_file():
            try:
                envelope = json.loads(cache_path.read_text(encoding="utf-8"))
                if envelope.get("cache_key") == cache_key:
                    cached_rep = SalesAnalyticsReport.model_validate(envelope["report"])
                    cached_skus = [
                        SKUAnalytics.model_validate(item)
                        for item in envelope.get("sku_analytics", [])
                    ]
                    charts_ok = all(Path(p).is_file() for p in cached_rep.chart_paths.values())
                    exports_ok = bool(cached_rep.exported_files) and all(
                        Path(p).is_file() for p in cached_rep.exported_files.values()
                    )
                    if charts_ok and exports_ok and cached_skus:
                        self._logger.info(
                            "Cache hit for sales analytics report (%s).", cache_path.name
                        )
                        ov = cached_rep.overall_metrics
                        prepared = self._agent._quality.prepare_sales_dataset(
                            raw_df,
                            sheet_name="sales data",
                            start_date=start_date,
                            end_date=end_date,
                            sku_filter=sku_filter,
                        )
                        exec_bundle = SalesAgentExecutionBundle(
                            prepared=prepared,
                            sku_analytics=cached_skus,
                            analytics_report=cached_rep,
                            compat_sales_metrics=None,
                            insight_outcome=self._agent.build_cached_insight_outcome(cached_rep),
                            warnings=[],
                        )
                        pipeline_rep = SalesPipelineReport(
                            run_id=cached_rep.run_id,
                            generated_at_utc=cached_rep.processing_timestamp_utc,
                            dry_run=False,
                            input_file=cached_rep.input_file,
                            input_file_hash_sha256=cached_rep.input_file_hash_sha256,
                            is_filtered=cached_rep.is_filtered,
                            filter_summary=cached_rep.filter_summary,
                            source_rows=ov.total_source_rows,
                            valid_rows=ov.valid_rows,
                            eligible_rows=ov.eligible_sales_rows,
                            excluded_rows=ov.excluded_rows,
                            duplicate_candidates=ov.duplicate_candidate_rows,
                            total_completed_orders=ov.total_completed_orders,
                            total_units_sold=ov.total_units_sold,
                            gross_sales_amount=ov.gross_sales_amount,
                            currency_code=ov.currency_code,
                            unique_skus_sold=ov.unique_skus_sold,
                            anomalies_detected=cached_rep.anomalies.total_anomalies_detected,
                            insights_generated=len(cached_rep.insights),
                            insight_source=(
                                cached_rep.insights[0].source.value
                                if cached_rep.insights
                                else "deterministic_fallback"
                            ),
                            charts_generated=len(cached_rep.chart_paths),
                            cache_hit=True,
                            duration_ms=0,
                            usage_summary={
                                "prompt_tokens": 0,
                                "output_tokens": 0,
                                "total_tokens": 0,
                            },
                            estimated_cost_usd=None,
                            exported_files=cached_rep.exported_files,
                            schema_version=cached_rep.schema_version,
                        )
                        return SalesPipelineBundle(
                            execution=exec_bundle,
                            pipeline_report=pipeline_rep,
                            cache_hit=True,
                        )
            except (OSError, json.JSONDecodeError, KeyError, ValidationError):
                pass

        charts_dir = resolved_root / "charts"
        exec_bundle = self._agent.analyze(
            raw_df,
            input_file=input_file,
            input_file_hash_sha256=input_file_hash_sha256,
            cross_sheet_sku_overlap_count=cross_sheet_sku_overlap_count,
            start_date=start_date,
            end_date=end_date,
            sku_filter=sku_filter,
            top_n=k,
            dry_run=dry_run,
            charts_dir=charts_dir if not dry_run else None,
        )

        # In non-dry-run mode, export reports first and persist complete cache envelope
        cache_hit = False
        rep = exec_bundle.analytics_report
        exported: dict[str, str] = {}
        if not dry_run:
            exported = self.export_reports(exec_bundle, output_root=resolved_root)
            rep = rep.model_copy(update={"exported_files": exported})
            exec_bundle.analytics_report = rep
            master_path = resolved_root / "sales_analytics_report.json"
            atomic_write_json(master_path, rep.model_dump(mode="json"))
            atomic_write_json(
                cache_path,
                {
                    "cache_key": cache_key,
                    "sku_analytics": [s.model_dump(mode="json") for s in exec_bundle.sku_analytics],
                    "report": rep.model_dump(mode="json"),
                },
            )

        ov = rep.overall_metrics
        pipeline_rep = SalesPipelineReport(
            run_id=rep.run_id,
            generated_at_utc=rep.processing_timestamp_utc,
            dry_run=dry_run,
            input_file=rep.input_file,
            input_file_hash_sha256=rep.input_file_hash_sha256,
            is_filtered=rep.is_filtered,
            filter_summary=rep.filter_summary,
            source_rows=ov.total_source_rows,
            valid_rows=ov.valid_rows,
            eligible_rows=ov.eligible_sales_rows,
            excluded_rows=ov.excluded_rows,
            duplicate_candidates=ov.duplicate_candidate_rows,
            total_completed_orders=ov.total_completed_orders,
            total_units_sold=ov.total_units_sold,
            gross_sales_amount=ov.gross_sales_amount,
            currency_code=ov.currency_code,
            unique_skus_sold=ov.unique_skus_sold,
            anomalies_detected=rep.anomalies.total_anomalies_detected,
            insights_generated=len(rep.insights),
            insight_source=exec_bundle.insight_outcome.source.value,
            charts_generated=len(rep.chart_paths),
            cache_hit=cache_hit,
            duration_ms=rep.duration_ms,
            usage_summary=rep.usage_summary,
            estimated_cost_usd=rep.estimated_cost_usd,
            exported_files=exported,
            schema_version=rep.schema_version,
        )
        return SalesPipelineBundle(
            execution=exec_bundle,
            pipeline_report=pipeline_rep,
            cache_hit=cache_hit,
        )

    def run(
        self,
        *,
        input_workbook: Path,
        parquet_path: Path | None = None,
        data_profile_path: Path | None = None,
        start_date: date | None = None,
        end_date: date | None = None,
        sku_filter: list[str] | None = None,
        top_n: int | None = None,
        force_recompute: bool = False,
        dry_run: bool = False,
        output_root: Path | None = None,
    ) -> SalesPipelineBundle:
        """Load sales source data safely and run full M06+M07 pipeline."""
        df, wb_hash, overlap = self.load_sales_source(
            input_workbook=input_workbook,
            parquet_path=parquet_path,
            data_profile_path=data_profile_path,
        )
        return self.run_dataframe(
            df,
            input_file=str(input_workbook.expanduser().resolve()),
            input_file_hash_sha256=wb_hash,
            cross_sheet_sku_overlap_count=overlap,
            start_date=start_date,
            end_date=end_date,
            sku_filter=sku_filter,
            top_n=top_n,
            force_recompute=force_recompute,
            dry_run=dry_run,
            output_root=output_root,
        )

    def export_reports(
        self,
        exec_bundle: SalesAgentExecutionBundle,
        *,
        output_root: Path,
    ) -> dict[str, str]:
        """Atomically serialize all 17 structured sales analytics files + chart paths."""
        output_root.mkdir(parents=True, exist_ok=True)
        rep = exec_bundle.analytics_report
        exported: dict[str, str] = {}

        def _write_json(filename: str, data: Any) -> None:
            p = output_root / filename
            atomic_write_json(p, data)
            exported[filename] = str(p)

        _write_json("sales_data_profile.json", rep.data_profile.model_dump(mode="json"))
        _write_json(
            "sales_data_quality_report.json", rep.data_quality_report.model_dump(mode="json")
        )
        _write_json("overall_sales_metrics.json", rep.overall_metrics.model_dump(mode="json"))
        _write_json("order_analytics.json", rep.order_analytics.model_dump(mode="json"))
        _write_json(
            "sku_analytics.json",
            [s.model_dump(mode="json") for s in exec_bundle.sku_analytics],
        )
        _write_json("sku_rankings.json", rep.sku_rankings.model_dump(mode="json"))
        _write_json("sku_segmentation.json", rep.sku_segmentation.model_dump(mode="json"))
        _write_json("vendor_analytics.json", rep.vendor_analytics.model_dump(mode="json"))
        _write_json("shipping_analytics.json", rep.shipping_analytics.model_dump(mode="json"))
        _write_json(
            "daily_sales_trends.json",
            {
                "observation_period": rep.trends.observation_period,
                "trend_reliability_note": rep.trends.trend_reliability_note,
                "series": [p.model_dump(mode="json") for p in rep.trends.daily_series],
            },
        )
        _write_json(
            "weekly_sales_trends.json",
            {
                "observation_period": rep.trends.observation_period,
                "comparisons": [
                    c.model_dump(mode="json")
                    for c in rep.trends.period_comparisons
                    if c.granularity == "weekly"
                ],
                "series": [p.model_dump(mode="json") for p in rep.trends.weekly_series],
            },
        )
        _write_json(
            "monthly_sales_trends.json",
            {
                "observation_period": rep.trends.observation_period,
                "comparisons": [
                    c.model_dump(mode="json")
                    for c in rep.trends.period_comparisons
                    if c.granularity == "monthly"
                ],
                "series": [p.model_dump(mode="json") for p in rep.trends.monthly_series],
            },
        )
        _write_json("sales_anomalies.json", rep.anomalies.model_dump(mode="json"))
        _write_json(
            "business_insights.json",
            [i.model_dump(mode="json") for i in rep.insights],
        )

        csv_path = output_root / "sales_analytics_report.csv"
        atomic_write_text(csv_path, self._render_csv_report(rep, exec_bundle.sku_analytics))
        exported["sales_analytics_report.csv"] = str(csv_path)

        md_path = output_root / "sales_analytics_summary.md"
        atomic_write_text(md_path, self._render_markdown_summary(rep))
        exported["sales_analytics_summary.md"] = str(md_path)

        # Include master report last cleanly
        rep_with_paths = rep.model_copy(
            update={
                "exported_files": {
                    **exported,
                    "sales_analytics_report.json": str(output_root / "sales_analytics_report.json"),
                }
            }
        )
        _write_json("sales_analytics_report.json", rep_with_paths.model_dump(mode="json"))
        return dict(exported)

    @staticmethod
    def _render_csv_report(rep: SalesAnalyticsReport, sku_items: list[Any]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "record_section",
                "rank_or_key",
                "masked_sku_or_label",
                "status_or_category",
                "lines",
                "orders",
                "units",
                "revenue_or_amount",
                "share_pct",
                "avg_selling_price",
                "first_date",
                "last_date",
                "active_days",
                "notes",
            ]
        )
        ov = rep.overall_metrics
        writer.writerow(
            [
                "OVERALL_COMPLETED",
                "SUMMARY",
                ov.observation_period,
                "COMPLETED",
                ov.eligible_sales_rows,
                ov.total_completed_orders,
                str(ov.total_units_sold),
                str(ov.gross_sales_amount),
                "100.00",
                str(ov.average_selling_price),
                ov.first_sales_date.isoformat() if ov.first_sales_date else "",
                ov.last_sales_date.isoformat() if ov.last_sales_date else "",
                ov.active_selling_days,
                f"currency={ov.currency_code}; filtered={ov.is_filtered}",
            ]
        )
        for st in ov.raw_status_summaries:
            writer.writerow(
                [
                    "ORDER_STATUS",
                    st.status_category.value,
                    st.status_label,
                    "INCLUDED" if st.included_in_completed_sales else "EXCLUDED",
                    st.line_count,
                    st.distinct_order_count,
                    str(st.total_units),
                    str(st.total_amount),
                    str(st.share_of_lines_pct),
                    "",
                    "",
                    "",
                    "",
                    st.handling_policy,
                ]
            )
        for rank_name, entries in (
            ("TOP_SKU_REVENUE", rep.sku_rankings.top_by_revenue),
            ("TOP_SKU_UNITS", rep.sku_rankings.top_by_units),
            ("LOWEST_SKU_REVENUE", rep.sku_rankings.lowest_by_revenue),
        ):
            for e in entries:
                writer.writerow(
                    [
                        rank_name,
                        e.rank,
                        e.masked_sku,
                        "CONFIRMED",
                        "",
                        e.number_of_orders,
                        str(e.units_sold),
                        str(e.total_revenue),
                        str(e.revenue_contribution_pct),
                        str(e.average_selling_price) if e.average_selling_price else "",
                        e.first_sale_date.isoformat() if e.first_sale_date else "",
                        e.last_sale_date.isoformat() if e.last_sale_date else "",
                        e.active_selling_days,
                        e.context_note,
                    ]
                )
        for c in rep.shipping_analytics.shipping_carrier_breakdown:
            writer.writerow(
                [
                    "SHIPPING_CARRIER",
                    c.carrier_name,
                    c.carrier_name,
                    "UNMAPPED" if c.is_unmapped else "MAPPED",
                    c.line_count,
                    c.order_count,
                    str(c.units_sold),
                    str(c.total_sales),
                    str(c.sales_share_pct),
                    str(c.median_unit_price_positive) if c.median_unit_price_positive else "",
                    "",
                    "",
                    "",
                    "Logistics carrier distribution only",
                ]
            )
        # UTF-8 BOM makes Excel open CSVs cleanly without encoding corruption
        return "\ufeff" + buf.getvalue()

    @staticmethod
    def _render_markdown_summary(rep: SalesAnalyticsReport) -> str:
        ov = rep.overall_metrics
        lines = [
            "# M06 & M07 Sales Analytics & Business Intelligence Summary",
            "",
            f"- **Run ID:** `{rep.run_id}`",
            f"- **Generated (UTC):** `{rep.processing_timestamp_utc.isoformat()}`",
            f"- **Input Workbook:** `{rep.input_file}` "
            f"(`sha256={rep.input_file_hash_sha256[:16]}...`)",
            f"- **Observation Period:** `{ov.observation_period}` "
            f"({ov.active_selling_days} active selling days / "
            f"{ov.calendar_span_days} calendar days)",
            f"- **Filtered Scope:** `{rep.is_filtered}` (`{rep.filter_summary}`)",
            f"- **Currency Status:** `{ov.currency_code}` "
            f"(`currency_verified={ov.currency_verified}` — omitted symbol when unverified)",
            "",
            "## Overall Performance (Completed vs Unfiltered Reconciliation)",
            f"- **Source Rows:** `{ov.total_source_rows:,}` (Valid: `{ov.valid_rows:,}`, "
            f"Eligible Completed: `{ov.eligible_sales_rows:,}`, Excluded: `{ov.excluded_rows:,}`, "
            f"Duplicate Candidates: `{ov.duplicate_candidate_rows:,}`)",
            f"- **Completed Gross Sales Amount:** `{ov.gross_sales_amount:,.2f}` "
            f"(Net Sales: `null` — {ov.net_sales_limitation})",
            f"- **Completed Units Sold:** `{ov.total_units_sold:,}` | "
            f"**Completed Orders:** `{ov.total_completed_orders:,}`",
            f"- **AOV:** `{ov.average_order_value:,.2f}` | "
            f"**Median Order Value:** `{ov.median_order_value:,.2f}` | "
            f"**ASP (Unit-Weighted):** `{ov.average_selling_price:,.2f}` | "
            f"**Positive-Price Median:** `{ov.median_unit_price_positive:,.2f}`",
            f"- **Unique Confirmed SKUs:** `{ov.unique_skus_sold:,}` "
            f"(All-status unique SKUs: `{ov.unique_skus_all_statuses:,}`, "
            f"Non-moving 0-confirmed SKUs: `{rep.sku_rankings.non_moving_sku_count}`)",
            "",
            "## Order Status Reconciliation",
            "| Status (`orderStatus`) | Category | Included | Lines | Orders | Units | Amount |",
            "| :--- | :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
        for s in ov.raw_status_summaries:
            lines.append(
                f"| `{s.status_label}` | `{s.status_category.value}` | "
                f"`{s.included_in_completed_sales}` | {s.line_count:,} | "
                f"{s.distinct_order_count:,} | {s.total_units:,} | {s.total_amount:,.2f} |"
            )

        lines.extend(
            [
                "",
                "## Top SKUs by Revenue",
                "| Rank | Masked SKU | Revenue | Share % | Units | Orders | ASP | Active Days |",
                "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for e in rep.sku_rankings.top_by_revenue:
            asp_txt = (
                f"{e.average_selling_price:,.2f}" if e.average_selling_price is not None else "N/A"
            )
            lines.append(
                f"| {e.rank} | `{e.masked_sku}` | {e.total_revenue:,.2f} | "
                f"{e.revenue_contribution_pct}% | {e.units_sold:,} | "
                f"{e.number_of_orders:,} | {asp_txt} | {e.active_selling_days} |"
            )

        lines.extend(["", "## Grounded Business Insights"])
        for ins in rep.insights:
            lines.append(
                f"- **[{ins.statement_type.value}] {ins.insight_id} — {ins.title}** "
                f"(`{ins.category.value}`, `{ins.source.value}`): {ins.observation} "
                f"*Implication:* {ins.business_implication} *Action:* {ins.recommended_action}"
            )

        lines.extend(["", "## Known Limitations & Data Quality Caveats"])
        for w in [*rep.data_quality_warnings, *rep.known_limitations]:
            lines.append(f"- {w}")

        lines.append("")
        return "\n".join(lines)
