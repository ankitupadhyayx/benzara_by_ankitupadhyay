"""M06 + M07 Sales Analytics Agent coordinating deterministic analysis, charts & insights."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd

from config import AppSettings
from schemas import (
    DimensionBreakdown,
    InsightSource,
    MonthlyTrend,
    OverallSalesMetrics,
    PriceTierBenchmarks,
    SalesAnalyticsReport,
    SalesMetrics,
    SalesTrendsReport,
    ShippingAnalytics,
    SKUAnalytics,
    SKUPerformance,
    StatusBucketSummary,
    VendorAnalytics,
    ZeroPriceSummary,
)
from services.business_insight_service import BusinessInsightService, InsightGenerationOutcome
from services.sales_aggregation_service import (
    SalesAggregationService,
    decimal_median,
    decimal_sum,
    safe_div,
)
from services.sales_anomaly_service import SalesAnomalyService
from services.sales_chart_service import SalesChartService
from services.sales_metrics_service import SalesMetricsService
from services.sales_quality_service import PreparedSalesDataset, SalesQualityService
from services.sales_ranking_service import SalesRankingService
from services.sales_trend_service import SalesTrendService


@dataclass
class SalesAgentExecutionBundle:
    """Complete runtime return bundle combining authoritative Phase 7 + Phase 0 schemas."""

    prepared: PreparedSalesDataset
    sku_analytics: list[SKUAnalytics]
    analytics_report: SalesAnalyticsReport
    compat_sales_metrics: SalesMetrics | None
    insight_outcome: InsightGenerationOutcome
    warnings: list[str]


class SalesAnalyticsAgent:
    """Orchestrates deterministic sales analytics and grounded insight synthesis."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        quality_service: SalesQualityService | None = None,
        aggregation_service: SalesAggregationService | None = None,
        metrics_service: SalesMetricsService | None = None,
        ranking_service: SalesRankingService | None = None,
        trend_service: SalesTrendService | None = None,
        anomaly_service: SalesAnomalyService | None = None,
        chart_service: SalesChartService | None = None,
        insight_service: BusinessInsightService | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.sales_agent")
        self._quality = quality_service or SalesQualityService(settings, logger=self._logger)
        self._agg = aggregation_service or SalesAggregationService()
        self._metrics = metrics_service or SalesMetricsService(settings, self._agg)
        self._ranking = ranking_service or SalesRankingService(settings)
        self._trends = trend_service or SalesTrendService(settings)
        self._anomalies = anomaly_service or SalesAnomalyService(settings)
        self._charts = chart_service or SalesChartService(settings, logger=self._logger)
        self._insights = insight_service or BusinessInsightService(settings, logger=self._logger)

    @staticmethod
    def build_cached_insight_outcome(rep: SalesAnalyticsReport) -> InsightGenerationOutcome:
        """Build lightweight insight outcome metadata for a cached SalesAnalyticsReport."""
        src = rep.insights[0].source if rep.insights else InsightSource.DETERMINISTIC_FALLBACK
        return InsightGenerationOutcome(
            insights=rep.insights,
            source=src,
            warnings=[],
            usage_summary={"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            estimated_cost_usd=None,
        )

    def analyze(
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
        dry_run: bool = False,
        charts_dir: Any | None = None,
    ) -> SalesAgentExecutionBundle:
        """Execute full deterministic sales analytics, charts, and insight generation."""
        started_perf = time.perf_counter()
        run_id = f"sales-{uuid.uuid4().hex[:12]}"
        warnings: list[str] = []

        prepared = self._quality.prepare_sales_dataset(
            raw_df,
            sheet_name="sales data",
            start_date=start_date,
            end_date=end_date,
            sku_filter=sku_filter,
        )
        overall = self._metrics.compute_overall_metrics(prepared)
        orders = self._metrics.compute_order_analytics(prepared, overall=overall)
        sku_analytics = self._agg.build_sku_analytics(
            prepared.filtered_df,
            currency_code=prepared.currency_code,
            schema_version=self._settings.sales_schema_version,
        )
        rankings = self._ranking.build_sku_rankings(
            sku_analytics,
            observation_period=overall.observation_period,
            top_n=top_n,
            is_filtered=prepared.is_filtered,
        )
        segmentation = self._ranking.segment_skus(
            sku_analytics,
            window_start=overall.first_sales_date,
            window_end=overall.last_sales_date,
            observation_period=overall.observation_period,
        )
        trends = self._trends.compute_trends(prepared)
        vendors = self._metrics.compute_vendor_analytics(prepared, overall=overall)
        shipping = self._metrics.compute_shipping_analytics(prepared, overall=overall)
        anomalies = self._anomalies.detect_anomalies(
            prepared, observation_period=overall.observation_period
        )
        metric_defs = self._metrics.build_metric_dictionary(
            currency_code=prepared.currency_code,
            currency_verified=prepared.currency_verified,
        )

        # Visual charts (skipped in dry-run to avoid unnecessary report artifacts)
        chart_paths: dict[str, str] = {}
        if not dry_run and charts_dir is not None and overall.total_source_rows > 0:
            chart_paths = self._charts.generate_charts(
                charts_dir=charts_dir,
                overall=overall,
                trends=trends,
                sku_analytics=sku_analytics,
                sku_rankings=rankings,
                vendor_analytics=vendors,
                segmentation=segmentation,
            )

        # Grounded Business Insights (zero LLM calls in dry_run)
        insight_outcome = self._insights.generate_insights(
            overall=overall,
            orders=orders,
            rankings=rankings,
            segmentation=segmentation,
            trends=trends,
            vendors=vendors,
            shipping=shipping,
            anomalies=anomalies,
            quality=prepared.quality_report,
            dry_run=dry_run,
        )
        warnings.extend(insight_outcome.warnings)

        # Surface crisp quality & scope caveats
        dq_warnings: list[str] = []
        if prepared.is_filtered:
            dq_warnings.append(
                f"FILTERED VIEW ACTIVE ({prepared.applied_filters}): metrics reflect filtered "
                "subset ONLY and must not be interpreted as full-catalog totals."
            )
        if not prepared.currency_verified:
            dq_warnings.append(
                "Currency metadata is not present in source Excel columns or cell formats; "
                "monetary totals are reported without inventing a currency symbol."
            )
        if shipping.unmapped_carrier_lines > 0:
            dq_warnings.append(
                f"Preserved {shipping.unmapped_carrier_lines} completed lines with "
                "'Carrier Not Mapped' "
                f"({shipping.unmapped_carrier_sales_share_pct}% of confirmed sales)."
            )
        for st_b in overall.raw_status_summaries:
            if not st_b.included_in_completed_sales:
                dq_warnings.append(
                    f"Excluded orderStatus='{st_b.status_label}' ({st_b.status_category.value}): "
                    f"{st_b.line_count} lines, {st_b.total_amount} amount."
                )

        known_limitations = [
            "Zero SKU overlap with vendor data (independent catalog slice); no cross-sheet join.",
            overall.net_sales_limitation,
            vendors.manufacturer_limitation_note,
            orders.customer_privacy_note,
            trends.trend_reliability_note,
            "No product cost, margin, inventory stock, or marketing spend columns in sales data.",
        ]

        duration_ms = int((time.perf_counter() - started_perf) * 1000)
        report = SalesAnalyticsReport(
            run_id=run_id,
            input_file=input_file,
            input_file_hash_sha256=input_file_hash_sha256,
            input_row_count=len(raw_df),
            processing_timestamp_utc=datetime.now(UTC),
            analytics_version=self._settings.sales_analytics_version,
            metric_definition_version=self._settings.sales_metric_definition_version,
            schema_version=self._settings.sales_schema_version,
            dry_run=dry_run,
            is_filtered=prepared.is_filtered,
            filter_summary=prepared.applied_filters,
            cross_sheet_sku_overlap_count=cross_sheet_sku_overlap_count,
            data_profile=prepared.data_profile,
            data_quality_report=prepared.quality_report,
            metric_definitions=metric_defs,
            overall_metrics=overall,
            order_analytics=orders,
            sku_rankings=rankings,
            sku_segmentation=segmentation,
            trends=trends,
            vendor_analytics=vendors,
            shipping_analytics=shipping,
            anomalies=anomalies,
            insights=insight_outcome.insights,
            data_quality_warnings=dq_warnings,
            known_limitations=known_limitations,
            chart_paths=chart_paths,
            exported_files={},
            usage_summary=insight_outcome.usage_summary,
            estimated_cost_usd=insight_outcome.estimated_cost_usd,
            duration_ms=duration_ms,
        )

        compat = self._build_compat_sales_metrics(
            prepared=prepared,
            overall=overall,
            sku_analytics=sku_analytics,
            rankings=rankings,
            trends=trends,
            vendors=vendors,
            shipping=shipping,
            dq_warnings=dq_warnings,
        )

        return SalesAgentExecutionBundle(
            prepared=prepared,
            sku_analytics=sku_analytics,
            analytics_report=report,
            compat_sales_metrics=compat,
            insight_outcome=insight_outcome,
            warnings=warnings,
        )

    @staticmethod
    def _build_compat_sales_metrics(
        *,
        prepared: PreparedSalesDataset,
        overall: OverallSalesMetrics,
        sku_analytics: list[SKUAnalytics],
        rankings: Any,
        trends: SalesTrendsReport,
        vendors: VendorAnalytics,
        shipping: ShippingAnalytics,
        dq_warnings: list[str],
    ) -> SalesMetrics | None:
        """Build Phase 0 SalesMetrics snapshot cleanly when dates and rows exist."""
        if (
            overall.first_sales_date is None
            or overall.last_sales_date is None
            or overall.total_source_rows == 0
        ):
            return None

        elig_df = prepared.filtered_df[prepared.filtered_df["is_eligible_for_sales"]]
        # Keep invariant: confirmed_line_count + excluded_status == total_rows_ingested
        excluded_buckets = [
            StatusBucketSummary(
                order_status=s.status_label,
                line_count=s.line_count,
                distinct_order_count=s.distinct_order_count,
                total_units=max(0, int(s.total_units)),
                total_amount=max(0.0, float(s.total_amount)),
                handling_policy=s.handling_policy,
            )
            for s in overall.raw_status_summaries
            if not s.included_in_completed_sales
        ]
        # Handle edge case where a COMPLETED status row failed numeric/date validity
        invalid_completed = sum(
            1
            for valid, st_cat in zip(
                prepared.filtered_df["is_valid"].tolist(),
                prepared.filtered_df["order_status_category"].tolist(),
                strict=True,
            )
            if not valid and st_cat == "COMPLETED"
        )
        if invalid_completed > 0:
            excluded_buckets.append(
                StatusBucketSummary(
                    order_status="Invalid Completed Lines",
                    line_count=invalid_completed,
                    distinct_order_count=0,
                    total_units=0,
                    total_amount=0.0,
                    handling_policy=(
                        "Invalid date/numeric/reconciliation lines excluded from sales metrics."
                    ),
                )
            )

        carrier_bd = [
            DimensionBreakdown(
                name=c.carrier_name,
                line_count=c.line_count,
                distinct_order_count=c.order_count,
                units_sold=max(0, int(c.units_sold)),
                revenue=max(0.0, float(c.total_sales)),
                revenue_share_pct=float(c.sales_share_pct),
                median_unit_price=(
                    float(c.median_unit_price_positive) if c.median_unit_price_positive else None
                ),
                mean_unit_price=(
                    float(c.mean_unit_price_positive) if c.mean_unit_price_positive else None
                ),
            )
            for c in shipping.shipping_carrier_breakdown
        ]
        route_bd = [
            DimensionBreakdown(
                name=v.name,
                line_count=v.line_count,
                distinct_order_count=v.order_count,
                units_sold=max(0, int(v.units_sold)),
                revenue=max(0.0, float(v.total_sales)),
                revenue_share_pct=float(v.sales_share_pct),
            )
            for v in vendors.fulfillment_route_breakdown
        ]
        supplier_bd = [
            DimensionBreakdown(
                name=v.name,
                line_count=v.line_count,
                distinct_order_count=v.order_count,
                units_sold=max(0, int(v.units_sold)),
                revenue=max(0.0, float(v.total_sales)),
                revenue_share_pct=float(v.sales_share_pct),
            )
            for v in vendors.supplier_breakdown[:25]
        ]

        monthly = [
            MonthlyTrend(
                year_month=m.period_key,
                confirmed_lines=m.line_count,
                confirmed_orders=m.order_count,
                units_sold=max(0, int(m.units_sold)),
                revenue=max(0.0, float(m.revenue)),
                is_partial_month=not m.is_complete_period,
            )
            for m in trends.monthly_series
        ]

        def _to_sku_perf(s: SKUAnalytics) -> SKUPerformance:
            return SKUPerformance(
                masked_sku=s.masked_sku,
                sample_item_name=s.item_name or s.masked_sku,
                confirmed_lines=s.line_count,
                units_sold=max(0, int(s.total_units)),
                revenue=max(0.0, float(s.total_revenue)),
                avg_unit_price=(
                    float(s.average_unit_selling_price)
                    if s.average_unit_selling_price is not None
                    and s.average_unit_selling_price >= 0
                    else None
                ),
                non_confirmed_statuses=s.non_confirmed_statuses,
            )

        sku_by_id = {s.masked_sku: s for s in sku_analytics}
        top_rev = [
            _to_sku_perf(sku_by_id[e.masked_sku])
            for e in rankings.top_by_revenue
            if e.masked_sku in sku_by_id
        ]
        top_units = [
            _to_sku_perf(sku_by_id[e.masked_sku])
            for e in rankings.top_by_units
            if e.masked_sku in sku_by_id
        ]
        low_moving = [
            s for s in sku_analytics if s.line_count > 0 and s.total_units == Decimal("1")
        ]
        non_moving = [s for s in sku_analytics if s.line_count == 0]

        pos_prices_all = [
            p for p in elig_df["unit_price"].tolist() if p is not None and p > Decimal("0")
        ]
        ltl_prices = [
            p
            for p, c in zip(
                elig_df["unit_price"].tolist(), elig_df["shipping_carrier"].tolist(), strict=True
            )
            if p is not None and p > Decimal("0") and c == "LTL"
        ]
        parcel_prices = [
            p
            for p, c in zip(
                elig_df["unit_price"].tolist(), elig_df["shipping_carrier"].tolist(), strict=True
            )
            if p is not None and p > Decimal("0") and c in {"FEDX", "UPSN"}
        ]

        zp_skus = sorted(
            {
                str(sku)
                for sku, p, q in zip(
                    elig_df["masked_sku"].tolist(),
                    elig_df["unit_price"].tolist(),
                    elig_df["quantity"].tolist(),
                    strict=True,
                )
                if sku and p is not None and p == Decimal("0") and q is not None and q > 0
            }
        )

        # Ensure confirmed_line_count + sum(excluded.line_count) == total_rows_ingested
        # Non-completed invalid rows are already counted in excluded_buckets above,
        # while COMPLETED invalid rows are tracked separately in invalid_completed.
        sum_excl = sum(b.line_count for b in excluded_buckets)
        if overall.eligible_sales_rows + sum_excl != overall.total_source_rows:
            return None

        return SalesMetrics(
            date_min=overall.first_sales_date,
            date_max=overall.last_sales_date,
            distinct_order_dates=max(1, overall.active_selling_days),
            total_rows_ingested=overall.total_source_rows,
            gross_unfiltered_amount=max(0.0, float(overall.all_source_gross_amount)),
            gross_unfiltered_units=max(0, int(overall.all_source_units)),
            confirmed_order_count=overall.total_completed_orders,
            confirmed_line_count=overall.eligible_sales_rows,
            confirmed_unique_skus=overall.unique_skus_sold,
            total_confirmed_revenue=max(0.0, float(overall.gross_sales_amount)),
            total_confirmed_units=max(0, int(overall.total_units_sold)),
            average_order_value=max(0.0, float(overall.average_order_value)),
            excluded_status_breakdown=excluded_buckets,
            shipping_carrier_breakdown=carrier_bd,
            fulfillment_route_breakdown=route_bd,
            supplier_breakdown=supplier_bd,
            # Privacy policy: omit raw Customer Name from Phase 7 customer_channel_breakdown
            customer_channel_breakdown=[],
            monthly_trends=monthly,
            top_skus_by_revenue=top_rev,
            top_skus_by_units=top_units,
            low_moving_skus_count=len(low_moving),
            low_moving_skus_sample=[_to_sku_perf(s) for s in low_moving[:10]],
            non_moving_skus_count=len(non_moving),
            non_moving_skus_sample=[_to_sku_perf(s) for s in non_moving[:10]],
            price_tier_benchmarks=PriceTierBenchmarks(
                overall_median_price=float(overall.median_unit_price_positive),
                overall_mean_price=float(overall.mean_unit_price_positive),
                ltl_freight_median_price=float(decimal_median(ltl_prices)) if ltl_prices else None,
                ltl_freight_mean_price=(
                    float(safe_div(decimal_sum(ltl_prices), Decimal(len(ltl_prices))))
                    if ltl_prices
                    else None
                ),
                parcel_fedx_upsn_median_price=(
                    float(decimal_median(parcel_prices)) if parcel_prices else None
                ),
                parcel_fedx_upsn_mean_price=(
                    float(safe_div(decimal_sum(parcel_prices), Decimal(len(parcel_prices))))
                    if parcel_prices
                    else None
                ),
                sample_size_lines=len(pos_prices_all),
                caveat=(
                    "Positive-price COMPLETED lines only; zero SKU overlap with vendor catalog "
                    "and carrier benchmarks must never substitute for retail competitor prices."
                ),
            ),
            zero_price_processed_summary=(
                ZeroPriceSummary(
                    processed_zero_price_lines=overall.zero_price_eligible_lines,
                    processed_zero_price_units=max(0, int(overall.zero_price_eligible_units)),
                    affected_skus=zp_skus[:20],
                    notes=(
                        "Completed lines with price==0.0 preserved in units and omitted "
                        "from positive unit-price medians."
                    ),
                )
                if overall.zero_price_eligible_lines > 0
                else None
            ),
            data_quality_notes=dq_warnings,
        )
