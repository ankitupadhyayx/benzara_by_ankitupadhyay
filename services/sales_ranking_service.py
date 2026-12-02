"""M06 Step 4: Deterministic SKU rankings & quantile-based behavior segmentation."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from config import AppSettings
from schemas import (
    SKUAnalytics,
    SKUPerformanceSegment,
    SKUPerformanceSegmentAssignment,
    SKUPerformanceSegmentEnum,
    SKURanking,
    SKURankingEntry,
    SKUSegmentSummary,
)
from services.sales_aggregation_service import (
    decimal_percentile,
    quantize_money,
    safe_div,
)


def _to_ranking_entry(rank: int, sku: SKUAnalytics, context_note: str) -> SKURankingEntry:
    return SKURankingEntry(
        rank=rank,
        masked_sku=sku.masked_sku,
        item_name=sku.item_name,
        total_revenue=sku.total_revenue,
        units_sold=sku.total_units,
        number_of_orders=sku.order_count,
        average_selling_price=sku.average_unit_selling_price,
        revenue_contribution_pct=sku.revenue_contribution_pct,
        units_contribution_pct=sku.units_contribution_pct,
        first_sale_date=sku.first_observed_sale,
        last_sale_date=sku.last_observed_sale,
        active_selling_days=sku.active_selling_days,
        context_note=context_note,
    )


class SalesRankingService:
    """Produces reproducible SKU rankings and quantile-grounded behavior segments."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

    def build_sku_rankings(
        self,
        sku_items: list[SKUAnalytics],
        *,
        observation_period: str,
        top_n: int | None = None,
        is_filtered: bool = False,
    ) -> SKURanking:
        """Build 6 deterministic rankings with explicit tie-breakers & window context."""
        k = top_n or self._settings.sales_default_top_n
        schema_ver = self._settings.sales_schema_version

        confirmed = [s for s in sku_items if s.line_count > 0]
        positive_rev = [s for s in confirmed if s.total_revenue > Decimal("0")]
        zero_rev_confirmed = [s for s in confirmed if s.total_revenue == Decimal("0")]
        non_moving = [s for s in sku_items if s.line_count == 0]

        tie_rule = (
            "Top rankings break ties by (-primary_metric, -total_revenue, -total_units, "
            "-order_count, masked_sku ASC). Lowest rankings sort strictly over SKUs with "
            "confirmed revenue > 0 (or units > 0) by (+primary_metric, +total_revenue, "
            "+total_units, masked_sku ASC), isolating zero-revenue/non-moving SKUs separately."
        )
        caveat = (
            "Low observed revenue or volume reflects realized transactions only during "
            f"[{observation_period}] and must NOT be equated to poor product quality without "
            "first/last observed dates, inventory stock availability, cost, or margin data "
            "(all absent from this dataset)."
        )

        by_rev = sorted(
            confirmed,
            key=lambda s: (-s.total_revenue, -s.total_units, -s.order_count, s.masked_sku),
        )
        by_units = sorted(
            confirmed,
            key=lambda s: (-s.total_units, -s.total_revenue, -s.order_count, s.masked_sku),
        )
        by_orders = sorted(
            confirmed,
            key=lambda s: (-s.order_count, -s.total_revenue, -s.total_units, s.masked_sku),
        )
        by_asp = sorted(
            [s for s in positive_rev if s.average_unit_selling_price is not None],
            key=lambda s: (
                -(s.average_unit_selling_price or Decimal("0")),
                -s.total_revenue,
                -s.total_units,
                s.masked_sku,
            ),
        )
        low_rev = sorted(
            positive_rev,
            key=lambda s: (s.total_revenue, s.total_units, s.active_selling_days, s.masked_sku),
        )
        low_units = sorted(
            [s for s in confirmed if s.total_units > Decimal("0")],
            key=lambda s: (s.total_units, s.total_revenue, s.active_selling_days, s.masked_sku),
        )

        def _ctx(s: SKUAnalytics) -> str:
            return (
                f"Active {s.active_selling_days}d within {s.observation_span_days}d span "
                f"({s.first_observed_sale}..{s.last_observed_sale}); "
                f"non_confirmed={s.non_confirmed_line_count}."
            )

        return SKURanking(
            observation_period=observation_period,
            top_n=k,
            total_eligible_skus_ranked=len(confirmed),
            non_moving_sku_count=len(non_moving),
            zero_revenue_confirmed_sku_count=len(zero_rev_confirmed),
            is_filtered=is_filtered,
            tie_breaking_rule=tie_rule,
            performance_interpretation_caveat=caveat,
            top_by_revenue=[_to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(by_rev[:k])],
            top_by_units=[_to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(by_units[:k])],
            top_by_orders=[
                _to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(by_orders[:k])
            ],
            top_by_avg_selling_price=[
                _to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(by_asp[:k])
            ],
            lowest_by_revenue=[
                _to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(low_rev[:k])
            ],
            lowest_by_units=[
                _to_ranking_entry(i + 1, s, _ctx(s)) for i, s in enumerate(low_units[:k])
            ],
            non_moving_skus_sample=non_moving[:k],
            schema_version=schema_ver,
        )

    def segment_skus(
        self,
        sku_items: list[SKUAnalytics],
        *,
        window_start: date | None,
        window_end: date | None,
        observation_period: str,
    ) -> SKUPerformanceSegment:
        """Assign deterministic quantile + recency segments without claiming profitability."""
        schema_ver = self._settings.sales_schema_version
        recency_days = self._settings.sales_new_sku_recency_days
        min_hist_days = self._settings.sales_min_history_days_for_low_perf

        new_cutoff = (
            window_end - timedelta(days=recency_days - 1) if window_end is not None else None
        )
        # Ensure dataset actually spans longer than recency window before treating tail as "NEW"
        window_days = ((window_end - window_start).days + 1) if (window_start and window_end) else 0
        apply_new_guard = new_cutoff is not None and window_days >= (recency_days + 7)

        inactive: list[SKUAnalytics] = []
        newly_observed: list[SKUAnalytics] = []
        established: list[SKUAnalytics] = []

        for item in sku_items:
            if item.line_count == 0 or item.total_units <= Decimal("0"):
                inactive.append(item)
                continue
            if (
                apply_new_guard
                and item.first_observed_sale is not None
                and new_cutoff is not None
                and item.first_observed_sale >= new_cutoff
                and item.active_selling_days < min_hist_days
                and item.order_count < 3
            ):
                newly_observed.append(item)
                continue
            established.append(item)

        # Compute quantile thresholds on established active SKUs
        revs = [s.total_revenue for s in established]
        units = [s.total_units for s in established]
        if len(established) >= 4:
            rev_thresh = decimal_percentile(revs, 75.0)
            p75_units = decimal_percentile(units, 75.0)
            units_thresh = max(Decimal("2.00"), p75_units)
            method_desc = (
                "75th-percentile (P75) quantile thresholds over established confirmed SKUs "
                "(with min high-volume floor of 2 units because >50% of SKUs sell 1 unit) plus "
                f"trailing {recency_days}-day NEWLY_OBSERVED guard."
            )
        else:
            rev_thresh = decimal_percentile(revs, 50.0) if revs else Decimal("0.00")
            p50_units = decimal_percentile(units, 50.0) if units else Decimal("2.00")
            units_thresh = max(Decimal("2.00"), p50_units)
            method_desc = (
                "50th-percentile (median) quantile fallback due to small sample (<4 SKUs) "
                "with >=2 units floor for high volume."
            )

        assignments: list[SKUPerformanceSegmentAssignment] = []
        grouped: dict[SKUPerformanceSegmentEnum, list[SKUAnalytics]] = {
            seg: [] for seg in SKUPerformanceSegmentEnum
        }

        for item in inactive:
            seg = SKUPerformanceSegmentEnum.INACTIVE_IN_OBSERVATION_PERIOD
            grouped[seg].append(item)
            assignments.append(
                SKUPerformanceSegmentAssignment(
                    masked_sku=item.masked_sku,
                    segment=seg,
                    total_revenue=item.total_revenue,
                    total_units=item.total_units,
                    order_count=item.order_count,
                    first_sale_date=item.first_observed_sale,
                    last_sale_date=item.last_observed_sale,
                    active_selling_days=item.active_selling_days,
                    rationale="Present only in non-completed statuses (0 confirmed units/revenue).",
                )
            )

        for item in newly_observed:
            seg = SKUPerformanceSegmentEnum.NEWLY_OBSERVED
            grouped[seg].append(item)
            assignments.append(
                SKUPerformanceSegmentAssignment(
                    masked_sku=item.masked_sku,
                    segment=seg,
                    total_revenue=item.total_revenue,
                    total_units=item.total_units,
                    order_count=item.order_count,
                    first_sale_date=item.first_observed_sale,
                    last_sale_date=item.last_observed_sale,
                    active_selling_days=item.active_selling_days,
                    rationale=(
                        f"First observed {item.first_observed_sale} (trailing {recency_days}d, "
                        f"{item.active_selling_days} active days); withheld from low-tier bucket."
                    ),
                )
            )

        for item in established:
            high_rev = item.total_revenue >= rev_thresh
            high_vol = item.total_units >= units_thresh
            if high_rev and high_vol:
                seg = SKUPerformanceSegmentEnum.HIGH_REVENUE_HIGH_VOLUME
                why = (
                    f"Revenue ({item.total_revenue}) >= {rev_thresh} and "
                    f"units ({item.total_units}) >= {units_thresh}."
                )
            elif high_rev and not high_vol:
                seg = SKUPerformanceSegmentEnum.HIGH_REVENUE_LOW_VOLUME
                why = (
                    f"Higher-ticket revenue ({item.total_revenue}) >= {rev_thresh} on lower volume "
                    f"({item.total_units} < {units_thresh})."
                )
            elif not high_rev and high_vol:
                seg = SKUPerformanceSegmentEnum.LOW_REVENUE_HIGH_VOLUME
                why = (
                    f"Higher unit velocity ({item.total_units}) >= {units_thresh} at lower total "
                    f"revenue ({item.total_revenue} < {rev_thresh})."
                )
            else:
                seg = SKUPerformanceSegmentEnum.LOW_REVENUE_LOW_VOLUME
                why = (
                    f"Revenue ({item.total_revenue}) < {rev_thresh} and "
                    f"units ({item.total_units}) < {units_thresh}."
                )
            grouped[seg].append(item)
            assignments.append(
                SKUPerformanceSegmentAssignment(
                    masked_sku=item.masked_sku,
                    segment=seg,
                    total_revenue=item.total_revenue,
                    total_units=item.total_units,
                    order_count=item.order_count,
                    first_sale_date=item.first_observed_sale,
                    last_sale_date=item.last_observed_sale,
                    active_selling_days=item.active_selling_days,
                    rationale=why,
                )
            )

        total_rev = quantize_money(sum((s.total_revenue for s in sku_items), Decimal("0")))
        total_units = sum((s.total_units for s in sku_items), Decimal("0"))

        summaries: list[SKUSegmentSummary] = []
        for seg in SKUPerformanceSegmentEnum:
            members = grouped[seg]
            seg_rev = quantize_money(sum((m.total_revenue for m in members), Decimal("0")))
            seg_units = sum((m.total_units for m in members), Decimal("0"))
            rev_pct = (
                safe_div(seg_rev * Decimal("100"), total_rev) if total_rev > 0 else Decimal("0.00")
            )
            unit_pct = (
                safe_div(seg_units * Decimal("100"), total_units)
                if total_units > 0
                else Decimal("0.00")
            )
            reps = [
                m.masked_sku
                for m in sorted(
                    members, key=lambda x: (-x.total_revenue, -x.total_units, x.masked_sku)
                )[:5]
            ]
            summaries.append(
                SKUSegmentSummary(
                    segment=seg,
                    sku_count=len(members),
                    total_revenue=seg_rev,
                    total_units=seg_units,
                    revenue_contribution_pct=rev_pct,
                    units_contribution_pct=unit_pct,
                    representative_skus=reps,
                )
            )

        return SKUPerformanceSegment(
            observation_period=observation_period,
            threshold_method=method_desc,
            revenue_threshold=rev_thresh,
            units_threshold=units_thresh,
            newly_observed_window_days=recency_days,
            min_history_days_for_classification=min_hist_days,
            rationale=(
                "Thresholds reflect heavy SKU velocity skew (>50% of SKUs sell 1 unit in 62d), "
                "isolating newly observed tail SKUs and 0-confirmed-unit SKUs."
            ),
            profitability_disclaimer=(
                "Segmentation classifies observed sales revenue and unit velocity only; COGS, "
                "freight expense, and profit margins are unavailable in this dataset."
            ),
            segment_summaries=summaries,
            sku_assignments=assignments,
            schema_version=schema_ver,
        )
