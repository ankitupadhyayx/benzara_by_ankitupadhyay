"""M06 Step 5: Calendar-complete time-series aggregation and guarded period comparisons."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from config import AppSettings
from schemas import PeriodComparison, SalesTimeSeriesPoint, SalesTrendsReport
from services.sales_aggregation_service import quantize_money, safe_div
from services.sales_quality_service import PreparedSalesDataset


def _week_bounds_mon_sun(d: date) -> tuple[date, date, str]:
    start = d - timedelta(days=d.weekday())
    end = start + timedelta(days=6)
    iso_year, iso_week, _ = d.isocalendar()
    return start, end, f"{iso_year}-W{iso_week:02d} ({start.isoformat()}..{end.isoformat()})"


def _month_bounds(d: date) -> tuple[date, date, str]:
    last_day = calendar.monthrange(d.year, d.month)[1]
    start = date(d.year, d.month, 1)
    end = date(d.year, d.month, last_day)
    return start, end, f"{d.year}-{d.month:02d}"


class SalesTrendService:
    """Computes daily, weekly, and monthly trends without comparing incomplete periods blindly."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

    def compute_trends(self, prepared: PreparedSalesDataset) -> SalesTrendsReport:
        """Build daily/weekly/monthly time series with explicit calendar completeness flags."""
        elig_df = prepared.filtered_df[prepared.filtered_df["is_eligible_for_sales"]]
        prof = prepared.data_profile
        schema_ver = self._settings.sales_schema_version

        w_start = prof.date_min
        w_end = prof.date_max
        if w_start is None or w_end is None:
            return SalesTrendsReport(
                observation_period=prof.observation_period_label,
                total_calendar_days=0,
                missing_calendar_dates=[],
                trend_reliability_note="No valid dates available to construct time-series trends.",
                daily_series=[],
                weekly_series=[],
                monthly_series=[],
                period_comparisons=[],
                schema_version=schema_ver,
            )

        # Accumulate line-level metrics keyed by exact date
        daily_acc: dict[date, dict[str, Any]] = {}
        for dt, oid, qty, amt in zip(
            elig_df["order_date"].tolist(),
            elig_df["order_id"].tolist(),
            elig_df["quantity"].tolist(),
            elig_df["line_amount"].tolist(),
            strict=True,
        ):
            if not isinstance(dt, date):
                continue
            slot = daily_acc.get(dt)
            if slot is None:
                slot = {"lines": 0, "orders": set(), "units": Decimal("0"), "rev": Decimal("0")}
                daily_acc[dt] = slot
            slot["lines"] += 1
            if oid is not None:
                slot["orders"].add(str(oid))
            if qty is not None:
                slot["units"] += qty
            if amt is not None:
                slot["rev"] += amt

        total_cal_days = (w_end - w_start).days + 1
        missing_dates: list[str] = []
        daily_series: list[SalesTimeSeriesPoint] = []

        for offset in range(total_cal_days):
            cur = w_start + timedelta(days=offset)
            slot = daily_acc.get(cur)
            if slot is None:
                missing_dates.append(cur.isoformat())
                n_lines = 0
                n_orders = 0
                units = Decimal("0")
                rev = Decimal("0.00")
            else:
                n_lines = slot["lines"]
                n_orders = len(slot["orders"])
                units = slot["units"]
                rev = quantize_money(slot["rev"])
            daily_series.append(
                SalesTimeSeriesPoint(
                    granularity="daily",
                    period_key=cur.isoformat(),
                    period_start=cur,
                    period_end=cur,
                    calendar_days_expected=1,
                    calendar_days_covered=1,
                    active_selling_days=1 if n_lines > 0 else 0,
                    is_complete_period=True,
                    completeness_note=None
                    if n_lines > 0
                    else "Zero completed sales on calendar date.",
                    line_count=n_lines,
                    order_count=n_orders,
                    units_sold=units,
                    revenue=rev,
                    average_order_value=safe_div(rev, Decimal(n_orders)),
                )
            )

        # Weekly roll-up (Mon-Sun ISO weeks overlapping [w_start, w_end])
        week_buckets: dict[str, dict[str, Any]] = {}
        for offset in range(total_cal_days):
            cur = w_start + timedelta(days=offset)
            wk_s, wk_e, wk_key = _week_bounds_mon_sun(cur)
            wb = week_buckets.get(wk_key)
            if wb is None:
                wb = {
                    "start": wk_s,
                    "end": wk_e,
                    "expected_days": 7,
                    "covered_days": 0,
                    "active_days": 0,
                    "lines": 0,
                    "orders": set(),
                    "units": Decimal("0"),
                    "rev": Decimal("0"),
                }
                week_buckets[wk_key] = wb
            wb["covered_days"] += 1
            slot = daily_acc.get(cur)
            if slot:
                wb["active_days"] += 1
                wb["lines"] += slot["lines"]
                wb["orders"].update(slot["orders"])
                wb["units"] += slot["units"]
                wb["rev"] += slot["rev"]

        weekly_series: list[SalesTimeSeriesPoint] = []
        for wk_key in sorted(week_buckets):
            wb = week_buckets[wk_key]
            is_complete = wb["covered_days"] == wb["expected_days"]
            note = (
                None
                if is_complete
                else (
                    f"Partial week covering {wb['covered_days']}/{wb['expected_days']} "
                    f"calendar days within dataset bounds [{w_start}..{w_end}]."
                )
            )
            rev = quantize_money(wb["rev"])
            n_orders = len(wb["orders"])
            weekly_series.append(
                SalesTimeSeriesPoint(
                    granularity="weekly",
                    period_key=wk_key,
                    period_start=wb["start"],
                    period_end=wb["end"],
                    calendar_days_expected=wb["expected_days"],
                    calendar_days_covered=wb["covered_days"],
                    active_selling_days=wb["active_days"],
                    is_complete_period=is_complete,
                    completeness_note=note,
                    line_count=wb["lines"],
                    order_count=n_orders,
                    units_sold=wb["units"],
                    revenue=rev,
                    average_order_value=safe_div(rev, Decimal(n_orders)),
                )
            )

        # Monthly roll-up
        month_buckets: dict[str, dict[str, Any]] = {}
        for offset in range(total_cal_days):
            cur = w_start + timedelta(days=offset)
            m_s, m_e, m_key = _month_bounds(cur)
            exp_days = (m_e - m_s).days + 1
            mb = month_buckets.get(m_key)
            if mb is None:
                mb = {
                    "start": m_s,
                    "end": m_e,
                    "expected_days": exp_days,
                    "covered_days": 0,
                    "active_days": 0,
                    "lines": 0,
                    "orders": set(),
                    "units": Decimal("0"),
                    "rev": Decimal("0"),
                }
                month_buckets[m_key] = mb
            mb["covered_days"] += 1
            slot = daily_acc.get(cur)
            if slot:
                mb["active_days"] += 1
                mb["lines"] += slot["lines"]
                mb["orders"].update(slot["orders"])
                mb["units"] += slot["units"]
                mb["rev"] += slot["rev"]

        monthly_series: list[SalesTimeSeriesPoint] = []
        for m_key in sorted(month_buckets):
            mb = month_buckets[m_key]
            is_complete = mb["covered_days"] == mb["expected_days"]
            note = (
                None
                if is_complete
                else (
                    f"Partial month covering {mb['covered_days']}/{mb['expected_days']} "
                    "calendar days in observation window."
                )
            )
            rev = quantize_money(mb["rev"])
            n_orders = len(mb["orders"])
            monthly_series.append(
                SalesTimeSeriesPoint(
                    granularity="monthly",
                    period_key=m_key,
                    period_start=mb["start"],
                    period_end=mb["end"],
                    calendar_days_expected=mb["expected_days"],
                    calendar_days_covered=mb["covered_days"],
                    active_selling_days=mb["active_days"],
                    is_complete_period=is_complete,
                    completeness_note=note,
                    line_count=mb["lines"],
                    order_count=n_orders,
                    units_sold=mb["units"],
                    revenue=rev,
                    average_order_value=safe_div(rev, Decimal(n_orders)),
                )
            )

        comparisons = self._build_guarded_comparisons(
            daily_series=daily_series,
            weekly_series=weekly_series,
            monthly_series=monthly_series,
            total_cal_days=total_cal_days,
        )

        reliability_note = (
            f"Observation window spans {total_cal_days} calendar days ({w_start} to {w_end}); "
            "seasonality or multi-year demand trends CANNOT be inferred from a ~2-month snapshot. "
            "Partial boundary periods are excluded from unadjusted MoM/WoW growth deltas."
        )
        if total_cal_days < 14:
            reliability_note = (
                f"Observation window is very short ({total_cal_days} days); a meaningful long-term "
                "trend cannot be reliably established."
            )

        return SalesTrendsReport(
            observation_period=prof.observation_period_label,
            total_calendar_days=total_cal_days,
            missing_calendar_dates=missing_dates,
            trend_reliability_note=reliability_note,
            daily_series=daily_series,
            weekly_series=weekly_series,
            monthly_series=monthly_series,
            period_comparisons=comparisons,
            schema_version=schema_ver,
        )

    @staticmethod
    def _compare_pair(
        *,
        name: str,
        granularity: str,
        base: SalesTimeSeriesPoint,
        curr: SalesTimeSeriesPoint,
        force_incomparable: bool = False,
        caveat: str,
    ) -> PeriodComparison:
        comparable = (not force_incomparable) and (
            base.is_complete_period and curr.is_complete_period
        )
        rev_delta = quantize_money(curr.revenue - base.revenue) if comparable else None
        pct_change = (
            safe_div((curr.revenue - base.revenue) * Decimal("100"), base.revenue)
            if comparable and base.revenue > 0
            else None
        )
        units_delta = (curr.units_sold - base.units_sold) if comparable else None
        orders_delta = (curr.order_count - base.order_count) if comparable else None
        return PeriodComparison(
            comparison_name=name,
            granularity=granularity,  # type: ignore[arg-type]
            baseline_period=base.period_key,
            current_period=curr.period_key,
            baseline_days=base.calendar_days_covered,
            current_days=curr.calendar_days_covered,
            comparable=comparable,
            baseline_revenue=base.revenue,
            current_revenue=curr.revenue,
            revenue_delta=rev_delta,
            revenue_pct_change=pct_change,
            baseline_units=base.units_sold,
            current_units=curr.units_sold,
            units_delta=units_delta,
            baseline_orders=base.order_count,
            current_orders=curr.order_count,
            orders_delta=orders_delta,
            caveat=caveat,
        )

    def _build_guarded_comparisons(
        self,
        *,
        daily_series: list[SalesTimeSeriesPoint],
        weekly_series: list[SalesTimeSeriesPoint],
        monthly_series: list[SalesTimeSeriesPoint],
        total_cal_days: int,
    ) -> list[PeriodComparison]:
        comps: list[PeriodComparison] = []

        # 1. Latest two complete 7-day weeks
        complete_weeks = [w for w in weekly_series if w.is_complete_period]
        if len(complete_weeks) >= 2:
            prev_wk, last_wk = complete_weeks[-2], complete_weeks[-1]
            comps.append(
                self._compare_pair(
                    name="Latest Complete Week vs Previous Complete Week",
                    granularity="weekly",
                    base=prev_wk,
                    curr=last_wk,
                    caveat="Both periods span exact full 7-day Mon-Sun weeks (comparable).",
                )
            )

        # 2. Symmetric First-Half vs Second-Half comparison across full calendar window
        if total_cal_days >= 14:
            half = total_cal_days // 2
            first_days = daily_series[:half]
            second_days = daily_series[-half:]
            f_rev = quantize_money(sum((d.revenue for d in first_days), Decimal("0")))
            s_rev = quantize_money(sum((d.revenue for d in second_days), Decimal("0")))
            f_units = sum((d.units_sold for d in first_days), Decimal("0"))
            s_units = sum((d.units_sold for d in second_days), Decimal("0"))
            f_orders = sum(d.order_count for d in first_days)
            s_orders = sum(d.order_count for d in second_days)
            rev_delta = quantize_money(s_rev - f_rev)
            pct = safe_div(rev_delta * Decimal("100"), f_rev) if f_rev > 0 else None
            comps.append(
                PeriodComparison(
                    comparison_name=f"Second {half}-Day Half vs First {half}-Day Half",
                    granularity="window_half",
                    baseline_period=f"{first_days[0].period_key}..{first_days[-1].period_key}",
                    current_period=f"{second_days[0].period_key}..{second_days[-1].period_key}",
                    baseline_days=half,
                    current_days=half,
                    comparable=True,
                    baseline_revenue=f_rev,
                    current_revenue=s_rev,
                    revenue_delta=rev_delta,
                    revenue_pct_change=pct,
                    baseline_units=f_units,
                    current_units=s_units,
                    units_delta=s_units - f_units,
                    baseline_orders=f_orders,
                    current_orders=s_orders,
                    orders_delta=s_orders - f_orders,
                    caveat=f"Equal {half}-day halves compare cleanly across active selling days.",
                )
            )

        # 3. Monthly pairs (strictly block/flag incomplete months!)
        if len(monthly_series) >= 2:
            for idx in range(1, len(monthly_series)):
                prev_m, curr_m = monthly_series[idx - 1], monthly_series[idx]
                both_full = prev_m.is_complete_period and curr_m.is_complete_period
                near_full = (
                    prev_m.calendar_days_covered >= 28 and curr_m.calendar_days_covered >= 28
                )
                if both_full:
                    comps.append(
                        self._compare_pair(
                            name=f"Month-over-Month: {curr_m.period_key} vs {prev_m.period_key}",
                            granularity="monthly",
                            base=prev_m,
                            curr=curr_m,
                            caveat="Both calendar months have 100% day coverage.",
                        )
                    )
                elif near_full and curr_m.is_complete_period:
                    # Explicitly note e.g. July missing Jul 1 (30/31 days) vs August (31/31 days)
                    daily_avg_prev = safe_div(prev_m.revenue, Decimal(prev_m.calendar_days_covered))
                    daily_avg_curr = safe_div(curr_m.revenue, Decimal(curr_m.calendar_days_covered))
                    comps.append(
                        self._compare_pair(
                            name=(
                                f"Month-over-Month (Partial-Day Caveat): "
                                f"{curr_m.period_key} vs {prev_m.period_key}"
                            ),
                            granularity="monthly",
                            base=prev_m,
                            curr=curr_m,
                            force_incomparable=True,
                            caveat=(
                                f"Marked non-comparable because {prev_m.period_key} covers "
                                f"{prev_m.calendar_days_covered}/"
                                f"{prev_m.calendar_days_expected} days vs {curr_m.period_key} "
                                f"({curr_m.calendar_days_covered}/"
                                f"{curr_m.calendar_days_expected}d). "
                                f"Avg covered-day rev: {prev_m.period_key}={daily_avg_prev}/day "
                                f"vs {curr_m.period_key}={daily_avg_curr}/day."
                            ),
                        )
                    )
                else:
                    comps.append(
                        self._compare_pair(
                            name=f"Partial Month Guard: {curr_m.period_key} vs {prev_m.period_key}",
                            granularity="monthly",
                            base=prev_m,
                            curr=curr_m,
                            force_incomparable=True,
                            caveat=(
                                f"Blocked MoM comparison: {curr_m.period_key} covers only "
                                f"{curr_m.calendar_days_covered}/"
                                f"{curr_m.calendar_days_expected} days; "
                                "raw MoM delta withheld to avoid false decline signal."
                            ),
                        )
                    )

        return comps
