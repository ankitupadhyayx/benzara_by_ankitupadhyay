"""M06 Step 7: Matplotlib visual analytics charts driven strictly by verified metrics."""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "benzara_mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from config import AppSettings  # noqa: E402
from schemas import (  # noqa: E402
    OverallSalesMetrics,
    SalesTrendsReport,
    SKUAnalytics,
    SKUPerformanceSegment,
    SKURanking,
    VendorAnalytics,
)

_MATPLOTLIB_LOCK = threading.Lock()


def _num_formatter(val: float, _pos: int) -> str:
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.2f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.0f}k"
    return f"{val:.0f}"


class SalesChartService:
    """Renders 8 clean, zero-baseline Matplotlib PNG charts from deterministic outputs."""

    def __init__(self, settings: AppSettings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.sales_charts")

    def generate_charts(
        self,
        *,
        charts_dir: Path,
        overall: OverallSalesMetrics,
        trends: SalesTrendsReport,
        sku_analytics: list[SKUAnalytics],
        sku_rankings: SKURanking,
        vendor_analytics: VendorAnalytics,
        segmentation: SKUPerformanceSegment,
    ) -> dict[str, str]:
        """Generate all supported charts into charts_dir and return {chart_key: path}."""
        with _MATPLOTLIB_LOCK:
            return self._generate_charts_unlocked(
                charts_dir=charts_dir,
                overall=overall,
                trends=trends,
                sku_analytics=sku_analytics,
                sku_rankings=sku_rankings,
                vendor_analytics=vendor_analytics,
                segmentation=segmentation,
            )

    def _generate_charts_unlocked(
        self,
        *,
        charts_dir: Path,
        overall: OverallSalesMetrics,
        trends: SalesTrendsReport,
        sku_analytics: list[SKUAnalytics],
        sku_rankings: SKURanking,
        vendor_analytics: VendorAnalytics,
        segmentation: SKUPerformanceSegment,
    ) -> dict[str, str]:
        if not self._settings.sales_enable_charts:
            return {}

        charts_dir.mkdir(parents=True, exist_ok=True)
        unit_label = (
            overall.currency_code
            if overall.currency_verified
            else "Monetary Amount (Currency Unspecified)"
        )
        paths: dict[str, str] = {}

        if trends.daily_series:
            paths["revenue_trend"] = self._plot_revenue_trend(
                charts_dir / "01_revenue_trend_over_time.png",
                trends=trends,
                unit_label=unit_label,
                is_filtered=overall.is_filtered,
            )
            paths["units_trend"] = self._plot_units_trend(
                charts_dir / "02_units_sold_trend.png",
                trends=trends,
                is_filtered=overall.is_filtered,
            )

        if sku_rankings.top_by_revenue:
            paths["top_skus_revenue"] = self._plot_top_skus(
                charts_dir / "03_top_10_skus_by_revenue.png",
                entries=sku_rankings.top_by_revenue[:10],
                metric="revenue",
                title="Top Confirmed SKUs by Gross Sales Revenue",
                xlabel=unit_label,
                color="#1f5a8a",
            )

        if sku_rankings.top_by_units:
            paths["top_skus_units"] = self._plot_top_skus(
                charts_dir / "04_top_10_skus_by_units.png",
                entries=sku_rankings.top_by_units[:10],
                metric="units",
                title="Top Confirmed SKUs by Units Sold",
                xlabel="Units Sold",
                color="#2e7d6b",
            )

        confirmed_pos = [s for s in sku_analytics if s.line_count > 0 and s.total_revenue > 0]
        if len(confirmed_pos) >= 2:
            paths["sku_revenue_concentration"] = self._plot_revenue_concentration(
                charts_dir / "05_sku_revenue_concentration.png",
                confirmed_skus=confirmed_pos,
            )

        if overall.raw_status_summaries:
            paths["sales_by_order_status"] = self._plot_status_distribution(
                charts_dir / "06_sales_by_order_status.png",
                overall=overall,
                unit_label=unit_label,
            )

        if vendor_analytics.supplier_breakdown:
            paths["vendor_comparison"] = self._plot_vendor_comparison(
                charts_dir / "07_vendor_revenue_comparison.png",
                vendor_analytics=vendor_analytics,
                unit_label=unit_label,
            )

        if segmentation.segment_summaries:
            paths["sku_segmentation"] = self._plot_segmentation(
                charts_dir / "08_sku_performance_segmentation.png",
                segmentation=segmentation,
            )

        return paths

    @staticmethod
    def _save_fig(fig: plt.Figure, out_path: Path) -> str:
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return str(out_path)

    def _plot_revenue_trend(
        self,
        out_path: Path,
        *,
        trends: SalesTrendsReport,
        unit_label: str,
        is_filtered: bool,
    ) -> str:
        dates = [pt.period_start for pt in trends.daily_series]
        revs = [float(pt.revenue) for pt in trends.daily_series]

        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.bar(dates, revs, width=0.72, color="#6ea8d6", alpha=0.85, label="Daily Gross Revenue")
        if len(revs) >= 7:
            rolling = [
                sum(revs[max(0, i - 6) : i + 1]) / len(revs[max(0, i - 6) : i + 1])
                for i in range(len(revs))
            ]
            ax.plot(dates, rolling, color="#0d3b66", linewidth=2.2, label="7-Day Rolling Avg")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(FuncFormatter(_num_formatter))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        suffix = " (Filtered Scope)" if is_filtered else ""
        ax.set_title(
            f"Completed Sales Revenue Trend ({trends.observation_period}){suffix}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_ylabel(unit_label)
        ax.set_xlabel("Order Date")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        return self._save_fig(fig, out_path)

    def _plot_units_trend(
        self,
        out_path: Path,
        *,
        trends: SalesTrendsReport,
        is_filtered: bool,
    ) -> str:
        dates = [pt.period_start for pt in trends.daily_series]
        units = [float(pt.units_sold) for pt in trends.daily_series]

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(dates, units, color="#2e7d6b", linewidth=1.8, marker="o", markersize=3)
        ax.fill_between(dates, units, color="#2e7d6b", alpha=0.15)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8)
        suffix = " (Filtered Scope)" if is_filtered else ""
        ax.set_title(
            f"Completed Units Sold Trend ({trends.observation_period}){suffix}",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_ylabel("Units Sold")
        ax.set_xlabel("Order Date")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        return self._save_fig(fig, out_path)

    def _plot_top_skus(
        self,
        out_path: Path,
        *,
        entries: list,
        metric: str,
        title: str,
        xlabel: str,
        color: str,
    ) -> str:
        ordered = list(reversed(entries))
        labels = [e.masked_sku for e in ordered]
        vals = [
            float(e.total_revenue) if metric == "revenue" else float(e.units_sold) for e in ordered
        ]

        fig, ax = plt.subplots(figsize=(9.5, max(3.5, 0.45 * len(labels) + 1.2)))
        bars = ax.barh(labels, vals, color=color)
        ax.set_xlim(left=0, right=(max(vals) * 1.18 if vals and max(vals) > 0 else 1.0))
        if metric == "revenue":
            ax.xaxis.set_major_formatter(FuncFormatter(_num_formatter))
        for bar, val in zip(bars, vals, strict=True):
            txt = f"{val:,.2f}" if metric == "revenue" else f"{int(val):,}"
            ax.text(
                bar.get_width() + (max(vals) * 0.015 if vals else 0.1),
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                fontsize=8,
            )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        return self._save_fig(fig, out_path)

    def _plot_revenue_concentration(
        self,
        out_path: Path,
        *,
        confirmed_skus: list[SKUAnalytics],
    ) -> str:
        ordered = sorted(confirmed_skus, key=lambda s: (-s.total_revenue, s.masked_sku))
        total_rev = sum((s.total_revenue for s in ordered), Decimal("0"))
        cum = Decimal("0")
        x_pcts: list[float] = [0.0]
        y_pcts: list[float] = [0.0]
        n = len(ordered)
        for idx, item in enumerate(ordered, start=1):
            cum += item.total_revenue
            x_pcts.append((idx / n) * 100.0)
            y_pcts.append(float((cum / total_rev) * Decimal("100")) if total_rev > 0 else 0.0)

        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        ax.plot(x_pcts, y_pcts, color="#1f5a8a", linewidth=2.2, label="Cumulative SKU Revenue")
        ax.plot(
            [0, 100], [0, 100], color="#888888", linestyle="--", linewidth=1.2, label="Equality"
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_title(
            f"Confirmed SKU Revenue Concentration Curve (n={n} revenue-generating SKUs)",
            fontsize=11.5,
            fontweight="bold",
        )
        ax.set_xlabel("Cumulative % of Ranked SKUs")
        ax.set_ylabel("Cumulative % of Gross Completed Revenue")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        return self._save_fig(fig, out_path)

    def _plot_status_distribution(
        self,
        out_path: Path,
        *,
        overall: OverallSalesMetrics,
        unit_label: str,
    ) -> str:
        statuses = overall.raw_status_summaries
        labels = [
            f"{s.status_label}\n({'Included' if s.included_in_completed_sales else 'Excluded'})"
            for s in statuses
        ]
        amounts = [float(s.total_amount) for s in statuses]
        colors = ["#2e7d6b" if s.included_in_completed_sales else "#c96f4a" for s in statuses]

        fig, ax = plt.subplots(figsize=(8.8, 4.6))
        bars = ax.bar(labels, amounts, color=colors, width=0.55)
        ax.set_ylim(bottom=0, top=(max(amounts) * 1.15 if amounts and max(amounts) > 0 else 1.0))
        ax.yaxis.set_major_formatter(FuncFormatter(_num_formatter))
        for bar, s in zip(bars, statuses, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max(amounts) * 0.015 if amounts else 0.1),
                f"{float(s.total_amount):,.2f}\n({s.line_count:,} lines)",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(
            "Sales Volume by Order Status (Completed vs Isolated Exclusions)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_ylabel(unit_label)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        return self._save_fig(fig, out_path)

    def _plot_vendor_comparison(
        self,
        out_path: Path,
        *,
        vendor_analytics: VendorAnalytics,
        unit_label: str,
    ) -> str:
        sup = list(reversed(vendor_analytics.supplier_breakdown[:10]))
        routes = list(reversed(vendor_analytics.fulfillment_route_breakdown))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        sup_names = [s.name for s in sup]
        sup_vals = [float(s.total_sales) for s in sup]
        ax1.barh(sup_names, sup_vals, color="#1f5a8a")
        ax1.set_xlim(left=0)
        ax1.xaxis.set_major_formatter(FuncFormatter(_num_formatter))
        ax1.set_title("Top 10 Suppliers (vendorType Column)", fontsize=11, fontweight="bold")
        ax1.set_xlabel(unit_label)
        ax1.grid(axis="x", linestyle="--", alpha=0.35)

        rt_names = [r.name for r in routes]
        rt_vals = [float(r.total_sales) for r in routes]
        ax2.barh(rt_names, rt_vals, color="#4a7c59")
        ax2.set_xlim(left=0)
        ax2.xaxis.set_major_formatter(FuncFormatter(_num_formatter))
        ax2.set_title("Fulfillment Routes (Vendor Column)", fontsize=11, fontweight="bold")
        ax2.set_xlabel(unit_label)
        ax2.grid(axis="x", linestyle="--", alpha=0.35)

        fig.suptitle(
            "Supplier & Fulfillment Route Revenue Comparison (Completed Sales)",
            fontsize=12,
            fontweight="bold",
        )
        return self._save_fig(fig, out_path)

    def _plot_segmentation(
        self,
        out_path: Path,
        *,
        segmentation: SKUPerformanceSegment,
    ) -> str:
        segs = segmentation.segment_summaries
        labels = [s.segment.value.replace("_", "\n") for s in segs]
        counts = [s.sku_count for s in segs]
        rev_shares = [float(s.revenue_contribution_pct) for s in segs]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        ax1.bar(labels, counts, color="#3b6e8c")
        ax1.set_ylim(bottom=0)
        ax1.set_title("SKU Count by Performance Segment", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Number of SKUs")
        plt.setp(ax1.get_xticklabels(), fontsize=7.5)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)

        ax2.bar(labels, rev_shares, color="#2e7d6b")
        ax2.set_ylim(0, 100)
        ax2.set_title("Revenue Contribution (%) by Segment", fontsize=11, fontweight="bold")
        ax2.set_ylabel("% of Gross Completed Sales")
        plt.setp(ax2.get_xticklabels(), fontsize=7.5)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)

        fig.suptitle(
            "Deterministic SKU Behavior Segmentation (Quantile + Recency Guard)",
            fontsize=12,
            fontweight="bold",
        )
        return self._save_fig(fig, out_path)
