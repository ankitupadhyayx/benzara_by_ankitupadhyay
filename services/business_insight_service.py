"""M07: Grounded executive business insights synthesis with strict metric verification."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from config import AppSettings
from schemas import (
    BusinessInsight,
    ConfidenceLevel,
    InsightCategory,
    InsightSource,
    InsightStatementType,
    LLMSalesInsightDraft,
    LLMSalesInsightsOutput,
    OrderAnalytics,
    OverallSalesMetrics,
    SalesAnomaliesReport,
    SalesDataQualityReport,
    SalesTrendsReport,
    ShippingAnalytics,
    SKUPerformanceSegment,
    SKURanking,
    VendorAnalytics,
)
from services.gemini_service import TextGenerationServiceProtocol
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError

_CURRENCY_SYMBOL_RE = re.compile(r"[$€£¥₹]")
_FORBIDDEN_UNSUPPORTED_CLAIMS_RE = re.compile(
    r"(?i)\b("
    r"profit\s+margin|net\s+margin|gross\s+margin|highest\s+profit|most\s+profitable|"
    r"inventory\s+shortage|out\s+of\s+stock|stockout|low\s+stock|"
    r"market\s+leader|industry\s+leader|best[\s-]selling\s+in\s+the\s+market|"
    r"caused\s+by\s+marketing|ad\s+spend\s+drove"
    r")\b"
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d[\d,]*(?:\.\d+)?)(?=%|\b)")


@dataclass(frozen=True)
class InsightGenerationOutcome:
    """Typed insight synthesis result plus LLM token/cost telemetry."""

    insights: list[BusinessInsight]
    source: InsightSource
    warnings: list[str]
    usage_summary: dict[str, int]
    estimated_cost_usd: Decimal | None


def load_sales_insight_prompts() -> tuple[str, str]:
    """Load versioned system and user prompt templates for M07 insights."""
    root = Path("prompts")
    sys_path = root / "sales_insight_system.txt"
    usr_path = root / "sales_insight_user_template.txt"
    sys_txt = (
        sys_path.read_text(encoding="utf-8")
        if sys_path.is_file()
        else "Generate strictly metric-grounded e-commerce sales business insights."
    )
    usr_txt = (
        usr_path.read_text(encoding="utf-8")
        if usr_path.is_file()
        else "OBSERVATION PERIOD: {observation_period}\n{analytics_payload_json}"
    )
    return sys_txt, usr_txt


def _collect_allowed_numbers(obj: Any) -> set[str]:
    """Extract normalized canonical numbers from deterministic payload."""
    allowed: set[str] = set()
    if isinstance(obj, dict):
        for v in obj.values():
            allowed.update(_collect_allowed_numbers(v))
    elif isinstance(obj, list):
        for item in obj:
            allowed.update(_collect_allowed_numbers(item))
    elif isinstance(obj, (int, float, Decimal)):
        s = str(obj)
        allowed.add(s)
        allowed.add(s.lstrip("-"))
        try:
            f = float(obj)
            allowed.add(f"{abs(f):.2f}")
            allowed.add(f"{abs(f):.1f}")
            allowed.add(f"{int(round(abs(f)))}")
        except (TypeError, ValueError):
            pass
    elif isinstance(obj, str):
        for m in _NUMBER_RE.findall(obj):
            allowed.add(m.replace(",", ""))
    return allowed


class BusinessInsightService:
    """Synthesizes validated BusinessInsights via Gemini with deterministic fallback."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        text_service: TextGenerationServiceProtocol | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._text_service = text_service
        self._logger = logger or logging.getLogger("benzara.business_insights")
        self._system_prompt, self._user_template = load_sales_insight_prompts()

    def build_structured_payload(
        self,
        *,
        overall: OverallSalesMetrics,
        orders: OrderAnalytics,
        rankings: SKURanking,
        segmentation: SKUPerformanceSegment,
        trends: SalesTrendsReport,
        vendors: VendorAnalytics,
        shipping: ShippingAnalytics,
        anomalies: SalesAnomaliesReport,
        quality: SalesDataQualityReport,
    ) -> dict[str, Any]:
        """Construct strictly privacy-safe, aggregated metric summary for LLM consumption."""
        top_rev = [
            {
                "rank": r.rank,
                "sku": r.masked_sku,
                "revenue": str(r.total_revenue),
                "units": str(r.units_sold),
                "orders": r.number_of_orders,
                "share_pct": str(r.revenue_contribution_pct),
            }
            for r in rankings.top_by_revenue[:5]
        ]
        top_units = [
            {
                "rank": r.rank,
                "sku": r.masked_sku,
                "units": str(r.units_sold),
                "revenue": str(r.total_revenue),
                "share_pct": str(r.units_contribution_pct),
            }
            for r in rankings.top_by_units[:5]
        ]
        statuses = [
            {
                "status": s.status_label,
                "category": s.status_category.value,
                "lines": s.line_count,
                "orders": s.distinct_order_count,
                "units": str(s.total_units),
                "amount": str(s.total_amount),
                "included": s.included_in_completed_sales,
            }
            for s in overall.raw_status_summaries
        ]
        top_suppliers = [
            {
                "supplier": v.name,
                "sales": str(v.total_sales),
                "share_pct": str(v.sales_share_pct),
                "orders": v.order_count,
                "skus": v.unique_skus,
            }
            for v in vendors.supplier_breakdown[:5]
        ]
        routes = [
            {
                "route": v.name,
                "sales": str(v.total_sales),
                "share_pct": str(v.sales_share_pct),
                "orders": v.order_count,
            }
            for v in vendors.fulfillment_route_breakdown
        ]
        carriers = [
            {
                "carrier": c.carrier_name,
                "lines": c.line_count,
                "orders": c.order_count,
                "sales": str(c.total_sales),
                "sales_share_pct": str(c.sales_share_pct),
                "median_price": str(c.median_unit_price_positive)
                if c.median_unit_price_positive
                else None,
            }
            for c in shipping.shipping_carrier_breakdown
        ]
        months = [
            {
                "month": m.period_key,
                "days_covered": m.calendar_days_covered,
                "days_expected": m.calendar_days_expected,
                "complete": m.is_complete_period,
                "revenue": str(m.revenue),
                "units": str(m.units_sold),
                "orders": m.order_count,
            }
            for m in trends.monthly_series
        ]
        comparisons = [
            {
                "name": c.comparison_name,
                "comparable": c.comparable,
                "baseline": c.baseline_period,
                "current": c.current_period,
                "baseline_revenue": str(c.baseline_revenue),
                "current_revenue": str(c.current_revenue),
                "revenue_pct_change": str(c.revenue_pct_change)
                if c.revenue_pct_change is not None
                else None,
                "caveat": c.caveat,
            }
            for c in trends.period_comparisons
        ]
        segments = [
            {
                "segment": s.segment.value,
                "sku_count": s.sku_count,
                "revenue_pct": str(s.revenue_contribution_pct),
                "units_pct": str(s.units_contribution_pct),
            }
            for s in segmentation.segment_summaries
        ]
        return {
            "observation_period": overall.observation_period,
            "currency_code": overall.currency_code,
            "currency_verified": overall.currency_verified,
            "is_filtered": overall.is_filtered,
            "overall": {
                "total_source_rows": overall.total_source_rows,
                "eligible_sales_rows": overall.eligible_sales_rows,
                "excluded_rows": overall.excluded_rows,
                "duplicate_candidate_rows": overall.duplicate_candidate_rows,
                "total_completed_orders": overall.total_completed_orders,
                "total_units_sold": str(overall.total_units_sold),
                "gross_sales_amount": str(overall.gross_sales_amount),
                "net_sales_supported": overall.net_sales_supported,
                "average_order_value": str(overall.average_order_value),
                "median_order_value": str(overall.median_order_value),
                "average_selling_price": str(overall.average_selling_price),
                "median_unit_price_positive": str(overall.median_unit_price_positive),
                "unique_skus_sold": overall.unique_skus_sold,
                "unique_skus_all_statuses": overall.unique_skus_all_statuses,
                "zero_price_eligible_lines": overall.zero_price_eligible_lines,
                "top_n_default": self._settings.sales_default_top_n,
            },
            "orders": {
                "multi_line_order_count": orders.multi_line_order_count,
                "multi_sku_order_count": orders.multi_sku_order_count,
                "unique_customer_references_completed": orders.unique_customer_references_completed,
                "repeat_customer_reference_count": orders.repeat_customer_reference_count,
            },
            "statuses": statuses,
            "top_skus_by_revenue": top_rev,
            "top_skus_by_units": top_units,
            "non_moving_sku_count": rankings.non_moving_sku_count,
            "zero_revenue_confirmed_sku_count": rankings.zero_revenue_confirmed_sku_count,
            "top_suppliers": top_suppliers,
            "top_10_supplier_sales_share_pct": str(vendors.top_10_supplier_sales_share_pct),
            "fulfillment_routes": routes,
            "carriers": carriers,
            "unmapped_carrier": {
                "lines": shipping.unmapped_carrier_lines,
                "orders": shipping.unmapped_carrier_orders,
                "sales": str(shipping.unmapped_carrier_sales),
                "sales_share_pct": str(shipping.unmapped_carrier_sales_share_pct),
            },
            "monthly_trends": months,
            "period_comparisons": comparisons,
            "segmentation_thresholds": {
                "revenue_threshold": str(segmentation.revenue_threshold),
                "units_threshold": str(segmentation.units_threshold),
            },
            "segments": segments,
            "anomalies_summary": {
                "total_anomalies": anomalies.total_anomalies_detected,
                "by_category": anomalies.counts_by_category,
            },
            "quality": {
                "valid_row_count": quality.valid_row_count,
                "excluded_row_count": quality.excluded_row_count,
                "warning_count": quality.warning_count,
                "error_count": quality.error_count,
            },
        }

    def generate_insights(
        self,
        *,
        overall: OverallSalesMetrics,
        orders: OrderAnalytics,
        rankings: SKURanking,
        segmentation: SKUPerformanceSegment,
        trends: SalesTrendsReport,
        vendors: VendorAnalytics,
        shipping: ShippingAnalytics,
        anomalies: SalesAnomaliesReport,
        quality: SalesDataQualityReport,
        dry_run: bool = False,
    ) -> InsightGenerationOutcome:
        """Generate verified insights via Gemini or fall back cleanly to deterministic insights."""
        payload = self.build_structured_payload(
            overall=overall,
            orders=orders,
            rankings=rankings,
            segmentation=segmentation,
            trends=trends,
            vendors=vendors,
            shipping=shipping,
            anomalies=anomalies,
            quality=quality,
        )
        warnings: list[str] = []
        usage = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cost: Decimal | None = None

        can_llm = (
            not dry_run
            and self._settings.sales_enable_llm_insights
            and self._text_service is not None
            and overall.total_source_rows > 0
        )

        if can_llm and self._text_service is not None:
            allowed_nums = _collect_allowed_numbers(payload)
            prompt = self._user_template.format(
                observation_period=overall.observation_period,
                currency_code=overall.currency_code,
                currency_verified=overall.currency_verified,
                is_filtered=overall.is_filtered,
                analytics_payload_json=json.dumps(payload, indent=2),
            )
            for attempt in range(2):
                try:
                    res = self._text_service.generate_structured(
                        sku="SALES_ANALYTICS",
                        system_instruction=self._system_prompt,
                        prompt=prompt,
                        response_schema=LLMSalesInsightsOutput,
                        temperature=0.1,
                    )
                    usage["prompt_tokens"] += res.prompt_tokens
                    usage["output_tokens"] += res.output_tokens
                    usage["total_tokens"] += res.total_tokens
                    if res.estimated_cost_usd is not None:
                        cost = (cost or Decimal("0")) + res.estimated_cost_usd

                    errs = self._validate_llm_drafts(
                        res.parsed.insights,
                        allowed_nums=allowed_nums,
                        currency_verified=overall.currency_verified,
                    )
                    if not errs:
                        converted = [
                            self._draft_to_insight(i + 1, draft, overall.observation_period)
                            for i, draft in enumerate(res.parsed.insights)
                        ]
                        return InsightGenerationOutcome(
                            insights=converted,
                            source=InsightSource.GEMINI_GROUNDED,
                            warnings=warnings,
                            usage_summary=usage,
                            estimated_cost_usd=cost,
                        )
                    self._logger.warning(
                        "LLM insight grounding check failed (attempt %d): %s", attempt + 1, errs
                    )
                    prompt = (
                        f"{prompt}\n\nPREVIOUS DRAFT REJECTED:\n{'; '.join(errs)}\n"
                        "Fix violations strictly using ONLY numbers present in the payload."
                    )
                    warnings.extend(errs)
                except (
                    TransientAPIError,
                    PermanentAPIError,
                    InvalidResponseError,
                ) as exc:
                    warnings.append(
                        f"Gemini insight generation unavailable ({exc}); used fallback."
                    )
                    self._logger.warning(
                        "Sales insight LLM unavailable; using deterministic fallback: %s", exc
                    )
                    break

        fallback = self.build_deterministic_fallback_insights(
            overall=overall,
            orders=orders,
            rankings=rankings,
            segmentation=segmentation,
            trends=trends,
            vendors=vendors,
            shipping=shipping,
            anomalies=anomalies,
            quality=quality,
        )
        return InsightGenerationOutcome(
            insights=fallback,
            source=InsightSource.DETERMINISTIC_FALLBACK,
            warnings=warnings,
            usage_summary=usage,
            estimated_cost_usd=cost,
        )

    @staticmethod
    def _validate_llm_drafts(
        drafts: list[LLMSalesInsightDraft],
        *,
        allowed_nums: set[str],
        currency_verified: bool,
    ) -> list[str]:
        errors: list[str] = []
        if len(drafts) < 3 or len(drafts) > 10:
            errors.append(f"Expected 3 to 10 insights, got {len(drafts)}.")
            return errors

        allowed_floats: list[float] = []
        for s in allowed_nums:
            try:
                allowed_floats.append(float(s))
            except ValueError:
                pass

        for idx, d in enumerate(drafts, start=1):
            if not d.supporting_metric_values:
                errors.append(f"Insight {idx} missing supporting_metric_values.")
                continue
            if len(d.title.strip()) < 5 or len(d.observation.strip()) < 15:
                errors.append(f"Insight {idx} title or observation is too brief.")
                continue
            try:
                InsightCategory(d.category.strip().lower())
            except ValueError:
                errors.append(f"Insight {idx} has unsupported category '{d.category}'.")
            try:
                InsightStatementType(d.statement_type.strip().upper())
            except ValueError:
                errors.append(f"Insight {idx} has unsupported statement_type '{d.statement_type}'.")
            try:
                ConfidenceLevel(d.confidence.strip().lower())
            except ValueError:
                errors.append(f"Insight {idx} has unsupported confidence '{d.confidence}'.")

            metric_vals_str = " ".join(m.metric_value for m in d.supporting_metric_values)
            corpus = (
                f"{d.title} {d.observation} {d.business_implication} {d.recommended_action} "
                f"{metric_vals_str}"
            )
            if _FORBIDDEN_UNSUPPORTED_CLAIMS_RE.search(corpus):
                errors.append(
                    f"Insight {idx} contains unsupported profit/inventory/market-leadership claim."
                )
            if not currency_verified and _CURRENCY_SYMBOL_RE.search(corpus):
                errors.append(
                    f"Insight {idx} injects unverified currency symbol when "
                    "currency is UNSPECIFIED."
                )
            # Check every number mentioned in observation & supporting_metric_values against payload
            check_text = f"{d.observation} {metric_vals_str}"
            for raw_num in _NUMBER_RE.findall(check_text):
                clean_num = raw_num.replace(",", "")
                if clean_num in allowed_nums:
                    continue
                # Allow small formatting tolerance against exact payload numbers
                try:
                    val = float(clean_num)
                except ValueError:
                    continue
                # Allow small ordinal integers like 1..10 referencing top-N ranks
                if val in {float(n) for n in range(1, 11)}:
                    continue
                matched = any(
                    abs(val - ref) <= max(0.05, abs(ref) * 0.005) for ref in allowed_floats
                )
                if not matched:
                    errors.append(
                        f"Insight {idx} cites unverified numeric value '{raw_num}' "
                        "not present in analytics payload."
                    )
        return errors

    def _draft_to_insight(
        self, idx: int, draft: LLMSalesInsightDraft, obs_period: str
    ) -> BusinessInsight:
        return BusinessInsight(
            insight_id=f"SINS-{idx:02d}",
            title=draft.title.strip(),
            category=InsightCategory(draft.category.strip().lower()),
            statement_type=InsightStatementType(draft.statement_type.strip().upper()),
            observation=draft.observation.strip(),
            supporting_metrics={
                m.metric_name.strip(): m.metric_value.strip()
                for m in draft.supporting_metric_values
                if m.metric_name.strip()
            },
            supporting_sku_or_group_refs=[
                r.strip() for r in draft.supporting_sku_or_group_refs if r.strip()
            ],
            observation_period=obs_period,
            evidence_references=[r.strip() for r in draft.evidence_references if r.strip()],
            confidence=ConfidenceLevel(draft.confidence.strip().lower()),
            business_implication=draft.business_implication.strip(),
            recommended_action=draft.recommended_action.strip(),
            source=InsightSource.GEMINI_GROUNDED,
            caveats=draft.caveats.strip() if draft.caveats else None,
            schema_version=self._settings.sales_schema_version,
        )

    def build_deterministic_fallback_insights(
        self,
        *,
        overall: OverallSalesMetrics,
        orders: OrderAnalytics,
        rankings: SKURanking,
        segmentation: SKUPerformanceSegment,
        trends: SalesTrendsReport,
        vendors: VendorAnalytics,
        shipping: ShippingAnalytics,
        anomalies: SalesAnomaliesReport,
        quality: SalesDataQualityReport,
    ) -> list[BusinessInsight]:
        """Generate audit-proof insights strictly citing computed metrics across A-F topics."""
        insights: list[BusinessInsight] = []
        obs = overall.observation_period
        ver = self._settings.sales_schema_version
        cur_tag = f" {overall.currency_code}" if overall.currency_verified else ""

        # 1. Revenue & Unconfirmed Exposure (OBSERVED_FACT)
        excl_lines = overall.excluded_rows
        excl_amt = overall.all_source_gross_amount - overall.gross_sales_amount
        insights.append(
            BusinessInsight(
                insight_id="SINS-01",
                title="Confirmed Revenue Baseline vs. Excluded Unfulfilled Exposure",
                category=InsightCategory.REVENUE,
                statement_type=InsightStatementType.OBSERVED_FACT,
                observation=(
                    f"Completed sales across [{obs}] total {overall.gross_sales_amount}{cur_tag} "
                    f"across {overall.total_units_sold} units and {overall.total_completed_orders} "
                    f"orders ({overall.eligible_sales_rows}/{overall.total_source_rows} rows), "
                    f"while {excl_lines} excluded rows account for {excl_amt}{cur_tag}."
                ),
                supporting_metrics={
                    "gross_sales_amount": str(overall.gross_sales_amount),
                    "total_units_sold": str(overall.total_units_sold),
                    "total_completed_orders": overall.total_completed_orders,
                    "excluded_rows": excl_lines,
                    "excluded_gross_amount": str(excl_amt),
                },
                supporting_sku_or_group_refs=["COMPLETED", "EXCLUDED_BUCKETS"],
                observation_period=obs,
                evidence_references=["overall_sales_metrics.json", "order_analytics.json"],
                confidence=ConfidenceLevel.HIGH,
                business_implication=(
                    "Including non-completed statuses would overstate confirmed sales; reporting "
                    "excludes net sales claims until discount and return credit fields exist."
                ),
                recommended_action=(
                    "Keep excluded status buckets separated in dashboards until ERP confirmation."
                ),
                source=InsightSource.DETERMINISTIC_FALLBACK,
                caveats=overall.net_sales_limitation,
                schema_version=ver,
            )
        )

        # 2. Top SKUs Revenue vs Volume Dynamics (OBSERVED_FACT)
        if rankings.top_by_revenue and rankings.top_by_units:
            top_r = rankings.top_by_revenue[0]
            top2_r = rankings.top_by_revenue[1] if len(rankings.top_by_revenue) > 1 else top_r
            insights.append(
                BusinessInsight(
                    insight_id="SINS-02",
                    title="SKU Revenue vs. Unit Velocity Divergence Across Leaders",
                    category=InsightCategory.SKU,
                    statement_type=InsightStatementType.OBSERVED_FACT,
                    observation=(
                        f"SKU {top_r.masked_sku} leads revenue ({top_r.total_revenue}{cur_tag}, "
                        f"{top_r.revenue_contribution_pct}% share) and volume "
                        f"({top_r.units_sold} units), while #{2} SKU {top2_r.masked_sku} "
                        f"generates {top2_r.total_revenue}{cur_tag} on {top2_r.units_sold} units "
                        f"(ASP={top2_r.average_selling_price}); {rankings.non_moving_sku_count} "
                        "SKUs recorded zero completed units."
                    ),
                    supporting_metrics={
                        "top_revenue_sku": top_r.masked_sku,
                        "top_revenue_amount": str(top_r.total_revenue),
                        "top_revenue_units": str(top_r.units_sold),
                        "second_revenue_sku": top2_r.masked_sku,
                        "second_revenue_amount": str(top2_r.total_revenue),
                        "non_moving_sku_count": rankings.non_moving_sku_count,
                    },
                    supporting_sku_or_group_refs=[top_r.masked_sku, top2_r.masked_sku],
                    observation_period=obs,
                    evidence_references=["sku_rankings.json", "sku_analytics.json"],
                    confidence=ConfidenceLevel.HIGH,
                    business_implication=(
                        "Revenue is driven by both high-velocity staples and higher-ASP items; "
                        "long-tail single-unit SKUs require inventory context before judgment."
                    ),
                    recommended_action=(
                        "Review stock availability and reorder cadence for top revenue "
                        "contributors without inferring product margin."
                    ),
                    source=InsightSource.DETERMINISTIC_FALLBACK,
                    caveats=rankings.performance_interpretation_caveat,
                    schema_version=ver,
                )
            )

        # 3. Order Value Distribution & Multi-Line Orders (OBSERVED_FACT)
        insights.append(
            BusinessInsight(
                insight_id="SINS-03",
                title="Order Value Skew and Multi-Line Fulfillment Structure",
                category=InsightCategory.ORDER,
                statement_type=InsightStatementType.OBSERVED_FACT,
                observation=(
                    f"Completed orders (n={orders.total_completed_orders}) show an AOV of "
                    f"{orders.average_order_value}{cur_tag} above the median order value of "
                    f"{orders.median_order_value}{cur_tag} (p90={orders.p90_order_value}), "
                    f"with {orders.multi_line_order_count} multi-line orders and "
                    f"{orders.multi_sku_order_count} multi-SKU orders."
                ),
                supporting_metrics={
                    "average_order_value": str(orders.average_order_value),
                    "median_order_value": str(orders.median_order_value),
                    "p90_order_value": str(orders.p90_order_value),
                    "multi_line_order_count": orders.multi_line_order_count,
                    "multi_sku_order_count": orders.multi_sku_order_count,
                },
                supporting_sku_or_group_refs=["orderId"],
                observation_period=obs,
                evidence_references=["order_analytics.json", "overall_sales_metrics.json"],
                confidence=ConfidenceLevel.HIGH,
                business_implication=(
                    "Preserving orderId grain avoids undercounting multi-line baskets; skewed "
                    "freight orders pull AOV well above the typical median order value."
                ),
                recommended_action=(
                    "Track both median order value and AOV across parcel vs. freight shipments."
                ),
                source=InsightSource.DETERMINISTIC_FALLBACK,
                caveats=orders.customer_privacy_note,
                schema_version=ver,
            )
        )

        # 4. Supplier & Fulfillment Route Concentration (INFERENCE)
        if vendors.supplier_breakdown and vendors.fulfillment_route_breakdown:
            top_sup = vendors.supplier_breakdown[0]
            top_rt = vendors.fulfillment_route_breakdown[0]
            insights.append(
                BusinessInsight(
                    insight_id="SINS-04",
                    title="Supplier Concentration and Fulfillment Route Channel Split",
                    category=InsightCategory.VENDOR,
                    statement_type=InsightStatementType.INFERENCE,
                    observation=(
                        f"Top 10 suppliers contribute {vendors.top_10_supplier_sales_share_pct}% "
                        f"of sales (led by {top_sup.name} at {top_sup.total_sales}{cur_tag} / "
                        f"{top_sup.sales_share_pct}% across "
                        f"{vendors.unique_suppliers_completed} suppliers), while primary route "
                        f"'{top_rt.name}' accounts for {top_rt.sales_share_pct}% share."
                    ),
                    supporting_metrics={
                        "top_supplier": top_sup.name,
                        "top_supplier_sales": str(top_sup.total_sales),
                        "top_10_supplier_sales_share_pct": str(
                            vendors.top_10_supplier_sales_share_pct
                        ),
                        "top_fulfillment_route": top_rt.name,
                        "top_route_sales_share_pct": str(top_rt.sales_share_pct),
                    },
                    supporting_sku_or_group_refs=[top_sup.name, top_rt.name],
                    observation_period=obs,
                    evidence_references=["vendor_analytics.json"],
                    confidence=ConfidenceLevel.HIGH,
                    business_implication=(
                        "Disambiguating vendorType (supplier) from Vendor (warehouse route) stops "
                        "misattributing warehouse fulfillment share to product suppliers."
                    ),
                    recommended_action=(
                        "Review supplier concentration across the top 10 vendorType accounts."
                    ),
                    source=InsightSource.DETERMINISTIC_FALLBACK,
                    caveats=vendors.manufacturer_limitation_note,
                    schema_version=ver,
                )
            )

        # 5. Data Quality & Carrier / Status / Partial Period Caveats (OBSERVED_FACT)
        insights.append(
            BusinessInsight(
                insight_id="SINS-05",
                title="Unmapped Carrier Share, Unknown Status Exposure & Period Completeness",
                category=InsightCategory.DATA_QUALITY,
                statement_type=InsightStatementType.OBSERVED_FACT,
                observation=(
                    f"'Carrier Not Mapped' appears on {shipping.unmapped_carrier_lines} completed "
                    f"lines ({shipping.unmapped_carrier_sales}{cur_tag}, "
                    f"{shipping.unmapped_carrier_sales_share_pct}% of confirmed sales), anomalies "
                    f"total {anomalies.total_anomalies_detected}, and excluded rows total "
                    f"{quality.excluded_row_count}."
                ),
                supporting_metrics={
                    "unmapped_carrier_lines": shipping.unmapped_carrier_lines,
                    "unmapped_carrier_sales": str(shipping.unmapped_carrier_sales),
                    "unmapped_carrier_sales_share_pct": str(
                        shipping.unmapped_carrier_sales_share_pct
                    ),
                    "total_anomalies_detected": anomalies.total_anomalies_detected,
                    "excluded_row_count": quality.excluded_row_count,
                },
                supporting_sku_or_group_refs=["Carrier Not Mapped"],
                observation_period=obs,
                evidence_references=[
                    "shipping_analytics.json",
                    "sales_data_quality_report.json",
                    "sales_anomalies.json",
                ],
                confidence=ConfidenceLevel.HIGH,
                business_implication=(
                    "Keeping unmapped carrier rows avoids revenue undercounting, while partial "
                    "calendar months require explicit comparability gating in trend comparisons."
                ),
                recommended_action=(
                    "Audit unmapped shippingCarrier rules in WMS/ERP and document status codes."
                ),
                source=InsightSource.DETERMINISTIC_FALLBACK,
                caveats=trends.trend_reliability_note,
                schema_version=ver,
            )
        )

        # 6. Actionable Data & Merchandising Review Recommendation (RECOMMENDATION)
        if trends.period_comparisons:
            comp0 = trends.period_comparisons[0]
            insights.append(
                BusinessInsight(
                    insight_id="SINS-06",
                    title="Operational Actions: Carrier Mapping, Currency Metadata & SKU Review",
                    category=InsightCategory.RECOMMENDATION,
                    statement_type=InsightStatementType.RECOMMENDATION,
                    observation=(
                        f"Across comparable intervals ({comp0.comparison_name}: "
                        f"{comp0.baseline_revenue} vs {comp0.current_revenue}{cur_tag}), "
                        f"{overall.zero_price_eligible_lines} zero-price completed lines and "
                        "absent currency/cost fields constrain automated margin reporting."
                    ),
                    supporting_metrics={
                        "baseline_period": comp0.baseline_period,
                        "baseline_revenue": str(comp0.baseline_revenue),
                        "current_period": comp0.current_period,
                        "current_revenue": str(comp0.current_revenue),
                        "zero_price_eligible_lines": overall.zero_price_eligible_lines,
                    },
                    supporting_sku_or_group_refs=["zero_price_completed", "currency_metadata"],
                    observation_period=obs,
                    evidence_references=[
                        "sales_anomalies.json",
                        "monthly_sales_trends.json",
                        "weekly_sales_trends.json",
                    ],
                    confidence=ConfidenceLevel.MEDIUM,
                    business_implication=(
                        "Adding currency codes, return/discount flags, and catalog join keys "
                        "to ERP exports would unlock true net-revenue and margin analytics."
                    ),
                    recommended_action=(
                        "1) Confirm ERP semantics for unknown statuses; 2) Add ISO currency "
                        "column to exports; 3) Audit zero-price lines and unmapped carriers."
                    ),
                    source=InsightSource.DETERMINISTIC_FALLBACK,
                    caveats=(
                        "Recommendations address data and operational gaps only; no profit claimed."
                    ),
                    schema_version=ver,
                )
            )

        return insights
