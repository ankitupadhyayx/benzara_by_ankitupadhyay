"""M06 Step 3: Documented metric dictionary & deterministic Decimal sales KPIs."""

from __future__ import annotations

from collections import Counter
from datetime import date
from decimal import Decimal
from typing import Any

from config import AppSettings
from schemas import (
    CarrierMetric,
    OrderAnalytics,
    OverallSalesMetrics,
    SalesMetric,
    SalesOrderStatusCategory,
    SalesStatusSummary,
    ShippingAnalytics,
    VendorAnalytics,
    VendorGroupMetric,
)
from services.sales_aggregation_service import (
    GroupAggregateRow,
    SalesAggregationService,
    decimal_median,
    decimal_percentile,
    decimal_sum,
    quantize_money,
    safe_div,
)
from services.sales_quality_service import PreparedSalesDataset

_STATUS_HANDLING_POLICIES: dict[SalesOrderStatusCategory, tuple[bool, str]] = {
    SalesOrderStatusCategory.COMPLETED: (
        True,
        "Included in primary confirmed sales revenue, units, AOV, ASP, and SKU velocity.",
    ),
    SalesOrderStatusCategory.PENDING: (
        False,
        "Excluded from confirmed sales until order fulfillment completes; reported separately.",
    ),
    SalesOrderStatusCategory.CANCELLED: (
        False,
        "Excluded from confirmed sales to avoid inflating gross revenue; reported separately.",
    ),
    SalesOrderStatusCategory.RETURNED: (
        False,
        "Excluded from confirmed gross sales; isolated for return reconciliation.",
    ),
    SalesOrderStatusCategory.REFUNDED: (
        False,
        "Excluded from confirmed gross sales; isolated for refund reconciliation.",
    ),
    SalesOrderStatusCategory.UNKNOWN: (
        False,
        "Excluded from confirmed sales until ERP status meaning (e.g., 'OJ Shipping') is verified.",
    ),
}


class SalesMetricsService:
    """Computes documented Decimal KPIs, order/customer analytics, vendor & carrier breakdowns."""

    def __init__(
        self,
        settings: AppSettings,
        aggregation_service: SalesAggregationService | None = None,
    ) -> None:
        self._settings = settings
        self._agg = aggregation_service or SalesAggregationService()

    def build_metric_dictionary(
        self, *, currency_code: str, currency_verified: bool
    ) -> list[SalesMetric]:
        """Return formal business metric definitions matching actual dataset columns."""
        ver = self._settings.sales_metric_definition_version
        cur_note = (
            f"Verified single currency '{currency_code}'."
            if currency_verified
            else (
                "No currency column or currency symbol exists in workbook; figures represent "
                f"unlabeled monetary units ({currency_code}). Never silently mixes currencies."
            )
        )
        return [
            SalesMetric(
                metric_name="Gross Sales Amount (Completed)",
                business_definition=(
                    "Total line-item monetary amount across valid rows whose orderStatus maps to "
                    "COMPLETED ('Processed'). Does not subtract unavailable returns/discounts."
                ),
                formula="sum(amount for row in eligible_completed_rows) using Decimal",
                source_columns=["amount", "quantity", "price", "orderStatus"],
                inclusion_criteria="Valid rows with orderStatus category == COMPLETED.",
                exclusion_criteria=(
                    "Cancelled, Pending, OJ Shipping/Unknown, invalid numeric/date rows."
                ),
                null_handling=(
                    "Rows with null/invalid numeric amount are flagged ERROR and excluded."
                ),
                aggregation_level="Line-item summed via exact Decimal arithmetic.",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Cannot be labeled Net Sales because discounts, taxes, and refunds are absent."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Net Sales Amount",
                business_definition=(
                    "Gross sales minus returns, refunds, allowances, and sales discounts."
                ),
                formula="Unsupported -> null when return/discount/refund fields are absent",
                source_columns=["amount", "orderStatus"],
                inclusion_criteria="Requires verified discount, tax, and return credit columns.",
                exclusion_criteria="All rows unless dataset supports net derivation.",
                null_handling=(
                    "Explicitly set to null rather than aliasing gross sales as net revenue."
                ),
                aggregation_level="Ledger-level.",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Workbook lacks discount, tax, credit-memo, and refund adjustment columns."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Units Sold",
                business_definition="Total item quantity across eligible COMPLETED sales rows.",
                formula="sum(quantity for row in eligible_completed_rows)",
                source_columns=["quantity", "orderStatus"],
                inclusion_criteria=(
                    "Valid rows with orderStatus category == COMPLETED and quantity > 0."
                ),
                exclusion_criteria=(
                    "Non-completed statuses and invalid/negative/zero quantity lines."
                ),
                null_handling=(
                    "Null or non-finite quantities mark the row invalid and exclude it."
                ),
                aggregation_level="Line-item sum or per-SKU sum.",
                currency_assumptions="Dimensionless unit count (independent of currency).",
                known_limitations=(
                    "Bundles or multi-box shipments are counted per line quantity as recorded."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Total Completed Orders",
                business_definition=(
                    "Distinct count of orderId among valid COMPLETED rows (keeps multi-line)."
                ),
                formula="nunique(orderId for row in eligible_completed_rows)",
                source_columns=["orderId", "orderStatus"],
                inclusion_criteria="Valid COMPLETED rows with non-null string orderId.",
                exclusion_criteria=(
                    "Cancelled, Pending, Unknown/OJ Shipping orders and invalid rows."
                ),
                null_handling="Blank orderId rows are marked invalid and excluded.",
                aggregation_level="Distinct orderId.",
                currency_assumptions="Order count (independent of currency).",
                known_limitations=(
                    "Does not deduplicate multi-line orders by line; preserves order grain."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Average Order Value (AOV)",
                business_definition="Average gross monetary amount per distinct completed order.",
                formula="gross_sales_amount / total_completed_orders",
                source_columns=["orderId", "amount", "orderStatus"],
                inclusion_criteria="Valid COMPLETED orders summed to orderId grain.",
                exclusion_criteria=(
                    "Non-completed orders; returns 0.00 when total_completed_orders == 0."
                ),
                null_handling=(
                    "Requires positive denominator; returns Decimal('0.00') on empty scope."
                ),
                aggregation_level="Distinct orderId.",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Sensitive to bulk multi-line B2B orders; inspect alongside median order value."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Average Selling Price (ASP)",
                business_definition=(
                    "Quantity-weighted average selling price across eligible completed units sold."
                ),
                formula="gross_sales_amount / total_units_sold",
                source_columns=["amount", "quantity", "price", "orderStatus"],
                inclusion_criteria="Valid COMPLETED lines (quantity > 0).",
                exclusion_criteria="Non-completed statuses and zero-quantity lines.",
                null_handling=(
                    "Returns Decimal('0.00') when units==0; positive-price median shown separately."
                ),
                aggregation_level="Unit-weighted line or SKU level.",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Includes zero-price Processed lines; see positive-price median/mean alongside."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Revenue Contribution (%)",
                business_definition=(
                    "Share of total eligible COMPLETED gross sales contributed by one SKU or group."
                ),
                formula="(group_revenue / gross_sales_amount) * 100",
                source_columns=["amount", "Masked SKU", "vendorType", "shippingCarrier"],
                inclusion_criteria="Valid COMPLETED rows with positive total denominator.",
                exclusion_criteria="Returns 0.00% if gross_sales_amount <= 0.",
                null_handling="Safe zero division guard.",
                aggregation_level="Per SKU, supplier, fulfillment route, or shipping carrier.",
                currency_assumptions=cur_note,
                known_limitations="Percentages across groups sum to ~100.00% within rounding.",
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Supplier vs Fulfillment Route Attribution",
                business_definition=(
                    "Disambiguates 'vendorType' (supplier company name) from 'Vendor' "
                    "(warehouse fulfillment route such as WareHouse, Import, Closeout, DropShip)."
                ),
                formula="sum(amount), sum(quantity), nunique(orderId) by vendorType / Vendor",
                source_columns=["vendorType", "Vendor", "orderId", "amount", "quantity"],
                inclusion_criteria="Valid COMPLETED rows.",
                exclusion_criteria="Non-completed statuses.",
                null_handling="Missing values preserved explicitly as '<MISSING>'.",
                aggregation_level="Supplier (vendorType) and Fulfillment Route (Vendor).",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Dataset does not confirm whether vendorType is original manufacturer."
                ),
                metric_version=ver,
            ),
            SalesMetric(
                metric_name="Shipping Carrier Distribution",
                business_definition=(
                    "Order, line, unit, and gross sales distribution by shippingCarrier "
                    "(preserving 'Carrier Not Mapped')."
                ),
                formula="sum(amount), nunique(orderId) grouped by shippingCarrier",
                source_columns=["shippingCarrier", "orderId", "amount", "quantity"],
                inclusion_criteria="Valid COMPLETED rows.",
                exclusion_criteria="Does not drop 'Carrier Not Mapped'.",
                null_handling="Nulls marked '<MISSING>'; 'Carrier Not Mapped' retained verbatim.",
                aggregation_level="Shipping carrier code.",
                currency_assumptions=cur_note,
                known_limitations=(
                    "Carrier reflects freight mode (LTL vs parcel), not seller or product price."
                ),
                metric_version=ver,
            ),
        ]

    def compute_overall_metrics(self, prepared: PreparedSalesDataset) -> OverallSalesMetrics:
        """Compute full Decimal KPI roll-up across all records and completed sales."""
        df = prepared.filtered_df
        schema_ver = self._settings.sales_schema_version
        metric_ver = self._settings.sales_metric_definition_version

        if df.empty:
            return OverallSalesMetrics(
                observation_period="Empty scope",
                first_sales_date=None,
                last_sales_date=None,
                active_selling_days=0,
                calendar_span_days=0,
                total_source_rows=0,
                valid_rows=0,
                eligible_sales_rows=0,
                excluded_rows=0,
                duplicate_candidate_rows=0,
                all_source_units=Decimal("0"),
                all_source_gross_amount=Decimal("0.00"),
                total_completed_orders=0,
                total_units_sold=Decimal("0"),
                gross_sales_amount=Decimal("0.00"),
                net_sales_amount=None,
                net_sales_supported=False,
                net_sales_limitation=(
                    "Net sales cannot be computed: workbook contains no discount, tax, "
                    "return-credit, or refund adjustment columns."
                ),
                average_order_value=Decimal("0.00"),
                median_order_value=Decimal("0.00"),
                average_selling_price=Decimal("0.00"),
                median_unit_price_positive=Decimal("0.00"),
                mean_unit_price_positive=Decimal("0.00"),
                average_units_per_order=Decimal("0.00"),
                unique_skus_sold=0,
                unique_skus_all_statuses=0,
                unique_vendors_represented=0,
                unique_fulfillment_routes=0,
                currency_code=prepared.currency_code,
                currency_verified=prepared.currency_verified,
                multi_currency_detected=prepared.multi_currency_detected,
                gross_sales_by_currency={},
                is_filtered=prepared.is_filtered,
                applied_filters=prepared.applied_filters,
                metric_version=metric_ver,
                schema_version=schema_ver,
            )

        elig_df = df[df["is_eligible_for_sales"]]
        valid_dates = [d for d in elig_df["order_date"].tolist() if isinstance(d, date)]
        if not valid_dates:
            valid_dates = [d for d in df["order_date"].tolist() if isinstance(d, date)]

        first_d = min(valid_dates) if valid_dates else None
        last_d = max(valid_dates) if valid_dates else None
        active_days = len(set(valid_dates))
        span_days = ((last_d - first_d).days + 1) if (first_d and last_d) else 0
        obs_period = (
            f"{first_d.isoformat()} to {last_d.isoformat()}"
            if (first_d and last_d)
            else "No valid dates"
        )

        all_units = sum((q for q in df["quantity"].tolist() if q is not None), Decimal("0"))
        all_gross = decimal_sum(df["line_amount"].tolist())

        # Eligible completed KPIs
        gross_sales = decimal_sum(elig_df["line_amount"].tolist())
        units_sold = sum((q for q in elig_df["quantity"].tolist() if q is not None), Decimal("0"))
        completed_orders = self._agg.aggregate_orders_table(elig_df)
        n_completed_orders = len(completed_orders)

        order_totals = [v["amount"] for v in completed_orders.values()]
        aov = safe_div(gross_sales, Decimal(n_completed_orders))
        med_ov = decimal_median(order_totals)
        asp = safe_div(gross_sales, units_sold)
        avg_units_order = safe_div(units_sold, Decimal(n_completed_orders))

        pos_prices = [
            p for p in elig_df["unit_price"].tolist() if p is not None and p > Decimal("0")
        ]
        med_pos_price = decimal_median(pos_prices)
        mean_pos_price = (
            safe_div(decimal_sum(pos_prices), Decimal(len(pos_prices)))
            if pos_prices
            else Decimal("0.00")
        )

        zp_mask = elig_df["unit_price"].map(lambda p: p is not None and p == Decimal("0"))
        zp_df = elig_df[zp_mask] if not elig_df.empty else elig_df
        zp_lines = len(zp_df)
        zp_units = sum((q for q in zp_df["quantity"].tolist() if q is not None), Decimal("0"))

        # Currency-separated rollups (never mixes distinct ISO codes implicitly)
        by_cur: dict[str, Decimal] = {}
        for cur, amt in zip(
            elig_df["currency_code"].tolist(), elig_df["line_amount"].tolist(), strict=True
        ):
            if amt is not None:
                c_key = str(cur or "UNSPECIFIED")
                by_cur[c_key] = quantize_money(by_cur.get(c_key, Decimal("0")) + amt)

        # Raw & standardized status reconciliations summing cleanly to total_source_rows
        total_rows = len(df)
        raw_groups = self._build_status_summaries(df, col="order_status_raw", total_rows=total_rows)
        cat_groups = self._build_status_summaries(
            df, col="order_status_category", total_rows=total_rows
        )

        return OverallSalesMetrics(
            observation_period=obs_period,
            first_sales_date=first_d,
            last_sales_date=last_d,
            active_selling_days=active_days,
            calendar_span_days=span_days,
            total_source_rows=total_rows,
            valid_rows=int(df["is_valid"].sum()),
            eligible_sales_rows=len(elig_df),
            excluded_rows=total_rows - len(elig_df),
            duplicate_candidate_rows=int(df["is_duplicate_candidate"].sum()),
            all_source_units=all_units,
            all_source_gross_amount=all_gross,
            total_completed_orders=n_completed_orders,
            total_units_sold=units_sold,
            gross_sales_amount=gross_sales,
            net_sales_amount=None,
            net_sales_supported=False,
            net_sales_limitation=(
                "Net sales cannot be reliably derived: source workbook contains line-item gross "
                "'amount' with no discount, sales tax, return credit, or refund columns."
            ),
            average_order_value=aov,
            median_order_value=med_ov,
            average_selling_price=asp,
            median_unit_price_positive=med_pos_price,
            mean_unit_price_positive=mean_pos_price,
            average_units_per_order=avg_units_order,
            unique_skus_sold=int(elig_df["masked_sku"].dropna().nunique())
            if not elig_df.empty
            else 0,
            unique_skus_all_statuses=int(df["masked_sku"].dropna().nunique()),
            unique_vendors_represented=(
                int(
                    elig_df.loc[elig_df["supplier_name"] != "<MISSING>", "supplier_name"]
                    .dropna()
                    .nunique()
                )
                if not elig_df.empty
                else 0
            ),
            unique_fulfillment_routes=(
                int(
                    elig_df.loc[elig_df["fulfillment_route"] != "<MISSING>", "fulfillment_route"]
                    .dropna()
                    .nunique()
                )
                if not elig_df.empty
                else 0
            ),
            currency_code=prepared.currency_code,
            currency_verified=prepared.currency_verified,
            multi_currency_detected=prepared.multi_currency_detected,
            gross_sales_by_currency=dict(sorted(by_cur.items())),
            zero_price_eligible_lines=zp_lines,
            zero_price_eligible_units=zp_units,
            status_category_summaries=cat_groups,
            raw_status_summaries=raw_groups,
            is_filtered=prepared.is_filtered,
            applied_filters=prepared.applied_filters,
            metric_version=metric_ver,
            schema_version=schema_ver,
        )

    def _build_status_summaries(
        self, df: Any, *, col: str, total_rows: int
    ) -> list[SalesStatusSummary]:
        buckets: dict[str, dict[str, Any]] = {}
        for st_val, st_cat, oid, qty, amt in zip(
            df[col].tolist(),
            df["order_status_category"].tolist(),
            df["order_id"].tolist(),
            df["quantity"].tolist(),
            df["line_amount"].tolist(),
            strict=True,
        ):
            key = str(st_val or "<MISSING>")
            slot = buckets.get(key)
            if slot is None:
                slot = {
                    "cat": SalesOrderStatusCategory(st_cat),
                    "lines": 0,
                    "orders": set(),
                    "units": Decimal("0"),
                    "amt": Decimal("0"),
                }
                buckets[key] = slot
            slot["lines"] += 1
            if oid is not None:
                slot["orders"].add(str(oid))
            if qty is not None:
                slot["units"] += qty
            if amt is not None:
                slot["amt"] += amt

        out: list[SalesStatusSummary] = []
        for label, d in buckets.items():
            included, policy = _STATUS_HANDLING_POLICIES[d["cat"]]
            share = (
                safe_div(Decimal(d["lines"]) * Decimal("100"), Decimal(total_rows))
                if total_rows > 0
                else Decimal("0.00")
            )
            out.append(
                SalesStatusSummary(
                    status_label=label,
                    status_category=d["cat"],
                    line_count=d["lines"],
                    distinct_order_count=len(d["orders"]),
                    total_units=d["units"],
                    total_amount=quantize_money(d["amt"]),
                    share_of_lines_pct=share,
                    included_in_completed_sales=included,
                    handling_policy=policy,
                    schema_version=self._settings.sales_schema_version,
                )
            )
        out.sort(key=lambda s: (-s.line_count, s.status_label))
        return out

    def compute_order_analytics(
        self, prepared: PreparedSalesDataset, *, overall: OverallSalesMetrics
    ) -> OrderAnalytics:
        """Compute order-level distribution and privacy-safe customerReferenceNumber metrics."""
        df = prepared.filtered_df
        elig_df = df[df["is_eligible_for_sales"]]

        orders_all = self._agg.aggregate_orders_table(df)
        orders_elig = self._agg.aggregate_orders_table(elig_df)

        # Orders by status category & raw status
        cat_orders: dict[str, set[str]] = {}
        raw_orders: dict[str, set[str]] = {}
        for oid, st_cat, st_raw in zip(
            df["order_id"].tolist(),
            df["order_status_category"].tolist(),
            df["order_status_raw"].tolist(),
            strict=True,
        ):
            if not oid:
                continue
            cat_orders.setdefault(str(st_cat), set()).add(str(oid))
            raw_orders.setdefault(str(st_raw), set()).add(str(oid))

        order_vals = [v["amount"] for v in orders_elig.values()]
        total_comp = len(orders_elig)

        multi_line = sum(1 for v in orders_elig.values() if v["lines"] > 1)
        multi_sku = sum(1 for v in orders_elig.values() if len(v["skus"]) > 1)
        multi_inv = sum(1 for v in orders_all.values() if len(v["invoices"]) > 1)
        max_lines = max((v["lines"] for v in orders_elig.values()), default=0)

        line_dist = Counter(
            "1_line" if v["lines"] == 1 else ("2_3_lines" if v["lines"] <= 3 else "4_plus_lines")
            for v in orders_elig.values()
        )
        unit_dist = Counter(
            "1_unit"
            if v["units"] == 1
            else (
                "2_units"
                if v["units"] == 2
                else ("3_5_units" if v["units"] <= 5 else "6_plus_units")
            )
            for v in orders_elig.values()
        )

        # Privacy-safe customerReferenceNumber aggregation (NEVER Customer Name!)
        cust_ref_all: set[str] = set()
        cust_ref_orders: dict[str, set[str]] = {}
        cust_ref_rev: dict[str, Decimal] = {}
        for oid, data in orders_elig.items():
            cref = data["cust_ref"]
            if cref:
                cust_ref_orders.setdefault(str(cref), set()).add(oid)
                cust_ref_rev[str(cref)] = quantize_money(
                    cust_ref_rev.get(str(cref), Decimal("0")) + data["amount"]
                )
        for cref in df["customer_reference_number"].dropna().tolist():
            cust_ref_all.add(str(cref))

        repeat_refs = sum(1 for oids in cust_ref_orders.values() if len(oids) > 1)
        n_comp_refs = len(cust_ref_orders)
        avg_orders_per_ref = (
            safe_div(Decimal(total_comp), Decimal(n_comp_refs))
            if n_comp_refs > 0
            else Decimal("0.00")
        )
        top_10_ref_rev = sum(sorted(cust_ref_rev.values(), reverse=True)[:10], Decimal("0"))
        top_10_ref_share = (
            safe_div(top_10_ref_rev * Decimal("100"), overall.gross_sales_amount)
            if overall.gross_sales_amount > 0
            else Decimal("0.00")
        )

        return OrderAnalytics(
            observation_period=overall.observation_period,
            total_orders_all_statuses=len(orders_all),
            total_completed_orders=total_comp,
            completed_line_count=len(elig_df),
            orders_by_status_category={k: len(v) for k, v in sorted(cat_orders.items())},
            orders_by_raw_status={k: len(v) for k, v in sorted(raw_orders.items())},
            average_order_value=overall.average_order_value,
            median_order_value=overall.median_order_value,
            min_order_value=quantize_money(min(order_vals)) if order_vals else Decimal("0.00"),
            max_order_value=quantize_money(max(order_vals)) if order_vals else Decimal("0.00"),
            p90_order_value=decimal_percentile(order_vals, 90.0),
            average_units_per_order=overall.average_units_per_order,
            average_sales_per_order=overall.average_order_value,
            multi_line_order_count=multi_line,
            multi_sku_order_count=multi_sku,
            multi_invoice_order_count=multi_inv,
            max_lines_per_order=max_lines,
            order_line_count_distribution=dict(sorted(line_dist.items())),
            order_units_distribution=dict(sorted(unit_dist.items())),
            unique_customer_references_completed=n_comp_refs,
            unique_customer_references_all=len(cust_ref_all),
            repeat_customer_reference_count=repeat_refs,
            orders_per_customer_ref_avg=avg_orders_per_ref,
            top_10_customer_ref_revenue_share_pct=top_10_ref_share,
            customer_privacy_note=(
                "Customer Name values are omitted from analytics reports for privacy. Repeat/LTV "
                "metrics reflect customerReferenceNumber across 62 days only (B2B/PO order refs, "
                "not verified end-consumer lifetime purchase history)."
            ),
            metric_version=self._settings.sales_metric_definition_version,
            schema_version=self._settings.sales_schema_version,
        )

    def compute_vendor_analytics(
        self, prepared: PreparedSalesDataset, *, overall: OverallSalesMetrics
    ) -> VendorAnalytics:
        """Compute Supplier (`vendorType`) and Fulfillment Route (`Vendor`) breakdowns."""
        elig_df = prepared.filtered_df[prepared.filtered_df["is_eligible_for_sales"]]
        supplier_rows = self._agg.aggregate_group(elig_df, "supplier_name")
        route_rows = self._agg.aggregate_group(elig_df, "fulfillment_route")

        def _to_vendor_metrics(rows: list[GroupAggregateRow]) -> list[VendorGroupMetric]:
            out: list[VendorGroupMetric] = []
            for r in rows:
                asp = safe_div(r.total_sales, r.units_sold) if r.units_sold > 0 else None
                sales_share = (
                    safe_div(r.total_sales * Decimal("100"), overall.gross_sales_amount)
                    if overall.gross_sales_amount > 0
                    else Decimal("0.00")
                )
                order_share = (
                    safe_div(
                        Decimal(r.order_count) * Decimal("100"),
                        Decimal(overall.total_completed_orders),
                    )
                    if overall.total_completed_orders > 0
                    else Decimal("0.00")
                )
                out.append(
                    VendorGroupMetric(
                        name=r.key,
                        line_count=r.line_count,
                        order_count=r.order_count,
                        unique_skus=r.unique_skus,
                        units_sold=r.units_sold,
                        total_sales=r.total_sales,
                        average_selling_price=asp,
                        sales_share_pct=sales_share,
                        order_share_pct=order_share,
                    )
                )
            return out

        suppliers = _to_vendor_metrics(supplier_rows)
        routes = _to_vendor_metrics(route_rows)
        top10_sum = sum((s.total_sales for s in suppliers[:10]), Decimal("0"))
        top10_share = (
            safe_div(top10_sum * Decimal("100"), overall.gross_sales_amount)
            if overall.gross_sales_amount > 0
            else Decimal("0.00")
        )

        return VendorAnalytics(
            observation_period=overall.observation_period,
            unique_suppliers_completed=sum(1 for s in suppliers if s.name != "<MISSING>"),
            unique_fulfillment_routes_completed=sum(1 for r in routes if r.name != "<MISSING>"),
            vendor_column_semantics=(
                "In the sales sheet, 'vendorType' holds supplier company names and 'Vendor' holds "
                "warehouse routes (WareHouse, Import, Closeout, DropShip, SecondWarehouse)."
            ),
            manufacturer_limitation_note=(
                "Supplier entities reflect recorded vendor accounts; dataset cannot prove "
                "whether each vendorType is the original factory manufacturer vs. importer."
            ),
            top_10_supplier_sales_share_pct=top10_share,
            supplier_breakdown=suppliers,
            fulfillment_route_breakdown=routes,
            schema_version=self._settings.sales_schema_version,
        )

    def compute_shipping_analytics(
        self, prepared: PreparedSalesDataset, *, overall: OverallSalesMetrics
    ) -> ShippingAnalytics:
        """Compute deterministic logistics breakdown preserving unmapped carriers."""
        elig_df = prepared.filtered_df[prepared.filtered_df["is_eligible_for_sales"]]
        carrier_rows = self._agg.aggregate_group(elig_df, "shipping_carrier")

        metrics: list[CarrierMetric] = []
        unmapped_lines = 0
        unmapped_orders = 0
        unmapped_units = Decimal("0")
        unmapped_sales = Decimal("0.00")

        for r in carrier_rows:
            is_unmapped = r.key in {"Carrier Not Mapped", "<MISSING>"}
            order_share = (
                safe_div(
                    Decimal(r.order_count) * Decimal("100"), Decimal(overall.total_completed_orders)
                )
                if overall.total_completed_orders > 0
                else Decimal("0.00")
            )
            sales_share = (
                safe_div(r.total_sales * Decimal("100"), overall.gross_sales_amount)
                if overall.gross_sales_amount > 0
                else Decimal("0.00")
            )
            med_p = decimal_median(r.positive_prices) if r.positive_prices else None
            mean_p = (
                safe_div(decimal_sum(r.positive_prices), Decimal(len(r.positive_prices)))
                if r.positive_prices
                else None
            )
            metrics.append(
                CarrierMetric(
                    carrier_name=r.key,
                    line_count=r.line_count,
                    order_count=r.order_count,
                    units_sold=r.units_sold,
                    total_sales=r.total_sales,
                    order_share_pct=order_share,
                    sales_share_pct=sales_share,
                    median_unit_price_positive=med_p,
                    mean_unit_price_positive=mean_p,
                    is_unmapped=is_unmapped,
                )
            )
            if is_unmapped:
                unmapped_lines += r.line_count
                unmapped_orders += r.order_count
                unmapped_units += r.units_sold
                unmapped_sales = quantize_money(unmapped_sales + r.total_sales)

        unmapped_order_share = (
            safe_div(
                Decimal(unmapped_orders) * Decimal("100"), Decimal(overall.total_completed_orders)
            )
            if overall.total_completed_orders > 0
            else Decimal("0.00")
        )
        unmapped_sales_share = (
            safe_div(unmapped_sales * Decimal("100"), overall.gross_sales_amount)
            if overall.gross_sales_amount > 0
            else Decimal("0.00")
        )

        return ShippingAnalytics(
            observation_period=overall.observation_period,
            carrier_disclaimer=(
                "shippingCarrier reflects outbound logistics mode (e.g., LTL freight vs FEDX/UPSN "
                "parcel) and NOT the seller, manufacturer, or product cost; 'Carrier Not Mapped' "
                "records are preserved verbatim without heuristic reassignment."
            ),
            total_completed_orders=overall.total_completed_orders,
            unmapped_carrier_lines=unmapped_lines,
            unmapped_carrier_orders=unmapped_orders,
            unmapped_carrier_units=unmapped_units,
            unmapped_carrier_sales=unmapped_sales,
            unmapped_carrier_order_share_pct=unmapped_order_share,
            unmapped_carrier_sales_share_pct=unmapped_sales_share,
            shipping_carrier_breakdown=metrics,
            schema_version=self._settings.sales_schema_version,
        )
