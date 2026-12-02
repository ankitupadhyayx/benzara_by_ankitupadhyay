"""M06 Step 2: Deterministic Decimal & Pandas sales aggregation primitives."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import pandas as pd

from schemas import SKUAnalytics

TWO_DP = Decimal("0.01")


def quantize_money(value: Decimal) -> Decimal:
    """Round Decimal monetary values cleanly to 2 decimal places."""
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


def safe_div(numerator: Decimal, denominator: Decimal, *, scale: Decimal = TWO_DP) -> Decimal:
    """Safely divide Decimal values returning 0 when denominator <= 0."""
    if denominator <= Decimal("0"):
        return Decimal("0.00")
    return (numerator / denominator).quantize(scale, rounding=ROUND_HALF_UP)


def decimal_sum(values: list[Decimal | None]) -> Decimal:
    """Exact Decimal sum ignoring None values."""
    total = Decimal("0")
    for v in values:
        if v is not None:
            total += v
    return quantize_money(total)


def decimal_median(values: list[Decimal]) -> Decimal:
    """Exact Decimal median over a sorted non-empty list."""
    if not values:
        return Decimal("0.00")
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return quantize_money(ordered[mid])
    return quantize_money((ordered[mid - 1] + ordered[mid]) / Decimal("2"))


def decimal_percentile(values: list[Decimal], pct: float) -> Decimal:
    """Compute linear-interpolated Decimal percentile (pct in [0, 100])."""
    if not values:
        return Decimal("0.00")
    ordered = sorted(values)
    if len(ordered) == 1:
        return quantize_money(ordered[0])
    pos = (pct / 100.0) * (len(ordered) - 1)
    lo = int(pos)
    hi = min(len(ordered) - 1, lo + 1)
    frac = Decimal(str(pos - lo))
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * frac
    return quantize_money(val)


@dataclass(frozen=True)
class GroupAggregateRow:
    """Internal typed Decimal roll-up row returned by deterministic grouping."""

    key: str
    line_count: int
    order_count: int
    unique_skus: int
    units_sold: Decimal
    total_sales: Decimal
    positive_prices: list[Decimal]


class SalesAggregationService:
    """Deterministic Pandas + exact Decimal aggregation engine over PreparedSalesDataset."""

    def aggregate_group(self, df: pd.DataFrame, group_col: str) -> list[GroupAggregateRow]:
        """Group dataframe rows deterministically by group_col with exact Decimal sums."""
        if df.empty or group_col not in df.columns:
            return []

        buckets: dict[str, dict[str, Any]] = {}
        cols = zip(
            df[group_col].tolist(),
            df["order_id"].tolist(),
            df["masked_sku"].tolist(),
            df["quantity"].tolist(),
            df["unit_price"].tolist(),
            df["line_amount"].tolist(),
            strict=True,
        )
        for grp_raw, oid, sku, qty, price, amt in cols:
            key = str(grp_raw) if grp_raw is not None else "<MISSING>"
            slot = buckets.get(key)
            if slot is None:
                slot = {
                    "lines": 0,
                    "orders": set(),
                    "skus": set(),
                    "units": Decimal("0"),
                    "sales": Decimal("0"),
                    "pos_prices": [],
                }
                buckets[key] = slot
            slot["lines"] += 1
            if oid is not None:
                slot["orders"].add(str(oid))
            if sku is not None:
                slot["skus"].add(str(sku))
            if qty is not None:
                slot["units"] += qty
            if amt is not None:
                slot["sales"] += amt
            if price is not None and price > Decimal("0"):
                slot["pos_prices"].append(price)

        results = [
            GroupAggregateRow(
                key=key,
                line_count=data["lines"],
                order_count=len(data["orders"]),
                unique_skus=len(data["skus"]),
                units_sold=data["units"],
                total_sales=quantize_money(data["sales"]),
                positive_prices=data["pos_prices"],
            )
            for key, data in buckets.items()
        ]
        results.sort(key=lambda r: (-r.total_sales, -r.units_sold, r.key))
        return results

    def build_sku_analytics(
        self,
        scope_df: pd.DataFrame,
        *,
        currency_code: str = "UNSPECIFIED",
        schema_version: str = "v1.0.0",
    ) -> list[SKUAnalytics]:
        """Aggregate confirmed and non-confirmed SKU performance deterministically."""
        if scope_df.empty:
            return []

        eligible_df = scope_df[scope_df["is_eligible_for_sales"]]
        total_rev = decimal_sum(eligible_df["line_amount"].tolist())
        total_units = sum(
            (q for q in eligible_df["quantity"].tolist() if q is not None), Decimal("0")
        )

        sku_map: dict[str, dict[str, Any]] = {}
        rows_zip = zip(
            scope_df["masked_sku"].tolist(),
            scope_df["item_name"].tolist(),
            scope_df["order_id"].tolist(),
            scope_df["order_date"].tolist(),
            scope_df["quantity"].tolist(),
            scope_df["unit_price"].tolist(),
            scope_df["line_amount"].tolist(),
            scope_df["order_status_raw"].tolist(),
            scope_df["is_eligible_for_sales"].tolist(),
            strict=True,
        )
        for sku, item_name, oid, dt, qty, price, amt, st_raw, eligible in rows_zip:
            if not sku:
                continue
            slot = sku_map.get(sku)
            if slot is None:
                slot = {
                    "item_name": item_name,
                    "units": Decimal("0"),
                    "rev": Decimal("0"),
                    "orders": set(),
                    "lines": 0,
                    "dates": set(),
                    "non_conf_lines": 0,
                    "non_conf_statuses": {},
                    "zero_price_lines": 0,
                }
                sku_map[sku] = slot
            if slot["item_name"] is None and item_name is not None:
                slot["item_name"] = item_name

            if eligible:
                slot["lines"] += 1
                if oid is not None:
                    slot["orders"].add(str(oid))
                if isinstance(dt, date):
                    slot["dates"].add(dt)
                if qty is not None:
                    slot["units"] += qty
                if amt is not None:
                    slot["rev"] += amt
                if price is not None and price == Decimal("0") and qty is not None and qty > 0:
                    slot["zero_price_lines"] += 1
            else:
                slot["non_conf_lines"] += 1
                st_label = str(st_raw or "<MISSING>")
                slot["non_conf_statuses"][st_label] = slot["non_conf_statuses"].get(st_label, 0) + 1

        items: list[SKUAnalytics] = []
        for sku, d in sku_map.items():
            rev = quantize_money(d["rev"])
            units = d["units"]
            ord_cnt = len(d["orders"])
            dates_sorted = sorted(d["dates"])
            first_d = dates_sorted[0] if dates_sorted else None
            last_d = dates_sorted[-1] if dates_sorted else None
            span_days = ((last_d - first_d).days + 1) if (first_d and last_d) else 0
            avg_price = safe_div(rev, units) if units > Decimal("0") and d["lines"] > 0 else None
            avg_qty_order = safe_div(units, Decimal(ord_cnt)) if ord_cnt > 0 else Decimal("0.00")
            rev_share = (
                safe_div(rev * Decimal("100"), total_rev) if total_rev > 0 else Decimal("0.00")
            )
            unit_share = (
                safe_div(units * Decimal("100"), total_units)
                if total_units > 0
                else Decimal("0.00")
            )

            items.append(
                SKUAnalytics(
                    masked_sku=sku,
                    item_name=d["item_name"],
                    total_units=units,
                    total_revenue=rev,
                    order_count=ord_cnt,
                    line_count=d["lines"],
                    average_unit_selling_price=avg_price,
                    average_quantity_per_order=avg_qty_order,
                    first_observed_sale=first_d,
                    last_observed_sale=last_d,
                    active_selling_days=len(dates_sorted),
                    observation_span_days=span_days,
                    revenue_contribution_pct=rev_share,
                    units_contribution_pct=unit_share,
                    non_confirmed_line_count=d["non_conf_lines"],
                    non_confirmed_statuses=d["non_conf_statuses"],
                    zero_price_line_count=d["zero_price_lines"],
                    currency_code=currency_code,
                    schema_version=schema_version,
                )
            )

        items.sort(key=lambda s: (-s.total_revenue, -s.total_units, -s.order_count, s.masked_sku))
        return items

    def aggregate_orders_table(self, df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Aggregate valid lines per distinct order_id using Decimal arithmetic."""
        if df.empty:
            return {}

        orders: dict[str, dict[str, Any]] = {}
        rows_zip = zip(
            df["order_id"].tolist(),
            df["invoice_number"].tolist(),
            df["customer_reference_number"].tolist(),
            df["masked_sku"].tolist(),
            df["quantity"].tolist(),
            df["line_amount"].tolist(),
            strict=True,
        )
        for oid, inv, cref, sku, qty, amt in rows_zip:
            if not oid:
                continue
            slot = orders.get(oid)
            if slot is None:
                slot = {
                    "lines": 0,
                    "invoices": set(),
                    "skus": set(),
                    "cust_ref": cref,
                    "units": Decimal("0"),
                    "amount": Decimal("0"),
                }
                orders[oid] = slot
            slot["lines"] += 1
            if inv:
                slot["invoices"].add(str(inv))
            if sku:
                slot["skus"].add(str(sku))
            if qty is not None:
                slot["units"] += qty
            if amt is not None:
                slot["amount"] += amt

        for data in orders.values():
            data["amount"] = quantize_money(data["amount"])
        return orders
