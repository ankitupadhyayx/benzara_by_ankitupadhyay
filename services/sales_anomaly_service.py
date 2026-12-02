"""M06 Step 6: Explainable statistical & data-quality anomaly detection (no fraud claims)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from config import AppSettings
from schemas import (
    SalesAnomaliesReport,
    SalesAnomaly,
    SalesAnomalyCategory,
    SalesOrderStatusCategory,
    SeverityLevel,
)
from services.sales_aggregation_service import (
    decimal_median,
    decimal_percentile,
    decimal_sum,
    quantize_money,
)
from services.sales_quality_service import PreparedSalesDataset


class SalesAnomalyService:
    """Detects IQR/MAD statistical outliers, quality issues & pattern anomalies neutrally."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

    def detect_anomalies(
        self,
        prepared: PreparedSalesDataset,
        *,
        observation_period: str,
    ) -> SalesAnomaliesReport:
        """Scan eligible and non-eligible records for traceable explainable anomalies."""
        df = prepared.filtered_df
        schema_ver = self._settings.sales_schema_version
        anomalies: list[SalesAnomaly] = []
        seq = 0

        def _add(
            *,
            scope: str,
            category: SalesAnomalyCategory,
            metric: str,
            observed_value: str,
            reference_value: str,
            detection_method: str,
            explanation: str,
            severity: SeverityLevel,
            review_recommendation: str,
            included: bool,
            masked_sku: str | None = None,
            order_id: str | None = None,
            source_row: int | None = None,
        ) -> None:
            nonlocal seq
            seq += 1
            anomalies.append(
                SalesAnomaly(
                    anomaly_id=f"ANM-{seq:05d}",
                    scope=scope,  # type: ignore[arg-type]
                    category=category,
                    masked_sku=masked_sku,
                    order_id=order_id,
                    source_row=source_row,
                    metric=metric,
                    observed_value=observed_value,
                    reference_value=reference_value,
                    detection_method=detection_method,
                    explanation=explanation,
                    severity=severity,
                    review_recommendation=review_recommendation,
                    included_in_confirmed_analytics=included,
                    schema_version=schema_ver,
                )
            )

        if df.empty:
            return SalesAnomaliesReport(
                observation_period=observation_period,
                total_anomalies_detected=0,
                counts_by_category={},
                counts_by_severity={},
                sensitivity_summary={},
                anomalies=[],
                schema_version=schema_ver,
            )

        # 1. Record-level quality/return/adjustment anomalies (negative values, mismatches, zeros)
        for rec in df.to_dict(orient="records"):
            notes = rec.get("validation_notes") or []
            src_row = int(rec["source_row_index"])
            oid = rec.get("order_id")
            sku = rec.get("masked_sku")
            qty = rec.get("quantity")
            price = rec.get("unit_price")
            amt = rec.get("line_amount")
            st_cat = rec.get("order_status_category")

            if (
                "negative_quantity" in notes
                or "negative_amount" in notes
                or "negative_price" in notes
            ):
                _add(
                    scope="record",
                    category=SalesAnomalyCategory.POSSIBLE_RETURN_OR_ADJUSTMENT,
                    masked_sku=sku,
                    order_id=oid,
                    source_row=src_row,
                    metric="quantity / price / amount",
                    observed_value=f"qty={qty}, price={price}, amount={amt}",
                    reference_value=">= 0 expected for standard purchase lines",
                    detection_method="deterministic_sign_rule",
                    explanation=(
                        f"Negative numeric value recorded (status={rec.get('order_status_raw')}); "
                        "may represent a credit adjustment or return entry."
                    ),
                    severity=SeverityLevel.WARNING,
                    review_recommendation=(
                        "Verify whether row reflects an ERP credit memo or return."
                    ),
                    included=False,
                )
            if "amount_reconciliation_mismatch" in notes:
                _add(
                    scope="record",
                    category=SalesAnomalyCategory.DATA_QUALITY_ANOMALY,
                    masked_sku=sku,
                    order_id=oid,
                    source_row=src_row,
                    metric="line_amount vs quantity*price",
                    observed_value=str(amt),
                    reference_value=str(rec.get("expected_line_amount")),
                    detection_method=(
                        f"arithmetic_tolerance_{self._settings.sales_amount_tolerance}"
                    ),
                    explanation=(
                        "Source line amount diverges from quantity*price beyond tolerance; "
                        "may reflect unrecorded discount, surcharge, or truncation."
                    ),
                    severity=SeverityLevel.ERROR,
                    review_recommendation="Audit invoice line pricing/discount adjustments in ERP.",
                    included=False,
                )
            if (
                st_cat == SalesOrderStatusCategory.COMPLETED.value
                and price is not None
                and price == Decimal("0")
                and qty is not None
                and qty > 0
            ):
                _add(
                    scope="record",
                    category=SalesAnomalyCategory.DATA_QUALITY_ANOMALY,
                    masked_sku=sku,
                    order_id=oid,
                    source_row=src_row,
                    metric="unit_price",
                    observed_value="0.00",
                    reference_value="price > 0 for paid merchandise",
                    detection_method="deterministic_zero_price_check",
                    explanation=(
                        f"Completed order line has quantity={qty} with price=0.00 and amount=0.00 "
                        "(e.g., warranty part, promotional sample, or missing ERP price)."
                    ),
                    severity=SeverityLevel.WARNING,
                    review_recommendation=(
                        "Confirm if zero-price item is warranty/free-part replacement."
                    ),
                    included=True,
                )

        # 2. Eligible statistical outliers via Tukey IQR + MAD (amount, unit_price, quantity)
        elig_df = df[df["is_eligible_for_sales"]]
        if not elig_df.empty:
            elig_amounts = [a for a in elig_df["line_amount"].tolist() if a is not None]
            elig_qtys = [q for q in elig_df["quantity"].tolist() if q is not None]
            pos_prices = [
                p for p in elig_df["unit_price"].tolist() if p is not None and p > Decimal("0")
            ]

            outlier_row_indices: set[int] = set()
            outlier_amount_total = Decimal("0.00")

            # A. High line_amount statistical outliers (3xIQR upper fence isolates true spikes)
            if len(elig_amounts) >= 8:
                q1 = decimal_percentile(elig_amounts, 25.0)
                q3 = decimal_percentile(elig_amounts, 75.0)
                med_amt = decimal_median(elig_amounts)
                iqr = q3 - q1
                upper_fence = q3 + Decimal("3.0") * iqr
                high_rows = [
                    r
                    for r in elig_df.to_dict(orient="records")
                    if r["line_amount"] is not None and r["line_amount"] > upper_fence
                ]
                high_rows.sort(key=lambda r: -r["line_amount"])
                for r in high_rows:
                    outlier_row_indices.add(int(r["source_row_index"]))
                    outlier_amount_total += r["line_amount"]
                for r in high_rows[:25]:
                    _add(
                        scope="record",
                        category=SalesAnomalyCategory.STATISTICAL_OUTLIER,
                        masked_sku=r["masked_sku"],
                        order_id=r["order_id"],
                        source_row=int(r["source_row_index"]),
                        metric="line_amount",
                        observed_value=str(r["line_amount"]),
                        reference_value=(
                            f"median={med_amt}, Tukey_3xIQR_upper={quantize_money(upper_fence)}"
                        ),
                        detection_method="tukey_3x_iqr_upper_fence",
                        explanation=(
                            f"Completed line amount ({r['line_amount']}) exceeds typical range "
                            f"(Q1={q1}, median={med_amt}, Q3={q3}; extreme lines={len(high_rows)})."
                        ),
                        severity=SeverityLevel.INFO,
                        review_recommendation=(
                            "Review whether bulk wholesale qty or multi-piece freight item."
                        ),
                        included=True,
                    )

            # B. Unusually low unit prices (bottom extreme tail among positive prices)
            if len(pos_prices) >= 8:
                p_med = decimal_median(pos_prices)
                mad = decimal_median([abs(p - p_med) for p in pos_prices])
                low_thresh = max(Decimal("0.01"), min(Decimal("5.00"), p_med / Decimal("20")))
                low_p_rows = [
                    r
                    for r in elig_df.to_dict(orient="records")
                    if r["unit_price"] is not None and Decimal("0") < r["unit_price"] < low_thresh
                ]
                if low_p_rows:
                    sample_r = min(low_p_rows, key=lambda r: r["unit_price"])
                    _add(
                        scope="record",
                        category=SalesAnomalyCategory.UNUSUAL_SALES_PATTERN,
                        masked_sku=sample_r["masked_sku"],
                        order_id=sample_r["order_id"],
                        source_row=int(sample_r["source_row_index"]),
                        metric="low_positive_unit_price",
                        observed_value=(
                            f"{sample_r['unit_price']} (affected_lines={len(low_p_rows)})"
                        ),
                        reference_value=(
                            f"median={p_med}, MAD={mad}, thresh=<{quantize_money(low_thresh)}"
                        ),
                        detection_method="robust_median_mad_and_low_tail_check",
                        explanation=(
                            f"{len(low_p_rows)} completed line(s) have low positive unit price "
                            f"(<{quantize_money(low_thresh)}), likely parts mixed with furniture."
                        ),
                        severity=SeverityLevel.INFO,
                        review_recommendation=(
                            "Segregate spare-part/accessory SKUs from furniture ASP benchmarks."
                        ),
                        included=True,
                    )

            # C. Unusually high line quantity outliers (>= 10 when p99 <= 5)
            p99_qty = decimal_percentile(elig_qtys, 99.0) if elig_qtys else Decimal("1")
            qty_thresh = max(Decimal("10"), p99_qty * Decimal("2"))
            hi_qty_rows = [
                r
                for r in elig_df.to_dict(orient="records")
                if r["quantity"] is not None and r["quantity"] >= qty_thresh
            ]
            hi_qty_rows.sort(key=lambda r: -r["quantity"])
            for r in hi_qty_rows[:15]:
                _add(
                    scope="record",
                    category=SalesAnomalyCategory.STATISTICAL_OUTLIER,
                    masked_sku=r["masked_sku"],
                    order_id=r["order_id"],
                    source_row=int(r["source_row_index"]),
                    metric="quantity",
                    observed_value=str(r["quantity"]),
                    reference_value=f"p99_qty={p99_qty}, threshold>={qty_thresh}",
                    detection_method="percentile_quantity_threshold",
                    explanation=(
                        f"Line quantity ({r['quantity']}) is well above "
                        f"99th percentile ({p99_qty})."
                    ),
                    severity=SeverityLevel.INFO,
                    review_recommendation="Confirm bulk B2B multi-unit shipment accuracy.",
                    included=True,
                )

            # D. Sudden SKU daily volume/revenue spikes across SKUs with >= 3 active dates
            sku_daily: dict[str, dict[date, Decimal]] = {}
            for sku, dt, amt in zip(
                elig_df["masked_sku"].tolist(),
                elig_df["order_date"].tolist(),
                elig_df["line_amount"].tolist(),
                strict=True,
            ):
                if sku and isinstance(dt, date) and amt is not None:
                    d_map = sku_daily.setdefault(str(sku), {})
                    d_map[dt] = d_map.get(dt, Decimal("0")) + amt

            spike_candidates: list[tuple[str, date, Decimal, Decimal]] = []
            for sku, d_map in sku_daily.items():
                if len(d_map) < 3:
                    continue
                vals = list(d_map.values())
                med_s = decimal_median(vals)
                if med_s <= Decimal("0"):
                    continue
                mad_s = decimal_median([abs(v - med_s) for v in vals])
                spike_cut = max(med_s * Decimal("3.5"), med_s + Decimal("5") * mad_s)
                for dt, rev in d_map.items():
                    if rev > spike_cut and rev > Decimal("1000"):
                        spike_candidates.append((sku, dt, rev, med_s))
            spike_candidates.sort(key=lambda t: (-t[2], t[0]))
            for sku, dt, rev, med_s in spike_candidates[:10]:
                _add(
                    scope="sku",
                    category=SalesAnomalyCategory.UNUSUAL_SALES_PATTERN,
                    masked_sku=sku,
                    metric="daily_sku_revenue",
                    observed_value=f"{quantize_money(rev)} on {dt.isoformat()}",
                    reference_value=f"SKU active-day median={med_s}",
                    detection_method="sku_daily_mad_spike",
                    explanation=(
                        f"SKU '{sku}' recorded daily revenue {quantize_money(rev)} on {dt}, "
                        f"exceeding 3.5x its active-day median ({med_s})."
                    ),
                    severity=SeverityLevel.INFO,
                    review_recommendation="Check whether bulk PO/event drove single-day spike.",
                    included=True,
                )

            # E. Status / concentration anomaly (e.g., UNKNOWN statuses like 'OJ Shipping')
            unk_df = df[df["order_status_category"] == SalesOrderStatusCategory.UNKNOWN.value]
            if not unk_df.empty:
                unk_amt = decimal_sum(unk_df["line_amount"].tolist())
                unk_carriers = unk_df["shipping_carrier"].dropna().unique().tolist()
                _add(
                    scope="status",
                    category=SalesAnomalyCategory.UNUSUAL_SALES_PATTERN,
                    metric="unknown_order_status_exposure",
                    observed_value=f"{len(unk_df)} lines, total_amount={unk_amt}",
                    reference_value=(
                        "Recognized statuses (COMPLETED/PENDING/CANCELLED/RETURNED/REFUNDED)"
                    ),
                    detection_method="status_classification_and_concentration_check",
                    explanation=(
                        f"Unverified status bucket "
                        f"({unk_df['order_status_raw'].dropna().unique().tolist()}) "
                        f"accounts for {len(unk_df)} lines ({unk_amt} gross amount), "
                        f"concentrated in carrier(s) {unk_carriers}."
                    ),
                    severity=SeverityLevel.WARNING,
                    review_recommendation=(
                        "Confirm ERP definition of unknown status code before revenue use."
                    ),
                    included=False,
                )

            # Sensitivity comparison (with vs without outlier/zero-price lines)
            zp_count = sum(
                1
                for p, q in zip(
                    elig_df["unit_price"].tolist(), elig_df["quantity"].tolist(), strict=True
                )
                if p is not None and p == Decimal("0") and q is not None and q > 0
            )
            elig_total_rev = decimal_sum(elig_amounts)
            elig_total_units = sum(elig_qtys, Decimal("0"))
            non_outlier_rev = quantize_money(elig_total_rev - outlier_amount_total)
            sensitivity: dict[str, Any] = {
                "with_all_eligible_records": {
                    "eligible_lines": len(elig_df),
                    "total_units": str(elig_total_units),
                    "gross_sales_amount": str(elig_total_rev),
                },
                "excluding_3x_iqr_high_amount_outliers_only": {
                    "excluded_outlier_lines": len(outlier_row_indices),
                    "excluded_outlier_amount": str(quantize_money(outlier_amount_total)),
                    "remaining_gross_sales_amount": str(non_outlier_rev),
                },
                "zero_price_eligible_lines_retained_in_units": zp_count,
                "policy_note": (
                    "Statistical outliers remain INCLUDED in primary KPIs because high-value bulk "
                    "B2B/freight lines represent real sales; sensitivity totals appear alongside."
                ),
            }
        else:
            sensitivity = {"with_all_eligible_records": {"eligible_lines": 0}}

        by_cat: dict[str, int] = {}
        by_sev: dict[str, int] = {}
        for a in anomalies:
            by_cat[a.category.value] = by_cat.get(a.category.value, 0) + 1
            by_sev[a.severity.value] = by_sev.get(a.severity.value, 0) + 1

        return SalesAnomaliesReport(
            observation_period=observation_period,
            total_anomalies_detected=len(anomalies),
            counts_by_category=dict(sorted(by_cat.items())),
            counts_by_severity=dict(sorted(by_sev.items())),
            sensitivity_summary=sensitivity,
            anomalies=anomalies,
            schema_version=schema_ver,
        )
