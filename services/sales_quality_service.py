"""M06 Step 1: Deterministic sales cleaning, validation, profiling & data-quality audit."""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

import pandas as pd

from config import AppSettings
from schemas import (
    SalesDataProfile,
    SalesDataQualityIssue,
    SalesDataQualityReport,
    SalesOrderStatusCategory,
    SalesRecord,
    SeverityLevel,
)

DEFAULT_STATUS_CATEGORY_MAP: dict[str, SalesOrderStatusCategory] = {
    "processed": SalesOrderStatusCategory.COMPLETED,
    "completed": SalesOrderStatusCategory.COMPLETED,
    "complete": SalesOrderStatusCategory.COMPLETED,
    "shipped": SalesOrderStatusCategory.COMPLETED,
    "delivered": SalesOrderStatusCategory.COMPLETED,
    "fulfilled": SalesOrderStatusCategory.COMPLETED,
    "invoiced": SalesOrderStatusCategory.COMPLETED,
    "pending": SalesOrderStatusCategory.PENDING,
    "open": SalesOrderStatusCategory.PENDING,
    "processing": SalesOrderStatusCategory.PENDING,
    "on hold": SalesOrderStatusCategory.PENDING,
    "hold": SalesOrderStatusCategory.PENDING,
    "cancelled": SalesOrderStatusCategory.CANCELLED,
    "canceled": SalesOrderStatusCategory.CANCELLED,
    "void": SalesOrderStatusCategory.CANCELLED,
    "voided": SalesOrderStatusCategory.CANCELLED,
    "returned": SalesOrderStatusCategory.RETURNED,
    "return": SalesOrderStatusCategory.RETURNED,
    "rma": SalesOrderStatusCategory.RETURNED,
    "refunded": SalesOrderStatusCategory.REFUNDED,
    "refund": SalesOrderStatusCategory.REFUNDED,
    "credited": SalesOrderStatusCategory.REFUNDED,
}

_ISO_CUR_RE = re.compile(r"^[A-Z]{3}$")

_BUSINESS_DUP_COLS: tuple[str, ...] = (
    "orderDate_iso",
    "order_id",
    "invoice_number",
    "customer_reference_number",
    "item_name",
    "masked_sku",
    "qty_str",
    "price_str",
    "amount_str",
    "order_status_raw",
    "shipping_carrier",
    "fulfillment_route",
    "supplier_name",
)


@dataclass
class PreparedSalesDataset:
    """Normalized, audited sales ledger ready for deterministic M06 aggregations."""

    sheet_name: str
    full_df: pd.DataFrame
    filtered_df: pd.DataFrame
    records_sample: list[SalesRecord]
    data_profile: SalesDataProfile
    quality_report: SalesDataQualityReport
    currency_code: str
    currency_verified: bool
    multi_currency_detected: bool
    is_filtered: bool
    applied_filters: dict[str, Any]


def _is_blank(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and (math.isnan(val) or pd.isna(val)):
        return True
    if pd.isna(val) is True:
        return True
    if isinstance(val, str) and val.strip() == "":
        return True
    return False


def coerce_identifier_str(val: Any) -> str | None:
    """Coerce numeric or text ID cleanly into trimmed string without '.0' corruption."""
    if _is_blank(val):
        return None
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val.is_integer():
            return str(int(val))
        return str(val).strip()
    text = str(val).strip()
    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        return text[:-2]
    return text or None


def to_decimal_safe(val: Any) -> Decimal | None:
    """Convert raw numeric cell cleanly into exact finite Decimal or None."""
    if _is_blank(val) or isinstance(val, bool):
        return None
    if isinstance(val, Decimal):
        return val if val.is_finite() else None
    if isinstance(val, int):
        return Decimal(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        return Decimal(str(val))
    cleaned = str(val).strip().replace(",", "")
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
        return dec if dec.is_finite() else None
    except InvalidOperation:
        return None


def parse_order_date(val: Any) -> date | None:
    """Parse timestamp/date/string safely without coercing garbage into today's date."""
    if _is_blank(val):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            return None
        return val.date()
    parsed = pd.to_datetime(str(val).strip(), errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.date()


class SalesQualityService:
    """Deterministic M06 validation, cleaning, profiling & quality audit service."""

    def __init__(self, settings: AppSettings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.sales_quality")
        self._status_map: dict[str, SalesOrderStatusCategory] = dict(DEFAULT_STATUS_CATEGORY_MAP)
        for raw_key, target in settings.sales_status_mapping_overrides.items():
            clean_key = raw_key.strip().lower()
            try:
                self._status_map[clean_key] = SalesOrderStatusCategory(target.strip().upper())
            except ValueError:
                self._logger.warning(
                    "Ignoring invalid sales status mapping override '%s' -> '%s'.",
                    raw_key,
                    target,
                )

    def classify_order_status(
        self, raw_status: str | None
    ) -> tuple[SalesOrderStatusCategory, bool]:
        """Map raw status to standardized enum and return (category, is_known_status)."""
        if not raw_status:
            return SalesOrderStatusCategory.UNKNOWN, False
        key = raw_status.strip().lower()
        if key in self._status_map:
            return self._status_map[key], True
        return SalesOrderStatusCategory.UNKNOWN, False

    def prepare_sales_dataset(
        self,
        raw_df: pd.DataFrame,
        *,
        sheet_name: str = "sales data",
        start_date: date | None = None,
        end_date: date | None = None,
        sku_filter: list[str] | None = None,
    ) -> PreparedSalesDataset:
        """Clean, validate, classify, profile, and audit sales rows without dropping records."""
        if start_date and end_date and end_date < start_date:
            raise ValueError(f"end_date ({end_date}) cannot precede start_date ({start_date}).")

        df_in = raw_df.copy()
        source_count = len(df_in)
        schema_ver = self._settings.sales_schema_version
        tol = self._settings.sales_amount_tolerance

        # Detect currency column if present in workbook
        currency_col = next(
            (c for c in df_in.columns if c.lower() in {"currency", "currency_code", "curr"}),
            None,
        )

        # Preserve raw column inventory (only canonical business sheet columns)
        canonical_expected = [
            "orderDate",
            "orderId",
            "customerReferenceNumber",
            "invoiceNumber",
            "itemName",
            "Masked SKU",
            "quantity",
            "price",
            "amount",
            "Customer Name",
            "orderStatus",
            "shippingCarrier",
            "Vendor",
            "vendorType",
        ]
        raw_columns = [c for c in df_in.columns if c in canonical_expected] or list(df_in.columns)

        missing_by_col: dict[str, int] = {}
        for col in raw_columns:
            if col in df_in.columns:
                miss_cnt = int(sum(1 for v in df_in[col].tolist() if _is_blank(v)))
                if miss_cnt > 0:
                    missing_by_col[col] = miss_cnt

        src_row_col = "__source_row__" if "__source_row__" in df_in.columns else None

        # Pre-extract raw status/columns via zipped lists for speed over 10k+ rows
        has_date_raw = "orderDate_raw" in df_in.columns
        has_status_raw = "orderStatus_raw" in df_in.columns
        has_qty_raw = "quantity_raw" in df_in.columns
        has_price_raw = "price_raw" in df_in.columns
        has_amt_raw = "amount_raw" in df_in.columns

        raw_dates = df_in["orderDate_raw" if has_date_raw else "orderDate"].tolist()
        parsed_dates_in = (
            df_in["orderDate"].tolist() if "orderDate" in df_in.columns else [None] * source_count
        )
        raw_order_ids = (
            df_in["orderId"].tolist() if "orderId" in df_in.columns else [None] * source_count
        )
        raw_inv_ids = (
            df_in["invoiceNumber"].tolist()
            if "invoiceNumber" in df_in.columns
            else [None] * source_count
        )
        raw_cust_refs = (
            df_in["customerReferenceNumber"].tolist()
            if "customerReferenceNumber" in df_in.columns
            else [None] * source_count
        )
        raw_item_names = (
            df_in["itemName"].tolist() if "itemName" in df_in.columns else [None] * source_count
        )
        raw_skus = (
            df_in["Masked SKU"].tolist() if "Masked SKU" in df_in.columns else [None] * source_count
        )
        raw_qtys = (
            df_in["quantity_raw" if has_qty_raw else "quantity"].tolist()
            if "quantity" in df_in.columns
            else [None] * source_count
        )
        raw_prices = (
            df_in["price_raw" if has_price_raw else "price"].tolist()
            if "price" in df_in.columns
            else [None] * source_count
        )
        raw_amts = (
            df_in["amount_raw" if has_amt_raw else "amount"].tolist()
            if "amount" in df_in.columns
            else [None] * source_count
        )
        raw_statuses = (
            df_in["orderStatus_raw" if has_status_raw else "orderStatus"].tolist()
            if "orderStatus" in df_in.columns
            else [None] * source_count
        )
        raw_carriers = (
            df_in["shippingCarrier"].tolist()
            if "shippingCarrier" in df_in.columns
            else [None] * source_count
        )
        raw_routes = (
            df_in["Vendor"].tolist() if "Vendor" in df_in.columns else [None] * source_count
        )
        raw_suppliers = (
            df_in["vendorType"].tolist() if "vendorType" in df_in.columns else [None] * source_count
        )
        raw_currencies = df_in[currency_col].tolist() if currency_col else [None] * source_count
        src_rows = (
            [int(r) for r in df_in[src_row_col].tolist()]
            if src_row_col
            else list(range(2, source_count + 2))
        )

        # Build issues and normalized row dictionary columns
        issues: list[SalesDataQualityIssue] = []
        issue_seq = 0

        def _add_issue(
            *,
            source_row: int | None,
            column_name: str | None,
            original_value: Any,
            issue_type: str,
            severity: SeverityLevel,
            description: str,
            action_taken: str,
            included_in_analytics: bool,
            affected_rows_count: int = 1,
            sample_source_rows: list[int] | None = None,
        ) -> None:
            nonlocal issue_seq
            issue_seq += 1
            issues.append(
                SalesDataQualityIssue(
                    issue_id=f"SDQ-{issue_seq:05d}",
                    source_row=source_row,
                    column_name=column_name,
                    original_value=original_value,
                    issue_type=issue_type,
                    severity=severity,
                    description=description,
                    action_taken=action_taken,
                    included_in_analytics=included_in_analytics,
                    affected_rows_count=affected_rows_count,
                    sample_source_rows=(
                        sample_source_rows or ([] if source_row is None else [source_row])
                    ),
                    schema_version=schema_ver,
                )
            )

        rows_out: list[dict[str, Any]] = []
        unexpected_statuses: set[str] = set()
        currencies_detected: set[str] = set()
        invalid_date_count = 0
        invalid_numeric_count = 0
        neg_qty_count = 0
        neg_price_count = 0
        neg_amt_count = 0
        zero_qty_count = 0
        zero_price_count = 0
        zero_amt_count = 0
        mismatch_count = 0

        # Track aggregated counts for non-fatal common conditions so quality report stays readable
        unmapped_carrier_rows: list[int] = []
        zero_price_completed_rows: list[int] = []
        zero_qty_cancelled_rows: list[int] = []
        unknown_status_rows: dict[str, list[int]] = {}
        order_date_map: dict[str, set[date]] = {}
        invoice_order_map: dict[str, set[str]] = {}

        override_cur = (
            self._settings.sales_currency_override.strip().upper()
            if self._settings.sales_currency_override
            else None
        )

        for idx in range(source_count):
            src_row = src_rows[idx]
            dt = parse_order_date(parsed_dates_in[idx]) or parse_order_date(raw_dates[idx])
            dt_raw_str = None if _is_blank(raw_dates[idx]) else str(raw_dates[idx])

            order_id = coerce_identifier_str(raw_order_ids[idx])
            invoice_num = coerce_identifier_str(raw_inv_ids[idx])
            cust_ref = coerce_identifier_str(raw_cust_refs[idx])
            item_name = coerce_identifier_str(raw_item_names[idx])
            masked_sku = coerce_identifier_str(raw_skus[idx])

            qty = to_decimal_safe(raw_qtys[idx])
            price = to_decimal_safe(raw_prices[idx])
            amount = to_decimal_safe(raw_amts[idx])

            status_raw = None if _is_blank(raw_statuses[idx]) else str(raw_statuses[idx]).strip()
            status_cat, status_known = self.classify_order_status(status_raw)
            if status_raw and not status_known:
                unexpected_statuses.add(status_raw)
                unknown_status_rows.setdefault(status_raw, []).append(src_row)

            carrier = None if _is_blank(raw_carriers[idx]) else str(raw_carriers[idx]).strip()
            route = None if _is_blank(raw_routes[idx]) else str(raw_routes[idx]).strip()
            supplier = None if _is_blank(raw_suppliers[idx]) else str(raw_suppliers[idx]).strip()

            cur_raw = (
                None if _is_blank(raw_currencies[idx]) else str(raw_currencies[idx]).strip().upper()
            )
            if cur_raw and _ISO_CUR_RE.match(cur_raw):
                row_cur = cur_raw
                currencies_detected.add(cur_raw)
            elif override_cur and _ISO_CUR_RE.match(override_cur):
                row_cur = override_cur
                currencies_detected.add(override_cur)
            else:
                row_cur = cur_raw or "UNSPECIFIED"
                if cur_raw:
                    currencies_detected.add(cur_raw)
                    _add_issue(
                        source_row=src_row,
                        column_name=currency_col or "currency",
                        original_value=cur_raw,
                        issue_type="unexpected_currency_code",
                        severity=SeverityLevel.WARNING,
                        description=f"Unexpected non-ISO currency value '{cur_raw}'.",
                        action_taken="Preserved verbatim without combining across currencies.",
                        included_in_analytics=True,
                    )

            row_valid = True
            notes: list[str] = []
            excl_reason: str | None = None

            if dt is None:
                row_valid = False
                invalid_date_count += 1
                notes.append("invalid_or_missing_order_date")
                excl_reason = excl_reason or "invalid_order_date"
                _add_issue(
                    source_row=src_row,
                    column_name="orderDate",
                    original_value=dt_raw_str,
                    issue_type="invalid_order_date",
                    severity=SeverityLevel.ERROR,
                    description=f"Missing or unparseable orderDate ({dt_raw_str!r}).",
                    action_taken="Excluded row from sales metrics while keeping raw record.",
                    included_in_analytics=False,
                )

            if order_id is None:
                row_valid = False
                notes.append("missing_order_id")
                excl_reason = excl_reason or "missing_order_id"
                _add_issue(
                    source_row=src_row,
                    column_name="orderId",
                    original_value=raw_order_ids[idx],
                    issue_type="missing_order_id",
                    severity=SeverityLevel.ERROR,
                    description="Mandatory orderId is missing or blank.",
                    action_taken="Excluded row from analytics without fabrication.",
                    included_in_analytics=False,
                )

            if masked_sku is None:
                row_valid = False
                notes.append("missing_masked_sku")
                excl_reason = excl_reason or "missing_masked_sku"
                _add_issue(
                    source_row=src_row,
                    column_name="Masked SKU",
                    original_value=raw_skus[idx],
                    issue_type="missing_masked_sku",
                    severity=SeverityLevel.ERROR,
                    description="Mandatory Masked SKU is missing or blank.",
                    action_taken="Excluded row from SKU/sales metrics without inventing SKU.",
                    included_in_analytics=False,
                )

            for col_label, num_val, raw_v in (
                ("quantity", qty, raw_qtys[idx]),
                ("price", price, raw_prices[idx]),
                ("amount", amount, raw_amts[idx]),
            ):
                if num_val is None:
                    row_valid = False
                    invalid_numeric_count += 1
                    notes.append(f"invalid_numeric_{col_label}")
                    excl_reason = excl_reason or f"invalid_numeric_{col_label}"
                    _add_issue(
                        source_row=src_row,
                        column_name=col_label,
                        original_value=raw_v,
                        issue_type=f"invalid_numeric_{col_label}",
                        severity=SeverityLevel.ERROR,
                        description=f"Non-numeric or missing '{col_label}' ({raw_v!r}).",
                        action_taken="Excluded invalid numeric row cleanly.",
                        included_in_analytics=False,
                    )

            if qty is not None:
                if qty < 0:
                    row_valid = False
                    neg_qty_count += 1
                    notes.append("negative_quantity")
                    excl_reason = excl_reason or "negative_quantity"
                    _add_issue(
                        source_row=src_row,
                        column_name="quantity",
                        original_value=str(qty),
                        issue_type="negative_quantity",
                        severity=SeverityLevel.WARNING,
                        description=f"Negative quantity ({qty}) encountered.",
                        action_taken=(
                            "Excluded from confirmed gross sales; flagged as possible "
                            "return or adjustment."
                        ),
                        included_in_analytics=False,
                    )
                elif qty == 0:
                    zero_qty_count += 1
                    if status_cat == SalesOrderStatusCategory.COMPLETED:
                        row_valid = False
                        notes.append("zero_quantity_completed")
                        excl_reason = excl_reason or "zero_quantity_completed"
                        _add_issue(
                            source_row=src_row,
                            column_name="quantity",
                            original_value="0",
                            issue_type="zero_quantity_completed",
                            severity=SeverityLevel.ERROR,
                            description="Completed order line has quantity == 0.",
                            action_taken=(
                                "Excluded from confirmed metrics to preserve ASP denominator."
                            ),
                            included_in_analytics=False,
                        )
                    else:
                        zero_qty_cancelled_rows.append(src_row)

            if price is not None:
                if price < 0:
                    row_valid = False
                    neg_price_count += 1
                    notes.append("negative_price")
                    excl_reason = excl_reason or "negative_price"
                    _add_issue(
                        source_row=src_row,
                        column_name="price",
                        original_value=str(price),
                        issue_type="negative_price",
                        severity=SeverityLevel.ERROR,
                        description=f"Negative unit price ({price}) encountered.",
                        action_taken=(
                            "Excluded from confirmed gross sales without altering source value."
                        ),
                        included_in_analytics=False,
                    )
                elif price == 0:
                    zero_price_count += 1
                    if (
                        status_cat == SalesOrderStatusCategory.COMPLETED
                        and qty is not None
                        and qty > 0
                    ):
                        zero_price_completed_rows.append(src_row)

            if amount is not None:
                if amount < 0:
                    row_valid = False
                    neg_amt_count += 1
                    notes.append("negative_amount")
                    excl_reason = excl_reason or "negative_amount"
                    _add_issue(
                        source_row=src_row,
                        column_name="amount",
                        original_value=str(amount),
                        issue_type="negative_amount",
                        severity=SeverityLevel.WARNING,
                        description=f"Negative line amount ({amount}) encountered.",
                        action_taken=(
                            "Excluded from gross sales; tracked for credit/return inspection."
                        ),
                        included_in_analytics=False,
                    )
                elif amount == 0:
                    zero_amt_count += 1

            expected_amt: Decimal | None = None
            variance: Decimal | None = None
            if qty is not None and price is not None and amount is not None:
                expected_amt = (qty * price).quantize(Decimal("0.0001"))
                variance = (amount - qty * price).quantize(Decimal("0.0001"))
                if abs(amount - (qty * price)) > tol:
                    row_valid = False
                    mismatch_count += 1
                    notes.append("amount_reconciliation_mismatch")
                    excl_reason = excl_reason or "amount_reconciliation_mismatch"
                    _add_issue(
                        source_row=src_row,
                        column_name="amount",
                        original_value={
                            "quantity": str(qty),
                            "price": str(price),
                            "amount": str(amount),
                        },
                        issue_type="amount_reconciliation_mismatch",
                        severity=SeverityLevel.ERROR,
                        description=(
                            f"Line amount ({amount}) differs from quantity*price "
                            f"({qty * price}) beyond tolerance ±{tol}."
                        ),
                        action_taken=(
                            "Preserved source amount untouched; excluded row from sales totals."
                        ),
                        included_in_analytics=False,
                    )

            if status_raw is None:
                row_valid = False
                notes.append("missing_order_status")
                excl_reason = excl_reason or "missing_order_status"
                _add_issue(
                    source_row=src_row,
                    column_name="orderStatus",
                    original_value=None,
                    issue_type="missing_order_status",
                    severity=SeverityLevel.ERROR,
                    description="orderStatus is missing.",
                    action_taken="Excluded row from confirmed sales.",
                    included_in_analytics=False,
                )

            if carrier == "Carrier Not Mapped":
                unmapped_carrier_rows.append(src_row)

            # Track cross-line consistency for valid IDs & dates
            if order_id is not None and dt is not None:
                order_date_map.setdefault(order_id, set()).add(dt)
            if invoice_num is not None and order_id is not None:
                invoice_order_map.setdefault(invoice_num, set()).add(order_id)

            # Determine eligibility for completed sales analytics
            is_eligible = row_valid and (status_cat == SalesOrderStatusCategory.COMPLETED)
            if not is_eligible and excl_reason is None:
                if status_cat == SalesOrderStatusCategory.CANCELLED:
                    excl_reason = "status_cancelled"
                elif status_cat == SalesOrderStatusCategory.PENDING:
                    excl_reason = "status_pending"
                elif status_cat == SalesOrderStatusCategory.RETURNED:
                    excl_reason = "status_returned"
                elif status_cat == SalesOrderStatusCategory.REFUNDED:
                    excl_reason = "status_refunded"
                else:
                    excl_reason = f"status_unknown:{status_raw or 'missing'}"

            rows_out.append(
                {
                    "source_row_index": src_row,
                    "order_date": dt,
                    "orderDate_iso": dt.isoformat() if dt else None,
                    "order_date_raw": dt_raw_str,
                    "order_id": order_id,
                    "invoice_number": invoice_num,
                    "customer_reference_number": cust_ref,
                    "item_name": item_name,
                    "masked_sku": masked_sku,
                    "quantity": qty,
                    "qty_str": str(qty) if qty is not None else None,
                    "unit_price": price,
                    "price_str": str(price) if price is not None else None,
                    "line_amount": amount,
                    "amount_str": str(amount) if amount is not None else None,
                    "expected_line_amount": expected_amt,
                    "amount_variance": variance,
                    "order_status_raw": status_raw or "<MISSING>",
                    "order_status_category": status_cat.value,
                    "shipping_carrier": carrier or "<MISSING>",
                    "fulfillment_route": route or "<MISSING>",
                    "supplier_name": supplier or "<MISSING>",
                    "currency_code": row_cur,
                    "is_valid": row_valid,
                    "is_eligible_for_sales": is_eligible,
                    "exclusion_reason": excl_reason,
                    "validation_notes": notes,
                }
            )

        out_df = pd.DataFrame(rows_out)
        if not out_df.empty:
            # Replace Pandas inferred NaN/NaT with explicit Python None across object cols.
            out_df = out_df.astype(object).where(pd.notna(out_df), None)

        # Conservative exact-row duplicate candidate check (multi-line orderId stays valid!)
        if out_df.empty:
            out_df = pd.DataFrame(
                columns=[
                    "source_row_index",
                    "order_date",
                    "orderDate_iso",
                    "order_date_raw",
                    "order_id",
                    "invoice_number",
                    "customer_reference_number",
                    "item_name",
                    "masked_sku",
                    "quantity",
                    "qty_str",
                    "unit_price",
                    "price_str",
                    "line_amount",
                    "amount_str",
                    "expected_line_amount",
                    "amount_variance",
                    "order_status_raw",
                    "order_status_category",
                    "shipping_carrier",
                    "fulfillment_route",
                    "supplier_name",
                    "currency_code",
                    "is_valid",
                    "is_eligible_for_sales",
                    "exclusion_reason",
                    "validation_notes",
                    "is_duplicate_candidate",
                ]
            )
            dup_count = 0
        else:
            dup_mask = out_df[list(_BUSINESS_DUP_COLS)].duplicated(keep="first")
            out_df["is_duplicate_candidate"] = dup_mask
            dup_count = int(dup_mask.sum())
            if dup_count > 0:
                dup_rows = [int(v) for v in out_df.loc[dup_mask, "source_row_index"].head(10)]
                _add_issue(
                    source_row=dup_rows[0] if dup_count == 1 else None,
                    column_name=None,
                    original_value=dup_count,
                    issue_type="exact_duplicate_candidate_rows",
                    severity=SeverityLevel.WARNING,
                    description=f"Detected {dup_count} exact identical row duplicate candidate(s).",
                    action_taken=(
                        "Flagged is_duplicate_candidate=True safely; multi-line orders kept."
                    ),
                    included_in_analytics=True,
                    affected_rows_count=dup_count,
                    sample_source_rows=dup_rows,
                )

        # Emit clean aggregated summaries for expected operational conditions
        for st_val, st_rows in sorted(unknown_status_rows.items()):
            _add_issue(
                source_row=st_rows[0] if len(st_rows) == 1 else None,
                column_name="orderStatus",
                original_value=st_val,
                issue_type="unknown_order_status_isolated",
                severity=SeverityLevel.WARNING,
                description=(f"{len(st_rows)} sales rows carry unverified orderStatus '{st_val}'."),
                action_taken=(
                    "Classified UNKNOWN and excluded from confirmed sales pending verification."
                ),
                included_in_analytics=False,
                affected_rows_count=len(st_rows),
                sample_source_rows=st_rows[:10],
            )

        if unmapped_carrier_rows:
            _add_issue(
                source_row=unmapped_carrier_rows[0] if len(unmapped_carrier_rows) == 1 else None,
                column_name="shippingCarrier",
                original_value="Carrier Not Mapped",
                issue_type="unmapped_shipping_carrier",
                severity=SeverityLevel.WARNING,
                description=(
                    f"{len(unmapped_carrier_rows)} sales rows contain 'Carrier Not Mapped'."
                ),
                action_taken=(
                    "Preserved verbatim as an explicit carrier bucket without imputation."
                ),
                included_in_analytics=True,
                affected_rows_count=len(unmapped_carrier_rows),
                sample_source_rows=unmapped_carrier_rows[:10],
            )

        if zero_price_completed_rows:
            _add_issue(
                source_row=(
                    zero_price_completed_rows[0] if len(zero_price_completed_rows) == 1 else None
                ),
                column_name="price",
                original_value="0",
                issue_type="zero_price_completed_lines",
                severity=SeverityLevel.WARNING,
                description=(
                    f"{len(zero_price_completed_rows)} completed lines have "
                    "price==0 and quantity>0."
                ),
                action_taken=(
                    "Included in unit/order counts; omitted from positive unit-price medians."
                ),
                included_in_analytics=True,
                affected_rows_count=len(zero_price_completed_rows),
                sample_source_rows=zero_price_completed_rows[:10],
            )

        if zero_qty_cancelled_rows:
            _add_issue(
                source_row=(
                    zero_qty_cancelled_rows[0] if len(zero_qty_cancelled_rows) == 1 else None
                ),
                column_name="quantity",
                original_value="0",
                issue_type="zero_quantity_non_completed_lines",
                severity=SeverityLevel.INFO,
                description=(
                    f"{len(zero_qty_cancelled_rows)} non-completed rows carry quantity==0."
                ),
                action_taken=(
                    "Excluded with non-completed status bucket; preserved in source audit."
                ),
                included_in_analytics=False,
                affected_rows_count=len(zero_qty_cancelled_rows),
                sample_source_rows=zero_qty_cancelled_rows[:10],
            )

        multi_date_orders = [oid for oid, dts in order_date_map.items() if len(dts) > 1]
        if multi_date_orders:
            _add_issue(
                source_row=None,
                column_name="orderDate",
                original_value=multi_date_orders[:5],
                issue_type="inconsistent_order_dates_per_order_id",
                severity=SeverityLevel.WARNING,
                description=(
                    f"{len(multi_date_orders)} orderId(s) appear across "
                    "multiple distinct orderDates."
                ),
                action_taken=(
                    "Retained line-level orderDates for time-series and noted discrepancy."
                ),
                included_in_analytics=True,
                affected_rows_count=len(multi_date_orders),
            )

        shared_invoices = [inv for inv, oids in invoice_order_map.items() if len(oids) > 1]
        if shared_invoices:
            _add_issue(
                source_row=None,
                column_name="invoiceNumber",
                original_value=shared_invoices[:5],
                issue_type="shared_invoice_across_orders",
                severity=SeverityLevel.INFO,
                description=(
                    f"{len(shared_invoices)} invoiceNumber(s) map to more than one orderId."
                ),
                action_taken="Preserved distinct orderId grain without deduplication.",
                included_in_analytics=True,
                affected_rows_count=len(shared_invoices),
            )

        # Currency verification determination
        multi_currency = len(currencies_detected) > 1
        if len(currencies_detected) == 1 and next(iter(currencies_detected)) == override_cur:
            currency_code = next(iter(currencies_detected))
            currency_verified = True
        elif currency_col and len(currencies_detected) == 1:
            currency_code = next(iter(currencies_detected))
            currency_verified = _ISO_CUR_RE.match(currency_code) is not None
        elif multi_currency:
            currency_code = "MIXED"
            currency_verified = False
            _add_issue(
                source_row=None,
                column_name=currency_col or "currency",
                original_value=sorted(currencies_detected),
                issue_type="mixed_currencies_detected",
                severity=SeverityLevel.WARNING,
                description=f"Multiple currencies detected: {sorted(currencies_detected)}.",
                action_taken="Kept per-currency breakdowns separated rather than combining sums.",
                included_in_analytics=True,
                affected_rows_count=source_count,
            )
        else:
            currency_code = "UNSPECIFIED"
            currency_verified = False
            _add_issue(
                source_row=None,
                column_name=None,
                original_value=None,
                issue_type="missing_currency_metadata",
                severity=SeverityLevel.INFO,
                description=(
                    "No currency column or currency format code exists in source workbook; "
                    "monetary totals are reported in unlabeled source units."
                ),
                action_taken=(
                    "Set currency_code='UNSPECIFIED' and omitted assumed currency symbols."
                ),
                included_in_analytics=True,
                affected_rows_count=max(1, source_count),
            )

        # Apply optional date/SKU scope filters AFTER full audit
        filtered_df = out_df
        applied_filters: dict[str, Any] = {}
        if start_date is not None:
            filtered_df = filtered_df[
                filtered_df["order_date"].notna() & (filtered_df["order_date"] >= start_date)
            ]
            applied_filters["start_date"] = start_date.isoformat()
        if end_date is not None:
            filtered_df = filtered_df[
                filtered_df["order_date"].notna() & (filtered_df["order_date"] <= end_date)
            ]
            applied_filters["end_date"] = end_date.isoformat()
        clean_skus = [s.strip() for s in sku_filter if s.strip()] if sku_filter else []
        if clean_skus:
            sku_set = set(clean_skus)
            filtered_df = filtered_df[filtered_df["masked_sku"].isin(sku_set)]
            applied_filters["sku_filter"] = clean_skus

        is_filtered = bool(applied_filters)

        # Build profile from filtered slice (if filtered) or full df
        prof_df = filtered_df if not filtered_df.empty else out_df
        valid_dates = [d for d in prof_df["order_date"].tolist() if isinstance(d, date)]
        date_min = min(valid_dates) if valid_dates else None
        date_max = max(valid_dates) if valid_dates else None
        distinct_dates = len(set(valid_dates))
        cal_span = ((date_max - date_min).days + 1) if (date_min and date_max) else 0
        obs_label = (
            f"{date_min.isoformat()} to {date_max.isoformat()}"
            if (date_min and date_max)
            else "No valid dates"
        )

        # Reconcile counts strictly across active scope
        scope_df = filtered_df if is_filtered else out_df
        scope_total = len(scope_df)
        scope_valid = int(scope_df["is_valid"].sum()) if scope_total else 0
        scope_eligible = int(scope_df["is_eligible_for_sales"].sum()) if scope_total else 0
        scope_dups = int(scope_df["is_duplicate_candidate"].sum()) if scope_total else 0
        elig_sub = scope_df[scope_df["is_eligible_for_sales"]] if scope_total else scope_df

        raw_status_cnts = (
            dict(Counter(scope_df["order_status_raw"].tolist())) if scope_total else {}
        )
        cat_status_cnts = (
            dict(Counter(scope_df["order_status_category"].tolist())) if scope_total else {}
        )

        data_profile = SalesDataProfile(
            sheet_name=sheet_name,
            total_source_rows=scope_total,
            valid_sales_rows=scope_valid,
            eligible_sales_rows=scope_eligible,
            excluded_rows=scope_total - scope_eligible,
            duplicate_candidate_rows=scope_dups,
            unique_order_ids=int(scope_df["order_id"].dropna().nunique()) if scope_total else 0,
            unique_invoice_numbers=(
                int(scope_df["invoice_number"].dropna().nunique()) if scope_total else 0
            ),
            unique_skus=int(scope_df["masked_sku"].dropna().nunique()) if scope_total else 0,
            unique_eligible_skus=(
                int(elig_sub["masked_sku"].dropna().nunique()) if not elig_sub.empty else 0
            ),
            unique_vendors_suppliers=(
                int(
                    scope_df.loc[scope_df["supplier_name"] != "<MISSING>", "supplier_name"]
                    .dropna()
                    .nunique()
                )
                if scope_total
                else 0
            ),
            unique_fulfillment_routes=(
                int(
                    scope_df.loc[scope_df["fulfillment_route"] != "<MISSING>", "fulfillment_route"]
                    .dropna()
                    .nunique()
                )
                if scope_total
                else 0
            ),
            unique_customer_references=(
                int(scope_df["customer_reference_number"].dropna().nunique()) if scope_total else 0
            ),
            date_min=date_min,
            date_max=date_max,
            distinct_active_dates=distinct_dates,
            calendar_span_days=cal_span,
            missing_values_by_column=missing_by_col,
            invalid_date_count=invalid_date_count,
            invalid_numeric_count=invalid_numeric_count,
            negative_quantity_count=neg_qty_count,
            negative_price_count=neg_price_count,
            negative_amount_count=neg_amt_count,
            zero_quantity_count=zero_qty_count,
            zero_price_count=zero_price_count,
            zero_amount_count=zero_amt_count,
            amount_reconciliation_mismatch_count=mismatch_count,
            amount_tolerance_used=tol,
            raw_status_counts={str(k): int(v) for k, v in sorted(raw_status_cnts.items())},
            status_category_counts={str(k): int(v) for k, v in sorted(cat_status_cnts.items())},
            unexpected_order_statuses=sorted(unexpected_statuses),
            currency_values_detected=sorted(currencies_detected),
            currency_status=currency_code,
            raw_columns=raw_columns,
            column_semantics_notes={
                "Vendor": (
                    "Stores fulfillment route/warehouse channel (WareHouse, Import, Closeout, "
                    "DropShip, SecondWarehouse) rather than supplier company name."
                ),
                "vendorType": (
                    "Stores supplier company name (e.g., Highveld Furnishings, Bluecrest Decor)."
                ),
                "itemName": (
                    "Stores masked SKU/part codes rather than human-readable titles; "
                    "zero overlap with vendor sheet SKUs."
                ),
                "Customer Name": (
                    "Redacted from analytics outputs to adhere to customer privacy controls."
                ),
            },
            observation_period_label=obs_label,
            schema_version=schema_ver,
        )

        # Build quality summary counters
        info_c = sum(1 for i in issues if i.severity == SeverityLevel.INFO)
        warn_c = sum(1 for i in issues if i.severity == SeverityLevel.WARNING)
        err_c = sum(1 for i in issues if i.severity == SeverityLevel.ERROR)
        crit_c = sum(1 for i in issues if i.severity == SeverityLevel.CRITICAL)

        excl_counter = (
            Counter(r for r in scope_df["exclusion_reason"].dropna().tolist())
            if scope_total
            else Counter()
        )
        row_class_counter = (
            Counter(
                "eligible_completed"
                if e
                else ("invalid_excluded" if not v else f"excluded_{c.lower()}")
                for v, e, c in zip(
                    scope_df["is_valid"].tolist(),
                    scope_df["is_eligible_for_sales"].tolist(),
                    scope_df["order_status_category"].tolist(),
                    strict=True,
                )
            )
            if scope_total
            else Counter()
        )

        quality_report = SalesDataQualityReport(
            generated_at_utc=datetime.now(UTC),
            source_row_count=scope_total,
            valid_row_count=scope_valid,
            invalid_row_count=scope_total - scope_valid,
            eligible_sales_row_count=scope_eligible,
            excluded_row_count=scope_total - scope_eligible,
            duplicate_candidate_count=scope_dups,
            info_count=info_c,
            warning_count=warn_c,
            error_count=err_c,
            critical_count=crit_c,
            row_classification_counts=dict(sorted(row_class_counter.items())),
            exclusion_reason_counts=dict(sorted(excl_counter.items())),
            issues=issues,
            schema_version=schema_ver,
        )

        # Build typed Pydantic record sample (up to 50 rows cleanly for boundary contracts)
        def _na_none(v: Any) -> Any:
            return None if _is_blank(v) else v

        sample_records = [
            SalesRecord(
                source_row_index=int(rec["source_row_index"]),
                order_date=_na_none(rec["order_date"]),
                order_date_raw=_na_none(rec["order_date_raw"]),
                order_id=_na_none(rec["order_id"]),
                invoice_number=_na_none(rec["invoice_number"]),
                customer_reference_number=_na_none(rec["customer_reference_number"]),
                item_name=_na_none(rec["item_name"]),
                masked_sku=_na_none(rec["masked_sku"]),
                quantity=_na_none(rec["quantity"]),
                unit_price=_na_none(rec["unit_price"]),
                line_amount=_na_none(rec["line_amount"]),
                expected_line_amount=_na_none(rec["expected_line_amount"]),
                amount_variance=_na_none(rec["amount_variance"]),
                order_status_raw=_na_none(rec["order_status_raw"]),
                order_status_category=SalesOrderStatusCategory(rec["order_status_category"]),
                shipping_carrier=_na_none(rec["shipping_carrier"]),
                fulfillment_route=_na_none(rec["fulfillment_route"]),
                supplier_name=_na_none(rec["supplier_name"]),
                currency_code=_na_none(rec["currency_code"]) or "UNSPECIFIED",
                is_valid=bool(rec["is_valid"]),
                is_eligible_for_sales=bool(rec["is_eligible_for_sales"]),
                exclusion_reason=_na_none(rec["exclusion_reason"]),
                is_duplicate_candidate=bool(rec["is_duplicate_candidate"]),
                validation_notes=(
                    list(rec["validation_notes"])
                    if isinstance(rec["validation_notes"], list)
                    else []
                ),
            )
            for rec in scope_df.head(50).to_dict(orient="records")
        ]

        return PreparedSalesDataset(
            sheet_name=sheet_name,
            full_df=out_df,
            filtered_df=scope_df,
            records_sample=sample_records,
            data_profile=data_profile,
            quality_report=quality_report,
            currency_code=currency_code,
            currency_verified=currency_verified,
            multi_currency_detected=multi_currency,
            is_filtered=is_filtered,
            applied_filters=applied_filters,
        )
