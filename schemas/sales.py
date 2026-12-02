"""Sales analytics, financial reconciliation, segmentation, anomaly, and insight schemas."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from schemas.competitor import ConfidenceLevel, InsightStatementType


class SeverityLevel(StrEnum):
    """Data quality and anomaly issue severity taxonomy."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class SalesOrderStatusCategory(StrEnum):
    """Configurable standardized status bucket separating completed sales from exclusions."""

    COMPLETED = "COMPLETED"
    PENDING = "PENDING"
    CANCELLED = "CANCELLED"
    RETURNED = "RETURNED"
    REFUNDED = "REFUNDED"
    UNKNOWN = "UNKNOWN"


class SalesAnomalyCategory(StrEnum):
    """Neutral classification for statistical and data-quality anomalies (never 'fraud')."""

    STATISTICAL_OUTLIER = "STATISTICAL_OUTLIER"
    DATA_QUALITY_ANOMALY = "DATA_QUALITY_ANOMALY"
    UNUSUAL_SALES_PATTERN = "UNUSUAL_SALES_PATTERN"
    POSSIBLE_RETURN_OR_ADJUSTMENT = "POSSIBLE_RETURN_OR_ADJUSTMENT"


class SKUPerformanceSegmentEnum(StrEnum):
    """Deterministic observed SKU sales behavior segments (not profitability)."""

    HIGH_REVENUE_HIGH_VOLUME = "HIGH_REVENUE_HIGH_VOLUME"
    HIGH_REVENUE_LOW_VOLUME = "HIGH_REVENUE_LOW_VOLUME"
    LOW_REVENUE_HIGH_VOLUME = "LOW_REVENUE_HIGH_VOLUME"
    LOW_REVENUE_LOW_VOLUME = "LOW_REVENUE_LOW_VOLUME"
    NEWLY_OBSERVED = "NEWLY_OBSERVED"
    INACTIVE_IN_OBSERVATION_PERIOD = "INACTIVE_IN_OBSERVATION_PERIOD"


class InsightCategory(StrEnum):
    """Taxonomy of executive sales business insights (Phase 0 + Phase 7 categories)."""

    REVENUE_CONCENTRATION = "revenue_concentration"
    SHIPPING_LOGISTICS = "shipping_logistics"
    ORDER_FULFILLMENT_ANOMALY = "order_fulfillment_anomaly"
    CATALOG_VELOCITY = "catalog_velocity"
    CHANNEL_PERFORMANCE = "channel_performance"
    PRICING_AND_OPERATIONS = "pricing_and_operations"
    REVENUE = "revenue"
    SKU = "sku"
    ORDER = "order"
    VENDOR = "vendor"
    DATA_QUALITY = "data_quality"
    RECOMMENDATION = "recommendation"


class InsightSource(StrEnum):
    """Origin of the insight synthesis."""

    GEMINI_GROUNDED = "gemini_grounded"
    DETERMINISTIC_FALLBACK = "deterministic_fallback"


# ---------------------------------------------------------------------------
# Phase 0 Backward-Compatible Contracts (used by M08/M09 & test_schemas.py)
# ---------------------------------------------------------------------------


class StatusBucketSummary(BaseModel):
    """Reconciliation summary for excluded or ambiguous order statuses."""

    model_config = ConfigDict(extra="forbid")

    order_status: str = Field(..., min_length=1)
    line_count: int = Field(..., ge=0)
    distinct_order_count: int = Field(..., ge=0)
    total_units: int = Field(..., ge=0)
    total_amount: float = Field(..., ge=0.0, allow_inf_nan=False)
    handling_policy: str = Field(..., min_length=3)


class DimensionBreakdown(BaseModel):
    """Deterministic grouping metric for carrier, fulfillment route, supplier, or channel."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    line_count: int = Field(..., ge=0)
    distinct_order_count: int = Field(..., ge=0)
    units_sold: int = Field(..., ge=0)
    revenue: float = Field(..., ge=0.0, allow_inf_nan=False)
    revenue_share_pct: float = Field(..., ge=0.0, le=100.0, allow_inf_nan=False)
    median_unit_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    mean_unit_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    notes: str | None = Field(default=None)


class MonthlyTrend(BaseModel):
    """Monthly confirmed sales summary."""

    model_config = ConfigDict(extra="forbid")

    year_month: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    confirmed_lines: int = Field(..., ge=0)
    confirmed_orders: int = Field(..., ge=0)
    units_sold: int = Field(..., ge=0)
    revenue: float = Field(..., ge=0.0, allow_inf_nan=False)
    is_partial_month: bool = Field(default=False)


class SKUPerformance(BaseModel):
    """SKU-level velocity and revenue record from sales data."""

    model_config = ConfigDict(extra="forbid")

    masked_sku: StrictStr = Field(..., description="Sales Masked SKU preserved strictly as string.")
    sample_item_name: str = Field(..., min_length=1)
    confirmed_lines: int = Field(..., ge=0)
    units_sold: int = Field(..., ge=0)
    revenue: float = Field(..., ge=0.0, allow_inf_nan=False)
    avg_unit_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    non_confirmed_statuses: dict[str, int] = Field(default_factory=dict)

    @field_validator("masked_sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("masked_sku cannot be blank.")
        return cleaned


class PriceTierBenchmarks(BaseModel):
    """Deterministic unit-price benchmarks (Processed lines with price > 0)."""

    model_config = ConfigDict(extra="forbid")

    overall_median_price: float = Field(..., ge=0.0, allow_inf_nan=False)
    overall_mean_price: float = Field(..., ge=0.0, allow_inf_nan=False)
    ltl_freight_median_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    ltl_freight_mean_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    parcel_fedx_upsn_median_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    parcel_fedx_upsn_mean_price: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    sample_size_lines: int = Field(..., ge=0)
    caveat: str = Field(..., min_length=5)


class ZeroPriceSummary(BaseModel):
    """Audit summary of confirmed Processed lines with zero unit price."""

    model_config = ConfigDict(extra="forbid")

    processed_zero_price_lines: int = Field(..., ge=0)
    processed_zero_price_units: int = Field(..., ge=0)
    affected_skus: list[str] = Field(default_factory=list)
    notes: str = Field(..., min_length=5)


class SalesMetrics(BaseModel):
    """Complete deterministic output contract compatible with M08/M09 summaries."""

    model_config = ConfigDict(extra="forbid")

    date_min: date
    date_max: date
    distinct_order_dates: int = Field(..., ge=1)
    total_rows_ingested: int = Field(..., ge=0)
    gross_unfiltered_amount: float = Field(..., ge=0.0, allow_inf_nan=False)
    gross_unfiltered_units: int = Field(..., ge=0)

    confirmed_order_count: int = Field(..., ge=0)
    confirmed_line_count: int = Field(..., ge=0)
    confirmed_unique_skus: int = Field(..., ge=0)
    total_confirmed_revenue: float = Field(..., ge=0.0, allow_inf_nan=False)
    total_confirmed_units: int = Field(..., ge=0)
    average_order_value: float = Field(..., ge=0.0, allow_inf_nan=False)

    excluded_status_breakdown: list[StatusBucketSummary]
    shipping_carrier_breakdown: list[DimensionBreakdown]
    fulfillment_route_breakdown: list[DimensionBreakdown]
    supplier_breakdown: list[DimensionBreakdown]
    customer_channel_breakdown: list[DimensionBreakdown]
    monthly_trends: list[MonthlyTrend]

    top_skus_by_revenue: list[SKUPerformance]
    top_skus_by_units: list[SKUPerformance]
    low_moving_skus_count: int = Field(..., ge=0)
    low_moving_skus_sample: list[SKUPerformance]
    non_moving_skus_count: int = Field(..., ge=0)
    non_moving_skus_sample: list[SKUPerformance]
    price_tier_benchmarks: PriceTierBenchmarks

    zero_price_processed_summary: ZeroPriceSummary | None = Field(default=None)
    data_quality_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_row_reconciliation(self) -> SalesMetrics:
        if self.date_max < self.date_min:
            raise ValueError("date_max cannot precede date_min.")
        excluded_lines = sum(bucket.line_count for bucket in self.excluded_status_breakdown)
        if self.confirmed_line_count + excluded_lines != self.total_rows_ingested:
            raise ValueError(
                "Row reconciliation failed: confirmed_line_count + excluded lines "
                f"({self.confirmed_line_count} + {excluded_lines}) != "
                f"total_rows_ingested ({self.total_rows_ingested})."
            )
        return self


class BusinessInsight(BaseModel):
    """Single grounded executive business insight generated by M07 Sales Analytics Agent."""

    model_config = ConfigDict(extra="forbid")

    insight_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=5)
    category: InsightCategory
    statement_type: InsightStatementType = Field(default=InsightStatementType.OBSERVED_FACT)
    observation: str = Field(..., min_length=15)
    supporting_metrics: dict[str, Any] = Field(..., min_length=1)
    supporting_sku_or_group_refs: list[str] = Field(default_factory=list)
    observation_period: str | None = Field(default=None)
    evidence_references: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.HIGH)
    business_implication: str = Field(..., min_length=10)
    recommended_action: str = Field(..., min_length=10)
    source: InsightSource = Field(default=InsightSource.GEMINI_GROUNDED)
    caveats: str | None = Field(default=None)
    schema_version: str = Field(default="v1.0.0", min_length=1)


# ---------------------------------------------------------------------------
# Phase 7 Enterprise Sales Analytics & Business Intelligence Contracts
# ---------------------------------------------------------------------------


class SalesRecord(BaseModel):
    """Normalized, privacy-safe sales ledger row contract (omits personal Customer Name)."""

    model_config = ConfigDict(extra="forbid")

    source_row_index: int = Field(..., ge=2)
    order_date: date | None = Field(default=None)
    order_date_raw: str | None = Field(default=None)
    order_id: StrictStr | None = Field(default=None)
    invoice_number: StrictStr | None = Field(default=None)
    customer_reference_number: StrictStr | None = Field(default=None)
    item_name: StrictStr | None = Field(default=None)
    masked_sku: StrictStr | None = Field(default=None)
    quantity: Decimal | None = Field(default=None)
    unit_price: Decimal | None = Field(default=None)
    line_amount: Decimal | None = Field(default=None)
    expected_line_amount: Decimal | None = Field(default=None)
    amount_variance: Decimal | None = Field(default=None)
    order_status_raw: str | None = Field(default=None)
    order_status_category: SalesOrderStatusCategory = Field(
        default=SalesOrderStatusCategory.UNKNOWN
    )
    shipping_carrier: str | None = Field(default=None)
    fulfillment_route: str | None = Field(
        default=None, description="Mapped from 'Vendor' column representing warehouse/route."
    )
    supplier_name: str | None = Field(
        default=None, description="Mapped from 'vendorType' column representing supplier company."
    )
    currency_code: str = Field(default="UNSPECIFIED", min_length=3, max_length=16)
    is_valid: bool = Field(default=True)
    is_eligible_for_sales: bool = Field(default=False)
    exclusion_reason: str | None = Field(default=None)
    is_duplicate_candidate: bool = Field(default=False)
    validation_notes: list[str] = Field(default_factory=list)


class SalesDataQualityIssue(BaseModel):
    """Auditable sales data quality defect or operational observation."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str = Field(..., min_length=1)
    source_row: int | None = Field(default=None, ge=1)
    column_name: str | None = Field(default=None)
    original_value: Any = Field(default=None)
    issue_type: str = Field(..., min_length=1)
    severity: SeverityLevel
    description: str = Field(..., min_length=3)
    action_taken: str = Field(..., min_length=3)
    included_in_analytics: bool
    affected_rows_count: int = Field(default=1, ge=1)
    sample_source_rows: list[int] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SalesDataQualityReport(BaseModel):
    """Structured M06 sales data-quality summary distinguishing validity vs eligibility."""

    model_config = ConfigDict(extra="forbid")

    generated_at_utc: datetime
    source_row_count: int = Field(..., ge=0)
    valid_row_count: int = Field(..., ge=0)
    invalid_row_count: int = Field(..., ge=0)
    eligible_sales_row_count: int = Field(..., ge=0)
    excluded_row_count: int = Field(..., ge=0)
    duplicate_candidate_count: int = Field(..., ge=0)
    info_count: int = Field(..., ge=0)
    warning_count: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    critical_count: int = Field(..., ge=0)
    row_classification_counts: dict[str, int] = Field(default_factory=dict)
    exclusion_reason_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[SalesDataQualityIssue] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)

    @model_validator(mode="after")
    def _validate_counts(self) -> SalesDataQualityReport:
        if self.valid_row_count + self.invalid_row_count != self.source_row_count:
            raise ValueError("valid_row_count + invalid_row_count must equal source_row_count.")
        if self.eligible_sales_row_count + self.excluded_row_count != self.source_row_count:
            raise ValueError(
                "eligible_sales_row_count + excluded_row_count must equal source_row_count."
            )
        return self


class SalesDataProfile(BaseModel):
    """Comprehensive programmatic profile of the sales dataset."""

    model_config = ConfigDict(extra="forbid")

    sheet_name: str = Field(..., min_length=1)
    total_source_rows: int = Field(..., ge=0)
    valid_sales_rows: int = Field(..., ge=0)
    eligible_sales_rows: int = Field(..., ge=0)
    excluded_rows: int = Field(..., ge=0)
    duplicate_candidate_rows: int = Field(..., ge=0)
    unique_order_ids: int = Field(..., ge=0)
    unique_invoice_numbers: int = Field(..., ge=0)
    unique_skus: int = Field(..., ge=0)
    unique_eligible_skus: int = Field(..., ge=0)
    unique_vendors_suppliers: int = Field(..., ge=0)
    unique_fulfillment_routes: int = Field(..., ge=0)
    unique_customer_references: int = Field(..., ge=0)
    date_min: date | None = Field(default=None)
    date_max: date | None = Field(default=None)
    distinct_active_dates: int = Field(..., ge=0)
    calendar_span_days: int = Field(..., ge=0)
    missing_values_by_column: dict[str, int] = Field(default_factory=dict)
    invalid_date_count: int = Field(default=0, ge=0)
    invalid_numeric_count: int = Field(default=0, ge=0)
    negative_quantity_count: int = Field(default=0, ge=0)
    negative_price_count: int = Field(default=0, ge=0)
    negative_amount_count: int = Field(default=0, ge=0)
    zero_quantity_count: int = Field(default=0, ge=0)
    zero_price_count: int = Field(default=0, ge=0)
    zero_amount_count: int = Field(default=0, ge=0)
    amount_reconciliation_mismatch_count: int = Field(default=0, ge=0)
    amount_tolerance_used: Decimal = Field(default=Decimal("0.02"))
    raw_status_counts: dict[str, int] = Field(default_factory=dict)
    status_category_counts: dict[str, int] = Field(default_factory=dict)
    unexpected_order_statuses: list[str] = Field(default_factory=list)
    currency_values_detected: list[str] = Field(default_factory=list)
    currency_status: str = Field(default="UNSPECIFIED", min_length=1)
    raw_columns: list[str] = Field(default_factory=list)
    column_semantics_notes: dict[str, str] = Field(default_factory=dict)
    observation_period_label: str = Field(..., min_length=1)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SalesMetric(BaseModel):
    """Formal documented definition entry for one business metric."""

    model_config = ConfigDict(extra="forbid")

    metric_name: str = Field(..., min_length=1)
    business_definition: str = Field(..., min_length=5)
    formula: str = Field(..., min_length=3)
    source_columns: list[str] = Field(..., min_length=1)
    inclusion_criteria: str = Field(..., min_length=3)
    exclusion_criteria: str = Field(..., min_length=3)
    null_handling: str = Field(..., min_length=3)
    aggregation_level: str = Field(..., min_length=3)
    currency_assumptions: str = Field(..., min_length=3)
    known_limitations: str = Field(..., min_length=3)
    metric_version: str = Field(default="v1.0.0", min_length=1)


class SalesStatusSummary(BaseModel):
    """Detailed Decimal reconciliation summary for one order status value or bucket."""

    model_config = ConfigDict(extra="forbid")

    status_label: str = Field(..., min_length=1)
    status_category: SalesOrderStatusCategory
    line_count: int = Field(..., ge=0)
    distinct_order_count: int = Field(..., ge=0)
    total_units: Decimal = Field(...)
    total_amount: Decimal = Field(...)
    share_of_lines_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    included_in_completed_sales: bool
    handling_policy: str = Field(..., min_length=3)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class OverallSalesMetrics(BaseModel):
    """Deterministic Decimal KPI roll-up across both unfiltered source rows and completed sales."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    first_sales_date: date | None = Field(default=None)
    last_sales_date: date | None = Field(default=None)
    active_selling_days: int = Field(..., ge=0)
    calendar_span_days: int = Field(..., ge=0)

    total_source_rows: int = Field(..., ge=0)
    valid_rows: int = Field(..., ge=0)
    eligible_sales_rows: int = Field(..., ge=0)
    excluded_rows: int = Field(..., ge=0)
    duplicate_candidate_rows: int = Field(..., ge=0)

    all_source_units: Decimal = Field(...)
    all_source_gross_amount: Decimal = Field(...)

    total_completed_orders: int = Field(..., ge=0)
    total_units_sold: Decimal = Field(...)
    gross_sales_amount: Decimal = Field(...)
    net_sales_amount: Decimal | None = Field(default=None)
    net_sales_supported: bool = Field(default=False)
    net_sales_limitation: str = Field(..., min_length=5)

    average_order_value: Decimal = Field(...)
    median_order_value: Decimal = Field(...)
    average_selling_price: Decimal = Field(...)
    median_unit_price_positive: Decimal = Field(...)
    mean_unit_price_positive: Decimal = Field(...)
    average_units_per_order: Decimal = Field(...)

    unique_skus_sold: int = Field(..., ge=0)
    unique_skus_all_statuses: int = Field(..., ge=0)
    unique_vendors_represented: int = Field(..., ge=0)
    unique_fulfillment_routes: int = Field(..., ge=0)

    currency_code: str = Field(default="UNSPECIFIED", min_length=1)
    currency_verified: bool = Field(default=False)
    multi_currency_detected: bool = Field(default=False)
    gross_sales_by_currency: dict[str, Decimal] = Field(default_factory=dict)

    zero_price_eligible_lines: int = Field(default=0, ge=0)
    zero_price_eligible_units: Decimal = Field(default=Decimal("0"))

    status_category_summaries: list[SalesStatusSummary] = Field(default_factory=list)
    raw_status_summaries: list[SalesStatusSummary] = Field(default_factory=list)

    is_filtered: bool = Field(default=False)
    applied_filters: dict[str, Any] = Field(default_factory=dict)
    metric_version: str = Field(default="v1.0.0", min_length=1)
    schema_version: str = Field(default="v1.0.0", min_length=1)

    @model_validator(mode="after")
    def _validate_status_line_totals(self) -> OverallSalesMetrics:
        if self.raw_status_summaries:
            raw_sum = sum(s.line_count for s in self.raw_status_summaries)
            if raw_sum != self.total_source_rows:
                raise ValueError(
                    f"Raw status line count sum ({raw_sum}) != "
                    f"total_source_rows ({self.total_source_rows})."
                )
        return self


class OrderAnalytics(BaseModel):
    """Order-level and privacy-safe customerReferenceNumber analytics."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    total_orders_all_statuses: int = Field(..., ge=0)
    total_completed_orders: int = Field(..., ge=0)
    completed_line_count: int = Field(..., ge=0)
    orders_by_status_category: dict[str, int] = Field(default_factory=dict)
    orders_by_raw_status: dict[str, int] = Field(default_factory=dict)

    average_order_value: Decimal = Field(...)
    median_order_value: Decimal = Field(...)
    min_order_value: Decimal = Field(...)
    max_order_value: Decimal = Field(...)
    p90_order_value: Decimal = Field(...)
    average_units_per_order: Decimal = Field(...)
    average_sales_per_order: Decimal = Field(...)

    multi_line_order_count: int = Field(..., ge=0)
    multi_sku_order_count: int = Field(..., ge=0)
    multi_invoice_order_count: int = Field(..., ge=0)
    max_lines_per_order: int = Field(..., ge=0)
    order_line_count_distribution: dict[str, int] = Field(default_factory=dict)
    order_units_distribution: dict[str, int] = Field(default_factory=dict)

    unique_customer_references_completed: int = Field(..., ge=0)
    unique_customer_references_all: int = Field(..., ge=0)
    repeat_customer_reference_count: int = Field(..., ge=0)
    orders_per_customer_ref_avg: Decimal = Field(...)
    top_10_customer_ref_revenue_share_pct: Decimal = Field(...)
    customer_privacy_note: str = Field(..., min_length=5)
    metric_version: str = Field(default="v1.0.0", min_length=1)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SKUAnalytics(BaseModel):
    """Complete deterministic SKU-level performance metrics."""

    model_config = ConfigDict(extra="forbid")

    masked_sku: StrictStr = Field(..., min_length=1)
    item_name: str | None = Field(default=None)
    total_units: Decimal = Field(...)
    total_revenue: Decimal = Field(...)
    order_count: int = Field(..., ge=0)
    line_count: int = Field(..., ge=0)
    average_unit_selling_price: Decimal | None = Field(default=None)
    average_quantity_per_order: Decimal = Field(...)
    first_observed_sale: date | None = Field(default=None)
    last_observed_sale: date | None = Field(default=None)
    active_selling_days: int = Field(..., ge=0)
    observation_span_days: int = Field(..., ge=0)
    revenue_contribution_pct: Decimal = Field(...)
    units_contribution_pct: Decimal = Field(...)
    non_confirmed_line_count: int = Field(default=0, ge=0)
    non_confirmed_statuses: dict[str, int] = Field(default_factory=dict)
    zero_price_line_count: int = Field(default=0, ge=0)
    currency_code: str = Field(default="UNSPECIFIED")
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SKURankingEntry(BaseModel):
    """One ranked SKU record with tie-breaking and observation context."""

    model_config = ConfigDict(extra="forbid")

    rank: int = Field(..., ge=1)
    masked_sku: StrictStr = Field(..., min_length=1)
    item_name: str | None = Field(default=None)
    total_revenue: Decimal = Field(...)
    units_sold: Decimal = Field(...)
    number_of_orders: int = Field(..., ge=0)
    average_selling_price: Decimal | None = Field(default=None)
    revenue_contribution_pct: Decimal = Field(...)
    units_contribution_pct: Decimal = Field(...)
    first_sale_date: date | None = Field(default=None)
    last_sale_date: date | None = Field(default=None)
    active_selling_days: int = Field(..., ge=0)
    context_note: str = Field(..., min_length=3)


class SKURanking(BaseModel):
    """Six deterministic SKU ranking lists with documented tie-breakers and caveats."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    top_n: int = Field(..., ge=1)
    total_eligible_skus_ranked: int = Field(..., ge=0)
    non_moving_sku_count: int = Field(..., ge=0)
    zero_revenue_confirmed_sku_count: int = Field(default=0, ge=0)
    is_filtered: bool = Field(default=False)
    tie_breaking_rule: str = Field(..., min_length=5)
    performance_interpretation_caveat: str = Field(..., min_length=5)
    top_by_revenue: list[SKURankingEntry] = Field(default_factory=list)
    top_by_units: list[SKURankingEntry] = Field(default_factory=list)
    top_by_orders: list[SKURankingEntry] = Field(default_factory=list)
    top_by_avg_selling_price: list[SKURankingEntry] = Field(default_factory=list)
    lowest_by_revenue: list[SKURankingEntry] = Field(default_factory=list)
    lowest_by_units: list[SKURankingEntry] = Field(default_factory=list)
    non_moving_skus_sample: list[SKUAnalytics] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class VendorGroupMetric(BaseModel):
    """Deterministic revenue and volume metrics for one supplier or fulfillment route."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1)
    line_count: int = Field(..., ge=0)
    order_count: int = Field(..., ge=0)
    unique_skus: int = Field(..., ge=0)
    units_sold: Decimal = Field(...)
    total_sales: Decimal = Field(...)
    average_selling_price: Decimal | None = Field(default=None)
    sales_share_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    order_share_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))


class VendorAnalytics(BaseModel):
    """Supplier (`vendorType`) and fulfillment route (`Vendor`) breakdown with caveats."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    unique_suppliers_completed: int = Field(..., ge=0)
    unique_fulfillment_routes_completed: int = Field(..., ge=0)
    vendor_column_semantics: str = Field(..., min_length=5)
    manufacturer_limitation_note: str = Field(..., min_length=5)
    top_10_supplier_sales_share_pct: Decimal = Field(...)
    supplier_breakdown: list[VendorGroupMetric] = Field(default_factory=list)
    fulfillment_route_breakdown: list[VendorGroupMetric] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class CarrierMetric(BaseModel):
    """Deterministic logistics breakdown for one shippingCarrier value."""

    model_config = ConfigDict(extra="forbid")

    carrier_name: str = Field(..., min_length=1)
    line_count: int = Field(..., ge=0)
    order_count: int = Field(..., ge=0)
    units_sold: Decimal = Field(...)
    total_sales: Decimal = Field(...)
    order_share_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    sales_share_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    median_unit_price_positive: Decimal | None = Field(default=None)
    mean_unit_price_positive: Decimal | None = Field(default=None)
    is_unmapped: bool = Field(default=False)


class ShippingAnalytics(BaseModel):
    """Shipping carrier analytics preserving unmapped values and non-price caveats."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    carrier_disclaimer: str = Field(..., min_length=5)
    total_completed_orders: int = Field(..., ge=0)
    unmapped_carrier_lines: int = Field(..., ge=0)
    unmapped_carrier_orders: int = Field(..., ge=0)
    unmapped_carrier_units: Decimal = Field(...)
    unmapped_carrier_sales: Decimal = Field(...)
    unmapped_carrier_order_share_pct: Decimal = Field(...)
    unmapped_carrier_sales_share_pct: Decimal = Field(...)
    shipping_carrier_breakdown: list[CarrierMetric] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SalesTimeSeriesPoint(BaseModel):
    """One daily, weekly, or monthly point with explicit completeness boundaries."""

    model_config = ConfigDict(extra="forbid")

    granularity: Literal["daily", "weekly", "monthly"]
    period_key: str = Field(..., min_length=4)
    period_start: date
    period_end: date
    calendar_days_expected: int = Field(..., ge=1)
    calendar_days_covered: int = Field(..., ge=0)
    active_selling_days: int = Field(..., ge=0)
    is_complete_period: bool
    completeness_note: str | None = Field(default=None)
    line_count: int = Field(..., ge=0)
    order_count: int = Field(..., ge=0)
    units_sold: Decimal = Field(...)
    revenue: Decimal = Field(...)
    average_order_value: Decimal = Field(...)


class PeriodComparison(BaseModel):
    """Explicitly gated period-over-period comparison preventing invalid partial comparisons."""

    model_config = ConfigDict(extra="forbid")

    comparison_name: str = Field(..., min_length=3)
    granularity: Literal["weekly", "monthly", "window_half"]
    baseline_period: str = Field(..., min_length=1)
    current_period: str = Field(..., min_length=1)
    baseline_days: int = Field(..., ge=0)
    current_days: int = Field(..., ge=0)
    comparable: bool
    baseline_revenue: Decimal = Field(...)
    current_revenue: Decimal = Field(...)
    revenue_delta: Decimal | None = Field(default=None)
    revenue_pct_change: Decimal | None = Field(default=None)
    baseline_units: Decimal = Field(...)
    current_units: Decimal = Field(...)
    units_delta: Decimal | None = Field(default=None)
    baseline_orders: int = Field(..., ge=0)
    current_orders: int = Field(..., ge=0)
    orders_delta: int | None = Field(default=None)
    caveat: str = Field(..., min_length=5)


class SalesTrendsReport(BaseModel):
    """Complete daily, weekly, monthly series plus validated period comparisons."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    total_calendar_days: int = Field(..., ge=0)
    missing_calendar_dates: list[str] = Field(default_factory=list)
    trend_reliability_note: str = Field(..., min_length=5)
    daily_series: list[SalesTimeSeriesPoint] = Field(default_factory=list)
    weekly_series: list[SalesTimeSeriesPoint] = Field(default_factory=list)
    monthly_series: list[SalesTimeSeriesPoint] = Field(default_factory=list)
    period_comparisons: list[PeriodComparison] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SKUPerformanceSegmentAssignment(BaseModel):
    """Per-SKU segment assignment anchored in quantile/recency thresholds."""

    model_config = ConfigDict(extra="forbid")

    masked_sku: StrictStr = Field(..., min_length=1)
    segment: SKUPerformanceSegmentEnum
    total_revenue: Decimal = Field(...)
    total_units: Decimal = Field(...)
    order_count: int = Field(..., ge=0)
    first_sale_date: date | None = Field(default=None)
    last_sale_date: date | None = Field(default=None)
    active_selling_days: int = Field(..., ge=0)
    rationale: str = Field(..., min_length=3)


class SKUSegmentSummary(BaseModel):
    """Aggregate summary for one SKU performance segment."""

    model_config = ConfigDict(extra="forbid")

    segment: SKUPerformanceSegmentEnum
    sku_count: int = Field(..., ge=0)
    total_revenue: Decimal = Field(...)
    total_units: Decimal = Field(...)
    revenue_contribution_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    units_contribution_pct: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    representative_skus: list[str] = Field(default_factory=list)


class SKUPerformanceSegment(BaseModel):
    """Complete explainable SKU segmentation bundle (behavior-only, not profit)."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    threshold_method: str = Field(..., min_length=3)
    revenue_threshold: Decimal = Field(...)
    units_threshold: Decimal = Field(...)
    newly_observed_window_days: int = Field(..., ge=1)
    min_history_days_for_classification: int = Field(..., ge=1)
    rationale: str = Field(..., min_length=5)
    profitability_disclaimer: str = Field(..., min_length=5)
    segment_summaries: list[SKUSegmentSummary] = Field(default_factory=list)
    sku_assignments: list[SKUPerformanceSegmentAssignment] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SalesAnomaly(BaseModel):
    """Single explainable statistical or data-quality anomaly finding."""

    model_config = ConfigDict(extra="forbid")

    anomaly_id: str = Field(..., min_length=1)
    scope: Literal["record", "sku", "date", "status"]
    category: SalesAnomalyCategory
    masked_sku: str | None = Field(default=None)
    order_id: str | None = Field(default=None)
    source_row: int | None = Field(default=None, ge=1)
    metric: str = Field(..., min_length=1)
    observed_value: str = Field(..., min_length=1)
    reference_value: str = Field(..., min_length=1)
    detection_method: str = Field(..., min_length=3)
    explanation: str = Field(..., min_length=5)
    severity: SeverityLevel
    review_recommendation: str = Field(..., min_length=5)
    included_in_confirmed_analytics: bool
    schema_version: str = Field(default="v1.0.0", min_length=1)


class SalesAnomaliesReport(BaseModel):
    """Traceable sales anomalies with sensitivity impact summary."""

    model_config = ConfigDict(extra="forbid")

    observation_period: str = Field(..., min_length=1)
    total_anomalies_detected: int = Field(..., ge=0)
    counts_by_category: dict[str, int] = Field(default_factory=dict)
    counts_by_severity: dict[str, int] = Field(default_factory=dict)
    sensitivity_summary: dict[str, Any] = Field(default_factory=dict)
    anomalies: list[SalesAnomaly] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0", min_length=1)


# Clean Gemini response_schema-compatible models (lightweight CFG without array/string bounds)


class LLMSalesMetricValue(BaseModel):
    """Named metric pair compatible with Gemini response_schema finite-state compiler."""

    metric_name: str
    metric_value: str


class LLMSalesInsightDraft(BaseModel):
    """Lightweight Gemini draft validated strictly post-parse into BusinessInsight."""

    category: str
    statement_type: str
    title: str
    observation: str
    supporting_metric_names: list[str]
    supporting_metric_values: list[LLMSalesMetricValue]
    supporting_sku_or_group_refs: list[str]
    evidence_references: list[str]
    confidence: str
    business_implication: str
    recommended_action: str
    caveats: str | None = None


class LLMSalesInsightsOutput(BaseModel):
    """Structured Gemini response schema for M07 Business Insights synthesis."""

    insights: list[LLMSalesInsightDraft]


class SalesAnalyticsReport(BaseModel):
    """Authoritative complete JSON contract for Phase 7 Sales Analytics & BI."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    input_file: str = Field(..., min_length=1)
    input_file_hash_sha256: str = Field(..., min_length=16)
    input_row_count: int = Field(..., ge=0)
    processing_timestamp_utc: datetime
    analytics_version: str = Field(..., min_length=1)
    metric_definition_version: str = Field(..., min_length=1)
    schema_version: str = Field(..., min_length=1)
    dry_run: bool = Field(default=False)
    is_filtered: bool = Field(default=False)
    filter_summary: dict[str, Any] = Field(default_factory=dict)
    cross_sheet_sku_overlap_count: int = Field(default=0, ge=0)

    data_profile: SalesDataProfile
    data_quality_report: SalesDataQualityReport
    metric_definitions: list[SalesMetric]
    overall_metrics: OverallSalesMetrics
    order_analytics: OrderAnalytics
    sku_rankings: SKURanking
    sku_segmentation: SKUPerformanceSegment
    trends: SalesTrendsReport
    vendor_analytics: VendorAnalytics
    shipping_analytics: ShippingAnalytics
    anomalies: SalesAnomaliesReport
    insights: list[BusinessInsight] = Field(default_factory=list)
    data_quality_warnings: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    chart_paths: dict[str, str] = Field(default_factory=dict)
    exported_files: dict[str, str] = Field(default_factory=dict)
    usage_summary: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: Decimal | None = Field(default=None)
    duration_ms: int = Field(..., ge=0)


class SalesPipelineReport(BaseModel):
    """Concise execution roll-up emitted by SalesAnalyticsPipeline and CLI."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    generated_at_utc: datetime
    dry_run: bool
    input_file: str = Field(..., min_length=1)
    input_file_hash_sha256: str = Field(..., min_length=16)
    is_filtered: bool
    filter_summary: dict[str, Any] = Field(default_factory=dict)
    source_rows: int = Field(..., ge=0)
    valid_rows: int = Field(..., ge=0)
    eligible_rows: int = Field(..., ge=0)
    excluded_rows: int = Field(..., ge=0)
    duplicate_candidates: int = Field(..., ge=0)
    total_completed_orders: int = Field(..., ge=0)
    total_units_sold: Decimal
    gross_sales_amount: Decimal
    currency_code: str
    unique_skus_sold: int = Field(..., ge=0)
    anomalies_detected: int = Field(..., ge=0)
    insights_generated: int = Field(..., ge=0)
    insight_source: str = Field(..., min_length=1)
    charts_generated: int = Field(..., ge=0)
    cache_hit: bool = Field(default=False)
    duration_ms: int = Field(..., ge=0)
    usage_summary: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: Decimal | None = Field(default=None)
    exported_files: dict[str, str] = Field(default_factory=dict)
    schema_version: str = Field(default="v1.0.0", min_length=1)
