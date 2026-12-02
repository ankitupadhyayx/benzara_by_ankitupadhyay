"""Pipeline state, LangGraph state TypedDict, and execution report contracts."""

from __future__ import annotations

import operator
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator, model_validator

from schemas.competitor import (
    CompetitorPipelineReport,
    CompetitorResearchReport,
    CompetitorResult,
)
from schemas.content import ContentPipelineReport, ProductContent
from schemas.image import ImageGenerationResult, ImagePipelineReport
from schemas.sales import (
    BusinessInsight,
    SalesAnalyticsReport,
    SalesMetrics,
    SalesPipelineReport,
    SeverityLevel,
)
from schemas.vendor import VendorProduct


class ExecutionStatus(StrEnum):
    """Canonical task/stage execution status enum."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class OverallPipelineStatus(StrEnum):
    """Overall run outcome enum."""

    SUCCESS = "success"
    PARTIAL_SUCCESS = "partial_success"
    FAILED = "failed"


class IngestionStatus(StrEnum):
    """Ingestion stage outcome enum."""

    SUCCESS = "success"
    FAILED = "failed"


class LogEventLevel(StrEnum):
    """Structured execution log event severity."""

    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class DataQualityIssue(BaseModel):
    """Granular, traceable data quality observation or defect."""

    model_config = ConfigDict(extra="forbid")

    issue_id: str = Field(..., min_length=1)
    dataset_name: str = Field(..., min_length=1)
    source_row: int | None = Field(
        default=None,
        ge=1,
        description="1-based Excel row index for single-row issues, or None for bulk summaries.",
    )
    column_name: str | None = Field(default=None)
    severity: SeverityLevel
    issue_type: str = Field(..., min_length=1)
    description: str = Field(..., min_length=3)
    original_value: Any = Field(default=None)
    action_taken: str = Field(..., min_length=3)
    affected_rows_count: int = Field(default=1, ge=1)
    sample_source_rows: list[int] = Field(default_factory=list)


class DatasetQualitySummary(BaseModel):
    """Per-dataset quality metrics and score breakdown."""

    model_config = ConfigDict(extra="forbid")

    dataset_name: str = Field(..., min_length=1)
    total_source_records: int = Field(..., ge=0)
    valid_records: int = Field(..., ge=0)
    invalid_records: int = Field(..., ge=0)
    info_count: int = Field(..., ge=0)
    warning_count: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    critical_count: int = Field(..., ge=0)
    duplicate_count: int = Field(..., ge=0)
    missing_value_summary: dict[str, int] = Field(default_factory=dict)
    cleaning_operations: list[str] = Field(default_factory=list)
    quality_score: float = Field(..., ge=0.0, le=100.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_counts(self) -> DatasetQualitySummary:
        if self.valid_records + self.invalid_records != self.total_source_records:
            raise ValueError("valid_records + invalid_records must equal total_source_records.")
        return self


class DataQualityReport(BaseModel):
    """Workbook-wide data quality report with transparent severity-weighted scoring."""

    model_config = ConfigDict(extra="forbid")

    workbook_path: str = Field(..., min_length=1)
    generated_at_utc: datetime
    total_source_records: int = Field(..., ge=0)
    valid_records: int = Field(..., ge=0)
    invalid_records: int = Field(..., ge=0)
    info_count: int = Field(..., ge=0)
    warning_count: int = Field(..., ge=0)
    error_count: int = Field(..., ge=0)
    critical_count: int = Field(..., ge=0)
    duplicate_count: int = Field(..., ge=0)
    missing_value_summary: dict[str, dict[str, int]] = Field(default_factory=dict)
    cleaning_operations: list[str] = Field(default_factory=list)
    dataset_quality_score: float = Field(..., ge=0.0, le=100.0, allow_inf_nan=False)
    dataset_summaries: dict[str, DatasetQualitySummary] = Field(default_factory=dict)
    quality_score_formula: str = Field(..., min_length=5)
    severity_weights: dict[str, float] = Field(default_factory=dict)
    issues: list[DataQualityIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_totals(self) -> DataQualityReport:
        if self.valid_records + self.invalid_records != self.total_source_records:
            raise ValueError("valid_records + invalid_records must equal total_source_records.")
        return self


class InvalidVendorRecord(BaseModel):
    """Quarantined vendor row preserving raw source data and failure diagnostics."""

    model_config = ConfigDict(extra="forbid")

    source_row_index: int = Field(..., ge=2)
    raw_sku: Any = Field(default=None)
    raw_data: dict[str, Any] = Field(default_factory=dict)
    error_reasons: list[str] = Field(..., min_length=1)


class VendorDataset(BaseModel):
    """Validated vendor dataset container with column inventory and provenance."""

    model_config = ConfigDict(extra="forbid")

    sheet_name: str = Field(..., min_length=1)
    source_row_count: int = Field(..., ge=0)
    valid_count: int = Field(..., ge=0)
    invalid_count: int = Field(..., ge=0)
    valid_records: list[VendorProduct] = Field(default_factory=list)
    invalid_records: list[InvalidVendorRecord] = Field(default_factory=list)
    raw_columns: list[str] = Field(default_factory=list)
    expected_columns: list[str] = Field(default_factory=list)
    unexpected_columns: list[str] = Field(default_factory=list)
    missing_optional_columns: list[str] = Field(default_factory=list)
    duplicate_skus: list[str] = Field(default_factory=list)
    cleaning_operations: list[str] = Field(default_factory=list)


class SalesDataset(BaseModel):
    """Boundary-validated sales dataset summary (bulk rows stay in Pandas/Parquet)."""

    model_config = ConfigDict(extra="forbid")

    sheet_name: str = Field(..., min_length=1)
    source_row_count: int = Field(..., ge=0)
    valid_row_count: int = Field(..., ge=0)
    invalid_row_count: int = Field(..., ge=0)
    raw_columns: list[str] = Field(default_factory=list)
    expected_columns: list[str] = Field(default_factory=list)
    unexpected_columns: list[str] = Field(default_factory=list)
    exact_duplicate_rows: int = Field(default=0, ge=0)
    duplicate_order_sku_pairs: int = Field(default=0, ge=0)
    date_min: str | None = Field(default=None)
    date_max: str | None = Field(default=None)
    distinct_order_dates: int = Field(default=0, ge=0)
    status_counts: dict[str, int] = Field(default_factory=dict)
    carrier_counts: dict[str, int] = Field(default_factory=dict)
    column_semantics: dict[str, dict[str, Any]] = Field(default_factory=dict)
    cleaning_operations: list[str] = Field(default_factory=list)
    parquet_path: str | None = Field(default=None)


class IngestionResult(BaseModel):
    """Complete output contract for Phase 1A ingestion + validation."""

    model_config = ConfigDict(extra="forbid")

    input_file: str = Field(..., min_length=1)
    workbook_metadata: dict[str, Any] = Field(default_factory=dict)
    vendor_dataset: VendorDataset
    sales_dataset: SalesDataset
    quality_report: DataQualityReport
    cleaning_report: DataCleaningReport
    cross_sheet_sku_overlap_count: int = Field(..., ge=0)
    duration_ms: int = Field(..., ge=0)
    exported_files: dict[str, str] = Field(default_factory=dict)


class ExecutionLogEntry(BaseModel):
    """Structured pipeline event persisted into state and execution reports."""

    model_config = ConfigDict(extra="forbid")

    timestamp_utc: datetime
    level: LogEventLevel
    module: str = Field(..., min_length=1)
    sku: str | None = Field(default=None)
    event: str = Field(..., min_length=1)
    detail: str = Field(..., min_length=1)


class SKUExecutionStatus(BaseModel):
    """Per-SKU status matrix required in the final execution summary."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    ingestion_status: IngestionStatus
    content_status: ExecutionStatus
    image_status: ExecutionStatus
    competitor_status: ExecutionStatus
    overall_sku_status: ExecutionStatus
    notes: list[str] = Field(default_factory=list)

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank.")
        return cleaned

    @field_validator("overall_sku_status", mode="after")
    @classmethod
    def _validate_overall_status(cls, value: ExecutionStatus) -> ExecutionStatus:
        if value == ExecutionStatus.SKIPPED:
            raise ValueError("overall_sku_status must be 'success', 'partial', or 'failed'.")
        return value


class StageExecutionSummary(BaseModel):
    """Execution roll-up for a single pipeline stage/module."""

    model_config = ConfigDict(extra="forbid")

    stage_name: str = Field(..., min_length=1)
    branch: str | None = Field(default=None)
    status: ExecutionStatus
    execution_mode: str | None = Field(default=None)
    provenance: str | None = Field(default=None)
    model_used: str | None = Field(default=None)
    duration_ms: int = Field(..., ge=0)
    succeeded_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: str | None = Field(default=None)
    error_summary: str | None = Field(default=None)


class DataCleaningReport(BaseModel):
    """Audit counts produced by deterministic validation & cleaning (M02)."""

    model_config = ConfigDict(extra="forbid")

    vendor_rows_read: int = Field(..., ge=0)
    vendor_rows_valid: int = Field(..., ge=0)
    vendor_rows_quarantined: int = Field(..., ge=0)
    sales_rows_read: int = Field(..., ge=0)
    sales_exact_duplicates_removed: int = Field(..., ge=0)
    sales_qty_price_mismatches: int = Field(..., ge=0)
    cross_sheet_sku_overlap_count: int = Field(..., ge=0)
    anomalies: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_vendor_counts(self) -> DataCleaningReport:
        if self.vendor_rows_valid + self.vendor_rows_quarantined != self.vendor_rows_read:
            raise ValueError(
                "vendor_rows_valid + vendor_rows_quarantined must equal vendor_rows_read."
            )
        return self


class PipelineExecutionReport(BaseModel):
    """Final audit & operational report emitted by M09."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    started_at_utc: datetime
    completed_at_utc: datetime
    input_file: str = Field(..., min_length=1)
    overall_status: OverallPipelineStatus
    sku_statuses: list[SKUExecutionStatus]
    stage_summaries: list[StageExecutionSummary]
    totals: dict[str, int] = Field(
        ...,
        description="Aggregate counts across SKUs and operations (succeeded, failed, skipped).",
    )

    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    generated_artifacts: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_report_integrity(self) -> PipelineExecutionReport:
        if self.completed_at_utc < self.started_at_utc:
            raise ValueError("completed_at_utc cannot precede started_at_utc.")
        seen_skus: set[str] = set()
        for entry in self.sku_statuses:
            if entry.sku in seen_skus:
                raise ValueError(f"Duplicate SKUExecutionStatus detected for SKU '{entry.sku}'.")
            seen_skus.add(entry.sku)
        return self


class ArtifactManifestEntry(BaseModel):
    """Traceable manifest entry describing a verified generated file on disk."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str = Field(..., min_length=1)
    artifact_type: str = Field(..., min_length=1)
    relative_path: str = Field(..., min_length=1)
    source_stage: str = Field(..., min_length=1)
    related_sku: str | None = Field(default=None)
    generation_timestamp: datetime
    provenance_classification: str = Field(..., min_length=1)
    validation_status: str = Field(..., min_length=1)
    size_bytes: int = Field(..., ge=0)


class PipelineState(TypedDict, total=False):
    """LangGraph StateGraph state schema with safe list reducers for parallel branches."""

    run_id: str
    input_path: str
    input_file_hash_sha256: str
    started_at_utc: str
    execution_mode: str
    resumed_from_checkpoint: bool

    # Ingestion & Cleaning (populated prior to Vendor/Sales branch split)
    ingestion_succeeded: bool
    ingestion_result: IngestionResult | None
    vendor_dataset: VendorDataset | None
    sales_dataset: SalesDataset | None
    vendor_products: list[VendorProduct]
    sales_records_ref: str
    cleaning_report: DataCleaningReport | None

    # Vendor Processing Branch (reducer-protected for concurrency safety)
    content_results: Annotated[list[ProductContent], operator.add]
    content_report: ContentPipelineReport | None
    image_results: Annotated[list[ImageGenerationResult], operator.add]
    image_report: ImagePipelineReport | None
    competitor_results: Annotated[list[CompetitorResult], operator.add]
    competitor_reports: Annotated[list[CompetitorResearchReport], operator.add]
    competitor_pipeline_report: CompetitorPipelineReport | None
    vendor_branch_status: ExecutionStatus | None

    # Sales Processing Branch
    sales_metrics: SalesMetrics | None
    sales_analytics_report: SalesAnalyticsReport | None
    sales_pipeline_report: SalesPipelineReport | None
    insights: Annotated[list[BusinessInsight], operator.add]
    sales_branch_status: ExecutionStatus | None

    # Observability & Final Reporting (reducer-protected)
    sku_statuses: Annotated[list[SKUExecutionStatus], operator.add]
    stage_summaries: Annotated[list[StageExecutionSummary], operator.add]
    exported_files_by_stage: Annotated[list[dict[str, str]], operator.add]
    warnings: Annotated[list[str], operator.add]
    errors: Annotated[list[ExecutionLogEntry], operator.add]
    execution_report: PipelineExecutionReport | None
    artifact_manifest: list[ArtifactManifestEntry]
    final_report_paths: dict[str, str]
    output_paths: dict[str, str]


class PipelineStateSnapshot(BaseModel):
    """Pydantic-validated export snapshot constructed at M09 fan-in."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(..., min_length=1)
    input_path: str = Field(..., min_length=1)
    cleaning_report: DataCleaningReport
    vendor_products: list[VendorProduct]
    content_results: list[ProductContent]
    image_results: list[ImageGenerationResult]
    competitor_results: list[CompetitorResult]
    sales_metrics: SalesMetrics | None = Field(default=None)
    insights: list[BusinessInsight] = Field(default_factory=list)
    execution_report: PipelineExecutionReport
