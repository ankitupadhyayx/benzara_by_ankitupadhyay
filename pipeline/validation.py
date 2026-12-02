"""M02: Deterministic data validation, cleaning, quality scoring, and ingestion exports."""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from pipeline.ingestion import (
    SOURCE_ROW_COL,
    RawWorkbookBundle,
    SheetColumnAudit,
)
from schemas import (
    AssemblyRequired,
    DataCleaningReport,
    DataQualityIssue,
    DataQualityReport,
    DatasetQualitySummary,
    DimensionSpec,
    IngestionResult,
    InvalidVendorRecord,
    SalesDataset,
    SeverityLevel,
    VendorDataset,
    VendorProduct,
)
from utils.file_io import atomic_write_json, atomic_write_parquet, atomic_write_text

AMOUNT_TOLERANCE = 0.02

SEVERITY_WEIGHTS: dict[str, float] = {
    SeverityLevel.INFO.value: 0.0,
    SeverityLevel.WARNING.value: 0.10,
    SeverityLevel.ERROR.value: 1.0,
    SeverityLevel.CRITICAL.value: 3.0,
}

QUALITY_SCORE_FORMULA = (
    "score = max(0.0, round(100.0 * (1.0 - min(1.0, weighted_defect_units / "
    "max(1, total_records))), 2)); row-level issues deduplicated by max severity per "
    "(dataset, source_row), aggregated issues weighted by affected_rows_count; "
    "INFO=0.0, WARNING=0.10, ERROR=1.0, CRITICAL=3.0"
)

_BULLET_RE = re.compile(r"^Bullet\s+(\d+)$")
_TRAILING_PUNCT_RE = re.compile(r"[,;\s]+$")
_URL_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+(?::\d+)?$")


@dataclass
class ValidationBundle:
    """Runtime container pairing Pydantic IngestionResult with bulk cleaned Pandas DataFrames."""

    ingestion_result: IngestionResult
    cleaned_sales_df: pd.DataFrame
    data_profile: dict[str, Any]


def _is_missing_cell(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and (math.isnan(value) or pd.isna(value)):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _to_clean_optional_str(value: Any) -> tuple[str | None, bool]:
    """Return (trimmed_or_None, was_whitespace_trimmed)."""
    if _is_missing_cell(value):
        return None, False
    raw = str(value)
    trimmed = raw.strip()
    if not trimmed:
        return None, False
    return trimmed, raw != trimmed


def _validate_url_syntax(url: str) -> bool:
    """Validate HTTP/HTTPS URL structure strictly without making network calls."""
    if any(ch.isspace() for ch in url):
        return False
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    if not parsed.netloc:
        return False
    host = parsed.hostname or ""
    if not host or (host != "localhost" and "." not in host):
        return False
    return bool(_URL_HOST_RE.match(parsed.netloc))


def _parse_assembly_flag(value: Any) -> tuple[AssemblyRequired, bool]:
    """Map raw assembly cell to AssemblyRequired enum. Returns (enum, recognized)."""
    cleaned, _ = _to_clean_optional_str(value)
    if cleaned is None:
        return AssemblyRequired.UNKNOWN, True
    lowered = cleaned.lower()
    if lowered in {"yes", "y", "true", "1"}:
        return AssemblyRequired.YES, True
    if lowered in {"no", "n", "false", "0"}:
        return AssemblyRequired.NO, True
    return AssemblyRequired.UNKNOWN, False


def _compute_quality_score(total_records: int, issues: list[DataQualityIssue]) -> float:
    """Compute a severity-weighted dataset quality score in [0.0, 100.0].

    Row-level issues (source_row != None) contribute at most the highest severity weight
    observed on that row so one multi-column defect row cannot disproportionately exceed
    a 1.0 record-error penalty. Bulk summary issues (source_row == None) contribute
    weight * affected_rows_count.
    """
    if total_records <= 0:
        return 0.0

    row_max_weights: dict[tuple[str, int], float] = {}
    bulk_defect_units = 0.0

    for issue in issues:
        weight = SEVERITY_WEIGHTS.get(issue.severity.value, 0.0)
        if issue.source_row is not None:
            key = (issue.dataset_name, issue.source_row)
            prev = row_max_weights.get(key, 0.0)
            if weight > prev:
                row_max_weights[key] = weight
        else:
            bulk_defect_units += weight * issue.affected_rows_count

    weighted_defects = sum(row_max_weights.values()) + bulk_defect_units
    penalty_ratio = min(1.0, weighted_defects / max(1, total_records))
    return max(0.0, round(100.0 * (1.0 - penalty_ratio), 2))


def _resolve_col(columns: list[str], *candidates: str) -> str | None:
    """Return the first matching column name preserving exact sheet header casing."""
    col_set = set(columns)
    for cand in candidates:
        if cand in col_set:
            return cand
    return None


class _IssueCollector:
    """Sequential ID generator for traceable DataQualityIssue records."""

    def __init__(self) -> None:
        self._counter = 0
        self.issues: list[DataQualityIssue] = []

    def add(
        self,
        *,
        dataset_name: str,
        source_row: int | None,
        column_name: str | None,
        severity: SeverityLevel,
        issue_type: str,
        description: str,
        original_value: Any,
        action_taken: str,
        affected_rows_count: int = 1,
        sample_source_rows: list[int] | None = None,
    ) -> DataQualityIssue:
        self._counter += 1
        issue = DataQualityIssue(
            issue_id=f"DQ-{self._counter:05d}",
            dataset_name=dataset_name,
            source_row=source_row,
            column_name=column_name,
            severity=severity,
            issue_type=issue_type,
            description=description,
            original_value=original_value,
            action_taken=action_taken,
            affected_rows_count=affected_rows_count,
            sample_source_rows=sample_source_rows or ([] if source_row is None else [source_row]),
        )
        self.issues.append(issue)
        return issue


class DataValidationService:
    """M02 deterministic validation, cleaning, provenance, and quality reporting service."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("benzara.validation")

    def validate_and_clean(self, raw_bundle: RawWorkbookBundle) -> ValidationBundle:
        """Validate and clean both vendor and sales sheets without cross-sheet SKU joins."""
        started_perf = time.perf_counter()
        collector = _IssueCollector()

        vendor_dataset, vendor_missing, vendor_ops = self._validate_vendor_sheet(
            raw_bundle.vendor_df,
            raw_bundle.vendor_audit,
            collector,
        )
        sales_dataset, cleaned_sales_df, sales_missing, sales_ops, exact_dups, mismatches = (
            self._validate_sales_sheet(
                raw_bundle.sales_df,
                raw_bundle.sales_audit,
                collector,
            )
        )

        cross_overlap = self._compute_cross_sheet_overlap(vendor_dataset, cleaned_sales_df)
        if cross_overlap == 0:
            collector.add(
                dataset_name="workbook",
                source_row=None,
                column_name="SKU / Masked SKU",
                severity=SeverityLevel.INFO,
                issue_type="disjoint_sheet_skus_confirmed",
                description=(
                    "Vendor SKU/Masked SKU and sales Masked SKU have zero overlap (0 matches). "
                    "No cross-sheet join performed."
                ),
                original_value={"overlap_count": 0},
                action_taken="Kept vendor and sales datasets completely isolated.",
                affected_rows_count=1,
            )
        else:
            collector.add(
                dataset_name="workbook",
                source_row=None,
                column_name="SKU / Masked SKU",
                severity=SeverityLevel.INFO,
                issue_type="cross_sheet_sku_overlap_detected",
                description=f"Detected {cross_overlap} shared SKUs between vendor and sales.",
                original_value={"overlap_count": cross_overlap},
                action_taken="Recorded overlap metric without forced automated joining.",
                affected_rows_count=1,
            )

        vendor_issues = [i for i in collector.issues if i.dataset_name == vendor_dataset.sheet_name]
        sales_issues = [i for i in collector.issues if i.dataset_name == sales_dataset.sheet_name]

        vendor_score = _compute_quality_score(vendor_dataset.source_row_count, vendor_issues)
        sales_score = _compute_quality_score(sales_dataset.source_row_count, sales_issues)

        total_records = vendor_dataset.source_row_count + sales_dataset.source_row_count
        valid_records = vendor_dataset.valid_count + sales_dataset.valid_row_count
        invalid_records = vendor_dataset.invalid_count + sales_dataset.invalid_row_count
        overall_score = _compute_quality_score(total_records, collector.issues)

        def _count_sev(items: list[DataQualityIssue], sev: SeverityLevel) -> int:
            return sum(1 for item in items if item.severity == sev)

        vendor_summary = DatasetQualitySummary(
            dataset_name=vendor_dataset.sheet_name,
            total_source_records=vendor_dataset.source_row_count,
            valid_records=vendor_dataset.valid_count,
            invalid_records=vendor_dataset.invalid_count,
            info_count=_count_sev(vendor_issues, SeverityLevel.INFO),
            warning_count=_count_sev(vendor_issues, SeverityLevel.WARNING),
            error_count=_count_sev(vendor_issues, SeverityLevel.ERROR),
            critical_count=_count_sev(vendor_issues, SeverityLevel.CRITICAL),
            duplicate_count=len(vendor_dataset.duplicate_skus),
            missing_value_summary=vendor_missing,
            cleaning_operations=vendor_ops,
            quality_score=vendor_score,
        )
        sales_summary = DatasetQualitySummary(
            dataset_name=sales_dataset.sheet_name,
            total_source_records=sales_dataset.source_row_count,
            valid_records=sales_dataset.valid_row_count,
            invalid_records=sales_dataset.invalid_row_count,
            info_count=_count_sev(sales_issues, SeverityLevel.INFO),
            warning_count=_count_sev(sales_issues, SeverityLevel.WARNING),
            error_count=_count_sev(sales_issues, SeverityLevel.ERROR),
            critical_count=_count_sev(sales_issues, SeverityLevel.CRITICAL),
            duplicate_count=sales_dataset.exact_duplicate_rows,
            missing_value_summary=sales_missing,
            cleaning_operations=sales_ops,
            quality_score=sales_score,
        )

        all_ops = [*vendor_ops, *sales_ops]
        quality_report = DataQualityReport(
            workbook_path=str(raw_bundle.input_path),
            generated_at_utc=datetime.now(UTC),
            total_source_records=total_records,
            valid_records=valid_records,
            invalid_records=invalid_records,
            info_count=_count_sev(collector.issues, SeverityLevel.INFO),
            warning_count=_count_sev(collector.issues, SeverityLevel.WARNING),
            error_count=_count_sev(collector.issues, SeverityLevel.ERROR),
            critical_count=_count_sev(collector.issues, SeverityLevel.CRITICAL),
            duplicate_count=len(vendor_dataset.duplicate_skus) + exact_dups,
            missing_value_summary={
                vendor_dataset.sheet_name: vendor_missing,
                sales_dataset.sheet_name: sales_missing,
            },
            cleaning_operations=all_ops,
            dataset_quality_score=overall_score,
            dataset_summaries={
                vendor_dataset.sheet_name: vendor_summary,
                sales_dataset.sheet_name: sales_summary,
            },
            quality_score_formula=QUALITY_SCORE_FORMULA,
            severity_weights=SEVERITY_WEIGHTS,
            issues=collector.issues,
        )

        cleaning_report = DataCleaningReport(
            vendor_rows_read=vendor_dataset.source_row_count,
            vendor_rows_valid=vendor_dataset.valid_count,
            vendor_rows_quarantined=vendor_dataset.invalid_count,
            sales_rows_read=sales_dataset.source_row_count,
            sales_exact_duplicates_removed=0,
            sales_qty_price_mismatches=mismatches,
            cross_sheet_sku_overlap_count=cross_overlap,
            anomalies=[
                issue.description
                for issue in collector.issues
                if issue.severity
                in (SeverityLevel.WARNING, SeverityLevel.ERROR, SeverityLevel.CRITICAL)
            ][:50],
        )

        validation_ms = int((time.perf_counter() - started_perf) * 1000)
        total_ms = raw_bundle.ingestion_duration_ms + validation_ms

        ingestion_result = IngestionResult(
            input_file=str(raw_bundle.input_path),
            workbook_metadata=raw_bundle.workbook_metadata,
            vendor_dataset=vendor_dataset,
            sales_dataset=sales_dataset,
            quality_report=quality_report,
            cleaning_report=cleaning_report,
            cross_sheet_sku_overlap_count=cross_overlap,
            duration_ms=total_ms,
        )

        data_profile = self._build_data_profile(
            raw_bundle=raw_bundle,
            vendor_dataset=vendor_dataset,
            sales_dataset=sales_dataset,
            cleaned_sales_df=cleaned_sales_df,
            vendor_missing=vendor_missing,
            sales_missing=sales_missing,
            cross_overlap=cross_overlap,
            validation_ms=validation_ms,
        )

        self._logger.info(
            "Validation complete in %d ms: vendor=%d/%d valid (score=%.2f), "
            "sales=%d/%d valid (score=%.2f), overall_score=%.2f.",
            validation_ms,
            vendor_dataset.valid_count,
            vendor_dataset.source_row_count,
            vendor_score,
            sales_dataset.valid_row_count,
            sales_dataset.source_row_count,
            sales_score,
            overall_score,
        )

        return ValidationBundle(
            ingestion_result=ingestion_result,
            cleaned_sales_df=cleaned_sales_df,
            data_profile=data_profile,
        )

    def export_ingestion_outputs(
        self, bundle: ValidationBundle, output_dir: Path | str
    ) -> dict[str, str]:
        """Atomically export all Phase 1A ingestion, quality, and dataset artifacts."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        parquet_path = out_dir / "cleaned_sales_data.parquet"
        vendor_json_path = out_dir / "cleaned_vendor_data.json"
        quality_json_path = out_dir / "data_quality_report.json"
        profile_json_path = out_dir / "data_profile.json"
        summary_md_path = out_dir / "ingestion_summary.md"

        # 1. Parquet sales export
        parquet_df = self._prepare_sales_df_for_parquet(bundle.cleaned_sales_df)
        atomic_write_parquet(parquet_path, parquet_df)
        bundle.ingestion_result.sales_dataset.parquet_path = str(parquet_path)

        # 2. Cleaned vendor JSON export
        vendor_payload = {
            "sheet_name": bundle.ingestion_result.vendor_dataset.sheet_name,
            "source_row_count": bundle.ingestion_result.vendor_dataset.source_row_count,
            "valid_count": bundle.ingestion_result.vendor_dataset.valid_count,
            "invalid_count": bundle.ingestion_result.vendor_dataset.invalid_count,
            "duplicate_skus": bundle.ingestion_result.vendor_dataset.duplicate_skus,
            "unexpected_columns": bundle.ingestion_result.vendor_dataset.unexpected_columns,
            "valid_records": [
                item.model_dump(mode="json")
                for item in bundle.ingestion_result.vendor_dataset.valid_records
            ],
            "invalid_records": [
                item.model_dump(mode="json")
                for item in bundle.ingestion_result.vendor_dataset.invalid_records
            ],
        }
        atomic_write_json(vendor_json_path, vendor_payload)

        # 3. Data quality report JSON export
        atomic_write_json(
            quality_json_path, bundle.ingestion_result.quality_report.model_dump(mode="json")
        )

        # 4. Data profile JSON export
        atomic_write_json(profile_json_path, bundle.data_profile)

        # 5. Markdown summary export
        exported_map = {
            "data_profile": str(profile_json_path),
            "data_quality_report": str(quality_json_path),
            "cleaned_vendor_data": str(vendor_json_path),
            "cleaned_sales_data": str(parquet_path),
            "ingestion_summary": str(summary_md_path),
        }
        bundle.ingestion_result.exported_files = exported_map

        summary_markdown = self._render_ingestion_summary_md(bundle, exported_map)
        atomic_write_text(summary_md_path, summary_markdown)
        return exported_map

    def _validate_vendor_sheet(
        self,
        vendor_df: pd.DataFrame,
        audit: SheetColumnAudit,
        collector: _IssueCollector,
    ) -> tuple[VendorDataset, dict[str, int], list[str]]:
        sheet_name = audit.sheet_name
        raw_cols = audit.raw_columns
        expected_set = set(audit.expected_columns_present)
        unexpected_cols = list(audit.unexpected_columns)
        operations: set[str] = set()
        missing_summary: dict[str, int] = {}

        if unexpected_cols:
            operations.add("preserved_unexpected_vendor_columns")
            collector.add(
                dataset_name=sheet_name,
                source_row=None,
                column_name=", ".join(unexpected_cols),
                severity=SeverityLevel.INFO,
                issue_type="unexpected_columns_preserved",
                description=(
                    f"Preserved {len(unexpected_cols)} unexpected column(s) in vendor data."
                ),
                original_value=unexpected_cols,
                action_taken="Stored in VendorProduct.extra_columns without discarding.",
                affected_rows_count=len(vendor_df),
            )

        for err_cell in audit.formula_error_cells:
            collector.add(
                dataset_name=sheet_name,
                source_row=err_cell["source_row"],
                column_name=err_cell["column"],
                severity=SeverityLevel.ERROR,
                issue_type="excel_formula_error",
                description=f"Cell contains Excel formula error '{err_cell['value']}'.",
                original_value=err_cell["value"],
                action_taken="Preserved raw value and flagged formula error.",
            )

        # Identify bullet columns sorted dynamically by N
        bullet_cols: list[tuple[int, str]] = []
        for col in raw_cols:
            match = _BULLET_RE.match(col)
            if match:
                bullet_cols.append((int(match.group(1)), col))
        bullet_cols.sort(key=lambda pair: pair[0])

        assembly_col = _resolve_col(raw_cols, "Assembly Required", "Assembly")
        core_known_cols = {
            "SKU",
            "Masked SKU",
            "Vendor1 Name",
            "Brand",
            "Category",
            "Color",
            "Material Used",
            "Image URL 1",
            *(col for _, col in bullet_cols),
        }
        if assembly_col:
            core_known_cols.add(assembly_col)

        # Missing value counts per core column (excluding unused ragged trailing bullets)
        for col in raw_cols:
            if col in vendor_df.columns:
                null_cnt = int(sum(1 for v in vendor_df[col] if _is_missing_cell(v)))
                if null_cnt > 0:
                    missing_summary[col] = null_cnt

        valid_records: list[VendorProduct] = []
        invalid_records: list[InvalidVendorRecord] = []
        seen_skus: Counter[str] = Counter()
        duplicate_skus: list[str] = []

        for row_dict in vendor_df.to_dict(orient="records"):
            source_row = int(row_dict[SOURCE_ROW_COL])
            row_transformations: list[str] = []
            row_warnings: list[str] = []
            raw_attributes: dict[str, Any] = {
                col: row_dict[col]
                for col in raw_cols
                if col not in {bcol for _, bcol in bullet_cols}
                and not _is_missing_cell(row_dict.get(col))
            }

            raw_sku = row_dict.get("SKU")
            sku_clean, sku_trimmed = _to_clean_optional_str(raw_sku)
            if sku_clean is None:
                invalid_records.append(
                    InvalidVendorRecord(
                        source_row_index=source_row,
                        raw_sku=raw_sku,
                        raw_data=raw_attributes,
                        error_reasons=["Missing or blank mandatory SKU."],
                    )
                )
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="SKU",
                    severity=SeverityLevel.ERROR,
                    issue_type="missing_sku",
                    description="Mandatory vendor SKU is missing or blank.",
                    original_value=raw_sku,
                    action_taken="Quarantined row in VendorDataset.invalid_records.",
                )
                continue

            if sku_trimmed:
                row_transformations.append("trimmed_sku_whitespace")
                operations.add("trimmed_sku_whitespace")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="SKU",
                    severity=SeverityLevel.INFO,
                    issue_type="whitespace_trimmed",
                    description="Trimmed leading/trailing whitespace on SKU.",
                    original_value=raw_sku,
                    action_taken=f"Normalized to '{sku_clean}' while preserving raw SKU.",
                )

            seen_skus[sku_clean] += 1
            if seen_skus[sku_clean] > 1:
                if sku_clean not in duplicate_skus:
                    duplicate_skus.append(sku_clean)
                row_warnings.append(f"Duplicate SKU detected: '{sku_clean}'.")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="SKU",
                    severity=SeverityLevel.ERROR,
                    issue_type="duplicate_sku",
                    description=f"Duplicate SKU '{sku_clean}' encountered on row {source_row}.",
                    original_value=raw_sku,
                    action_taken="Preserved duplicate record and flagged in duplicate_skus.",
                )

            masked_sku, msku_trimmed = _to_clean_optional_str(row_dict.get("Masked SKU"))
            if masked_sku is None:
                row_warnings.append("Missing Masked SKU.")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Masked SKU",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_masked_sku",
                    description="Masked SKU is missing.",
                    original_value=row_dict.get("Masked SKU"),
                    action_taken="Preserved as None without inventing identifier.",
                )
            elif msku_trimmed:
                row_transformations.append("trimmed_masked_sku_whitespace")
                operations.add("trimmed_masked_sku_whitespace")

            vendor_name, vn_trim = _to_clean_optional_str(row_dict.get("Vendor1 Name"))
            if vn_trim:
                row_transformations.append("trimmed_vendor_name")
                operations.add("trimmed_vendor_name")
            if vendor_name is None and "Vendor1 Name" in expected_set:
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Vendor1 Name",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_vendor_name",
                    description="Vendor1 Name is empty.",
                    original_value=row_dict.get("Vendor1 Name"),
                    action_taken="Preserved as None without inventing supplier name.",
                )

            brand, br_trim = _to_clean_optional_str(row_dict.get("Brand"))
            if br_trim:
                row_transformations.append("trimmed_brand")
                operations.add("trimmed_brand")
            if brand is None and "Brand" in expected_set:
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Brand",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_brand",
                    description="Brand is missing.",
                    original_value=row_dict.get("Brand"),
                    action_taken="Preserved as None without inventing brand name.",
                )

            category, cat_trim = _to_clean_optional_str(row_dict.get("Category"))
            if cat_trim:
                row_transformations.append("trimmed_category")
                operations.add("trimmed_category")

            color, col_trim = _to_clean_optional_str(row_dict.get("Color"))
            if col_trim:
                row_transformations.append("trimmed_color")
                operations.add("trimmed_color")
            if color is None and "Color" in expected_set:
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Color",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_color",
                    description="Product Color is missing.",
                    original_value=row_dict.get("Color"),
                    action_taken="Preserved as None without inventing color.",
                )

            raw_material = row_dict.get("Material Used")
            material_used, mat_trim = _to_clean_optional_str(raw_material)
            if material_used is not None:
                stripped_punct = _TRAILING_PUNCT_RE.sub("", material_used)
                if stripped_punct != material_used:
                    row_transformations.append("cleaned_material_trailing_punctuation")
                    operations.add("cleaned_material_trailing_punctuation")
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name="Material Used",
                        severity=SeverityLevel.INFO,
                        issue_type="trailing_punctuation_cleaned",
                        description="Removed accidental trailing punctuation on Material Used.",
                        original_value=raw_material,
                        action_taken=f"Normalized to '{stripped_punct}'.",
                    )
                    material_used = stripped_punct if stripped_punct else None
                elif mat_trim:
                    row_transformations.append("trimmed_material_whitespace")
                    operations.add("trimmed_material_whitespace")
            elif "Material Used" in expected_set:
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Material Used",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_material",
                    description="Material Used is missing.",
                    original_value=raw_material,
                    action_taken="Preserved as None without inventing materials.",
                )

            raw_assembly = row_dict.get(assembly_col) if assembly_col else None
            assembly_enum, asm_recognized = _parse_assembly_flag(raw_assembly)
            if not asm_recognized:
                row_warnings.append(f"Unrecognized assembly value: {raw_assembly!r}")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name=assembly_col,
                    severity=SeverityLevel.WARNING,
                    issue_type="unrecognized_assembly_value",
                    description=f"Unrecognized assembly value {raw_assembly!r}.",
                    original_value=raw_assembly,
                    action_taken="Set assembly_required to Unknown while preserving raw value.",
                )

            # Bullets 1..20 (ragged compaction preserving raw text and order)
            raw_bullets: dict[str, str] = {}
            cleaned_bullets: list[str] = []
            trimmed_bullet_cols: list[str] = []
            for _, bcol in bullet_cols:
                bval = row_dict.get(bcol)
                if _is_missing_cell(bval):
                    continue
                raw_text = str(bval)
                cleaned_text = raw_text.strip()
                raw_bullets[bcol] = raw_text
                cleaned_bullets.append(cleaned_text)
                if cleaned_text != raw_text:
                    trimmed_bullet_cols.append(bcol)

            if trimmed_bullet_cols:
                row_transformations.append("trimmed_bullet_whitespace")
                operations.add("trimmed_bullet_whitespace")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name=", ".join(trimmed_bullet_cols),
                    severity=SeverityLevel.INFO,
                    issue_type="bullet_whitespace_trimmed",
                    description=(
                        f"Trimmed whitespace on {len(trimmed_bullet_cols)} bullet cell(s)."
                    ),
                    original_value={c: raw_bullets[c] for c in trimmed_bullet_cols},
                    action_taken="Trimmed outer whitespace while preserving raw_bullets.",
                )

            if not cleaned_bullets:
                row_warnings.append("All Bullet columns are empty.")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Bullet 1..20",
                    severity=SeverityLevel.ERROR,
                    issue_type="missing_all_bullets",
                    description="Product row has zero populated vendor bullets.",
                    original_value=None,
                    action_taken="Flagged missing bullets without fabricating features.",
                )

            # Image URL validation
            raw_img = row_dict.get("Image URL 1")
            img_clean, img_trimmed = _to_clean_optional_str(raw_img)
            img_valid: bool | None = None
            if img_clean is None:
                row_warnings.append("Missing Image URL 1.")
                collector.add(
                    dataset_name=sheet_name,
                    source_row=source_row,
                    column_name="Image URL 1",
                    severity=SeverityLevel.WARNING,
                    issue_type="missing_image_url",
                    description="Image URL 1 is missing.",
                    original_value=raw_img,
                    action_taken="Set image_url=None; downstream image task will skip.",
                )
            else:
                if img_trimmed:
                    row_transformations.append("trimmed_image_url")
                    operations.add("trimmed_image_url")
                img_valid = _validate_url_syntax(img_clean)
                if not img_valid:
                    row_warnings.append(f"Invalid Image URL syntax: {img_clean}")
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name="Image URL 1",
                        severity=SeverityLevel.ERROR,
                        issue_type="invalid_image_url",
                        description=f"Malformed Image URL 1 '{img_clean}'.",
                        original_value=raw_img,
                        action_taken="Preserved URL string with image_url_valid=False.",
                    )

            # Product dimensions (slots 1..8) vs Shipping cartons (slots 1..8)
            product_dims, unused_prod_slots = self._parse_dimension_slots(
                row_dict=row_dict,
                raw_cols=raw_cols,
                is_shipping=False,
                source_row=source_row,
                sheet_name=sheet_name,
                collector=collector,
            )
            if unused_prod_slots:
                row_transformations.append(f"ignored_unused_zero_product_slots:{unused_prod_slots}")
                operations.add("distinguished_unused_zero_product_dimension_slots")

            shipping_cartons, unused_ship_slots = self._parse_dimension_slots(
                row_dict=row_dict,
                raw_cols=raw_cols,
                is_shipping=True,
                source_row=source_row,
                sheet_name=sheet_name,
                collector=collector,
            )
            if unused_ship_slots:
                row_transformations.append(
                    f"ignored_unused_zero_shipping_slots:{unused_ship_slots}"
                )
                operations.add("distinguished_unused_zero_shipping_carton_slots")

            extra_columns = {
                col: row_dict[col]
                for col in unexpected_cols
                if col in row_dict and not _is_missing_cell(row_dict[col])
            }

            product = VendorProduct(
                sku=sku_clean,
                masked_sku=masked_sku,
                vendor_name=vendor_name,
                brand=brand,
                category=category,
                raw_bullets=raw_bullets,
                cleaned_bullets=cleaned_bullets,
                source_row_index=source_row,
                color=color,
                material_used=material_used,
                assembly_required=assembly_enum,
                image_url=img_clean,
                image_url_valid=img_valid,
                product_dimensions=product_dims,
                shipping_cartons=shipping_cartons,
                ingestion_warnings=row_warnings,
                raw_attributes=raw_attributes,
                extra_columns=extra_columns,
                cleaning_transformations=row_transformations,
            )
            valid_records.append(product)

        vendor_dataset = VendorDataset(
            sheet_name=sheet_name,
            source_row_count=len(vendor_df),
            valid_count=len(valid_records),
            invalid_count=len(invalid_records),
            valid_records=valid_records,
            invalid_records=invalid_records,
            raw_columns=raw_cols,
            expected_columns=audit.expected_columns_present,
            unexpected_columns=unexpected_cols,
            missing_optional_columns=audit.missing_optional_columns,
            duplicate_skus=duplicate_skus,
            cleaning_operations=sorted(operations),
        )
        return vendor_dataset, missing_summary, sorted(operations)

    def _parse_dimension_slots(
        self,
        *,
        row_dict: dict[str, Any],
        raw_cols: list[str],
        is_shipping: bool,
        source_row: int,
        sheet_name: str,
        collector: _IssueCollector,
    ) -> tuple[list[DimensionSpec], list[int]]:
        """Parse product dimension slots vs shipping carton slots without masking genuine zeros."""
        specs: list[DimensionSpec] = []
        unused_slots: list[int] = []
        prefix = "Ship " if is_shipping else ""

        for idx in range(1, 9):
            w_col = _resolve_col(raw_cols, f"{prefix}Weight{idx}", f"{prefix}Weight {idx}")
            l_col = _resolve_col(raw_cols, f"{prefix}Length{idx}", f"{prefix}Length {idx}")
            wi_col = _resolve_col(raw_cols, f"{prefix}Width{idx}", f"{prefix}Width {idx}")
            h_col = _resolve_col(raw_cols, f"{prefix}Height{idx}", f"{prefix}Height {idx}")
            d_col = None if is_shipping else _resolve_col(raw_cols, f"Dim{idx}", f"Dim {idx}")

            present_cols = [c for c in (w_col, l_col, wi_col, h_col, d_col) if c is not None]
            if not present_cols:
                continue

            raw_w = row_dict.get(w_col) if w_col else None
            raw_l = row_dict.get(l_col) if l_col else None
            raw_wi = row_dict.get(wi_col) if wi_col else None
            raw_h = row_dict.get(h_col) if h_col else None
            raw_d, _ = _to_clean_optional_str(row_dict.get(d_col)) if d_col else (None, False)

            numeric_raws = [raw_w, raw_l, raw_wi, raw_h]
            all_zero_or_empty = all(
                _is_missing_cell(v)
                or (isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0)
                for v in numeric_raws
            )
            if idx >= 2 and all_zero_or_empty and raw_d is None:
                unused_slots.append(idx)
                continue

            parsed_nums: dict[str, float | None] = {}
            slot_has_any_data = raw_d is not None or any(
                not _is_missing_cell(v) for v in numeric_raws
            )
            if not slot_has_any_data:
                continue

            for key, col_name, raw_val in (
                ("weight_lbs", w_col, raw_w),
                ("length_in", l_col, raw_l),
                ("width_in", wi_col, raw_wi),
                ("height_in", h_col, raw_h),
            ):
                if col_name is None or _is_missing_cell(raw_val):
                    parsed_nums[key] = None
                    continue
                if isinstance(raw_val, bool):
                    parsed_nums[key] = None
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name=col_name,
                        severity=SeverityLevel.ERROR,
                        issue_type="invalid_dimension_type",
                        description=f"Boolean value in dimension column '{col_name}'.",
                        original_value=raw_val,
                        action_taken="Set dimension field to None (unknown).",
                    )
                    continue
                try:
                    num = float(raw_val)
                except (TypeError, ValueError):
                    parsed_nums[key] = None
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name=col_name,
                        severity=SeverityLevel.ERROR,
                        issue_type="non_numeric_dimension",
                        description=f"Non-numeric dimension value {raw_val!r} in '{col_name}'.",
                        original_value=raw_val,
                        action_taken="Set dimension field to None (unknown).",
                    )
                    continue

                if not math.isfinite(num):
                    parsed_nums[key] = None
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name=col_name,
                        severity=SeverityLevel.ERROR,
                        issue_type="non_finite_dimension",
                        description=f"Non-finite number in '{col_name}'.",
                        original_value=str(raw_val),
                        action_taken="Set dimension field to None (unknown).",
                    )
                elif num < 0:
                    parsed_nums[key] = None
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name=col_name,
                        severity=SeverityLevel.ERROR,
                        issue_type="negative_dimension",
                        description=f"Negative measurement ({num}) in '{col_name}'.",
                        original_value=raw_val,
                        action_taken="Set dimension field to None (unknown).",
                    )
                elif num == 0:
                    # Active slot (slot 1 or partially populated slot >1) has genuine zero!
                    parsed_nums[key] = None
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=source_row,
                        column_name=col_name,
                        severity=SeverityLevel.WARNING,
                        issue_type="zero_dimension_in_active_slot",
                        description=(
                            f"Zero measurement in active slot '{col_name}' "
                            "(not an unused zero-padded slot)."
                        ),
                        original_value=raw_val,
                        action_taken="Preserved raw zero and recorded field as unknown (None).",
                    )
                else:
                    parsed_nums[key] = num

            # Validate DimN consistency when numeric L/W/H and DimN are all present
            if (
                raw_d is not None
                and parsed_nums["length_in"] is not None
                and parsed_nums["width_in"] is not None
                and parsed_nums["height_in"] is not None
            ):
                dim_match = re.match(
                    r"^\s*(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[xX]\s*(\d+(?:\.\d+)?)\s*$",
                    raw_d,
                )
                if dim_match:
                    dl, dw, dh = (float(dim_match.group(i)) for i in (1, 2, 3))
                    if (
                        abs(dl - parsed_nums["length_in"]) > 0.05
                        or abs(dw - parsed_nums["width_in"]) > 0.05
                        or abs(dh - parsed_nums["height_in"]) > 0.05
                    ):
                        collector.add(
                            dataset_name=sheet_name,
                            source_row=source_row,
                            column_name=d_col,
                            severity=SeverityLevel.WARNING,
                            issue_type="dimension_text_mismatch",
                            description=(
                                f"Dim string '{raw_d}' does not match L/W/H "
                                f"({parsed_nums['length_in']}x{parsed_nums['width_in']}x"
                                f"{parsed_nums['height_in']})."
                            ),
                            original_value=raw_d,
                            action_taken="Preserved both numeric fields and raw dim_text.",
                        )

            if any(v is not None for v in parsed_nums.values()) or raw_d is not None:
                specs.append(
                    DimensionSpec(
                        slot_index=idx,
                        weight_lbs=parsed_nums["weight_lbs"],
                        length_in=parsed_nums["length_in"],
                        width_in=parsed_nums["width_in"],
                        height_in=parsed_nums["height_in"],
                        dim_text=raw_d,
                    )
                )

        return specs, unused_slots

    def _validate_sales_sheet(
        self,
        raw_sales_df: pd.DataFrame,
        audit: SheetColumnAudit,
        collector: _IssueCollector,
    ) -> tuple[SalesDataset, pd.DataFrame, dict[str, int], list[str], int, int]:
        sheet_name = audit.sheet_name
        raw_cols = audit.raw_columns
        unexpected_cols = list(audit.unexpected_columns)
        operations: list[str] = []

        # Shallow copy avoids duplicating underlying NumPy buffers unnecessarily
        df = raw_sales_df.copy(deep=False)
        row_count = len(df)
        missing_summary: dict[str, int] = {}

        if unexpected_cols:
            operations.append("preserved_unexpected_sales_columns")
            collector.add(
                dataset_name=sheet_name,
                source_row=None,
                column_name=", ".join(unexpected_cols),
                severity=SeverityLevel.INFO,
                issue_type="unexpected_columns_preserved",
                description=f"Preserved {len(unexpected_cols)} unexpected column(s) in sales data.",
                original_value=unexpected_cols,
                action_taken="Retained columns intact in cleaned_sales_data.parquet.",
                affected_rows_count=row_count,
            )

        for err_cell in audit.formula_error_cells:
            collector.add(
                dataset_name=sheet_name,
                source_row=err_cell["source_row"],
                column_name=err_cell["column"],
                severity=SeverityLevel.ERROR,
                issue_type="excel_formula_error",
                description=f"Cell contains Excel formula error '{err_cell['value']}'.",
                original_value=err_cell["value"],
                action_taken="Preserved raw value and marked row invalid.",
            )

        # Missing value audit prior to normalization
        for col in raw_cols:
            series = df[col]
            is_null = series.isna()
            if series.dtype == object:
                is_blank = series.map(lambda v: isinstance(v, str) and v.strip() == "")
                missing_cnt = int((is_null | is_blank).sum())
            else:
                missing_cnt = int(is_null.sum())
            if missing_cnt > 0:
                missing_summary[col] = missing_cnt

        # Track per-row validity flags via boolean masks (fast vectorized Pandas operations)
        invalid_mask = pd.Series(False, index=df.index)
        row_error_notes: dict[int, list[str]] = {}

        def _mark_invalid(idx_list: list[int], reason: str) -> None:
            for idx in idx_list:
                invalid_mask.iat[idx] = True
                row_error_notes.setdefault(idx, []).append(reason)

        # 1. Preserve raw provenance and normalize IDs / string columns
        id_columns = (
            "orderId",
            "invoiceNumber",
            "customerReferenceNumber",
            "itemName",
            "Masked SKU",
        )
        for id_col in id_columns:
            if id_col not in df.columns:
                continue
            raw_series = df[id_col]
            cleaned_series = raw_series.map(
                lambda v: None if _is_missing_cell(v) else str(v).strip()
            )
            changed_mask = raw_series.notna() & (
                raw_series.astype(str) != cleaned_series.fillna("")
            )
            if int(changed_mask.sum()) > 0:
                df[f"{id_col}_raw"] = raw_series
                operations.append(f"trimmed_{id_col}_whitespace")
            df[id_col] = cleaned_series

        # Flag missing mandatory string IDs
        for req_id in ("orderId", "Masked SKU"):
            miss_mask = df[req_id].isna()
            if miss_mask.any():
                miss_pos = [int(df.index.get_loc(i)) for i in df.index[miss_mask]]
                _mark_invalid(miss_pos, f"Missing {req_id}")
                for pos in miss_pos:
                    src_row = int(df[SOURCE_ROW_COL].iat[pos])
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=src_row,
                        column_name=req_id,
                        severity=SeverityLevel.ERROR,
                        issue_type=f"missing_{req_id.lower().replace(' ', '_')}",
                        description=f"Mandatory '{req_id}' is missing or blank.",
                        original_value=raw_sales_df[req_id].iat[pos],
                        action_taken="Flagged row invalid while preserving source record.",
                    )

        # 2. Dates: preserve orderDate_raw, parse orderDate cleanly
        df["orderDate_raw"] = df["orderDate"].map(lambda v: None if _is_missing_cell(v) else str(v))
        parsed_dates = pd.to_datetime(df["orderDate"], errors="coerce")
        invalid_date_mask = parsed_dates.isna()
        df["orderDate"] = parsed_dates
        operations.append("parsed_orderDate_preserving_orderDate_raw")

        if invalid_date_mask.any():
            bad_positions = [int(df.index.get_loc(i)) for i in df.index[invalid_date_mask]]
            _mark_invalid(bad_positions, "Invalid or missing orderDate")
            for pos in bad_positions:
                src_row = int(df[SOURCE_ROW_COL].iat[pos])
                raw_dt = df["orderDate_raw"].iat[pos]
                collector.add(
                    dataset_name=sheet_name,
                    source_row=src_row,
                    column_name="orderDate",
                    severity=SeverityLevel.ERROR,
                    issue_type="invalid_order_date",
                    description=f"Unparseable or missing orderDate {raw_dt!r}.",
                    original_value=raw_dt,
                    action_taken="Set orderDate=NaT without fabricating date; marked row invalid.",
                )

        # 3. Order Status: preserve orderStatus & add orderStatus_normalized (never filter!)
        df["orderStatus_raw"] = df["orderStatus"].map(
            lambda v: None if _is_missing_cell(v) else str(v)
        )
        df["orderStatus_normalized"] = df["orderStatus"].map(
            lambda v: None if _is_missing_cell(v) else str(v).strip()
        )
        operations.append("normalized_orderStatus_without_filtering")

        missing_status_mask = df["orderStatus_normalized"].isna()
        if missing_status_mask.any():
            bad_pos = [int(df.index.get_loc(i)) for i in df.index[missing_status_mask]]
            _mark_invalid(bad_pos, "Missing orderStatus")
            for pos in bad_pos:
                src_row = int(df[SOURCE_ROW_COL].iat[pos])
                collector.add(
                    dataset_name=sheet_name,
                    source_row=src_row,
                    column_name="orderStatus",
                    severity=SeverityLevel.ERROR,
                    issue_type="missing_order_status",
                    description="orderStatus is missing.",
                    original_value=df["orderStatus_raw"].iat[pos],
                    action_taken="Preserved row and flagged invalid.",
                )

        # 4. Shipping Carrier: preserve raw + normalized, never remap Carrier Not Mapped
        df["shippingCarrier_raw"] = df["shippingCarrier"].map(
            lambda v: None if _is_missing_cell(v) else str(v)
        )
        df["shippingCarrier"] = df["shippingCarrier"].map(
            lambda v: None if _is_missing_cell(v) else str(v).strip()
        )
        operations.append("preserved_unmapped_shipping_carriers")

        unmapped_mask = df["shippingCarrier"] == "Carrier Not Mapped"
        if unmapped_mask.any():
            unmapped_rows = [int(v) for v in df.loc[unmapped_mask, SOURCE_ROW_COL].head(10)]
            collector.add(
                dataset_name=sheet_name,
                source_row=unmapped_rows[0] if int(unmapped_mask.sum()) == 1 else None,
                column_name="shippingCarrier",
                severity=SeverityLevel.WARNING,
                issue_type="unmapped_shipping_carrier",
                description=(f"{int(unmapped_mask.sum())} sales rows carry 'Carrier Not Mapped'."),
                original_value="Carrier Not Mapped",
                action_taken="Preserved verbatim without inventing carrier mappings.",
                affected_rows_count=int(unmapped_mask.sum()),
                sample_source_rows=unmapped_rows,
            )

        # 5. Customer Name: trim whitespace while preserving Customer Name_raw
        if "Customer Name" in df.columns:
            df["Customer Name_raw"] = df["Customer Name"].map(
                lambda v: None if _is_missing_cell(v) else str(v)
            )
            df["Customer Name"] = df["Customer Name"].map(
                lambda v: None if _is_missing_cell(v) else str(v).strip()
            )
            ws_cust_mask = df["Customer Name_raw"].notna() & (
                df["Customer Name_raw"] != df["Customer Name"]
            )
            if ws_cust_mask.any():
                operations.append("trimmed_customer_name_whitespace")
                sample_cust_rows = [int(v) for v in df.loc[ws_cust_mask, SOURCE_ROW_COL].head(10)]
                sample_vals = sorted(
                    set(df.loc[ws_cust_mask, "Customer Name_raw"].dropna().tolist())
                )
                collector.add(
                    dataset_name=sheet_name,
                    source_row=sample_cust_rows[0] if int(ws_cust_mask.sum()) == 1 else None,
                    column_name="Customer Name",
                    severity=SeverityLevel.INFO,
                    issue_type="customer_name_whitespace_trimmed",
                    description=(
                        f"Trimmed leading/trailing whitespace on {int(ws_cust_mask.sum())} "
                        "Customer Name cells."
                    ),
                    original_value=sample_vals[:10],
                    action_taken="Trimmed outer whitespace while preserving Customer Name_raw.",
                    affected_rows_count=int(ws_cust_mask.sum()),
                    sample_source_rows=sample_cust_rows,
                )

        # 6. Numeric validation: quantity, price, amount
        num_cols = ("quantity", "price", "amount")
        numeric_arrays: dict[str, pd.Series] = {}
        for ncol in num_cols:
            df[f"{ncol}_raw"] = df[ncol]
            coerced = pd.to_numeric(df[ncol], errors="coerce")
            finite_mask = np.isfinite(coerced.to_numpy(dtype=float, na_value=np.nan))
            bad_num_mask = ~pd.Series(finite_mask, index=df.index)
            if bad_num_mask.any():
                bad_pos = [int(df.index.get_loc(i)) for i in df.index[bad_num_mask]]
                _mark_invalid(bad_pos, f"Invalid or non-finite {ncol}")
                for pos in bad_pos:
                    src_row = int(df[SOURCE_ROW_COL].iat[pos])
                    raw_val = df[f"{ncol}_raw"].iat[pos]
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=src_row,
                        column_name=ncol,
                        severity=SeverityLevel.ERROR,
                        issue_type=f"invalid_numeric_{ncol}",
                        description=f"Non-numeric or non-finite value {raw_val!r} in '{ncol}'.",
                        original_value=raw_val,
                        action_taken="Set parsed value to NaN and marked row invalid.",
                    )
            df[ncol] = coerced.where(finite_mask, np.nan)
            numeric_arrays[ncol] = df[ncol]

            neg_mask = df[ncol].notna() & (df[ncol] < 0)
            if neg_mask.any():
                neg_pos = [int(df.index.get_loc(i)) for i in df.index[neg_mask]]
                _mark_invalid(neg_pos, f"Negative {ncol}")
                for pos in neg_pos:
                    src_row = int(df[SOURCE_ROW_COL].iat[pos])
                    neg_val = float(df[ncol].iat[pos])
                    collector.add(
                        dataset_name=sheet_name,
                        source_row=src_row,
                        column_name=ncol,
                        severity=SeverityLevel.ERROR,
                        issue_type=f"negative_{ncol}",
                        description=f"Negative value {neg_val} detected in '{ncol}'.",
                        original_value=neg_val,
                        action_taken="Preserved negative value and marked row invalid.",
                    )

        # Preserve legitimate zero-price lines (flag without deleting)
        zero_price_mask = df["price"].notna() & (df["price"] == 0)
        if zero_price_mask.any():
            operations.append("preserved_zero_price_lines")
            zp_rows = [int(v) for v in df.loc[zero_price_mask, SOURCE_ROW_COL].head(10)]
            collector.add(
                dataset_name=sheet_name,
                source_row=zp_rows[0] if int(zero_price_mask.sum()) == 1 else None,
                column_name="price",
                severity=SeverityLevel.WARNING,
                issue_type="zero_price_lines_preserved",
                description=(
                    f"Preserved {int(zero_price_mask.sum())} sales line(s) with unit price == 0.0."
                ),
                original_value=0.0,
                action_taken="Retained zero-price lines (e.g. warranty/parts) without deletion.",
                affected_rows_count=int(zero_price_mask.sum()),
                sample_source_rows=zp_rows,
            )

        # Amount reconciliation: amount ~= quantity * price within explicit tolerance
        both_valid_num = (
            numeric_arrays["quantity"].notna()
            & numeric_arrays["price"].notna()
            & numeric_arrays["amount"].notna()
        )
        expected_amount = numeric_arrays["quantity"] * numeric_arrays["price"]
        diff = (numeric_arrays["amount"] - expected_amount).abs()
        mismatch_mask = both_valid_num & (diff > AMOUNT_TOLERANCE)
        mismatch_count = int(mismatch_mask.sum())
        operations.append(f"checked_amount_reconciliation_tol_{AMOUNT_TOLERANCE}")

        if mismatch_count > 0:
            bad_pos = [int(df.index.get_loc(i)) for i in df.index[mismatch_mask]]
            _mark_invalid(bad_pos, "amount != quantity * price")
            for pos in bad_pos:
                src_row = int(df[SOURCE_ROW_COL].iat[pos])
                q_val = float(df["quantity"].iat[pos])
                p_val = float(df["price"].iat[pos])
                a_val = float(df["amount"].iat[pos])
                collector.add(
                    dataset_name=sheet_name,
                    source_row=src_row,
                    column_name="amount",
                    severity=SeverityLevel.ERROR,
                    issue_type="amount_reconciliation_mismatch",
                    description=(
                        f"amount ({a_val}) differs from quantity*price ({q_val}*{p_val}="
                        f"{round(q_val * p_val, 4)}) beyond ±{AMOUNT_TOLERANCE}."
                    ),
                    original_value={"quantity": q_val, "price": p_val, "amount": a_val},
                    action_taken=(
                        "Preserved original amount without overwriting; marked row invalid."
                    ),
                )

        # 7. Exact duplicate check across raw business columns (never drop silently!)
        dup_mask = raw_sales_df[raw_cols].duplicated(keep="first")
        exact_dup_count = int(dup_mask.sum())
        if exact_dup_count > 0:
            dup_rows = [int(v) for v in df.loc[dup_mask, SOURCE_ROW_COL].head(10)]
            collector.add(
                dataset_name=sheet_name,
                source_row=dup_rows[0] if exact_dup_count == 1 else None,
                column_name=None,
                severity=SeverityLevel.WARNING,
                issue_type="exact_duplicate_sales_rows",
                description=f"Detected {exact_dup_count} exact duplicate row(s) in sales data.",
                original_value=exact_dup_count,
                action_taken="Preserved rows with duplicate audit count (no silent drops).",
                affected_rows_count=exact_dup_count,
                sample_source_rows=dup_rows,
            )

        dup_order_sku_pairs = int(
            df.dropna(subset=["orderId", "Masked SKU"])
            .duplicated(subset=["orderId", "Masked SKU"], keep="first")
            .sum()
        )

        # 8. Vendor and vendorType semantic inspection (do NOT rename or reverse!)
        df["Vendor"] = df["Vendor"].map(lambda v: None if _is_missing_cell(v) else str(v).strip())
        df["vendorType"] = df["vendorType"].map(
            lambda v: None if _is_missing_cell(v) else str(v).strip()
        )
        vendor_vals = df["Vendor"].dropna().value_counts().to_dict()
        vendor_type_vals = df["vendorType"].dropna().value_counts().to_dict()
        column_semantics = {
            "Vendor": {
                "preserved_column_name": "Vendor",
                "observed_distinct_count": len(vendor_vals),
                "top_values": dict(list(vendor_vals.items())[:10]),
                "documented_meaning": (
                    "Represents fulfillment route / warehouse channel "
                    "(e.g., WareHouse, Import, Closeout, DropShip, SecondWarehouse) — "
                    "not supplier name."
                ),
            },
            "vendorType": {
                "preserved_column_name": "vendorType",
                "observed_distinct_count": len(vendor_type_vals),
                "top_values": dict(list(vendor_type_vals.items())[:10]),
                "documented_meaning": (
                    "Represents supplier / vendor company name "
                    "(e.g., Bluecrest Decor, Highveld Furnishings)."
                ),
            },
        }
        operations.append("inspected_and_preserved_Vendor_and_vendorType_semantics")

        # Attach row-level validation flags cleanly
        df["is_valid_row"] = ~invalid_mask
        df["validation_errors"] = [
            "; ".join(row_error_notes.get(pos, [])) if pos in row_error_notes else None
            for pos in range(row_count)
        ]

        valid_dates = df["orderDate"].dropna()
        date_min_str = valid_dates.min().date().isoformat() if not valid_dates.empty else None
        date_max_str = valid_dates.max().date().isoformat() if not valid_dates.empty else None
        distinct_dates = int(valid_dates.dt.date.nunique()) if not valid_dates.empty else 0

        status_counts = {
            str(k): int(v)
            for k, v in df["orderStatus_normalized"].fillna("<MISSING>").value_counts().items()
        }
        carrier_counts = {
            str(k): int(v)
            for k, v in df["shippingCarrier"].fillna("<MISSING>").value_counts().items()
        }

        invalid_row_count = int(invalid_mask.sum())
        valid_row_count = row_count - invalid_row_count

        sales_dataset = SalesDataset(
            sheet_name=sheet_name,
            source_row_count=row_count,
            valid_row_count=valid_row_count,
            invalid_row_count=invalid_row_count,
            raw_columns=raw_cols,
            expected_columns=audit.expected_columns_present,
            unexpected_columns=unexpected_cols,
            exact_duplicate_rows=exact_dup_count,
            duplicate_order_sku_pairs=dup_order_sku_pairs,
            date_min=date_min_str,
            date_max=date_max_str,
            distinct_order_dates=distinct_dates,
            status_counts=status_counts,
            carrier_counts=carrier_counts,
            column_semantics=column_semantics,
            cleaning_operations=operations,
        )
        return sales_dataset, df, missing_summary, operations, exact_dup_count, mismatch_count

    @staticmethod
    def _compute_cross_sheet_overlap(vendor_dataset: VendorDataset, sales_df: pd.DataFrame) -> int:
        vendor_skus: set[str] = set()
        for prod in vendor_dataset.valid_records:
            vendor_skus.add(prod.sku)
            if prod.masked_sku:
                vendor_skus.add(prod.masked_sku)
        sales_skus = {str(v) for v in sales_df["Masked SKU"].dropna().tolist()}
        return len(vendor_skus & sales_skus)

    @staticmethod
    def _prepare_sales_df_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
        """Normalize mixed-object columns safely so PyArrow Parquet writes deterministically."""
        out = df.copy(deep=False)
        for col in out.columns:
            if col == "orderDate":
                continue
            if out[col].dtype == object:
                out[col] = (
                    out[col]
                    .map(lambda v: None if v is None or pd.isna(v) else str(v))
                    .astype("string")
                )
        return out

    @staticmethod
    def _build_data_profile(
        *,
        raw_bundle: RawWorkbookBundle,
        vendor_dataset: VendorDataset,
        sales_dataset: SalesDataset,
        cleaned_sales_df: pd.DataFrame,
        vendor_missing: dict[str, int],
        sales_missing: dict[str, int],
        cross_overlap: int,
        validation_ms: int,
    ) -> dict[str, Any]:
        bullet_counts = [len(p.cleaned_bullets) for p in vendor_dataset.valid_records]
        multi_carton_skus = [
            p.sku for p in vendor_dataset.valid_records if len(p.shipping_cartons) > 1
        ]
        return {
            "workbook_metadata": raw_bundle.workbook_metadata,
            "cross_sheet_sku_overlap_count": cross_overlap,
            "processing_timing_ms": {
                "ingestion_ms": raw_bundle.ingestion_duration_ms,
                "validation_ms": validation_ms,
                "total_ms": raw_bundle.ingestion_duration_ms + validation_ms,
            },
            "vendor_profile": {
                "sheet_name": vendor_dataset.sheet_name,
                "row_count": vendor_dataset.source_row_count,
                "valid_count": vendor_dataset.valid_count,
                "invalid_count": vendor_dataset.invalid_count,
                "column_count": len(vendor_dataset.raw_columns),
                "expected_columns": vendor_dataset.expected_columns,
                "unexpected_columns": vendor_dataset.unexpected_columns,
                "missing_optional_columns": vendor_dataset.missing_optional_columns,
                "duplicate_skus": vendor_dataset.duplicate_skus,
                "missing_value_counts": vendor_missing,
                "bullet_count_min": min(bullet_counts) if bullet_counts else 0,
                "bullet_count_max": max(bullet_counts) if bullet_counts else 0,
                "multi_carton_skus": multi_carton_skus,
                "distinct_brands": sorted(
                    {p.brand for p in vendor_dataset.valid_records if p.brand}
                ),
                "distinct_vendors": sorted(
                    {p.vendor_name for p in vendor_dataset.valid_records if p.vendor_name}
                ),
                "assembly_distribution": dict(
                    Counter(p.assembly_required.value for p in vendor_dataset.valid_records)
                ),
            },
            "sales_profile": {
                "sheet_name": sales_dataset.sheet_name,
                "row_count": sales_dataset.source_row_count,
                "valid_row_count": sales_dataset.valid_row_count,
                "invalid_row_count": sales_dataset.invalid_row_count,
                "column_count": len(sales_dataset.raw_columns),
                "expected_columns": sales_dataset.expected_columns,
                "unexpected_columns": sales_dataset.unexpected_columns,
                "exact_duplicate_rows": sales_dataset.exact_duplicate_rows,
                "duplicate_order_sku_pairs": sales_dataset.duplicate_order_sku_pairs,
                "date_min": sales_dataset.date_min,
                "date_max": sales_dataset.date_max,
                "distinct_order_dates": sales_dataset.distinct_order_dates,
                "unique_order_ids": int(cleaned_sales_df["orderId"].dropna().nunique()),
                "unique_masked_skus": int(cleaned_sales_df["Masked SKU"].dropna().nunique()),
                "status_counts": sales_dataset.status_counts,
                "carrier_counts": sales_dataset.carrier_counts,
                "column_semantics": sales_dataset.column_semantics,
                "missing_value_counts": sales_missing,
            },
        }

    @staticmethod
    def _render_ingestion_summary_md(bundle: ValidationBundle, exported_map: dict[str, str]) -> str:
        res = bundle.ingestion_result
        qr = res.quality_report
        vd = res.vendor_dataset
        sd = res.sales_dataset
        vendor_sem = sd.column_semantics["Vendor"]
        vtype_sem = sd.column_semantics["vendorType"]
        lines = [
            "# Ingestion & Data Quality Summary",
            "",
            f"- **Input Workbook:** `{res.input_file}`",
            f"- **Generated At (UTC):** `{qr.generated_at_utc.isoformat()}`",
            f"- **Total Duration:** `{res.duration_ms} ms`",
            f"- **Cross-Sheet SKU Overlap:** `{res.cross_sheet_sku_overlap_count}` "
            "(datasets kept strictly isolated)",
            f"- **Overall Quality Score:** `{qr.dataset_quality_score:.2f} / 100.0`",
            "",
            "## Quality Score Methodology",
            f"- **Formula:** `{qr.quality_score_formula}`",
            f"- **Severity Breakdown:** INFO=`{qr.info_count}`, WARNING=`{qr.warning_count}`, "
            f"ERROR=`{qr.error_count}`, CRITICAL=`{qr.critical_count}`",
            "",
            "## Dataset Summary",
            "| Dataset | Source Rows | Valid | Invalid | Duplicates | Quality Score |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| `{vd.sheet_name}` | {vd.source_row_count} | {vd.valid_count} | "
                f"{vd.invalid_count} | {len(vd.duplicate_skus)} | "
                f"{qr.dataset_summaries[vd.sheet_name].quality_score:.2f} |"
            ),
            (
                f"| `{sd.sheet_name}` | {sd.source_row_count} | {sd.valid_row_count} | "
                f"{sd.invalid_row_count} | {sd.exact_duplicate_rows} | "
                f"{qr.dataset_summaries[sd.sheet_name].quality_score:.2f} |"
            ),
            "",
            "## Sales Status & Carrier Preservation",
            f"- **Order Status Counts (unfiltered):** `{sd.status_counts}`",
            f"- **Shipping Carrier Counts:** `{sd.carrier_counts}`",
            f"- **Date Range:** `{sd.date_min}` to `{sd.date_max}` "
            f"({sd.distinct_order_dates} distinct dates)",
            "",
            "## Preserved Vendor Semantics (`Vendor` vs `vendorType`)",
            f"- **`Vendor` ({vendor_sem['observed_distinct_count']} distinct):** "
            f"{vendor_sem['documented_meaning']}",
            f"- **`vendorType` ({vtype_sem['observed_distinct_count']} distinct):** "
            f"{vtype_sem['documented_meaning']}",
            "",
            "## Cleaning Operations Applied",
        ]
        for op in qr.cleaning_operations:
            lines.append(f"- `{op}`")

        lines.extend(["", "## Key Data Quality Issues"])
        for issue in qr.issues[:25]:
            lines.append(
                f"- **[{issue.severity.value}] {issue.issue_id}** ({issue.dataset_name}, "
                f"row={issue.source_row}, col=`{issue.column_name}`, "
                f"affected={issue.affected_rows_count}): {issue.description} "
                f"*Action:* {issue.action_taken}"
            )

        lines.extend(["", "## Exported Artifacts"])
        for key, path_str in exported_map.items():
            lines.append(f"- **{key}:** `{path_str}`")

        lines.append("")
        return "\n".join(lines)
