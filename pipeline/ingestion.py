"""M01: Read-only Excel workbook ingestion service with header and type preservation."""

from __future__ import annotations

import logging
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException
from openpyxl.workbook import Workbook

SOURCE_ROW_COL = "__source_row__"

VENDOR_SHEET_NAME = "vendor data"
SALES_SHEET_NAME = "sales data"

VENDOR_REQUIRED_COLUMNS: tuple[str, ...] = ("SKU", "Masked SKU")
VENDOR_EXPECTED_CORE_COLUMNS: tuple[str, ...] = (
    "SKU",
    "Masked SKU",
    "Vendor1 Name",
    "Brand",
    "Category",
    "Color",
    "Material Used",
    "Assembly Required",
    "Image URL 1",
)
SALES_REQUIRED_COLUMNS: tuple[str, ...] = (
    "orderDate",
    "orderId",
    "Masked SKU",
    "quantity",
    "price",
    "amount",
    "orderStatus",
    "shippingCarrier",
    "Vendor",
    "vendorType",
)
SALES_EXPECTED_COLUMNS: tuple[str, ...] = (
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
)

# Columns whose values represent identifiers (never coerce to numeric float/int)
_VENDOR_STRING_ID_COLUMNS: frozenset[str] = frozenset({"SKU", "Masked SKU"})
_SALES_STRING_ID_COLUMNS: frozenset[str] = frozenset(
    {"orderId", "invoiceNumber", "customerReferenceNumber", "itemName", "Masked SKU"}
)

_EXCEL_FORMULA_ERRORS: frozenset[str] = frozenset(
    {"#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A", "#GETTING_DATA"}
)

_VENDOR_DYNAMIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^Bullet\s+\d+$"),
    re.compile(r"^Image URL\s+\d+$"),
    re.compile(r"^(?:Ship\s+)?(?:Weight|Length|Width|Height)\s*\d+$"),
    re.compile(r"^Dim\s*\d+$"),
    re.compile(r"^Assembly(?:\s+Required)?$"),
)


class IngestionError(RuntimeError):
    """Raised when source Excel workbook loading or structural validation fails."""


@dataclass(frozen=True)
class SheetColumnAudit:
    """Header classification and column inventory for one worksheet."""

    sheet_name: str
    raw_columns: list[str]
    expected_columns_present: list[str]
    missing_optional_columns: list[str]
    unexpected_columns: list[str]
    duplicate_headers: list[str]
    empty_header_positions: list[int]
    formula_error_cells: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RawWorkbookBundle:
    """In-memory raw sheets and workbook metadata read in a single pass."""

    input_path: Path
    workbook_metadata: dict[str, Any]
    vendor_df: pd.DataFrame
    sales_df: pd.DataFrame
    vendor_audit: SheetColumnAudit
    sales_audit: SheetColumnAudit
    ingestion_duration_ms: int


def _preserve_identifier_as_str(value: Any) -> Any:
    """Convert numeric Excel IDs to clean strings without trailing '.0' suffixes."""
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if pd.isna(value):
            return None
        if value.is_integer():
            return str(int(value))
        return str(value)
    return str(value)


def _is_expected_vendor_column(col_name: str) -> bool:
    if col_name in VENDOR_EXPECTED_CORE_COLUMNS:
        return True
    return any(pattern.match(col_name) for pattern in _VENDOR_DYNAMIC_PATTERNS)


class ExcelIngestionService:
    """Reusable, read-only Excel ingestion service for vendor and sales workbooks."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("benzara.ingestion")
        self._input_path: Path | None = None
        self._workbook: Workbook | None = None
        self._metadata: dict[str, Any] | None = None
        self._vendor_df: pd.DataFrame | None = None
        self._sales_df: pd.DataFrame | None = None
        self._vendor_audit: SheetColumnAudit | None = None
        self._sales_audit: SheetColumnAudit | None = None
        self._load_started_perf: float | None = None

    def __enter__(self) -> ExcelIngestionService:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the open read-only workbook handle cleanly."""
        if self._workbook is not None:
            try:
                self._workbook.close()
            except Exception:
                pass
            self._workbook = None

    def load_workbook(self, input_path: Path | str) -> ExcelIngestionService:
        """Validate path and open the Excel workbook once in read-only mode."""
        self.close()
        self._vendor_df = None
        self._sales_df = None
        self._vendor_audit = None
        self._sales_audit = None
        self._metadata = None
        self._load_started_perf = time.perf_counter()

        path = Path(input_path).expanduser().resolve()
        if not path.exists():
            raise IngestionError(f"Input Excel file does not exist: {path}")
        if not path.is_file():
            raise IngestionError(f"Input path is not a file: {path}")
        if path.suffix.lower() != ".xlsx":
            raise IngestionError(f"Unsupported file extension '{path.suffix}'; expected '.xlsx'.")

        try:
            workbook = openpyxl.load_workbook(filename=path, read_only=True, data_only=True)
        except (InvalidFileException, zipfile.BadZipFile, OSError, ValueError) as exc:
            raise IngestionError(f"Failed to open Excel workbook '{path.name}': {exc}") from exc

        sheet_names = list(workbook.sheetnames)
        missing_sheets = [
            name for name in (VENDOR_SHEET_NAME, SALES_SHEET_NAME) if name not in sheet_names
        ]
        if missing_sheets:
            workbook.close()
            missing_str = ", ".join(missing_sheets)
            raise IngestionError(
                f"Workbook '{path.name}' is missing required sheet(s): {missing_str}. "
                f"Found sheets: {sheet_names}"
            )

        self._input_path = path
        self._workbook = workbook
        self._metadata = {
            "file_name": path.name,
            "file_path": str(path),
            "file_size_bytes": path.stat().st_size,
            "sheet_names": sheet_names,
            "sheet_count": len(sheet_names),
        }
        self._logger.info(
            "Opened workbook '%s' (%d bytes) with sheets %s.",
            path.name,
            self._metadata["file_size_bytes"],
            sheet_names,
        )
        return self

    def get_workbook_metadata(self) -> dict[str, Any]:
        """Return metadata for the currently loaded workbook."""
        if self._metadata is None:
            raise IngestionError("Workbook has not been loaded. Call load_workbook() first.")
        return dict(self._metadata)

    def read_vendor_sheet(self) -> pd.DataFrame:
        """Read and cache the vendor sheet without modifying column order or raw values."""
        if self._vendor_df is not None:
            return self._vendor_df

        df, audit = self._read_sheet_to_dataframe(
            sheet_name=VENDOR_SHEET_NAME,
            required_columns=VENDOR_REQUIRED_COLUMNS,
            expected_columns=VENDOR_EXPECTED_CORE_COLUMNS,
            string_id_columns=_VENDOR_STRING_ID_COLUMNS,
            is_vendor=True,
        )
        self._vendor_df = df
        self._vendor_audit = audit
        return df

    def read_sales_sheet(self) -> pd.DataFrame:
        """Read and cache the sales sheet preserving all original headers and IDs as strings."""
        if self._sales_df is not None:
            return self._sales_df

        df, audit = self._read_sheet_to_dataframe(
            sheet_name=SALES_SHEET_NAME,
            required_columns=SALES_REQUIRED_COLUMNS,
            expected_columns=SALES_EXPECTED_COLUMNS,
            string_id_columns=_SALES_STRING_ID_COLUMNS,
            is_vendor=False,
        )
        self._sales_df = df
        self._sales_audit = audit
        return df

    def get_ingestion_result(self) -> RawWorkbookBundle:
        """Read both sheets once and return the complete RawWorkbookBundle."""
        if self._workbook is None or self._input_path is None:
            raise IngestionError("Workbook has not been loaded. Call load_workbook() first.")

        vendor_df = self.read_vendor_sheet()
        sales_df = self.read_sales_sheet()
        assert self._vendor_audit is not None
        assert self._sales_audit is not None

        elapsed_ms = int(
            (time.perf_counter() - (self._load_started_perf or time.perf_counter())) * 1000
        )
        metadata = self.get_workbook_metadata()
        metadata["vendor_row_count"] = len(vendor_df)
        metadata["vendor_column_count"] = len(self._vendor_audit.raw_columns)
        metadata["sales_row_count"] = len(sales_df)
        metadata["sales_column_count"] = len(self._sales_audit.raw_columns)

        self._logger.info(
            "Ingested '%s': vendor=%d rows (%d cols), sales=%d rows (%d cols) in %d ms.",
            self._input_path.name,
            len(vendor_df),
            len(self._vendor_audit.raw_columns),
            len(sales_df),
            len(self._sales_audit.raw_columns),
            elapsed_ms,
        )

        return RawWorkbookBundle(
            input_path=self._input_path,
            workbook_metadata=metadata,
            vendor_df=vendor_df,
            sales_df=sales_df,
            vendor_audit=self._vendor_audit,
            sales_audit=self._sales_audit,
            ingestion_duration_ms=elapsed_ms,
        )

    def _read_sheet_to_dataframe(
        self,
        *,
        sheet_name: str,
        required_columns: tuple[str, ...],
        expected_columns: tuple[str, ...],
        string_id_columns: frozenset[str],
        is_vendor: bool,
    ) -> tuple[pd.DataFrame, SheetColumnAudit]:
        if self._workbook is None:
            raise IngestionError("Workbook has not been loaded. Call load_workbook() first.")

        worksheet = self._workbook[sheet_name]
        rows_iter = worksheet.iter_rows(values_only=True)

        try:
            header_row = next(rows_iter)
        except StopIteration as exc:
            raise IngestionError(f"Sheet '{sheet_name}' is empty (no header row).") from exc

        # Trim trailing completely empty header columns while keeping internal positions intact
        header_list = list(header_row)
        while header_list and (header_list[-1] is None or str(header_list[-1]).strip() == ""):
            header_list.pop()

        if not header_list:
            raise IngestionError(f"Sheet '{sheet_name}' contains an empty header row.")

        raw_columns: list[str] = []
        duplicate_headers: list[str] = []
        empty_header_positions: list[int] = []
        seen_headers: set[str] = set()

        for col_idx, raw_header in enumerate(header_list):
            if raw_header is None or str(raw_header).strip() == "":
                col_name = f"__unnamed_col_{col_idx + 1}__"
                empty_header_positions.append(col_idx + 1)
            else:
                col_name = str(raw_header)
                if col_name in seen_headers:
                    duplicate_headers.append(col_name)
                    col_name = f"{col_name}__dup_{col_idx + 1}"
                seen_headers.add(col_name)
            raw_columns.append(col_name)

        if duplicate_headers:
            raise IngestionError(
                f"Sheet '{sheet_name}' contains duplicate header names: {duplicate_headers}"
            )

        missing_required = [col for col in required_columns if col not in seen_headers]
        if missing_required:
            raise IngestionError(
                f"Sheet '{sheet_name}' is missing required column(s): {', '.join(missing_required)}"
            )

        num_cols = len(raw_columns)
        id_col_indices = {idx for idx, col in enumerate(raw_columns) if col in string_id_columns}

        records: list[list[Any]] = []
        formula_error_cells: list[dict[str, Any]] = []

        for excel_row_idx, row_values in enumerate(rows_iter, start=2):
            row_slice = list(row_values[:num_cols])
            if len(row_slice) < num_cols:
                row_slice.extend([None] * (num_cols - len(row_slice)))

            if all(
                cell is None or (isinstance(cell, str) and cell.strip() == "") for cell in row_slice
            ):
                continue

            for col_idx, cell in enumerate(row_slice):
                if isinstance(cell, str) and cell.strip() in _EXCEL_FORMULA_ERRORS:
                    formula_error_cells.append(
                        {
                            "source_row": excel_row_idx,
                            "column": raw_columns[col_idx],
                            "value": cell.strip(),
                        }
                    )
                if col_idx in id_col_indices and cell is not None:
                    row_slice[col_idx] = _preserve_identifier_as_str(cell)

            row_slice.append(excel_row_idx)
            records.append(row_slice)

        if not records:
            raise IngestionError(f"Sheet '{sheet_name}' contains zero data rows.")

        df_columns = [*raw_columns, SOURCE_ROW_COL]
        dataframe = pd.DataFrame(records, columns=df_columns)

        # Ensure ID columns are stored as object/string dtype without numeric coercion
        for col in string_id_columns:
            if col in dataframe.columns:
                dataframe[col] = dataframe[col].astype("object")

        if is_vendor:
            expected_present = [c for c in raw_columns if _is_expected_vendor_column(c)]
            unexpected = [
                c
                for c in raw_columns
                if not _is_expected_vendor_column(c) and not c.startswith("__unnamed_col_")
            ]
            missing_optional = [c for c in expected_columns if c not in seen_headers]
        else:
            expected_present = [c for c in raw_columns if c in expected_columns]
            unexpected = [
                c
                for c in raw_columns
                if c not in expected_columns and not c.startswith("__unnamed_col_")
            ]
            missing_optional = [c for c in expected_columns if c not in seen_headers]

        if unexpected:
            self._logger.warning(
                "Sheet '%s' contains unexpected column(s) that will be preserved: %s",
                sheet_name,
                unexpected,
            )

        audit = SheetColumnAudit(
            sheet_name=sheet_name,
            raw_columns=raw_columns,
            expected_columns_present=expected_present,
            missing_optional_columns=missing_optional,
            unexpected_columns=unexpected,
            duplicate_headers=duplicate_headers,
            empty_header_positions=empty_header_positions,
            formula_error_cells=formula_error_cells,
        )
        return dataframe, audit
