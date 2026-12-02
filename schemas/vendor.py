"""Vendor catalog domain schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator


class AssemblyRequired(StrEnum):
    """Normalized vendor assembly flag."""

    YES = "Yes"
    NO = "No"
    UNKNOWN = "Unknown"


class DimensionSpec(BaseModel):
    """Physical piece or shipping carton measurements with positive numeric bounds."""

    model_config = ConfigDict(extra="forbid")

    slot_index: int = Field(..., ge=1, le=8, description="1-based carton or piece slot index.")
    weight_lbs: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    length_in: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    width_in: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    height_in: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    dim_text: str | None = Field(default=None, description="Raw dimension string e.g. '41x37x41'.")


class VendorProduct(BaseModel):
    """Canonical cleaned vendor SKU record preserving exact original identifiers."""

    model_config = ConfigDict(extra="forbid")

    # Mandatory fields (never defaulted/fabricated)
    sku: StrictStr = Field(..., description="Original vendor SKU identifier preserved as string.")
    source_row_index: int = Field(
        ..., ge=2, description="1-based Excel row index for traceability."
    )

    # Identifiers & descriptive attributes (missing values remain None; never invented)
    masked_sku: StrictStr | None = Field(
        default=None, description="Original Masked SKU from vendor sheet preserved as string."
    )
    vendor_name: str | None = Field(default=None, description="Source Vendor1 Name.")
    brand: str | None = Field(default=None, description="Source Brand.")
    category: str | None = Field(default=None, description="Source Category.")
    raw_bullets: dict[str, str] = Field(
        default_factory=dict,
        description="Original non-empty Bullet N column mapping for auditability.",
    )
    cleaned_bullets: list[str] = Field(
        default_factory=list,
        description="Ordered, whitespace-normalized non-empty vendor bullets.",
    )

    # Optional fields (missing data stays None / Unknown)
    color: str | None = Field(default=None, description="Normalized vendor Color attribute.")
    material_used: str | None = Field(
        default=None, description="Normalized vendor Material Used attribute."
    )
    assembly_required: AssemblyRequired = Field(
        default=AssemblyRequired.UNKNOWN,
        description="Assembly flag from vendor sheet ('Yes', 'No', or 'Unknown').",
    )
    image_url: str | None = Field(
        default=None, description="Trimmed Image URL 1 string prior to HTTP fetch."
    )
    image_url_valid: bool | None = Field(
        default=None,
        description="URL syntax check result (True=valid, False=malformed, None=missing).",
    )
    product_dimensions: list[DimensionSpec] = Field(
        default_factory=list, description="Active product dimension slots (1..7/8)."
    )
    shipping_cartons: list[DimensionSpec] = Field(
        default_factory=list, description="Active shipping carton slots (1..8)."
    )
    ingestion_warnings: list[str] = Field(default_factory=list)

    # Full provenance & unmapped column preservation
    raw_attributes: dict[str, Any] = Field(
        default_factory=dict, description="Original raw source values prior to normalization."
    )
    extra_columns: dict[str, Any] = Field(
        default_factory=dict, description="Preserved unexpected source columns from workbook."
    )
    cleaning_transformations: list[str] = Field(
        default_factory=list, description="Audit log of deterministic cleanups applied to row."
    )

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned

    @field_validator("masked_sku", mode="after")
    @classmethod
    def _normalize_masked_sku(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator(
        "vendor_name", "brand", "category", "image_url", "color", "material_used", mode="before"
    )
    @classmethod
    def _empty_str_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned if cleaned else None
        return value
