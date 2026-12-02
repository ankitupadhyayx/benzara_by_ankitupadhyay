"""Competitor discovery, source verification, matching, pricing, and intelligence contracts."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StrictStr,
    field_validator,
    model_validator,
)

from schemas.vendor import AssemblyRequired


class CompetitorStatus(StrEnum):
    """Execution status for competitor benchmarking per SKU."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILED = "failed"
    SKIPPED = "skipped"


class PriceDerivationMethod(StrEnum):
    """Explicit provenance taxonomy for Benzara reference pricing."""

    EXTERNAL_BRAND_LISTING_VERIFIED = "external_brand_listing_verified"
    SALES_CARRIER_TIER_BENCHMARK = "sales_carrier_tier_benchmark"
    SALES_CATALOG_MEDIAN = "sales_catalog_median"
    UNAVAILABLE = "unavailable"


class CompetitorVerificationStatus(StrEnum):
    """Verification outcome strictly distinguishing discovered snippets from checked PDPs."""

    VERIFIED = "VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    INACCESSIBLE = "INACCESSIBLE"
    REJECTED = "REJECTED"


class ComparabilityClassification(StrEnum):
    """Product comparability tier determining eligibility for primary market benchmarking."""

    DIRECT_COMPARABLE = "DIRECT_COMPARABLE"
    CLOSE_COMPARABLE = "CLOSE_COMPARABLE"
    RELATED_PRODUCT = "RELATED_PRODUCT"
    NOT_COMPARABLE = "NOT_COMPARABLE"


class PriceStatus(StrEnum):
    """Granular verification & semantic taxonomy for observed prices."""

    VERIFIED_CURRENT = "VERIFIED_CURRENT"
    VERIFIED_LIST_PRICE = "VERIFIED_LIST_PRICE"
    VERIFIED_SALE_PRICE = "VERIFIED_SALE_PRICE"
    VARIANT_DEPENDENT = "VARIANT_DEPENDENT"
    PRICE_UNAVAILABLE = "PRICE_UNAVAILABLE"
    PRICE_AMBIGUOUS = "PRICE_AMBIGUOUS"
    PRICE_OUTDATED = "PRICE_OUTDATED"
    PRICE_ESTIMATED = "PRICE_ESTIMATED"


class SourceType(StrEnum):
    """Classification of the competitor listing source domain/page type."""

    OFFICIAL_BRAND = "official_brand"
    ESTABLISHED_RETAILER = "established_retailer"
    RECOGNIZED_MARKETPLACE = "recognized_marketplace"
    AUTHORIZED_DISTRIBUTOR = "authorized_distributor"
    SEARCH_SNIPPET_ONLY = "search_snippet_only"
    UNCLASSIFIED = "unclassified"


class ConfidenceLevel(StrEnum):
    """Explicit epistemic confidence tier for matches, prices, and statistical samples."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INSUFFICIENT = "insufficient"


class InsightStatementType(StrEnum):
    """Epistemic label separating facts from inferences and recommendations."""

    OBSERVED_FACT = "OBSERVED_FACT"
    INFERENCE = "INFERENCE"
    RECOMMENDATION = "RECOMMENDATION"


class CurrencyConversionSource(StrEnum):
    """Traceable source classification for FX conversion rates."""

    IDENTITY = "identity"
    LIVE_PROVIDER = "live_provider"
    INJECTED_RATE_PROVIDER = "injected_rate_provider"
    UNAVAILABLE = "unavailable"


# ---------------------------------------------------------------------------
# Phase 0 Backward-Compatible Contracts (preserved for M09 & test_schemas.py)
# ---------------------------------------------------------------------------


class CompetitorListing(BaseModel):
    """Single comparable competitor listing summary anchored to a verified URL."""

    model_config = ConfigDict(extra="forbid")

    competitor_product: str = Field(..., min_length=3)
    marketplace_or_website: str = Field(..., min_length=2)
    competitor_price: float = Field(..., gt=0.0, allow_inf_nan=False)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    source_url: HttpUrl = Field(..., description="Verified URL retrieved from search grounding.")
    collected_at_utc: datetime = Field(..., description="UTC timestamp of competitor observation.")
    collection_method: str = Field(default="gemini_google_search_grounding", min_length=3)

    price_difference_abs: float | None = Field(
        default=None,
        allow_inf_nan=False,
        description=(
            "competitor_price - our_reference_price (positive means competitor is pricier)."
        ),
    )
    price_difference_pct: float | None = Field(default=None, allow_inf_nan=False)
    competitive_insight: str = Field(..., min_length=5)

    @field_validator("currency", mode="after")
    @classmethod
    def _uppercase_currency(cls, value: str) -> str:
        return _validate_iso_currency(value)


class CompetitorResult(BaseModel):
    """SKU-level competitor benchmarking record compatible with unified M09 export contracts."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr = Field(..., description="Original vendor SKU preserved as string.")
    price_derivation_method: PriceDerivationMethod
    price_derivation_notes: str = Field(..., min_length=5)
    competitors: list[CompetitorListing] = Field(default_factory=list)
    status: CompetitorStatus

    our_reference_price: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    reference_source_url: HttpUrl | None = Field(default=None)
    search_queries_used: list[str] = Field(default_factory=list)
    error_or_skip_reason: str | None = Field(default=None)

    @field_validator("sku", mode="after")
    @classmethod
    def _validate_non_blank_sku(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("SKU identifier cannot be blank or whitespace.")
        return cleaned

    @model_validator(mode="after")
    def _validate_competitor_consistency(self) -> CompetitorResult:
        if self.status == CompetitorStatus.SUCCESS and len(self.competitors) == 0:
            raise ValueError(
                "CompetitorResult with status='success' must include at least one verified listing."
            )
        if self.status in (CompetitorStatus.FAILED, CompetitorStatus.SKIPPED) and not (
            self.error_or_skip_reason and self.error_or_skip_reason.strip()
        ):
            raise ValueError(
                "error_or_skip_reason is required when competitor status is 'failed' or 'skipped'."
            )
        return self


def _validate_iso_currency(value: str) -> str:
    cleaned = value.strip().upper()
    if len(cleaned) != 3 or not cleaned.isalpha():
        raise ValueError(f"Invalid 3-letter ISO currency code: '{value}'.")
    return cleaned


# ---------------------------------------------------------------------------
# Phase 6 Production Competitor Research & Price Intelligence Contracts
# ---------------------------------------------------------------------------


class CompetitorResearchProfile(BaseModel):
    """Stage A grounded research profile derived strictly from verified vendor facts."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    product_name: str = Field(..., min_length=3)
    brand: str | None = Field(default=None)
    vendor: str | None = Field(default=None)
    category: str | None = Field(default=None)
    product_type: str = Field(..., min_length=2)
    intended_use: str = Field(..., min_length=3)
    color: str | None = Field(default=None)
    material: str | None = Field(default=None)
    style: str | None = Field(default=None)
    dimensions: str | None = Field(default=None)
    length_in: float | None = Field(default=None, gt=0.0)
    width_in: float | None = Field(default=None, gt=0.0)
    height_in: float | None = Field(default=None, gt=0.0)
    weight_lbs: float | None = Field(default=None, gt=0.0)
    component_count: int = Field(default=1, ge=1)
    is_bundle_or_set: bool = Field(default=False)
    important_product_features: list[str] = Field(default_factory=list)
    assembly_required: AssemblyRequired = Field(default=AssemblyRequired.UNKNOWN)
    distinguishing_characteristics: list[str] = Field(default_factory=list)
    source_image_url: str | None = Field(default=None)
    image_context: dict[str, Any] = Field(default_factory=dict)
    supplementary_content_title: str | None = Field(default=None)
    source_evidence: dict[str, list[str]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    created_at_utc: datetime
    schema_version: str = Field(default="v1.0.0")


class CompetitorSearchQuery(BaseModel):
    """Targeted search query paired with its exact grounding provenance."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    query_id: str = Field(..., min_length=1)
    query_text: str = Field(..., min_length=3)
    query_strategy: str = Field(..., min_length=3)
    grounding_attributes_used: list[str] = Field(default_factory=list)
    generated_by: str = Field(default="deterministic")
    created_at_utc: datetime
    schema_version: str = Field(default="v1.0.0")


class CompetitorCandidate(BaseModel):
    """Deduplicated candidate discovered from grounded search results prior to page verification."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    candidate_id: str = Field(..., min_length=3)
    source_url: HttpUrl
    canonical_url: HttpUrl
    domain: str = Field(..., min_length=2)
    title: str = Field(..., min_length=1)
    snippet: str = Field(default="")
    retailer_name: str | None = Field(default=None)
    brand: str | None = Field(default=None)
    retailer_sku: str | None = Field(default=None)
    discovery_provider: str = Field(..., min_length=2)
    search_queries: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    retrieved_timestamp_utc: datetime
    source_type: SourceType = Field(default=SourceType.SEARCH_SNIPPET_ONLY)
    is_self_brand_listing: bool = Field(default=False)
    is_rejected_non_pdp: bool = Field(default=False)
    rejection_reason: str | None = Field(default=None)
    duplicate_source_urls: list[str] = Field(default_factory=list)
    verification_status: CompetitorVerificationStatus = Field(
        default=CompetitorVerificationStatus.UNVERIFIED
    )
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.LOW)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorSource(BaseModel):
    """HTTP access, robots compliance, and evidentiary audit record for one candidate URL."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    candidate_id: str = Field(..., min_length=3)
    source_url: HttpUrl
    canonical_url: HttpUrl | None = Field(default=None)
    website_domain: str = Field(..., min_length=2)
    retailer_name: str = Field(..., min_length=2)
    brand: str | None = Field(default=None)
    product_title: str | None = Field(default=None)
    product_identifier: str | None = Field(default=None)
    source_type: SourceType
    http_status_code: int | None = Field(default=None)
    access_status: str = Field(..., min_length=2)
    page_retrieval_timestamp_utc: datetime
    page_updated_timestamp_utc: datetime | None = Field(default=None)
    product_identity_evidence: list[str] = Field(default_factory=list)
    price_evidence: list[str] = Field(default_factory=list)
    currency_evidence: list[str] = Field(default_factory=list)
    availability_evidence: list[str] = Field(default_factory=list)
    verification_status: CompetitorVerificationStatus
    verification_notes: str = Field(..., min_length=3)
    source_references: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel = Field(default=ConfidenceLevel.LOW)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorProduct(BaseModel):
    """Structured competitor product attributes extracted cleanly from a verified PDP."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    candidate_id: str = Field(..., min_length=3)
    canonical_url: HttpUrl
    domain: str = Field(..., min_length=2)
    retailer_name: str = Field(..., min_length=2)
    brand: str | None = Field(default=None)
    title: str = Field(..., min_length=2)
    product_type: str = Field(default="unknown")
    intended_use: str = Field(default="unknown")
    category: str | None = Field(default=None)
    color: str | None = Field(default=None)
    material: str | None = Field(default=None)
    style: str | None = Field(default=None)
    dimensions_text: str | None = Field(default=None)
    length_in: float | None = Field(default=None, gt=0.0)
    width_in: float | None = Field(default=None, gt=0.0)
    height_in: float | None = Field(default=None, gt=0.0)
    weight_lbs: float | None = Field(default=None, gt=0.0)
    component_count: int | None = Field(default=None, ge=1)
    is_bundle_or_set: bool | None = Field(default=None)
    is_self_brand_listing: bool = Field(default=False)
    condition: str = Field(default="new")
    features: list[str] = Field(default_factory=list)
    variant_options: list[str] = Field(default_factory=list)
    selected_variant: str | None = Field(default=None)
    availability: str | None = Field(default=None)
    stock_status: str | None = Field(default=None)
    source_references: list[str] = Field(default_factory=list)
    retrieved_timestamp_utc: datetime
    verification_status: CompetitorVerificationStatus
    confidence: ConfidenceLevel
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorProductMatch(BaseModel):
    """Structured category-aware comparability scorecard and critical mismatch audit."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    candidate_id: str = Field(..., min_length=3)
    canonical_url: HttpUrl
    match_score: Decimal = Field(..., ge=Decimal("0"), le=Decimal("100"))
    classification: ComparabilityClassification
    weights_profile_name: str = Field(..., min_length=2)
    weights_used: dict[str, Decimal] = Field(default_factory=dict)
    dimension_scores: dict[str, Decimal] = Field(default_factory=dict)
    critical_mismatches: list[str] = Field(default_factory=list)
    matching_attributes: list[str] = Field(default_factory=list)
    mismatching_attributes: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list)
    confidence_level: ConfidenceLevel
    explanation: str = Field(..., min_length=5)
    eligible_for_primary_comparison: bool
    verification_status: CompetitorVerificationStatus
    retrieved_timestamp_utc: datetime
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CurrencyConversion(BaseModel):
    """Deterministic Python Decimal FX conversion provenance record."""

    model_config = ConfigDict(extra="forbid")

    original_amount: Decimal = Field(..., gt=Decimal("0"))
    original_currency: str = Field(..., min_length=3, max_length=3)
    target_currency: str = Field(..., min_length=3, max_length=3)
    conversion_rate: Decimal | None = Field(default=None, gt=Decimal("0"))
    normalized_amount: Decimal | None = Field(default=None, gt=Decimal("0"))
    conversion_source: CurrencyConversionSource
    provider_name: str | None = Field(default=None)
    conversion_timestamp_utc: datetime | None = Field(default=None)
    rounding_rule: str = Field(default="ROUND_HALF_UP to 2 decimal places")
    status: str = Field(..., min_length=3)
    error: str | None = Field(default=None)
    schema_version: str = Field(default="v1.0.0")

    @field_validator("original_currency", "target_currency", mode="after")
    @classmethod
    def _validate_currencies(cls, value: str) -> str:
        return _validate_iso_currency(value)


class CompetitorPriceObservation(BaseModel):
    """Point-in-time verified or flagged price record preserving variant & freshness state."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    observation_id: str = Field(..., min_length=3)
    candidate_id: str = Field(..., min_length=3)
    source_url: HttpUrl
    canonical_url: HttpUrl
    domain: str = Field(..., min_length=2)
    retailer_name: str = Field(..., min_length=2)
    original_displayed_price: str | None = Field(default=None)
    numeric_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    original_list_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    sale_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    currency: str | None = Field(default=None)
    price_unit: str | None = Field(default=None)
    price_type: str = Field(..., min_length=3)
    variant_specific_price: bool = Field(default=False)
    variant_label: str | None = Field(default=None)
    price_status: PriceStatus
    availability: str | None = Field(default=None)
    stock_status: str | None = Field(default=None)
    shipping_charge: Decimal | None = Field(default=None, ge=Decimal("0"))
    shipping_currency: str | None = Field(default=None)
    delivery_info: str | None = Field(default=None)
    tax_included: bool | None = Field(default=None)
    tax_info: str | None = Field(default=None)
    discount_info: str | None = Field(default=None)
    total_payable_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    currency_normalization: CurrencyConversion | None = Field(default=None)
    normalized_price_usd: Decimal | None = Field(default=None, gt=Decimal("0"))
    observation_timestamp_utc: datetime
    retrieved_timestamp_utc: datetime
    page_timestamp_utc: datetime | None = Field(default=None)
    freshness_status: str = Field(default="fresh")
    freshness_ttl_hours: int = Field(default=24, ge=1)
    verification_status: CompetitorVerificationStatus
    eligible_for_primary_comparison: bool
    exclusion_reason: str | None = Field(default=None)
    source_references: list[str] = Field(default_factory=list)
    confidence: ConfidenceLevel
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")

    @field_validator("currency", "shipping_currency", mode="after")
    @classmethod
    def _validate_optional_currency(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_iso_currency(value)


class CompetitorPriceComparison(BaseModel):
    """Statistical benchmark over verified comparable competitors for one Benzara SKU."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    target_currency: str = Field(default="USD", min_length=3, max_length=3)
    discovered_competitors_count: int = Field(..., ge=0)
    verified_competitors_count: int = Field(..., ge=0)
    direct_comparable_count: int = Field(..., ge=0)
    close_comparable_count: int = Field(..., ge=0)
    comparable_verified_prices_count: int = Field(..., ge=0)
    excluded_records_count: int = Field(..., ge=0)
    min_comparable_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    max_comparable_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    median_comparable_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    mean_comparable_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    price_spread: Decimal | None = Field(default=None, ge=Decimal("0"))
    benzara_verified_price: Decimal | None = Field(default=None, gt=Decimal("0"))
    benzara_price_source_url: HttpUrl | None = Field(default=None)
    benzara_price_status: PriceStatus = Field(default=PriceStatus.PRICE_UNAVAILABLE)
    price_derivation_method: PriceDerivationMethod
    price_derivation_notes: str = Field(..., min_length=5)
    absolute_price_difference: Decimal | None = Field(default=None)
    percentage_price_difference: Decimal | None = Field(default=None)
    relative_price_position: str | None = Field(default=None)
    formula_explanation: str = Field(..., min_length=5)
    sign_convention: str = Field(..., min_length=5)
    sample_confidence: ConfidenceLevel
    sufficient_sample_for_benchmark: bool
    tax_or_shipping_flags: list[str] = Field(default_factory=list)
    source_references: list[str] = Field(default_factory=list)
    retrieved_timestamp_utc: datetime
    verification_status: CompetitorVerificationStatus
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorInsight(BaseModel):
    """Single source-grounded market intelligence statement tagged by epistemic type."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    insight_id: str = Field(..., min_length=2)
    statement_type: InsightStatementType
    category: str = Field(..., min_length=3)
    title: str = Field(..., min_length=4)
    statement: str = Field(..., min_length=10)
    source_references: list[str] = Field(..., min_length=1)
    retrieved_timestamp_utc: datetime
    verification_status: CompetitorVerificationStatus
    confidence: ConfidenceLevel
    sample_size: int = Field(..., ge=0)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorQualityIssue(BaseModel):
    """Audit record retaining why a discovered candidate/price was flagged or excluded."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    issue_type: str = Field(..., min_length=3)
    candidate_id: str | None = Field(default=None)
    source_url: str | None = Field(default=None)
    reason: str = Field(..., min_length=3)
    retained_status: str = Field(..., min_length=2)


class CompetitorDataQualityReport(BaseModel):
    """Explicit data-quality scorecard tracking excluded, stale, and ambiguous records."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    missing_urls_count: int = Field(default=0, ge=0)
    inaccessible_sources_count: int = Field(default=0, ge=0)
    unverified_products_count: int = Field(default=0, ge=0)
    ambiguous_prices_count: int = Field(default=0, ge=0)
    stale_prices_count: int = Field(default=0, ge=0)
    currency_mismatches_count: int = Field(default=0, ge=0)
    variant_ambiguity_count: int = Field(default=0, ge=0)
    non_comparable_products_count: int = Field(default=0, ge=0)
    duplicate_candidates_count: int = Field(default=0, ge=0)
    conflicting_source_info_count: int = Field(default=0, ge=0)
    issues: list[CompetitorQualityIssue] = Field(default_factory=list)
    retrieved_timestamp_utc: datetime
    schema_version: str = Field(default="v1.0.0")


class CompetitorResearchReport(BaseModel):
    """Full end-to-end M05 research deliverable bundle for one Benzara SKU."""

    model_config = ConfigDict(extra="forbid")

    sku: StrictStr
    research_profile: CompetitorResearchProfile
    search_queries: list[CompetitorSearchQuery] = Field(default_factory=list)
    discovered_candidates: list[CompetitorCandidate] = Field(default_factory=list)
    sources: list[CompetitorSource] = Field(default_factory=list)
    competitor_products: list[CompetitorProduct] = Field(default_factory=list)
    product_matches: list[CompetitorProductMatch] = Field(default_factory=list)
    price_observations: list[CompetitorPriceObservation] = Field(default_factory=list)
    price_comparison: CompetitorPriceComparison
    competitive_insights: list[CompetitorInsight] = Field(default_factory=list)
    data_quality: CompetitorDataQualityReport
    source_manifest: list[dict[str, Any]] = Field(default_factory=list)
    status: CompetitorStatus
    legacy_competitor_result: CompetitorResult | None = Field(default=None)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    usage_metadata: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    duration_ms: int = Field(default=0, ge=0)
    retrieved_timestamp_utc: datetime
    verification_status: CompetitorVerificationStatus
    confidence: ConfidenceLevel
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    schema_version: str = Field(default="v1.0.0")


class CompetitorPipelineReport(BaseModel):
    """Run-level summary metrics, cache stats, quality audit, and exported artifact paths."""

    model_config = ConfigDict(extra="forbid")

    generated_at_utc: datetime
    dry_run: bool = False
    discovery_provider: str
    freshness_ttl_hours: int = Field(..., ge=1)
    skus_discovered: int = Field(..., ge=0)
    eligible_skus: int = Field(..., ge=0)
    skus_succeeded: int = Field(..., ge=0)
    skus_partial: int = Field(..., ge=0)
    skus_skipped: int = Field(..., ge=0)
    skus_failed: int = Field(..., ge=0)
    total_queries_generated: int = Field(..., ge=0)
    total_candidates_discovered: int = Field(..., ge=0)
    total_unique_candidates: int = Field(..., ge=0)
    total_verified_products: int = Field(..., ge=0)
    total_direct_comparables: int = Field(..., ge=0)
    total_close_comparables: int = Field(..., ge=0)
    total_verified_prices: int = Field(..., ge=0)
    total_unavailable_or_ambiguous_prices: int = Field(..., ge=0)
    total_stale_prices: int = Field(..., ge=0)
    cache_hits: int = Field(..., ge=0)
    cache_misses: int = Field(..., ge=0)
    total_retries: int = Field(..., ge=0)
    total_duration_ms: int = Field(..., ge=0)
    usage_summary: dict[str, int] = Field(default_factory=dict)
    estimated_cost_usd: Decimal | None = Field(default=None, ge=Decimal("0"))
    exported_files: dict[str, str] = Field(default_factory=dict)
    schema_version: str = Field(default="v1.0.0")


# ---------------------------------------------------------------------------
# Gemini Structured Output Helper Models (no dict[str, Any])
# ---------------------------------------------------------------------------


class LLMQuerySuggestion(BaseModel):
    query_text: str = Field(..., min_length=4)
    query_strategy: str = Field(..., min_length=3)
    grounding_attributes: list[str] = Field(default_factory=list)


class LLMQuerySuggestionsOutput(BaseModel):
    queries: list[LLMQuerySuggestion] = Field(default_factory=list)


class LLMExtractedCompetitorInfo(BaseModel):
    """Structured extraction over search response (URLs cross-checked against grounding chunks)."""

    title: str = Field(..., min_length=2)
    retailer_name: str = Field(..., min_length=2)
    brand: str | None = None
    source_url: str = Field(..., min_length=8)
    snippet: str = ""
    snippet_price_text: str | None = None


class LLMSearchExtractionOutput(BaseModel):
    candidates: list[LLMExtractedCompetitorInfo] = Field(default_factory=list)


class LLMInsightDraft(BaseModel):
    statement_type: InsightStatementType
    category: str = Field(..., min_length=3)
    title: str = Field(..., min_length=4)
    statement: str = Field(..., min_length=10)
    evidence_references: list[str] = Field(..., min_length=1)


class LLMInsightsOutput(BaseModel):
    insights: list[LLMInsightDraft] = Field(default_factory=list)
