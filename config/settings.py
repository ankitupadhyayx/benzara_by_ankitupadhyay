"""Application configuration and environment settings using Pydantic v2."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigurationError(ValueError):
    """Raised when required configuration or credentials are missing or invalid."""


class AppEnvironment(StrEnum):
    """Supported deployment environments."""

    DEVELOPMENT = "development"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    """Supported logging severity levels."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


def _normalize_optional_str(value: str | None) -> str | None:
    """Strip whitespace and convert empty strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class AppSettings(BaseSettings):
    """Centralized runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Credentials & Gemini Text/Search/Insights Model Selection (never hardcode keys/models)
    gemini_api_key: SecretStr | None = Field(
        default=None,
        description="Google Gemini API key loaded strictly from environment or .env.",
    )
    gemini_text_model: str | None = Field(
        default=None,
        description=(
            "Gemini text/structured-output model ID. Must be verified against "
            "client.models.list() for the active API key."
        ),
    )
    gemini_image_model: str | None = Field(
        default=None,
        description=(
            "Deprecated legacy Gemini image model ID (live image generation now uses "
            "Cloudflare Workers AI via CLOUDFLARE_IMAGE_MODEL)."
        ),
    )
    gemini_search_model: str | None = Field(
        default=None,
        description=(
            "Optional override model ID for Google Search grounding; falls back to text model."
        ),
    )
    gemini_insights_model: str | None = Field(
        default=None,
        description="Optional override model ID for business insights; falls back to text model.",
    )

    # Cloudflare Workers AI Configuration (dedicated lifestyle image generation/editing)
    cloudflare_account_id: str | None = Field(
        default=None,
        description="Cloudflare Account ID loaded strictly from environment or .env.",
    )
    cloudflare_api_token: SecretStr | None = Field(
        default=None,
        description="Cloudflare Workers AI API token loaded strictly from environment or .env.",
    )
    cloudflare_image_model: str | None = Field(
        default="@cf/black-forest-labs/flux-2-klein-4b",
        description="Cloudflare Workers AI image generation/editing model ID.",
    )
    cloudflare_api_base_url: str = Field(
        default="https://api.cloudflare.com/client/v4",
        description="Official Cloudflare REST API v4 base URL.",
    )
    cloudflare_image_guidance: float | None = Field(
        default=None,
        ge=1.0,
        le=20.0,
        description="Optional documented guidance scale parameter for flux-2-klein-4b.",
    )
    cloudflare_image_seed: int | None = Field(
        default=None,
        ge=0,
        description="Optional documented reproducible seed parameter for flux-2-klein-4b.",
    )
    verify_cloudflare_model_availability: bool = Field(
        default=True,
        description=(
            "Verify Cloudflare API token and configured model schema before live image generation."
        ),
    )
    cloudflare_max_images_per_run: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional cap on total Cloudflare image-generation API requests within one run."
        ),
    )
    cloudflare_max_neurons_per_run: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Optional safety budget cap on estimated Neurons consumed within one run.",
    )
    cloudflare_daily_free_neurons: int = Field(
        default=10000,
        ge=0,
        description="Documented Cloudflare Workers AI shared daily free allocation in Neurons.",
    )
    cloudflare_input_tile_neurons: Decimal = Field(
        default=Decimal("5.37"),
        ge=Decimal("0"),
        description="Documented Neurons per 512x512 input image tile for flux-2-klein-4b.",
    )
    cloudflare_output_tile_neurons: Decimal = Field(
        default=Decimal("26.05"),
        ge=Decimal("0"),
        description="Documented Neurons per 512x512 output image tile for flux-2-klein-4b.",
    )
    cloudflare_paid_usd_per_1k_neurons: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description=(
            "Optional USD billing rate per 1,000 Neurons above the daily free allocation "
            "(documented: 0.011 when on paid tier; None leaves free-tier cost reporting neutral)."
        ),
    )

    # Environment & Paths
    app_env: AppEnvironment = Field(
        default=AppEnvironment.DEVELOPMENT,
        description="Execution mode: development or production.",
    )
    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        description="Root application logging severity level.",
    )
    output_dir: Path = Field(
        default=Path("output"),
        description="Directory where structured reports, CSVs, and logs are exported.",
    )
    image_dir: Path = Field(
        default=Path("images"),
        description="Directory where SKU-named generated lifestyle images are saved.",
    )

    # Execution Guardrails: Timeouts, Retries & Subset Limits
    text_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    search_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    image_download_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    image_gen_timeout_seconds: float = Field(
        default=120.0,
        gt=0.0,
        le=600.0,
        validation_alias=AliasChoices("IMAGE_GENERATION_TIMEOUT", "IMAGE_GEN_TIMEOUT_SECONDS"),
    )
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_base_delay_seconds: float = Field(default=1.5, gt=0.0, le=60.0)
    retry_max_delay_seconds: float = Field(default=65.0, gt=0.0, le=300.0)

    image_limit: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on number of SKUs for lifestyle image generation.",
    )
    competitor_limit: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on number of SKUs for competitor research.",
    )

    # M03 Product Content Generation Controls
    gemini_max_concurrency: int = Field(
        default=3,
        ge=1,
        le=20,
        description="Bounded maximum concurrent Gemini API calls.",
    )
    gemini_input_cost_per_1m_tokens: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Optional configured USD cost per 1M input tokens (never estimated blindly).",
    )
    gemini_output_cost_per_1m_tokens: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Optional configured USD cost per 1M output tokens (never estimated blindly).",
    )
    content_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    content_max_repair_attempts: int = Field(
        default=2,
        ge=0,
        le=5,
        description=(
            "Maximum targeted repair regeneration attempts on validation/grounding failure."
        ),
    )
    content_min_overall_quality_score: Decimal = Field(
        default=Decimal("80"),
        ge=Decimal("0"),
        le=Decimal("100"),
    )
    content_min_grounding_score: Decimal = Field(
        default=Decimal("100"),
        ge=Decimal("0"),
        le=Decimal("100"),
    )
    content_cache_dir: Path = Field(
        default=Path("output/cache/content"),
        description="Directory for deterministic M03 content cache artifacts.",
    )
    content_prompt_version: str = Field(default="v1.0.0")
    content_schema_version: str = Field(default="v1.0.0")
    verify_gemini_model_availability: bool = Field(
        default=True,
        description="Verify configured Gemini model IDs via client.models.list() before running.",
    )

    # M04 Lifestyle Image Generation & QA Controls
    image_generation_enabled: bool = Field(default=True)
    image_max_retries: int = Field(default=3, ge=0, le=10)
    image_max_concurrency: int = Field(default=1, ge=1, le=10)
    image_output_format: Literal["JPEG", "PNG", "WEBP"] = Field(default="JPEG")
    image_output_quality: int = Field(default=92, ge=1, le=100)
    image_min_width: int = Field(default=512, ge=64, le=4096)
    image_min_height: int = Field(default=512, ge=64, le=4096)
    image_target_width: int = Field(default=1024, ge=256, le=4096)
    image_target_height: int = Field(default=1024, ge=256, le=4096)
    image_variants_per_sku: int = Field(default=3, ge=1, le=3)
    image_max_download_bytes: int = Field(default=20 * 1024 * 1024, ge=1024)
    image_source_min_width: int = Field(default=200, ge=32, le=4096)
    image_source_min_height: int = Field(default=200, ge=32, le=4096)
    image_output_root: Path = Field(
        default=Path("output/images"),
        description="Structured SKU-organized source/lifestyle image and report root directory.",
    )
    image_cache_dir: Path = Field(
        default=Path("output/cache/images"),
        description="Deterministic cache directory for approved M04 image variants.",
    )
    image_prompt_version: str = Field(default="v1.0.0")
    image_creative_direction_version: str = Field(default="v1.0.0")
    image_schema_version: str = Field(default="v1.0.0")
    image_max_repair_attempts: int = Field(default=1, ge=0, le=3)
    image_min_overall_quality_score: Decimal = Field(
        default=Decimal("75"), ge=Decimal("0"), le=Decimal("100")
    )
    image_min_fidelity_score: Decimal = Field(
        default=Decimal("75"), ge=Decimal("0"), le=Decimal("100")
    )
    image_enable_vision_analysis: bool = Field(default=True)
    image_enable_vision_qa: bool = Field(default=True)
    gemini_image_cost_per_image: Decimal | None = Field(
        default=None,
        ge=Decimal("0"),
        description="Optional configured USD cost per generated image (never assumed).",
    )

    # M05 Competitor Research & Price Intelligence Controls
    competitor_research_enabled: bool = Field(default=True)
    competitor_max_concurrency: int = Field(default=1, ge=1, le=10)
    competitor_max_queries_per_sku: int = Field(default=3, ge=1, le=8)
    competitor_max_candidates_per_sku: int = Field(default=6, ge=1, le=25)
    competitor_max_pages_to_verify_per_sku: int = Field(default=6, ge=1, le=25)
    competitor_page_timeout_seconds: float = Field(default=15.0, gt=1.0, le=120.0)
    competitor_max_page_bytes: int = Field(default=2 * 1024 * 1024, ge=4096)
    competitor_domain_rate_limit_seconds: float = Field(default=1.0, ge=0.0, le=30.0)
    competitor_respect_robots_txt: bool = Field(default=True)
    competitor_price_freshness_hours: int = Field(default=24, ge=1, le=720)
    competitor_target_currency: str = Field(default="USD", min_length=3, max_length=3)
    competitor_enable_live_fx: bool = Field(default=True)
    competitor_enable_llm_query_refinement: bool = Field(default=True)
    competitor_enable_llm_insights: bool = Field(default=True)
    competitor_output_root: Path = Field(
        default=Path("output/competitor_research"),
        description="SKU-organized competitor research, verification, pricing & report root.",
    )
    competitor_cache_dir: Path = Field(
        default=Path("output/cache/competitors"),
        description="Separate cache directory for search, identity, price, and FX observations.",
    )
    competitor_prompt_version: str = Field(default="v1.0.0")
    competitor_matching_version: str = Field(default="v1.0.0")
    competitor_extraction_version: str = Field(default="v1.0.0")
    competitor_schema_version: str = Field(default="v1.0.0")
    competitor_direct_match_min_score: Decimal = Field(
        default=Decimal("78"), ge=Decimal("0"), le=Decimal("100")
    )
    competitor_close_match_min_score: Decimal = Field(
        default=Decimal("60"), ge=Decimal("0"), le=Decimal("100")
    )

    # M06 / M07 Sales Analytics & Business Intelligence Controls
    sales_analytics_enabled: bool = Field(default=True)
    sales_output_root: Path = Field(
        default=Path("output/sales_analytics"),
        description="Structured sales analytics reports and charts directory.",
    )
    sales_cache_dir: Path = Field(
        default=Path("output/cache/sales"),
        description="Deterministic analytics & grounded insights cache directory.",
    )
    sales_analytics_version: str = Field(default="v1.0.0")
    sales_metric_definition_version: str = Field(default="v1.0.0")
    sales_schema_version: str = Field(default="v1.0.0")
    sales_default_top_n: int = Field(default=10, ge=1, le=100)
    sales_amount_tolerance: Decimal = Field(
        default=Decimal("0.02"), ge=Decimal("0"), le=Decimal("10")
    )
    sales_new_sku_recency_days: int = Field(default=14, ge=1, le=90)
    sales_min_history_days_for_low_perf: int = Field(default=7, ge=1, le=90)
    sales_enable_charts: bool = Field(default=True)
    sales_enable_llm_insights: bool = Field(default=True)
    sales_currency_override: str | None = Field(
        default=None,
        description="Optional verified ISO currency code; leave None when unverified in workbook.",
    )
    sales_status_mapping_overrides: dict[str, str] = Field(
        default_factory=dict,
        description="Optional raw orderStatus -> SalesOrderStatusCategory mapping overrides.",
    )

    @field_validator("gemini_api_key", "cloudflare_api_token", mode="before")
    @classmethod
    def _clean_secret_key(cls, value: Any) -> Any:
        if isinstance(value, SecretStr):
            raw = value.get_secret_value().strip()
            return SecretStr(raw) if raw else None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned if cleaned else None
        return value

    @field_validator(
        "gemini_text_model",
        "gemini_image_model",
        "gemini_search_model",
        "gemini_insights_model",
        "cloudflare_account_id",
        "cloudflare_image_model",
        mode="before",
    )
    @classmethod
    def _clean_model_name(cls, value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return _normalize_optional_str(value)
        raise TypeError("Model or account identifier must be a string or None.")

    @field_validator("cloudflare_api_base_url", mode="before")
    @classmethod
    def _clean_cloudflare_base_url(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            return "https://api.cloudflare.com/client/v4"
        return value.strip().rstrip("/")

    @field_validator(
        "log_level", "image_output_format", "competitor_target_currency", mode="before"
    )
    @classmethod
    def _uppercase_enum_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @property
    def has_api_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return self.gemini_api_key is not None and bool(self.gemini_api_key.get_secret_value())

    @property
    def has_cloudflare_credentials(self) -> bool:
        """Return True if non-empty Cloudflare Account ID and API token are configured."""
        return (
            bool(self.cloudflare_account_id)
            and self.cloudflare_api_token is not None
            and bool(self.cloudflare_api_token.get_secret_value())
        )

    @property
    def effective_search_model(self) -> str | None:
        """Return configured search model or fallback to text model."""
        return self.gemini_search_model or self.gemini_text_model

    @property
    def effective_insights_model(self) -> str | None:
        """Return configured insights model or fallback to text model."""
        return self.gemini_insights_model or self.gemini_text_model

    def validate_live_execution(
        self,
        *,
        require_text_model: bool = True,
        require_image_model: bool = True,
    ) -> None:
        """Fail fast with a clear diagnostic when credentials or model IDs are missing."""
        missing: list[str] = []
        if require_text_model:
            if not self.has_api_key:
                missing.append("GEMINI_API_KEY")
            if not self.gemini_text_model:
                missing.append("GEMINI_TEXT_MODEL")
        if require_image_model:
            if not self.cloudflare_account_id:
                missing.append("CLOUDFLARE_ACCOUNT_ID")
            if (
                self.cloudflare_api_token is None
                or not self.cloudflare_api_token.get_secret_value()
            ):
                missing.append("CLOUDFLARE_API_TOKEN")
            if not self.cloudflare_image_model:
                missing.append("CLOUDFLARE_IMAGE_MODEL")

        if missing:
            joined = ", ".join(missing)
            raise ConfigurationError(
                f"Missing required live-execution configuration: {joined}. "
                "Set Gemini text variables (GEMINI_API_KEY, GEMINI_TEXT_MODEL) and/or "
                "Cloudflare Workers AI image variables (CLOUDFLARE_ACCOUNT_ID, "
                "CLOUDFLARE_API_TOKEN, CLOUDFLARE_IMAGE_MODEL) in .env or environment."
            )

    def ensure_directories(self) -> None:
        """Create configured output and image directories if they do not exist."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.image_output_root.mkdir(parents=True, exist_ok=True)
        self.competitor_output_root.mkdir(parents=True, exist_ok=True)
        self.sales_output_root.mkdir(parents=True, exist_ok=True)

    def safe_summary(self) -> dict[str, Any]:
        """Return a non-secret configuration dictionary safe for console and log output."""
        return {
            "app_env": self.app_env.value,
            "log_level": self.log_level.value,
            "output_dir": str(self.output_dir),
            "image_dir": str(self.image_dir),
            "gemini_api_key_status": "CONFIGURED (REDACTED)" if self.has_api_key else "NOT SET",
            "gemini_text_model": self.gemini_text_model or "<NOT CONFIGURED>",
            "gemini_image_model": self.gemini_image_model or "<LEGACY/UNUSED>",
            "gemini_search_model": self.effective_search_model or "<NOT CONFIGURED>",
            "gemini_insights_model": self.effective_insights_model or "<NOT CONFIGURED>",
            "image_provider": "cloudflare_workers_ai",
            "cloudflare_account_id_status": (
                "CONFIGURED (REDACTED)" if self.cloudflare_account_id else "NOT SET"
            ),
            "cloudflare_api_token_status": (
                "CONFIGURED (REDACTED)"
                if (
                    self.cloudflare_api_token is not None
                    and self.cloudflare_api_token.get_secret_value()
                )
                else "NOT SET"
            ),
            "cloudflare_image_model": self.cloudflare_image_model or "<NOT CONFIGURED>",
            "cloudflare_max_images_per_run": self.cloudflare_max_images_per_run,
            "cloudflare_max_neurons_per_run": (
                str(self.cloudflare_max_neurons_per_run)
                if self.cloudflare_max_neurons_per_run is not None
                else None
            ),
            "cloudflare_daily_free_neurons": self.cloudflare_daily_free_neurons,
            "max_retries": self.max_retries,
            "gemini_max_concurrency": self.gemini_max_concurrency,
            "text_timeout_seconds": self.text_timeout_seconds,
            "image_gen_timeout_seconds": self.image_gen_timeout_seconds,
            "image_generation_enabled": self.image_generation_enabled,
            "image_variants_per_sku": self.image_variants_per_sku,
            "image_output_format": self.image_output_format,
            "image_output_quality": self.image_output_quality,
            "image_output_root": str(self.image_output_root),
            "content_max_repair_attempts": self.content_max_repair_attempts,
            "content_min_overall_quality_score": str(self.content_min_overall_quality_score),
            "content_cache_dir": str(self.content_cache_dir),
            "image_limit": self.image_limit,
            "competitor_limit": self.competitor_limit,
            "competitor_output_root": str(self.competitor_output_root),
            "competitor_price_freshness_hours": self.competitor_price_freshness_hours,
            "sales_output_root": str(self.sales_output_root),
            "sales_default_top_n": self.sales_default_top_n,
            "sales_enable_charts": self.sales_enable_charts,
        }


def _resolve_default_env_file(env_file: Path | str | None) -> Path | str | None:
    """Resolve default '.env' cleanly across CWD and immediate project parent directories."""
    if env_file is None:
        return None
    candidate = Path(env_file)
    if candidate != Path(".env"):
        return env_file
    if candidate.is_file():
        return candidate
    cwd = Path.cwd()
    for ancestor in (cwd.parent, cwd.parent.parent):
        parent_env = ancestor / ".env"
        if parent_env.is_file():
            return parent_env
    return env_file


def load_settings(*, env_file: Path | str | None = ".env") -> AppSettings:
    """Load application settings from the specified env file and process environment."""
    resolved_env = _resolve_default_env_file(env_file)
    return AppSettings(_env_file=resolved_env)
