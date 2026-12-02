"""CLI entry point for the Benzara AI Commerce Intelligence Agent."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from agents import (
    CompetitorResearchAgent,
    LifestyleImageAgent,
    ProductContentAgent,
    SalesAnalyticsAgent,
)
from config import AppSettings, ConfigurationError, load_settings
from pipeline import (
    CompetitorResearchPipeline,
    ContentGenerationPipeline,
    DataValidationService,
    ExcelIngestionService,
    ImageGenerationPipeline,
    IngestionError,
    SalesAnalyticsPipeline,
    load_cleaned_vendor_dataset,
    load_optional_product_content,
    run_commerce_pipeline,
)
from schemas import OverallPipelineStatus, VendorDataset
from services import (
    BusinessInsightService,
    CompetitorAnalysisService,
    CompetitorPriceService,
    CompetitorProductMatchingService,
    CompetitorSearchService,
    CompetitorSourceService,
    CompetitorVerificationService,
    CurrencyConversionService,
    GeminiGoogleSearchDiscoveryProvider,
    GeminiService,
    ImageAnalysisService,
    ImageGenerationServiceProtocol,
    ImageProcessingService,
    ImageQualityService,
    SalesAggregationService,
    SalesAnomalyService,
    SalesChartService,
    SalesMetricsService,
    SalesQualityService,
    SalesRankingService,
    SalesTrendService,
    SourceImageService,
    create_image_generation_provider,
)
from utils import PermanentAPIError, TransientAPIError, close_logger_handlers, setup_logger


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line argument parser."""
    parser = argparse.ArgumentParser(
        prog="benzara-ai-agent",
        description=(
            "Benzara AI Commerce Intelligence Agent (Track A) — automated vendor content, "
            "lifestyle image, competitor benchmarking, and sales analytics pipeline."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help='Path to the source Excel workbook (e.g. "test data.xlsx").',
    )
    parser.add_argument(
        "--stage",
        choices=["foundation", "ingestion", "content", "images", "competitors", "sales", "all"],
        default="all",
        help=(
            "Pipeline stage to execute (default: all for full M08 LangGraph + "
            "M09 consolidated pipeline; 'foundation' for bootstrap summary; 'ingestion' for "
            "M01+M02; 'content' for M03 product content; 'images' for M04 lifestyle images; "
            "'competitors' for M05 competitor research; 'sales' for M06+M07 sales analytics)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output artifacts directory (defaults to OUTPUT_DIR).",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help=(
            "Optional override for top-level SKU lifestyle images directory "
            "(defaults to IMAGE_DIR, i.e. images/)."
        ),
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default=None,
        help="Optional logging severity override.",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Bypass M03 content cache / M04 image cache and regenerate targeted SKUs.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass M05 competitor search and source verification caches.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Bounded concurrent Gemini API calls for M03/M04/M05 (defaults to config setting).",
    )
    parser.add_argument(
        "--sku",
        nargs="+",
        default=None,
        help="Optional SKU(s) to target in images/competitors stage (comma or space separated).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of SKUs to process in images/competitors stages.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=None,
        help="Optional maximum unique competitor candidates per SKU for M05.",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default=None,
        help="Optional inclusive start date (YYYY-MM-DD) filter for --stage sales.",
    )
    parser.add_argument(
        "--end-date",
        type=str,
        default=None,
        help="Optional inclusive end date (YYYY-MM-DD) filter for --stage sales.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Optional number of SKUs per ranking list in --stage sales (defaults to config).",
    )
    parser.add_argument(
        "--force-recompute",
        action="store_true",
        help="Bypass M06/M07 sales analytics cache and recompute metrics, charts, and insights.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run M04 (deterministic composite), M05 (profiles & queries only), or M06/M07 "
            "(validate/inspect/profile sales only) without invoking external Gemini APIs."
        ),
    )
    parser.add_argument(
        "--validate-live-config",
        action="store_true",
        help="Strictly fail if GEMINI_API_KEY or model IDs are not configured.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume --stage all from compatible saved stage checkpoints and caches.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose DEBUG console logging when --log-level is not explicitly set.",
    )
    return parser


def validate_input_path(input_path: Path) -> Path:
    """Verify that the provided Excel input path exists and is a readable .xlsx file."""
    resolved = input_path.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Input Excel file does not exist: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Input path is not a file: {resolved}")
    if resolved.suffix.lower() != ".xlsx":
        raise ValueError(f"Input file must have .xlsx extension, got: {resolved.name}")
    return resolved


def apply_cli_overrides(settings: AppSettings, args: argparse.Namespace) -> AppSettings:
    """Return a validated AppSettings copy with explicit CLI argument overrides applied."""
    updates: dict[str, object] = {}
    if args.output_dir is not None:
        updates["output_dir"] = args.output_dir
        updates["content_cache_dir"] = args.output_dir / "cache" / "content"
        updates["image_output_root"] = args.output_dir / "images"
        updates["image_cache_dir"] = args.output_dir / "cache" / "images"
        updates["competitor_output_root"] = args.output_dir / "competitor_research"
        updates["competitor_cache_dir"] = args.output_dir / "cache" / "competitors"
        updates["sales_output_root"] = args.output_dir / "sales_analytics"
        updates["sales_cache_dir"] = args.output_dir / "cache" / "sales"
    if args.image_dir is not None:
        updates["image_dir"] = args.image_dir
    elif args.output_dir is not None:
        updates["image_dir"] = args.output_dir / "sku_images"
    if args.log_level is not None:
        updates["log_level"] = args.log_level
    elif getattr(args, "verbose", False):
        updates["log_level"] = "DEBUG"
    if getattr(args, "concurrency", None) is not None:
        updates["gemini_max_concurrency"] = args.concurrency
        updates["image_max_concurrency"] = args.concurrency
        updates["competitor_max_concurrency"] = args.concurrency
    if not updates:
        return settings
    return AppSettings.model_validate({**settings.model_dump(), **updates})


def _run_foundation_stage(
    validated_input: Path, settings: AppSettings, logger_name: str = "benzara"
) -> int:
    logger = logging.getLogger(logger_name)
    startup_summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "phase": "Unified Workflow Ready (M00-M09 Implemented; Default --stage all)",
        "input_file": str(validated_input),
        "input_size_bytes": validated_input.stat().st_size,
        "configuration": settings.safe_summary(),
        "implemented_modules": [
            "M00 (Configuration & Logging)",
            "M01 (Excel Ingestion)",
            "M02 (Data Validation & Cleaning)",
            "M03 (Product Content Generation Agent)",
            "M04 (Lifestyle Image Generation Agent)",
            "M05 (Competitor Research Agent)",
            "M06 (Sales Analytics Agent)",
            "M07 (Business Insights Agent)",
            "M08 (Unified LangGraph Orchestrator)",
            "M09 (Consolidated Final Report Exporter)",
            "Schemas (Pydantic v2 Contracts)",
            "CLI Stage Dispatcher (main.py)",
        ],
        "pending_modules": [],
    }

    logger.info("Initialized Benzara AI Agent foundation for input '%s'.", validated_input.name)
    logger.info(
        "Default stage is '--stage all'; run standalone stages via "
        "'--stage ingestion|content|images|competitors|sales|foundation'."
    )

    print("\n=== Benzara AI Commerce Intelligence Agent — Startup Summary ===")
    print(json.dumps(startup_summary, indent=2))
    print(
        "\nAll modules M00-M09 are implemented. Omit '--stage' (or pass '--stage all' / "
        "'--dry-run') to execute the full LangGraph pipeline."
    )
    return 0


def _run_ingestion_stage(
    validated_input: Path, settings: AppSettings, logger_name: str = "benzara"
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        with ExcelIngestionService(logger=logger) as ingestion_svc:
            raw_bundle = ingestion_svc.load_workbook(validated_input).get_ingestion_result()

        validation_svc = DataValidationService(logger=logger)
        validation_bundle = validation_svc.validate_and_clean(raw_bundle)
        exported = validation_svc.export_ingestion_outputs(validation_bundle, settings.output_dir)
    except IngestionError as exc:
        logger.error("Ingestion failed: %s", exc)
        print(f"Ingestion error: {exc}", file=sys.stderr)
        return 1

    res = validation_bundle.ingestion_result
    qr = res.quality_report
    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "Phase 1A — M01 Ingestion + M02 Validation",
        "input_file": str(validated_input),
        "duration_ms": res.duration_ms,
        "vendor_dataset": {
            "source_rows": res.vendor_dataset.source_row_count,
            "valid_rows": res.vendor_dataset.valid_count,
            "invalid_rows": res.vendor_dataset.invalid_count,
            "duplicate_skus": res.vendor_dataset.duplicate_skus,
            "unexpected_columns": res.vendor_dataset.unexpected_columns,
            "quality_score": qr.dataset_summaries[res.vendor_dataset.sheet_name].quality_score,
        },
        "sales_dataset": {
            "source_rows": res.sales_dataset.source_row_count,
            "valid_rows": res.sales_dataset.valid_row_count,
            "invalid_rows": res.sales_dataset.invalid_row_count,
            "exact_duplicate_rows": res.sales_dataset.exact_duplicate_rows,
            "status_counts": res.sales_dataset.status_counts,
            "carrier_counts": res.sales_dataset.carrier_counts,
            "unexpected_columns": res.sales_dataset.unexpected_columns,
            "quality_score": qr.dataset_summaries[res.sales_dataset.sheet_name].quality_score,
        },
        "cross_sheet_sku_overlap_count": res.cross_sheet_sku_overlap_count,
        "overall_quality_score": qr.dataset_quality_score,
        "quality_issue_counts": {
            "INFO": qr.info_count,
            "WARNING": qr.warning_count,
            "ERROR": qr.error_count,
            "CRITICAL": qr.critical_count,
        },
        "exported_files": exported,
    }

    print("\n=== Benzara AI Commerce Intelligence Agent — Ingestion Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


def _load_or_run_vendor_dataset(
    validated_input: Path,
    settings: AppSettings,
    logger: logging.Logger,
) -> VendorDataset:
    cleaned_vendor_path = settings.output_dir / "cleaned_vendor_data.json"
    if cleaned_vendor_path.exists():
        dataset = load_cleaned_vendor_dataset(cleaned_vendor_path)
        logger.info("Loaded cleaned vendor dataset from '%s'.", cleaned_vendor_path)
        return dataset

    logger.info(
        "No pre-existing '%s'; running M01+M02 ingestion from '%s'.",
        cleaned_vendor_path,
        validated_input.name,
    )
    with ExcelIngestionService(logger=logger) as ingestion_svc:
        raw_bundle = ingestion_svc.load_workbook(validated_input).get_ingestion_result()
    validation_svc = DataValidationService(logger=logger)
    validation_bundle = validation_svc.validate_and_clean(raw_bundle)
    validation_svc.export_ingestion_outputs(validation_bundle, settings.output_dir)
    return validation_bundle.ingestion_result.vendor_dataset


def _parse_sku_args(raw_skus: Sequence[str] | None) -> list[str] | None:
    if not raw_skus:
        return None
    parsed: list[str] = []
    for item in raw_skus:
        for piece in item.split(","):
            cleaned = piece.strip()
            if cleaned and cleaned not in parsed:
                parsed.append(cleaned)
    return parsed or None


def _run_content_stage(
    validated_input: Path,
    settings: AppSettings,
    *,
    force_regenerate: bool,
    concurrency: int | None,
    logger_name: str = "benzara",
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        settings.validate_live_execution(require_text_model=True, require_image_model=False)
        vendor_dataset = _load_or_run_vendor_dataset(validated_input, settings, logger)

        gemini_service = GeminiService(settings, logger=logger)
        gemini_service.verify_model_availability()
        agent = ProductContentAgent(settings=settings, llm_service=gemini_service, logger=logger)
        pipeline = ContentGenerationPipeline(settings=settings, agent=agent, logger=logger)
        run_bundle = pipeline.generate_all_products(
            vendor_dataset,
            force_regenerate=force_regenerate,
            max_concurrency=concurrency,
        )
        exported = pipeline.export_outputs(run_bundle, settings.output_dir)
    except (
        ConfigurationError,
        PermanentAPIError,
        TransientAPIError,
        IngestionError,
        FileNotFoundError,
    ) as exc:
        logger.error("Content stage aborted: %s", exc)
        print(f"Content stage error: {exc}", file=sys.stderr)
        return 2

    rep = run_bundle.report
    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "Phase 2 — M03 Product Content Generation",
        "model_used": rep.model_used,
        "total_skus_discovered": rep.total_skus_discovered,
        "succeeded_count": rep.succeeded_count,
        "needs_review_count": rep.needs_review_count,
        "failed_count": rep.failed_count,
        "cache_hits": rep.cache_hits,
        "cache_misses": rep.cache_misses,
        "total_api_attempts": rep.total_api_attempts,
        "total_api_retries": rep.total_api_retries,
        "total_tokens": rep.total_tokens,
        "estimated_cost_usd": str(rep.estimated_cost_usd) if rep.estimated_cost_usd else None,
        "duration_ms": rep.total_duration_ms,
        "exported_files": exported,
    }
    print("\n=== Benzara AI Commerce Intelligence Agent — Content Generation Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


def _run_images_stage(
    validated_input: Path,
    settings: AppSettings,
    *,
    sku_filter: list[str] | None,
    limit: int | None,
    force_regenerate: bool,
    dry_run: bool,
    concurrency: int | None,
    logger_name: str = "benzara",
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        if not settings.image_generation_enabled:
            raise ConfigurationError(
                "IMAGE_GENERATION_ENABLED is disabled; enable it before running --stage images."
            )
        if limit is not None and limit < 1:
            raise ConfigurationError(f"--limit must be >= 1, got: {limit}")

        need_text_model = settings.image_enable_vision_analysis or settings.image_enable_vision_qa
        if not dry_run:
            settings.validate_live_execution(
                require_text_model=need_text_model,
                require_image_model=True,
            )

        vendor_dataset = _load_or_run_vendor_dataset(validated_input, settings, logger)
        content_by_sku = load_optional_product_content(settings.output_dir / "product_content.json")

        text_service: GeminiService | None = None
        image_service: ImageGenerationServiceProtocol | None = None

        if not dry_run:
            if settings.has_api_key and settings.gemini_text_model:
                text_service = GeminiService(settings, logger=logger)
                if need_text_model:
                    text_service.verify_model_availability()
            image_service = create_image_generation_provider(settings, logger=logger)
            image_service.verify_model_availability()

        source_service = SourceImageService(settings, logger=logger)
        analysis_service = ImageAnalysisService(
            settings,
            text_service=text_service,
            logger=logger,
        )
        processing_service = ImageProcessingService(settings)
        quality_service = ImageQualityService(
            settings,
            text_service=text_service,
            logger=logger,
        )
        agent = LifestyleImageAgent(
            settings=settings,
            source_image_service=source_service,
            image_analysis_service=analysis_service,
            image_generation_service=image_service,
            image_processing_service=processing_service,
            image_quality_service=quality_service,
            text_service=text_service,
            logger=logger,
        )
        pipeline = ImageGenerationPipeline(settings=settings, agent=agent, logger=logger)
        bundle = pipeline.run(
            vendor_dataset,
            content_by_sku=content_by_sku,
            sku_filter=sku_filter,
            limit=limit,
            force_regenerate=force_regenerate,
            dry_run=dry_run,
            max_concurrency=concurrency,
        )
        exported = pipeline.export_reports(bundle, output_root=settings.image_output_root)
    except (
        ConfigurationError,
        PermanentAPIError,
        TransientAPIError,
        IngestionError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        logger.error("Image stage aborted: %s", exc)
        print(f"Image stage error: {exc}", file=sys.stderr)
        return 2

    rep = bundle.report
    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "Phase 5 — M04 Lifestyle Image Generation & QA",
        "dry_run": rep.dry_run,
        "image_model_used": rep.image_model_used,
        "analysis_model_used": rep.analysis_model_used,
        "vendor_products_discovered": rep.vendor_products_discovered,
        "eligible_products": rep.eligible_products,
        "valid_source_images": rep.valid_source_images,
        "source_image_failures": rep.source_image_failures,
        "products_processed": rep.products_processed,
        "products_skipped": rep.products_skipped,
        "products_failed": rep.products_failed,
        "variants_generated": rep.variants_generated,
        "approved_count": rep.approved_count,
        "needs_review_count": rep.needs_review_count,
        "rejected_count": rep.rejected_count,
        "failed_count": rep.failed_count,
        "cache_hits": rep.cache_hits,
        "cache_misses": rep.cache_misses,
        "total_retries": rep.total_retries,
        "avg_generation_time_ms": rep.avg_generation_time_ms,
        "total_duration_ms": rep.total_duration_ms,
        "usage_summary": rep.usage_summary,
        "total_estimated_neurons": (
            str(rep.total_estimated_neurons) if rep.total_estimated_neurons is not None else None
        ),
        "estimated_cost_usd": str(rep.estimated_cost_usd) if rep.estimated_cost_usd else None,
        "exported_files": {k: str(v) for k, v in exported.items()},
    }
    print("\n=== Benzara AI Commerce Intelligence Agent — Lifestyle Image Generation Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


def _run_competitors_stage(
    validated_input: Path,
    settings: AppSettings,
    *,
    sku_filter: list[str] | None,
    limit: int | None,
    max_candidates: int | None,
    force_refresh: bool,
    dry_run: bool,
    concurrency: int | None,
    logger_name: str = "benzara",
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        if not settings.competitor_research_enabled:
            raise ConfigurationError(
                "COMPETITOR_RESEARCH_ENABLED is disabled; enable it before --stage competitors."
            )
        if limit is not None and limit < 1:
            raise ConfigurationError(f"--limit must be >= 1, got: {limit}")
        if max_candidates is not None and max_candidates < 1:
            raise ConfigurationError(f"--max-candidates must be >= 1, got: {max_candidates}")

        if not dry_run:
            settings.validate_live_execution(require_text_model=True, require_image_model=False)

        vendor_dataset = _load_or_run_vendor_dataset(validated_input, settings, logger)
        content_by_sku = load_optional_product_content(settings.output_dir / "product_content.json")

        gemini_service: GeminiService | None = None
        discovery_provider: GeminiGoogleSearchDiscoveryProvider | None = None

        if not dry_run:
            gemini_service = GeminiService(settings, logger=logger)
            gemini_service.verify_model_availability()
            discovery_provider = GeminiGoogleSearchDiscoveryProvider(
                settings=settings,
                search_service=gemini_service,
                structured_service=gemini_service,
                logger=logger,
            )

        search_svc = CompetitorSearchService(
            settings,
            text_service=gemini_service,
            discovery_provider=discovery_provider,
            logger=logger,
        )
        source_svc = CompetitorSourceService(settings, logger=logger)
        verify_svc = CompetitorVerificationService(settings, logger=logger)
        match_svc = CompetitorProductMatchingService(
            settings, text_service=gemini_service, logger=logger
        )
        price_svc = CompetitorPriceService(settings, logger=logger)
        fx_svc = CurrencyConversionService(settings, logger=logger)
        analysis_svc = CompetitorAnalysisService(
            settings,
            currency_service=fx_svc,
            text_service=gemini_service,
            logger=logger,
        )
        agent = CompetitorResearchAgent(
            settings=settings,
            search_service=search_svc,
            source_service=source_svc,
            verification_service=verify_svc,
            matching_service=match_svc,
            price_service=price_svc,
            analysis_service=analysis_svc,
            logger=logger,
        )
        pipeline = CompetitorResearchPipeline(settings=settings, agent=agent, logger=logger)
        bundle = pipeline.run(
            vendor_dataset,
            content_by_sku=content_by_sku,
            sku_filter=sku_filter,
            limit=limit,
            max_candidates=max_candidates,
            force_refresh=force_refresh,
            dry_run=dry_run,
            max_concurrency=concurrency,
        )
        exported = pipeline.export_reports(bundle, output_root=settings.competitor_output_root)
    except (
        ConfigurationError,
        PermanentAPIError,
        TransientAPIError,
        IngestionError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        logger.error("Competitor stage aborted: %s", exc)
        print(f"Competitor stage error: {exc}", file=sys.stderr)
        return 2

    rep = bundle.summary
    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "Phase 6 — M05 Competitor Research & Price Intelligence",
        "dry_run": rep.dry_run,
        "discovery_provider": rep.discovery_provider,
        "skus_discovered": rep.skus_discovered,
        "eligible_skus": rep.eligible_skus,
        "skus_succeeded": rep.skus_succeeded,
        "skus_partial": rep.skus_partial,
        "skus_skipped": rep.skus_skipped,
        "skus_failed": rep.skus_failed,
        "total_queries_generated": rep.total_queries_generated,
        "total_unique_candidates": rep.total_unique_candidates,
        "total_verified_products": rep.total_verified_products,
        "total_direct_comparables": rep.total_direct_comparables,
        "total_close_comparables": rep.total_close_comparables,
        "total_verified_prices": rep.total_verified_prices,
        "total_unavailable_or_ambiguous_prices": rep.total_unavailable_or_ambiguous_prices,
        "total_stale_prices": rep.total_stale_prices,
        "cache_hits": rep.cache_hits,
        "cache_misses": rep.cache_misses,
        "total_retries": rep.total_retries,
        "total_duration_ms": rep.total_duration_ms,
        "usage_summary": rep.usage_summary,
        "estimated_cost_usd": str(rep.estimated_cost_usd) if rep.estimated_cost_usd else None,
        "exported_files": {k: str(v) for k, v in exported.items()},
    }
    print("\n=== Benzara AI Commerce Intelligence Agent — Competitor Research Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


def _parse_iso_date_arg(raw_val: str | None, flag_name: str) -> date | None:
    if raw_val is None:
        return None
    try:
        return date.fromisoformat(raw_val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid {flag_name} '{raw_val}'; expected YYYY-MM-DD.") from exc


def _run_sales_stage(
    validated_input: Path,
    settings: AppSettings,
    *,
    start_date_str: str | None,
    end_date_str: str | None,
    sku_filter: list[str] | None,
    top_n: int | None,
    force_recompute: bool,
    dry_run: bool,
    logger_name: str = "benzara",
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        if not settings.sales_analytics_enabled:
            raise ConfigurationError(
                "SALES_ANALYTICS_ENABLED is disabled; enable it before running --stage sales."
            )
        if top_n is not None and top_n < 1:
            raise ConfigurationError(f"--top-n must be >= 1, got: {top_n}")
        parsed_start = _parse_iso_date_arg(start_date_str, "--start-date")
        parsed_end = _parse_iso_date_arg(end_date_str, "--end-date")
        if parsed_start and parsed_end and parsed_end < parsed_start:
            raise ValueError(
                f"--end-date ({parsed_end}) cannot precede --start-date ({parsed_start})."
            )

        text_service: GeminiService | None = None
        if not dry_run and settings.sales_enable_llm_insights and settings.has_api_key:
            try:
                if settings.effective_insights_model:
                    insight_settings = AppSettings.model_validate(
                        {
                            **settings.model_dump(),
                            "gemini_text_model": settings.effective_insights_model,
                        }
                    )
                else:
                    insight_settings = settings
                candidate_svc = GeminiService(insight_settings, logger=logger)
                candidate_svc.verify_model_availability()
                text_service = candidate_svc
            except (ConfigurationError, PermanentAPIError, TransientAPIError) as exc:
                logger.warning(
                    "Gemini insights unavailable (%s); continuing with deterministic "
                    "sales analytics & fallback insights.",
                    exc,
                )
                text_service = None

        agg_svc = SalesAggregationService()
        agent = SalesAnalyticsAgent(
            settings=settings,
            quality_service=SalesQualityService(settings, logger=logger),
            aggregation_service=agg_svc,
            metrics_service=SalesMetricsService(settings, agg_svc),
            ranking_service=SalesRankingService(settings),
            trend_service=SalesTrendService(settings),
            anomaly_service=SalesAnomalyService(settings),
            chart_service=SalesChartService(settings, logger=logger),
            insight_service=BusinessInsightService(
                settings, text_service=text_service, logger=logger
            ),
            logger=logger,
        )
        pipeline = SalesAnalyticsPipeline(settings=settings, agent=agent, logger=logger)
        bundle = pipeline.run(
            input_workbook=validated_input,
            parquet_path=settings.output_dir / "cleaned_sales_data.parquet",
            data_profile_path=settings.output_dir / "data_profile.json",
            start_date=parsed_start,
            end_date=parsed_end,
            sku_filter=sku_filter,
            top_n=top_n,
            force_recompute=force_recompute,
            dry_run=dry_run,
            output_root=settings.sales_output_root,
        )
    except (
        ConfigurationError,
        IngestionError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        logger.error("Sales analytics stage aborted: %s", exc)
        print(f"Sales analytics error: {exc}", file=sys.stderr)
        return 2

    pr = bundle.pipeline_report
    rep = bundle.execution.analytics_report
    if dry_run:
        dry_summary = {
            "application": "Benzara AI Commerce Intelligence Agent",
            "stage": "Phase 7 — M06/M07 Sales Analytics (DRY RUN)",
            "dry_run": True,
            "input_file": pr.input_file,
            "input_file_hash_sha256": pr.input_file_hash_sha256,
            "is_filtered": pr.is_filtered,
            "filter_summary": pr.filter_summary,
            "data_profile": rep.data_profile.model_dump(mode="json"),
            "planned_analytics": [
                "overall_sales_metrics",
                "order_and_customer_reference_analytics",
                "sku_analytics_rankings_and_segmentation",
                "daily_weekly_monthly_trends_with_completeness_guards",
                "vendor_supplier_and_fulfillment_route_analytics",
                "shipping_carrier_analytics",
                "statistical_iqr_mad_and_quality_anomalies",
                "matplotlib_visual_charts",
                "grounded_business_insights",
            ],
            "gemini_calls_executed": 0,
            "reports_written": 0,
            "duration_ms": pr.duration_ms,
        }
        print("\n=== Benzara AI Commerce Intelligence Agent — Sales Analytics Dry Run ===")
        print(json.dumps(dry_summary, indent=2))
        return 0

    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "Phase 7 — M06/M07 Sales Analytics & Business Intelligence",
        "run_id": pr.run_id,
        "dry_run": pr.dry_run,
        "cache_hit": pr.cache_hit,
        "is_filtered": pr.is_filtered,
        "filter_summary": pr.filter_summary,
        "observation_period": rep.overall_metrics.observation_period,
        "currency_code": pr.currency_code,
        "source_rows": pr.source_rows,
        "valid_rows": pr.valid_rows,
        "eligible_rows": pr.eligible_rows,
        "excluded_rows": pr.excluded_rows,
        "duplicate_candidates": pr.duplicate_candidates,
        "total_completed_orders": pr.total_completed_orders,
        "total_units_sold": str(pr.total_units_sold),
        "gross_sales_amount": str(pr.gross_sales_amount),
        "unique_skus_sold": pr.unique_skus_sold,
        "anomalies_detected": pr.anomalies_detected,
        "insights_generated": pr.insights_generated,
        "insight_source": pr.insight_source,
        "charts_generated": pr.charts_generated,
        "duration_ms": pr.duration_ms,
        "usage_summary": pr.usage_summary,
        "estimated_cost_usd": str(pr.estimated_cost_usd) if pr.estimated_cost_usd else None,
        "chart_paths": rep.chart_paths,
        "exported_files": pr.exported_files,
    }
    print("\n=== Benzara AI Commerce Intelligence Agent — Sales Analytics Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


def _run_all_stage(
    validated_input: Path,
    settings: AppSettings,
    *,
    sku_filter: list[str] | None,
    limit: int | None,
    max_candidates: int | None,
    force_regenerate: bool,
    force_refresh: bool,
    force_recompute: bool,
    dry_run: bool,
    resume: bool,
    concurrency: int | None,
    logger_name: str = "benzara",
) -> int:
    logger = logging.getLogger(logger_name)
    try:
        if limit is not None and limit < 1:
            raise ConfigurationError(f"--limit must be >= 1, got: {limit}")
        if max_candidates is not None and max_candidates < 1:
            raise ConfigurationError(f"--max-candidates must be >= 1, got: {max_candidates}")

        execution = run_commerce_pipeline(
            input_path=validated_input,
            settings=settings,
            logger=logger,
            dry_run=dry_run,
            limit=limit,
            sku_filter=sku_filter,
            max_candidates=max_candidates,
            concurrency=concurrency,
            force_regenerate=force_regenerate,
            force_refresh=force_refresh,
            force_recompute=force_recompute,
            resume=resume,
        )
    except (ConfigurationError, ValueError, OSError) as exc:
        logger.error("Unified pipeline aborted: %s", exc)
        print(f"Pipeline configuration error: {exc}", file=sys.stderr)
        return 2

    rep = execution.execution_report
    st_state = execution.final_state
    summary = {
        "application": "Benzara AI Commerce Intelligence Agent",
        "stage": "M08+M09 — Unified LangGraph End-to-End Pipeline",
        "run_id": rep.run_id,
        "execution_mode": "dry_run" if dry_run else "live",
        "resumed_from_checkpoint": bool(st_state.get("resumed_from_checkpoint", False)),
        "overall_status": rep.overall_status.value.upper(),
        "vendor_branch_status": (
            st_state["vendor_branch_status"].value.upper()
            if st_state.get("vendor_branch_status") is not None
            else "SKIPPED"
        ),
        "sales_branch_status": (
            st_state["sales_branch_status"].value.upper()
            if st_state.get("sales_branch_status") is not None
            else "SKIPPED"
        ),
        "totals": rep.totals,
        "stage_summaries": [
            {
                "stage_name": s.stage_name,
                "branch": s.branch,
                "status": s.status.value.upper(),
                "duration_ms": s.duration_ms,
                "succeeded_count": s.succeeded_count,
                "failed_count": s.failed_count,
                "skipped_count": s.skipped_count,
                "provenance": s.provenance,
            }
            for s in rep.stage_summaries
        ],
        "verified_artifact_count": len(execution.artifact_manifest),
        "final_report_files": execution.final_report_paths,
        "warnings": rep.warnings[:10],
    }

    print("\n=== Benzara AI Commerce Intelligence Agent — Unified Pipeline Summary ===")
    print(json.dumps(summary, indent=2))

    if rep.overall_status == OverallPipelineStatus.FAILED:
        logger.error("Unified workflow finished with overall_status=FAILED.")
        return 1
    if rep.overall_status == OverallPipelineStatus.PARTIAL_SUCCESS:
        logger.warning(
            "Unified workflow finished with overall_status=PARTIAL_SUCCESS; inspect "
            "final_report/final_pipeline_report.md for stage/SKU failures."
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI command for the selected pipeline stage."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        validated_input = validate_input_path(args.input)
        settings = apply_cli_overrides(load_settings(), args)
        if args.validate_live_config:
            settings.validate_live_execution()
        settings.ensure_directories()
    except (FileNotFoundError, ValueError, ConfigurationError, OSError) as exc:
        print(f"Startup validation error: {exc}", file=sys.stderr)
        return 2

    secret_values = [
        secret
        for secret in (
            settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None,
            settings.cloudflare_api_token.get_secret_value()
            if settings.cloudflare_api_token
            else None,
        )
        if secret
    ]
    logger = setup_logger(
        log_level=settings.log_level.value,
        log_dir=settings.output_dir,
        secrets_to_redact=secret_values,
    )

    try:
        if args.stage == "all":
            return _run_all_stage(
                validated_input,
                settings,
                sku_filter=_parse_sku_args(args.sku),
                limit=args.limit,
                max_candidates=args.max_candidates,
                force_regenerate=args.force_regenerate,
                force_refresh=(args.force_refresh or args.force_regenerate),
                force_recompute=(
                    args.force_recompute or args.force_regenerate or args.force_refresh
                ),
                dry_run=args.dry_run,
                resume=args.resume,
                concurrency=args.concurrency,
            )
        if args.stage == "ingestion":
            return _run_ingestion_stage(validated_input, settings)
        if args.stage == "content":
            return _run_content_stage(
                validated_input,
                settings,
                force_regenerate=args.force_regenerate,
                concurrency=args.concurrency,
            )
        if args.stage == "images":
            return _run_images_stage(
                validated_input,
                settings,
                sku_filter=_parse_sku_args(args.sku),
                limit=args.limit,
                force_regenerate=args.force_regenerate,
                dry_run=args.dry_run,
                concurrency=args.concurrency,
            )
        if args.stage == "competitors":
            return _run_competitors_stage(
                validated_input,
                settings,
                sku_filter=_parse_sku_args(args.sku),
                limit=args.limit,
                max_candidates=args.max_candidates,
                force_refresh=(args.force_refresh or args.force_regenerate),
                dry_run=args.dry_run,
                concurrency=args.concurrency,
            )
        if args.stage == "sales":
            return _run_sales_stage(
                validated_input,
                settings,
                start_date_str=args.start_date,
                end_date_str=args.end_date,
                sku_filter=_parse_sku_args(args.sku),
                top_n=args.top_n,
                force_recompute=(
                    args.force_recompute or args.force_regenerate or args.force_refresh
                ),
                dry_run=args.dry_run,
            )
        return _run_foundation_stage(validated_input, settings)
    finally:
        close_logger_handlers(logger)


if __name__ == "__main__":
    raise SystemExit(main())
