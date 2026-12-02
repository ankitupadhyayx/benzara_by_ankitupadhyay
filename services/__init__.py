"""External service adapters (Gemini SDK, validation, quality scoring, image & competitor I/O)."""

from services.business_insight_service import BusinessInsightService, InsightGenerationOutcome
from services.competitor_analysis_service import CompetitorAnalysisService
from services.competitor_price_service import CompetitorPriceService
from services.competitor_product_matching_service import CompetitorProductMatchingService
from services.competitor_search_service import (
    CompetitorSearchService,
    DiscoveryBatchResult,
    GeminiGoogleSearchDiscoveryProvider,
    RawDiscoveryHit,
    SearchDiscoveryProviderProtocol,
    classify_retailer_from_domain,
    extract_retailer_sku_from_url,
    load_optional_image_metadata,
)
from services.competitor_source_service import CompetitorSourceService, FetchedPageOutcome
from services.competitor_verification_service import (
    CompetitorVerificationService,
    VerifiedPageBundle,
    sanitize_untrusted_text,
)
from services.content_cache_service import ContentCacheService
from services.content_quality_service import QUALITY_SCORING_FORMULA, ContentQualityService
from services.content_validation_service import ContentValidationService
from services.currency_conversion_service import (
    CurrencyConversionService,
    ExchangeRateProviderProtocol,
    FrankfurterFXProvider,
    InjectedFXRateProvider,
)
from services.gemini_image_service import GeminiImageService
from services.gemini_service import (
    GeminiGenerationResult,
    GeminiSearchResult,
    GeminiService,
    SearchGroundedServiceProtocol,
    SearchGroundingChunk,
    TextGenerationServiceProtocol,
    classify_gemini_exception,
)
from services.image_analysis_service import (
    ImageAnalysisExecution,
    ImageAnalysisService,
)
from services.image_composition_service import ImageCompositionService
from services.image_generator import (
    CloudflareImageGenerator,
    build_vendor_lifestyle_prompt,
    create_image_generation_provider,
)
from services.image_processing_service import ImageProcessingService
from services.image_provider import (
    CloudflareWorkersAIImageProvider,
    ImageGenerationPayload,
    ImageGenerationServiceProtocol,
    QuotaBudgetExceededError,
    RunGenerationBudgetTracker,
    classify_cloudflare_http_response,
)
from services.image_quality_service import (
    IMAGE_QUALITY_SCORING_FORMULA,
    ImageQAExecution,
    ImageQualityService,
)
from services.report_exporter import (
    ConsolidatedExportResult,
    ConsolidatedReportExporter,
)
from services.sales_aggregation_service import SalesAggregationService
from services.sales_anomaly_service import SalesAnomalyService
from services.sales_chart_service import SalesChartService
from services.sales_metrics_service import SalesMetricsService
from services.sales_quality_service import PreparedSalesDataset, SalesQualityService
from services.sales_ranking_service import SalesRankingService
from services.sales_trend_service import SalesTrendService
from services.source_image_service import (
    OversizedDownloadError,
    SourceImageService,
    UnsafeURLError,
    compute_dhash,
    safe_resolve_child,
    sanitize_sku_for_path,
)

__all__ = [
    "BusinessInsightService",
    "CloudflareImageGenerator",
    "CloudflareWorkersAIImageProvider",
    "CompetitorAnalysisService",
    "CompetitorPriceService",
    "CompetitorProductMatchingService",
    "CompetitorSearchService",
    "CompetitorSourceService",
    "CompetitorVerificationService",
    "ConsolidatedExportResult",
    "ConsolidatedReportExporter",
    "ContentCacheService",
    "ContentQualityService",
    "ContentValidationService",
    "CurrencyConversionService",
    "DiscoveryBatchResult",
    "ExchangeRateProviderProtocol",
    "FetchedPageOutcome",
    "FrankfurterFXProvider",
    "GeminiGenerationResult",
    "GeminiGoogleSearchDiscoveryProvider",
    "GeminiImageService",
    "GeminiSearchResult",
    "GeminiService",
    "IMAGE_QUALITY_SCORING_FORMULA",
    "ImageAnalysisExecution",
    "ImageAnalysisService",
    "ImageCompositionService",
    "ImageGenerationPayload",
    "ImageGenerationServiceProtocol",
    "ImageProcessingService",
    "ImageQAExecution",
    "ImageQualityService",
    "InjectedFXRateProvider",
    "OversizedDownloadError",
    "PreparedSalesDataset",
    "QUALITY_SCORING_FORMULA",
    "QuotaBudgetExceededError",
    "RawDiscoveryHit",
    "RunGenerationBudgetTracker",
    "SalesAggregationService",
    "SalesAnomalyService",
    "SalesChartService",
    "SalesMetricsService",
    "SalesQualityService",
    "SalesRankingService",
    "SalesTrendService",
    "InsightGenerationOutcome",
    "SearchDiscoveryProviderProtocol",
    "SearchGroundedServiceProtocol",
    "SearchGroundingChunk",
    "SourceImageService",
    "TextGenerationServiceProtocol",
    "UnsafeURLError",
    "VerifiedPageBundle",
    "build_vendor_lifestyle_prompt",
    "classify_cloudflare_http_response",
    "classify_gemini_exception",
    "classify_retailer_from_domain",
    "compute_dhash",
    "create_image_generation_provider",
    "extract_retailer_sku_from_url",
    "load_optional_image_metadata",
    "safe_resolve_child",
    "sanitize_sku_for_path",
    "sanitize_untrusted_text",
]
