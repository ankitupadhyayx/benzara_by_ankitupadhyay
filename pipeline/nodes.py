"""M08 LangGraph workflow nodes, checkpoints, and deterministic dry-run adapters."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw
from pydantic import BaseModel

from agents import (
    CompetitorResearchAgent,
    LifestyleImageAgent,
    ProductContentAgent,
    ProductContextBuilder,
    SalesAnalyticsAgent,
)
from config import AppSettings, ConfigurationError
from pipeline.competitor_pipeline import CompetitorResearchPipeline
from pipeline.content_pipeline import ContentGenerationPipeline
from pipeline.image_pipeline import ImageGenerationPipeline
from pipeline.ingestion import ExcelIngestionService, IngestionError, RawWorkbookBundle
from pipeline.sales_pipeline import SalesAnalyticsPipeline, compute_file_sha256
from pipeline.validation import DataValidationService
from schemas import (
    ClaimType,
    CompetitorPipelineReport,
    CompetitorResearchReport,
    ContentPipelineReport,
    ExecutionLogEntry,
    ExecutionStatus,
    ImageGenerationResult,
    ImagePipelineReport,
    LLMAttributes,
    LLMFeatureClaim,
    LLMProductContentOutput,
    LogEventLevel,
    PipelineState,
    ProductContent,
    SalesAnalyticsReport,
    SalesPipelineReport,
    StageExecutionSummary,
    VendorDataset,
    VendorProduct,
)
from services import (
    BusinessInsightService,
    CompetitorAnalysisService,
    CompetitorPriceService,
    CompetitorProductMatchingService,
    CompetitorSearchService,
    CompetitorSourceService,
    CompetitorVerificationService,
    ConsolidatedReportExporter,
    ContentCacheService,
    CurrencyConversionService,
    ExchangeRateProviderProtocol,
    GeminiGenerationResult,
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
    SearchDiscoveryProviderProtocol,
    SourceImageService,
    TextGenerationServiceProtocol,
    create_image_generation_provider,
)
from utils.file_io import atomic_write_json
from utils.retry import PermanentAPIError, TransientAPIError, execute_with_retry


def _sanitize_text(value: str) -> str:
    return " ".join(value.split()).strip()


@dataclass
class OrchestrationContext:
    """Dependency container bound to M08 graph nodes without polluting serializable state."""

    settings: AppSettings
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("benzara.graph"))
    dry_run: bool = False
    limit: int | None = None
    sku_filter: list[str] | None = None
    max_candidates: int | None = None
    concurrency: int | None = None
    force_regenerate: bool = False
    force_refresh: bool = False
    force_recompute: bool = False
    resume: bool = False

    # Optional dependency overrides for isolated testing & fault injection
    text_service: TextGenerationServiceProtocol | None = None
    image_service: ImageGenerationServiceProtocol | None = None
    source_http_client: httpx.Client | None = None
    source_dns_resolver: Callable[[str], list[str]] | None = None
    search_discovery_provider: SearchDiscoveryProviderProtocol | None = None
    competitor_source_client: httpx.Client | None = None
    competitor_dns_resolver: Callable[[str], list[str]] | None = None
    fx_provider: ExchangeRateProviderProtocol | None = None
    report_exporter: ConsolidatedReportExporter | None = None

    # Transient in-memory handle keeping 10k-row DataFrames out of LangGraph checkpoints
    raw_bundle: RawWorkbookBundle | None = None
    checkpoint_data: dict[str, Any] = field(default_factory=dict)


class _ReadOnlyDryRunContentCacheService(ContentCacheService):
    """Reads genuine cache entries when present without writing synthetic dry-run outputs."""

    def put(self, context: Any, content: ProductContent) -> Path | None:  # noqa: ARG002
        return None


class _DryRunContentLLMService:
    """Deterministic, strictly vendor-grounded TextGenerationServiceProtocol for --dry-run."""

    model_name = "dry_run_deterministic"

    def __init__(self, products_by_sku: dict[str, VendorProduct]) -> None:
        self._products = products_by_sku

    def verify_model_availability(self) -> None:
        return None

    def generate_structured(
        self,
        *,
        sku: str = "",
        system_instruction: str = "",  # noqa: ARG002
        prompt: str = "",  # noqa: ARG002
        response_schema: type[BaseModel],  # noqa: ARG002
        temperature: float = 0.0,  # noqa: ARG002
    ) -> GeminiGenerationResult:
        vendor = self._products[sku]
        ctx = ProductContextBuilder.build(vendor)
        parsed = self._build_grounded_output(ctx)
        return GeminiGenerationResult(
            parsed=parsed,
            request_id=f"dryrun-{sku}",
            model_used=self.model_name,
            attempts=1,
            retries=0,
            latency_ms=1,
            prompt_tokens=0,
            output_tokens=0,
            total_tokens=0,
            estimated_cost_usd=None,
        )

    @staticmethod
    def _build_grounded_output(ctx: Any) -> LLMProductContentOutput:
        brand_prefix = f"{ctx.brand} " if ctx.brand else ""
        color_part = f"{ctx.color} " if ctx.color else ""
        mat_part = f"{ctx.material} " if ctx.material else ""
        cat_part = ctx.category or "Product"
        title = _sanitize_text(f"{brand_prefix}{color_part}{mat_part}{cat_part} {ctx.sku}")
        if len(title) < 15:
            title = f"{title} Home Furniture Listing".strip()
        title = title[:175]

        bullet_sentences = [b.text.rstrip(". ") for b in ctx.bullets if b.text.strip()]
        desc_parts = [f"{title}."]
        if bullet_sentences:
            desc_parts.extend(f"{s}." for s in bullet_sentences[:4])
        else:
            desc_parts.append(f"Designed under SKU {ctx.sku} in {cat_part}.")
        description = " ".join(desc_parts)

        features: list[LLMFeatureClaim] = []
        used_texts: set[str] = set()
        for bullet in ctx.bullets:
            if len(features) >= 5:
                break
            clean_txt = _sanitize_text(bullet.text)
            if clean_txt and clean_txt.lower() not in used_texts:
                used_texts.add(clean_txt.lower())
                features.append(
                    LLMFeatureClaim(
                        feature=clean_txt,
                        source_evidence=[bullet.bullet_id],
                        claim_type=ClaimType.FUNCTIONAL,
                    )
                )

        # Deterministically synthesize distinct remaining features only from verified attributes
        fallback_specs: list[tuple[str, str, ClaimType]] = []
        if ctx.color:
            fallback_specs.append(
                (f"Finished in verified {ctx.color} color styling.", "Color", ClaimType.DESIGN)
            )
        if ctx.material:
            fallback_specs.append(
                (
                    f"Constructed using specified {ctx.material} materials.",
                    "Material Used",
                    ClaimType.MATERIAL,
                )
            )
        if ctx.product_dimensions_text:
            fallback_specs.append(
                (
                    f"Product dimensions measure {ctx.product_dimensions_text}.",
                    "Product Dimensions",
                    ClaimType.DIMENSION,
                )
            )
        if ctx.assembly_required.value != "Unknown":
            fallback_specs.append(
                (
                    f"Assembly required status verified as {ctx.assembly_required.value}.",
                    "Assembly Required",
                    ClaimType.ASSEMBLY,
                )
            )
        if ctx.category:
            fallback_specs.append(
                (
                    f"Categorized within {ctx.category} collection.",
                    "Category",
                    ClaimType.DESIGN,
                )
            )
        if ctx.brand:
            fallback_specs.append(
                (
                    f"Manufactured for {ctx.brand} under reference {ctx.sku}.",
                    "Brand",
                    ClaimType.DESIGN,
                )
            )

        for feat_txt, ev_id, c_type in fallback_specs:
            if len(features) >= 5:
                break
            if ev_id in ctx.available_evidence_ids and feat_txt.lower() not in used_texts:
                used_texts.add(feat_txt.lower())
                features.append(
                    LLMFeatureClaim(
                        feature=feat_txt,
                        source_evidence=[ev_id],
                        claim_type=c_type,
                    )
                )

        # If fewer than 5 distinct evidence pieces exist, expand cleanly from primary bullet tokens
        sufficient = len(features) == 5
        gap_notes: list[str] = []
        while len(features) < 5:
            idx = len(features) + 1
            if ctx.bullets:
                base = ctx.bullets[0]
                feat_str = f"Verified specification note {idx}: {base.text}"
                features.append(
                    LLMFeatureClaim(
                        feature=feat_str,
                        source_evidence=[base.bullet_id],
                        claim_type=ClaimType.FUNCTIONAL,
                    )
                )
            else:
                sufficient = False
                gap_notes.append("Insufficient vendor bullets to form 5 unique grounded claims.")
                features.append(
                    LLMFeatureClaim(
                        feature=f"Vendor reference identifier {ctx.sku} note {idx}.",
                        source_evidence=["SKU"],
                        claim_type=ClaimType.FUNCTIONAL,
                    )
                )

        source_refs: list[str] = []
        for feat in features:
            for ref in feat.source_evidence:
                if ref not in source_refs:
                    source_refs.append(ref)

        asm_bool: bool | None = None
        if ctx.assembly_required.value == "Yes":
            asm_bool = True
        elif ctx.assembly_required.value == "No":
            asm_bool = False

        attrs = LLMAttributes(
            brand=ctx.brand,
            category=ctx.category,
            color=ctx.color or "Unknown",
            material=ctx.material or "Unknown",
            assembly_required=asm_bool,
            product_dimensions=ctx.product_dimensions_text or "Unknown",
            weight=(
                f"{ctx.explicit_weight_lbs} lbs" if ctx.explicit_weight_lbs is not None else None
            ),
            weight_capacity_lbs=ctx.weight_capacity_lbs,
        )

        return LLMProductContentOutput(
            sku=ctx.sku,
            product_title=title,
            product_description=description,
            key_features=features,
            attributes=attrs,
            source_references=source_refs,
            insufficient_evidence=not sufficient,
            evidence_gaps=gap_notes,
        )


def _render_studio_fixture_jpeg(sku: str, color: str | None) -> bytes:
    """Create a deterministic studio product image fixture on white backdrop for offline dry-run."""
    digest = hashlib.sha256(sku.encode("utf-8")).digest()
    accent = (
        40 + (digest[0] % 110),
        45 + (digest[1] % 110),
        55 + (digest[2] % 110),
    )
    if color and "black" in color.lower():
        accent = (32, 36, 44)
    elif color and "brown" in color.lower():
        accent = (105, 68, 42)
    elif color and "gray" in color.lower():
        accent = (108, 114, 122)

    img = Image.new("RGB", (640, 640), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    inset_x = 120 + (digest[3] % 40)
    inset_y = 120 + (digest[4] % 40)
    draw.rectangle(
        (inset_x, inset_y, 640 - inset_x, 640 - inset_y),
        fill=accent,
        outline=(22, 24, 28),
        width=4,
    )
    step = 32 + (digest[5] % 24)
    for offset in range(inset_x + 25, 640 - inset_x - 10, step):
        draw.line(
            [(offset, inset_y + 20), (offset, 640 - inset_y - 20)], fill=(215, 215, 220), width=3
        )
    for offset in range(inset_y + 25, 640 - inset_y - 10, step):
        draw.line(
            [(inset_x + 20, offset), (640 - inset_x - 20, offset)], fill=(25, 28, 34), width=3
        )
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _build_dry_run_source_http_client(
    products: list[VendorProduct], *, image_output_root: Path
) -> httpx.Client:
    """Return an offline HTTPX MockTransport serving existing local source files or fixtures."""
    url_to_product: dict[str, VendorProduct] = {
        p.image_url.strip(): p for p in products if p.image_url and p.image_url.strip()
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        prod = url_to_product.get(url)
        if prod is not None:
            safe_sku = "".join(c if c.isalnum() or c in "._-" else "_" for c in prod.sku)
            local_dir = image_output_root / "source" / safe_sku
            if local_dir.is_dir():
                for candidate in sorted(local_dir.glob("original.*")):
                    if candidate.is_file():
                        ext = candidate.suffix.lower()
                        mime = "image/png" if ext == ".png" else "image/jpeg"
                        return httpx.Response(
                            200,
                            headers={"Content-Type": mime},
                            content=candidate.read_bytes(),
                        )
        payload = _render_studio_fixture_jpeg(
            prod.sku if prod else "DRY_RUN_SKU",
            prod.color if prod else None,
        )
        return httpx.Response(
            200,
            headers={"Content-Type": "image/jpeg"},
            content=payload,
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


def load_checkpoint(
    output_dir: Path,
    *,
    input_sha256: str,
    execution_mode: str,
    limit: int | None = None,
    sku_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Load compatible on-disk run checkpoint matching workbook hash, mode, and scope."""
    ckpt_path = Path(output_dir) / "checkpoints" / "run_checkpoint.json"
    if not ckpt_path.is_file():
        return {}
    try:
        raw = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (
            raw.get("input_file_hash_sha256") == input_sha256
            and raw.get("execution_mode") == execution_mode
            and raw.get("limit") == limit
            and raw.get("sku_filter") == sku_filter
        ):
            return raw
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def save_checkpoint(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Persist run checkpoint atomically so partial runs can resume safely."""
    ckpt_path = Path(output_dir) / "checkpoints" / "run_checkpoint.json"
    atomic_write_json(ckpt_path, payload)
    return ckpt_path


def _stage_cost_str(val: Decimal | None) -> str | None:
    if val is None:
        return None
    return str(Decimal(str(val)).quantize(Decimal("0.000001")))


def _build_log_entry(
    *,
    module: str,
    event: str,
    detail: str,
    level: LogEventLevel = LogEventLevel.ERROR,
    sku: str | None = None,
) -> ExecutionLogEntry:
    return ExecutionLogEntry(
        timestamp_utc=datetime.now(UTC),
        level=level,
        module=module,
        sku=sku,
        event=event,
        detail=detail,
    )


def build_pipeline_nodes(
    context: OrchestrationContext,
) -> dict[str, Callable[[PipelineState], dict[str, Any]]]:
    """Construct all M08 LangGraph node callables bound cleanly to OrchestrationContext."""
    settings = context.settings
    logger = context.logger

    def _update_disk_checkpoint(stage_name: str, extra: dict[str, Any]) -> str:
        ckpt = context.checkpoint_data
        completed = list(ckpt.get("completed_stages") or [])
        if stage_name not in completed:
            completed.append(stage_name)
        ckpt["completed_stages"] = completed
        ckpt.update(extra)
        ckpt["updated_at_utc"] = datetime.now(UTC).isoformat()
        path = save_checkpoint(settings.output_dir, ckpt)
        return str(path)

    def ingestion_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        input_path = Path(state["input_path"])
        try:
            wb_hash = state.get("input_file_hash_sha256") or compute_file_sha256(input_path)
            if not context.checkpoint_data:
                context.checkpoint_data = {
                    "run_id": state["run_id"],
                    "input_path": str(input_path),
                    "input_file_hash_sha256": wb_hash,
                    "execution_mode": "dry_run" if context.dry_run else "live",
                    "limit": context.limit,
                    "sku_filter": context.sku_filter,
                    "completed_stages": [],
                }

            def _load(_attempt: int) -> RawWorkbookBundle:
                with ExcelIngestionService(logger=logger) as ingestion_svc:
                    return ingestion_svc.load_workbook(input_path).get_ingestion_result()

            retry_res = execute_with_retry(
                _load,
                max_retries=1,
                base_delay_seconds=0.05,
                max_delay_seconds=0.1,
                logger=logger,
                operation_label="M01 Excel Ingestion",
            )
            context.raw_bundle = retry_res.value
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            v_rows = len(context.raw_bundle.vendor_df)
            s_rows = len(context.raw_bundle.sales_df)
            ckpt_path = _update_disk_checkpoint("ingestion", {})
            return {
                "input_file_hash_sha256": wb_hash,
                "ingestion_succeeded": True,
                "checkpoint_path": ckpt_path,
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="ingestion",
                        branch="ingestion",
                        status=ExecutionStatus.SUCCESS,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="REAL_SOURCE_DATA",
                        duration_ms=elapsed_ms,
                        succeeded_count=v_rows + s_rows,
                    )
                ],
            }
        except (IngestionError, OSError, ValueError) as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error("M01 ingestion node failed: %s", exc)
            return {
                "ingestion_succeeded": False,
                "vendor_branch_status": ExecutionStatus.SKIPPED,
                "sales_branch_status": ExecutionStatus.SKIPPED,
                "warnings": [f"Ingestion failed: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M01_INGESTION",
                        event="ingestion_failed",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="ingestion",
                        branch="ingestion",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="REAL_SOURCE_DATA",
                        duration_ms=elapsed_ms,
                        failed_count=1,
                        error_summary=str(exc),
                    ),
                    StageExecutionSummary(
                        stage_name="validation",
                        branch="ingestion",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="Skipped because ingestion failed.",
                    ),
                ],
            }

    def validation_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        if not state.get("ingestion_succeeded", False) or context.raw_bundle is None:
            return {"ingestion_succeeded": False}

        try:
            validation_svc = DataValidationService(logger=logger)
            validation_bundle = validation_svc.validate_and_clean(context.raw_bundle)
            exported = validation_svc.export_ingestion_outputs(
                validation_bundle, settings.output_dir
            )
            res = validation_bundle.ingestion_result
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            v_valid = res.vendor_dataset.valid_count
            s_valid = res.sales_dataset.valid_row_count
            if v_valid == 0 and s_valid == 0:
                msg = (
                    "Empty dataset after validation: 0 valid vendor records and 0 valid "
                    "sales records."
                )
                logger.error(msg)
                return {
                    "ingestion_succeeded": False,
                    "ingestion_result": res,
                    "vendor_dataset": res.vendor_dataset,
                    "sales_dataset": res.sales_dataset,
                    "cleaning_report": res.cleaning_report,
                    "vendor_products": [],
                    "vendor_branch_status": ExecutionStatus.SKIPPED,
                    "sales_branch_status": ExecutionStatus.SKIPPED,
                    "exported_files_by_stage": [exported],
                    "warnings": [msg],
                    "errors": [
                        _build_log_entry(
                            module="M02_VALIDATION",
                            event="empty_dataset",
                            detail=msg,
                        )
                    ],
                    "stage_summaries": [
                        StageExecutionSummary(
                            stage_name="validation",
                            branch="ingestion",
                            status=ExecutionStatus.FAILED,
                            execution_mode="dry_run" if context.dry_run else "live",
                            provenance="DETERMINISTIC_LOCAL",
                            duration_ms=elapsed_ms,
                            failed_count=1,
                            error_summary=msg,
                        )
                    ],
                }

            val_status = (
                ExecutionStatus.PARTIAL
                if res.vendor_dataset.invalid_count > 0
                else ExecutionStatus.SUCCESS
            )
            ckpt_path = _update_disk_checkpoint("validation", {})
            return {
                "ingestion_succeeded": True,
                "ingestion_result": res,
                "vendor_dataset": res.vendor_dataset,
                "sales_dataset": res.sales_dataset,
                "vendor_products": list(res.vendor_dataset.valid_records),
                "sales_records_ref": exported.get(
                    "cleaned_sales_data_parquet",
                    str(settings.output_dir / "cleaned_sales_data.parquet"),
                ),
                "cleaning_report": res.cleaning_report,
                "checkpoint_path": ckpt_path,
                "exported_files_by_stage": [exported],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="validation",
                        branch="ingestion",
                        status=val_status,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=elapsed_ms,
                        succeeded_count=v_valid + s_valid,
                        failed_count=res.vendor_dataset.invalid_count
                        + res.sales_dataset.invalid_row_count,
                    )
                ],
            }
        except (IngestionError, OSError, ValueError) as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error("M02 validation node failed: %s", exc)
            return {
                "ingestion_succeeded": False,
                "vendor_branch_status": ExecutionStatus.SKIPPED,
                "sales_branch_status": ExecutionStatus.SKIPPED,
                "warnings": [f"Validation failed: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M02_VALIDATION",
                        event="validation_failed",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="validation",
                        branch="ingestion",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=elapsed_ms,
                        failed_count=1,
                        error_summary=str(exc),
                    )
                ],
            }

    def route_after_validation(state: PipelineState) -> list[str]:
        if state.get("ingestion_succeeded", False):
            return ["vendor_content", "sales_analytics"]
        return ["consolidated_report"]

    def vendor_content_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        vendor_dataset: VendorDataset | None = state.get("vendor_dataset")
        if vendor_dataset is None or vendor_dataset.valid_count == 0:
            return {
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="product_content",
                        branch="vendor",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="Skipped: 0 valid vendor SKUs available.",
                    )
                ]
            }

        # Resume check: reuse validated checkpointed content outputs cleanly when requested
        ckpt_content = context.checkpoint_data.get("content_results")
        if (
            context.resume
            and not context.force_regenerate
            and "product_content" in (context.checkpoint_data.get("completed_stages") or [])
            and isinstance(ckpt_content, list)
            and (settings.output_dir / "product_content.json").is_file()
        ):
            try:
                restored_results = [ProductContent.model_validate(item) for item in ckpt_content]
                restored_rep = ContentPipelineReport.model_validate(
                    context.checkpoint_data["content_report"]
                )
                return {
                    "resumed_from_checkpoint": True,
                    "content_results": restored_results,
                    "content_report": restored_rep,
                    "exported_files_by_stage": [restored_rep.exported_files],
                    "stage_summaries": [
                        StageExecutionSummary(
                            stage_name="product_content",
                            branch="vendor",
                            status=ExecutionStatus.SUCCESS,
                            execution_mode="dry_run" if context.dry_run else "live",
                            provenance="CACHED_CHECKPOINT_RESUME",
                            model_used=restored_rep.model_used,
                            duration_ms=0,
                            succeeded_count=restored_rep.succeeded_count,
                            failed_count=restored_rep.failed_count,
                            prompt_tokens=0,
                            output_tokens=0,
                            total_tokens=0,
                        )
                    ],
                }
            except Exception:
                pass

        try:
            products_by_sku = {p.sku: p for p in vendor_dataset.valid_records}
            if context.text_service is not None:
                llm_svc: Any = context.text_service
                llm_svc.verify_model_availability()
                cache_svc: ContentCacheService = ContentCacheService(settings, logger=logger)
                prov = "INJECTED_ADAPTER" if context.dry_run else "LIVE_GEMINI"
            elif context.dry_run:
                llm_svc = _DryRunContentLLMService(products_by_sku)
                cache_svc = _ReadOnlyDryRunContentCacheService(settings, logger=logger)
                prov = "MOCKED_DRY_RUN"
            else:
                settings.validate_live_execution(require_text_model=True, require_image_model=False)
                llm_svc = GeminiService(settings, logger=logger)
                llm_svc.verify_model_availability()
                cache_svc = ContentCacheService(settings, logger=logger)
                prov = "LIVE_GEMINI"

            agent = ProductContentAgent(
                settings=settings,
                llm_service=llm_svc,
                cache_service=cache_svc,
                logger=logger,
            )
            pipe = ContentGenerationPipeline(settings=settings, agent=agent, logger=logger)
            bundle = pipe.generate_all_products(
                vendor_dataset,
                force_regenerate=context.force_regenerate,
                max_concurrency=context.concurrency,
            )
            if context.dry_run and context.text_service is None and bundle.report.cache_hits == 0:
                bundle.report = bundle.report.model_copy(update={"model_used": llm_svc.model_name})
            exported = pipe.export_outputs(bundle, settings.output_dir)
            rep = bundle.report
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            if rep.succeeded_count == 0 and rep.needs_review_count == 0 and rep.failed_count > 0:
                stage_st = ExecutionStatus.FAILED
            elif rep.failed_count > 0 or rep.needs_review_count > 0:
                stage_st = ExecutionStatus.PARTIAL
            else:
                stage_st = ExecutionStatus.SUCCESS

            ckpt_path = _update_disk_checkpoint(
                "product_content",
                {
                    "content_results": [r.model_dump(mode="json") for r in bundle.results],
                    "content_report": rep.model_dump(mode="json"),
                },
            )
            return {
                "content_results": bundle.results,
                "content_report": rep,
                "checkpoint_path": ckpt_path,
                "exported_files_by_stage": [exported],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="product_content",
                        branch="vendor",
                        status=stage_st,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance=prov,
                        model_used=rep.model_used,
                        duration_ms=elapsed_ms,
                        succeeded_count=rep.succeeded_count,
                        failed_count=rep.failed_count,
                        skipped_count=rep.needs_review_count,
                        prompt_tokens=rep.total_prompt_tokens,
                        output_tokens=rep.total_output_tokens,
                        total_tokens=rep.total_tokens,
                        estimated_cost_usd=_stage_cost_str(rep.estimated_cost_usd),
                    )
                ],
            }
        except (
            ConfigurationError,
            PermanentAPIError,
            TransientAPIError,
            Exception,
        ) as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error("M03 vendor content node failed gracefully: %s", exc)
            return {
                "warnings": [f"Vendor content stage failed: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M03_CONTENT",
                        event="content_stage_failed",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="product_content",
                        branch="vendor",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="MOCKED_DRY_RUN" if context.dry_run else "LIVE_GEMINI",
                        duration_ms=elapsed_ms,
                        failed_count=len(vendor_dataset.valid_records),
                        error_summary=str(exc),
                    )
                ],
            }

    def vendor_images_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        vendor_dataset: VendorDataset | None = state.get("vendor_dataset")
        if vendor_dataset is None or vendor_dataset.valid_count == 0:
            return {
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="lifestyle_images",
                        branch="vendor",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="Skipped: 0 valid vendor SKUs available.",
                    )
                ]
            }

        if not settings.image_generation_enabled:
            return {
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="lifestyle_images",
                        branch="vendor",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="IMAGE_GENERATION_ENABLED=false",
                    )
                ]
            }

        ckpt_images = context.checkpoint_data.get("image_results")
        if (
            context.resume
            and not context.force_regenerate
            and "lifestyle_images" in (context.checkpoint_data.get("completed_stages") or [])
            and isinstance(ckpt_images, list)
            and (settings.image_output_root / "image_generation_report.json").is_file()
        ):
            try:
                restored_imgs = [ImageGenerationResult.model_validate(item) for item in ckpt_images]
                restored_rep = ImagePipelineReport.model_validate(
                    context.checkpoint_data["image_report"]
                )
                return {
                    "resumed_from_checkpoint": True,
                    "image_results": restored_imgs,
                    "image_report": restored_rep,
                    "exported_files_by_stage": [restored_rep.exported_files],
                    "stage_summaries": [
                        StageExecutionSummary(
                            stage_name="lifestyle_images",
                            branch="vendor",
                            status=ExecutionStatus.SUCCESS,
                            execution_mode="dry_run" if context.dry_run else "live",
                            provenance="CACHED_CHECKPOINT_RESUME",
                            model_used=restored_rep.image_model_used,
                            duration_ms=0,
                            succeeded_count=restored_rep.products_processed,
                            failed_count=restored_rep.products_failed,
                            skipped_count=restored_rep.products_skipped,
                        )
                    ],
                }
            except Exception:
                pass

        try:
            content_by_sku = {c.sku: c for c in (state.get("content_results") or [])}
            need_text_model = (
                settings.image_enable_vision_analysis or settings.image_enable_vision_qa
            )

            text_svc: Any = context.text_service
            img_svc: Any = context.image_service

            if not context.dry_run:
                if img_svc is None:
                    settings.validate_live_execution(
                        require_text_model=need_text_model and text_svc is None,
                        require_image_model=True,
                    )
                    if text_svc is None and settings.has_api_key and settings.gemini_text_model:
                        text_svc = GeminiService(settings, logger=logger)
                        if need_text_model:
                            text_svc.verify_model_availability()
                    img_svc = create_image_generation_provider(settings, logger=logger)
                img_svc.verify_model_availability()

            src_http = context.source_http_client
            src_dns = context.source_dns_resolver
            created_dry_client: httpx.Client | None = None
            if context.dry_run and src_http is None:
                created_dry_client = _build_dry_run_source_http_client(
                    vendor_dataset.valid_records,
                    image_output_root=settings.image_output_root,
                )
                src_http = created_dry_client
                if src_dns is None:
                    src_dns = lambda _host: ["93.184.216.34"]  # noqa: E731

            try:
                source_service = SourceImageService(
                    settings,
                    http_client=src_http,
                    dns_resolver=src_dns,
                    logger=logger,
                )
                analysis_service = ImageAnalysisService(
                    settings,
                    text_service=None if context.dry_run else text_svc,
                    logger=logger,
                )
                processing_service = ImageProcessingService(settings)
                quality_service = ImageQualityService(
                    settings,
                    text_service=None if context.dry_run else text_svc,
                    logger=logger,
                )
                agent = LifestyleImageAgent(
                    settings=settings,
                    source_image_service=source_service,
                    image_analysis_service=analysis_service,
                    image_generation_service=None if context.dry_run else img_svc,
                    image_processing_service=processing_service,
                    image_quality_service=quality_service,
                    text_service=None if context.dry_run else text_svc,
                    logger=logger,
                )
                img_pipe = ImageGenerationPipeline(settings=settings, agent=agent, logger=logger)
                bundle = img_pipe.run(
                    vendor_dataset,
                    content_by_sku=content_by_sku,
                    sku_filter=context.sku_filter,
                    limit=context.limit,
                    force_regenerate=context.force_regenerate,
                    dry_run=context.dry_run,
                    max_concurrency=context.concurrency,
                )
                exported = img_pipe.export_reports(bundle, output_root=settings.image_output_root)
            finally:
                if created_dry_client is not None:
                    created_dry_client.close()

            rep = bundle.report
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            if rep.products_processed == 0 and rep.products_failed > 0:
                stage_st = ExecutionStatus.FAILED
            elif rep.products_failed > 0:
                stage_st = ExecutionStatus.PARTIAL
            elif rep.products_processed == 0 and rep.products_skipped > 0:
                stage_st = ExecutionStatus.SKIPPED
            else:
                stage_st = ExecutionStatus.SUCCESS

            usage = rep.usage_summary or {}
            ckpt_path = _update_disk_checkpoint(
                "lifestyle_images",
                {
                    "image_results": [r.model_dump(mode="json") for r in bundle.results],
                    "image_report": rep.model_dump(mode="json"),
                },
            )
            return {
                "image_results": bundle.results,
                "image_report": rep,
                "checkpoint_path": ckpt_path,
                "exported_files_by_stage": [{k: str(v) for k, v in exported.items()}],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="lifestyle_images",
                        branch="vendor",
                        status=stage_st,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="MOCKED_DRY_RUN_COMPOSITE"
                        if context.dry_run
                        else "LIVE_CLOUDFLARE_IMAGE",
                        model_used=rep.image_model_used,
                        duration_ms=elapsed_ms,
                        succeeded_count=rep.products_processed,
                        failed_count=rep.products_failed,
                        skipped_count=rep.products_skipped,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                        total_tokens=int(usage.get("total_tokens", 0)),
                        estimated_cost_usd=_stage_cost_str(rep.estimated_cost_usd),
                    )
                ],
            }
        except (
            ConfigurationError,
            PermanentAPIError,
            TransientAPIError,
            Exception,
        ) as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error("M04 vendor image node failed gracefully: %s", exc)
            return {
                "warnings": [f"Lifestyle image stage failed: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M04_IMAGES",
                        event="image_stage_failed",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="lifestyle_images",
                        branch="vendor",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="MOCKED_DRY_RUN_COMPOSITE"
                        if context.dry_run
                        else "LIVE_CLOUDFLARE_IMAGE",
                        duration_ms=elapsed_ms,
                        failed_count=len(vendor_dataset.valid_records),
                        error_summary=str(exc),
                    )
                ],
            }

    def vendor_competitors_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        vendor_dataset: VendorDataset | None = state.get("vendor_dataset")
        if vendor_dataset is None or vendor_dataset.valid_count == 0:
            return {
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="competitors",
                        branch="vendor",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="Skipped: 0 valid vendor SKUs available.",
                    )
                ]
            }

        if not settings.competitor_research_enabled:
            return {
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="competitors",
                        branch="vendor",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        error_summary="COMPETITOR_RESEARCH_ENABLED=false",
                    )
                ]
            }

        ckpt_comp = context.checkpoint_data.get("competitor_reports")
        if (
            context.resume
            and not (context.force_refresh or context.force_regenerate)
            and "competitors" in (context.checkpoint_data.get("completed_stages") or [])
            and isinstance(ckpt_comp, list)
            and (settings.competitor_output_root / "competitor_research_summary.json").is_file()
        ):
            try:
                restored_comp = [
                    CompetitorResearchReport.model_validate(item) for item in ckpt_comp
                ]
                restored_rep = CompetitorPipelineReport.model_validate(
                    context.checkpoint_data["competitor_pipeline_report"]
                )
                legacy_restored = [
                    r.legacy_competitor_result
                    for r in restored_comp
                    if r.legacy_competitor_result is not None
                ]
                return {
                    "resumed_from_checkpoint": True,
                    "competitor_results": legacy_restored,
                    "competitor_reports": restored_comp,
                    "competitor_pipeline_report": restored_rep,
                    "exported_files_by_stage": [restored_rep.exported_files],
                    "stage_summaries": [
                        StageExecutionSummary(
                            stage_name="competitors",
                            branch="vendor",
                            status=(
                                ExecutionStatus.SKIPPED
                                if context.dry_run and restored_rep.skus_succeeded == 0
                                else ExecutionStatus.SUCCESS
                            ),
                            execution_mode="dry_run" if context.dry_run else "live",
                            provenance="CACHED_CHECKPOINT_RESUME",
                            model_used=restored_rep.discovery_provider,
                            duration_ms=0,
                            succeeded_count=restored_rep.skus_succeeded,
                            failed_count=restored_rep.skus_failed,
                            skipped_count=restored_rep.skus_skipped + restored_rep.skus_partial,
                        )
                    ],
                }
            except Exception:
                pass

        try:
            content_by_sku = {c.sku: c for c in (state.get("content_results") or [])}
            text_svc: Any = context.text_service
            disc_provider = context.search_discovery_provider

            if not context.dry_run:
                if disc_provider is None:
                    settings.validate_live_execution(
                        require_text_model=True, require_image_model=False
                    )
                    if text_svc is None:
                        text_svc = GeminiService(settings, logger=logger)
                        text_svc.verify_model_availability()
                    disc_provider = GeminiGoogleSearchDiscoveryProvider(
                        settings=settings,
                        search_service=text_svc,  # type: ignore[arg-type]
                        structured_service=text_svc,  # type: ignore[arg-type]
                        logger=logger,
                    )

            search_svc = CompetitorSearchService(
                settings,
                text_service=None if context.dry_run else text_svc,
                discovery_provider=None if context.dry_run else disc_provider,
                logger=logger,
            )
            source_svc = CompetitorSourceService(
                settings,
                http_client=context.competitor_source_client,
                dns_resolver=context.competitor_dns_resolver,
                logger=logger,
            )
            verify_svc = CompetitorVerificationService(settings, logger=logger)
            match_svc = CompetitorProductMatchingService(
                settings,
                text_service=None if context.dry_run else text_svc,
                logger=logger,
            )
            price_svc = CompetitorPriceService(settings, logger=logger)
            fx_svc = CurrencyConversionService(
                settings,
                rate_provider=context.fx_provider,
                logger=logger,
            )
            analysis_svc = CompetitorAnalysisService(
                settings,
                currency_service=fx_svc,
                text_service=None if context.dry_run else text_svc,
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
            comp_pipe = CompetitorResearchPipeline(settings=settings, agent=agent, logger=logger)
            bundle = comp_pipe.run(
                vendor_dataset,
                content_by_sku=content_by_sku,
                sku_filter=context.sku_filter,
                limit=context.limit,
                max_candidates=context.max_candidates,
                force_refresh=(context.force_refresh or context.force_regenerate),
                dry_run=context.dry_run,
                max_concurrency=context.concurrency,
            )
            exported = comp_pipe.export_reports(bundle, output_root=settings.competitor_output_root)

            rep = bundle.summary
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            legacy_results = [
                r.legacy_competitor_result
                for r in bundle.reports
                if r.legacy_competitor_result is not None
            ]

            quota_or_unavail = any(
                "quota" in w.lower() or "429" in w or "unavailable" in w.lower()
                for r in bundle.reports
                for w in [*r.warnings, *r.errors]
            )

            if context.dry_run and rep.skus_failed == 0 and rep.skus_succeeded == 0:
                stage_st = ExecutionStatus.SKIPPED
                err_sum = (
                    "Dry-run offline mode: generated search profiles and queries; "
                    "external web scraping skipped cleanly."
                )
            elif rep.skus_succeeded == 0 and rep.skus_partial == 0 and rep.skus_failed > 0:
                stage_st = (
                    ExecutionStatus.UNAVAILABLE if quota_or_unavail else ExecutionStatus.FAILED
                )
                err_sum = "Competitor search unavailable or returned 0 verifiable competitors."
            elif rep.skus_failed > 0 or rep.skus_partial > 0:
                stage_st = ExecutionStatus.PARTIAL
                err_sum = None
            else:
                stage_st = ExecutionStatus.SUCCESS
                err_sum = None

            usage = rep.usage_summary or {}
            ckpt_path = _update_disk_checkpoint(
                "competitors",
                {
                    "competitor_reports": [r.model_dump(mode="json") for r in bundle.reports],
                    "competitor_pipeline_report": rep.model_dump(mode="json"),
                },
            )
            return {
                "competitor_results": legacy_results,
                "competitor_reports": bundle.reports,
                "competitor_pipeline_report": rep,
                "checkpoint_path": ckpt_path,
                "exported_files_by_stage": [{k: str(v) for k, v in exported.items()}],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="competitors",
                        branch="vendor",
                        status=stage_st,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DRY_RUN_OFFLINE" if context.dry_run else "LIVE_SEARCH_AND_PDP",
                        model_used=rep.discovery_provider,
                        duration_ms=elapsed_ms,
                        succeeded_count=rep.skus_succeeded,
                        failed_count=rep.skus_failed,
                        skipped_count=rep.skus_skipped + rep.skus_partial,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                        total_tokens=int(usage.get("total_tokens", 0)),
                        estimated_cost_usd=_stage_cost_str(rep.estimated_cost_usd),
                        error_summary=err_sum,
                    )
                ],
            }
        except (
            ConfigurationError,
            PermanentAPIError,
            TransientAPIError,
            Exception,
        ) as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error("M05 vendor competitor node unavailable/failed gracefully: %s", exc)
            return {
                "warnings": [f"Competitor research unavailable: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M05_COMPETITORS",
                        event="competitor_stage_unavailable",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="competitors",
                        branch="vendor",
                        status=ExecutionStatus.UNAVAILABLE,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DRY_RUN_OFFLINE" if context.dry_run else "LIVE_SEARCH_AND_PDP",
                        duration_ms=elapsed_ms,
                        failed_count=len(vendor_dataset.valid_records),
                        error_summary=str(exc),
                    )
                ],
            }

    def vendor_branch_finalize_node(state: PipelineState) -> dict[str, Any]:
        vendor_stages = [
            s
            for s in (state.get("stage_summaries") or [])
            if s.stage_name in {"product_content", "lifestyle_images", "competitors"}
        ]
        if not vendor_stages:
            return {"vendor_branch_status": ExecutionStatus.FAILED}

        statuses = [s.status for s in vendor_stages]
        has_success_or_partial = any(
            st in (ExecutionStatus.SUCCESS, ExecutionStatus.PARTIAL) for st in statuses
        )
        has_failure = any(
            st in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE) for st in statuses
        )

        if not has_success_or_partial and has_failure:
            branch_status = ExecutionStatus.FAILED
        elif has_failure or any(st == ExecutionStatus.PARTIAL for st in statuses):
            branch_status = ExecutionStatus.PARTIAL
        else:
            branch_status = ExecutionStatus.SUCCESS
        return {"vendor_branch_status": branch_status}

    def sales_analytics_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        sales_ds = state.get("sales_dataset")
        if sales_ds is None or sales_ds.valid_row_count == 0:
            msg = "Sales dataset has 0 valid rows; skipping sales analytics."
            return {
                "sales_branch_status": ExecutionStatus.FAILED,
                "warnings": [msg],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="sales_analytics",
                        branch="sales",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=0,
                        failed_count=1,
                        error_summary=msg,
                    ),
                    StageExecutionSummary(
                        stage_name="business_insights",
                        branch="sales",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_FALLBACK",
                        duration_ms=0,
                        error_summary="Skipped because sales analytics dataset was empty.",
                    ),
                ],
            }

        try:
            # Wait in dry-run with LLM insights disabled while running full deterministic analytics
            eff_settings = (
                settings.model_copy(update={"sales_enable_llm_insights": False})
                if context.dry_run
                else settings
            )

            insight_text_svc: Any = None
            if not context.dry_run and eff_settings.sales_enable_llm_insights:
                if context.text_service is not None:
                    insight_text_svc = context.text_service
                elif eff_settings.has_api_key and eff_settings.effective_insights_model:
                    try:
                        if eff_settings.effective_insights_model != eff_settings.gemini_text_model:
                            ins_settings = eff_settings.model_copy(
                                update={"gemini_text_model": eff_settings.effective_insights_model}
                            )
                        else:
                            ins_settings = eff_settings
                        candidate_svc = GeminiService(ins_settings, logger=logger)
                        candidate_svc.verify_model_availability()
                        insight_text_svc = candidate_svc
                    except (ConfigurationError, PermanentAPIError, TransientAPIError) as exc:
                        logger.warning(
                            "Sales insights Gemini unavailable (%s); using deterministic fallback.",
                            exc,
                        )
                        insight_text_svc = None

            agg_svc = SalesAggregationService()
            agent = SalesAnalyticsAgent(
                settings=eff_settings,
                quality_service=SalesQualityService(eff_settings, logger=logger),
                aggregation_service=agg_svc,
                metrics_service=SalesMetricsService(eff_settings, agg_svc),
                ranking_service=SalesRankingService(eff_settings),
                trend_service=SalesTrendService(eff_settings),
                anomaly_service=SalesAnomalyService(eff_settings),
                chart_service=SalesChartService(eff_settings, logger=logger),
                insight_service=BusinessInsightService(
                    eff_settings, text_service=insight_text_svc, logger=logger
                ),
                logger=logger,
            )
            sales_pipe = SalesAnalyticsPipeline(settings=eff_settings, agent=agent, logger=logger)
            bundle = sales_pipe.run(
                input_workbook=Path(state["input_path"]),
                parquet_path=Path(
                    state.get("sales_records_ref")
                    or (settings.output_dir / "cleaned_sales_data.parquet")
                ),
                data_profile_path=settings.output_dir / "data_profile.json",
                force_recompute=(context.force_recompute or context.force_regenerate),
                # Run deterministic analytics & charts locally (LLM disabled above in dry-run)
                dry_run=False,
                output_root=settings.sales_output_root,
            )
            pr: SalesPipelineReport = bundle.pipeline_report
            rep: SalesAnalyticsReport = bundle.execution.analytics_report
            elapsed_ms = int((time.perf_counter() - started) * 1000)

            usage = pr.usage_summary or {}
            insight_prov = (
                "DETERMINISTIC_FALLBACK"
                if pr.insight_source == "deterministic_fallback"
                else "LIVE_GEMINI_GROUNDED"
            )
            ckpt_path = _update_disk_checkpoint("sales_analytics", {})
            return {
                "sales_metrics": bundle.execution.compat_sales_metrics,
                "sales_analytics_report": rep,
                "sales_pipeline_report": pr,
                "insights": rep.insights,
                "sales_branch_status": ExecutionStatus.SUCCESS,
                "checkpoint_path": ckpt_path,
                "exported_files_by_stage": [pr.exported_files],
                "warnings": list(bundle.execution.warnings),
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="sales_analytics",
                        branch="sales",
                        status=ExecutionStatus.SUCCESS,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=elapsed_ms,
                        succeeded_count=pr.eligible_rows,
                        skipped_count=pr.excluded_rows,
                    ),
                    StageExecutionSummary(
                        stage_name="business_insights",
                        branch="sales",
                        status=ExecutionStatus.SUCCESS,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance=insight_prov,
                        model_used=(
                            eff_settings.effective_insights_model
                            if insight_prov == "LIVE_GEMINI_GROUNDED"
                            else "deterministic_fallback"
                        ),
                        duration_ms=0,
                        succeeded_count=pr.insights_generated,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        output_tokens=int(usage.get("output_tokens", 0)),
                        total_tokens=int(usage.get("total_tokens", 0)),
                        estimated_cost_usd=_stage_cost_str(pr.estimated_cost_usd),
                    ),
                ],
            }
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.error(
                "M06/M07 sales branch failed cleanly without halting vendor branch: %s", exc
            )
            return {
                "sales_branch_status": ExecutionStatus.FAILED,
                "warnings": [f"Sales analytics branch failed: {exc}"],
                "errors": [
                    _build_log_entry(
                        module="M06_M07_SALES",
                        event="sales_branch_failed",
                        detail=str(exc),
                    )
                ],
                "stage_summaries": [
                    StageExecutionSummary(
                        stage_name="sales_analytics",
                        branch="sales",
                        status=ExecutionStatus.FAILED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_LOCAL",
                        duration_ms=elapsed_ms,
                        failed_count=1,
                        error_summary=str(exc),
                    ),
                    StageExecutionSummary(
                        stage_name="business_insights",
                        branch="sales",
                        status=ExecutionStatus.SKIPPED,
                        execution_mode="dry_run" if context.dry_run else "live",
                        provenance="DETERMINISTIC_FALLBACK",
                        duration_ms=0,
                        error_summary="Skipped due to sales analytics failure.",
                    ),
                ],
            }

    def consolidated_report_node(state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        exporter = context.report_exporter or ConsolidatedReportExporter(settings, logger=logger)
        reporting_summary = StageExecutionSummary(
            stage_name="consolidated_reporting",
            branch="reporting",
            status=ExecutionStatus.SUCCESS,
            execution_mode="dry_run" if context.dry_run else "live",
            provenance="DETERMINISTIC_LOCAL",
            duration_ms=0,
            succeeded_count=7,
        )
        export_state: PipelineState = {
            **state,
            "stage_summaries": [*(state.get("stage_summaries") or []), reporting_summary],
        }
        export_res = exporter.export(export_state, output_dir=settings.output_dir)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        merged_paths: dict[str, str] = {}
        for m in state.get("exported_files_by_stage") or []:
            if isinstance(m, dict):
                merged_paths.update({str(k): str(v) for k, v in m.items()})
        merged_paths.update(export_res.exported_files)

        reporting_summary = reporting_summary.model_copy(update={"duration_ms": elapsed_ms})
        return {
            "stage_summaries": [reporting_summary],
            "execution_report": export_res.execution_report,
            "artifact_manifest": export_res.artifact_manifest,
            "final_report_paths": export_res.exported_files,
            "output_paths": merged_paths,
        }

    return {
        "ingestion": ingestion_node,
        "validation": validation_node,
        "route_after_validation": route_after_validation,  # type: ignore[dict-item]
        "vendor_content": vendor_content_node,
        "vendor_images": vendor_images_node,
        "vendor_competitors": vendor_competitors_node,
        "vendor_branch_finalize": vendor_branch_finalize_node,
        "sales_analytics": sales_analytics_node,
        "consolidated_report": consolidated_report_node,
    }
