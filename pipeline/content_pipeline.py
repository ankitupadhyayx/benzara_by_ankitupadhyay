"""M03 Content Generation Pipeline: dynamic SKU orchestration, concurrency, and exports."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd

from agents.product_content_agent import ProductContentAgent, ProductContextBuilder
from config import AppSettings
from schemas import (
    ContentPipelineReport,
    ContentStatus,
    ProductContent,
    ProductContext,
    ReviewStatus,
    VendorDataset,
    VendorProduct,
)
from utils.file_io import atomic_write_json, atomic_write_text


@dataclass
class ContentRunBundle:
    """In-memory bundle pairing generated ProductContent list with execution telemetry."""

    results: list[ProductContent]
    report: ContentPipelineReport


def load_cleaned_vendor_dataset(vendor_json_path: Path | str) -> VendorDataset:
    """Load and validate Phase 1A output/cleaned_vendor_data.json into VendorDataset."""
    path = Path(vendor_json_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned vendor dataset not found at '{path}'. "
            'Run Phase 1A ingestion first: python main.py --input "test data.xlsx" '
            "--stage ingestion"
        )
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    records = [VendorProduct.model_validate(item) for item in raw_data.get("valid_records", [])]
    return VendorDataset(
        sheet_name=raw_data.get("sheet_name", "vendor data"),
        source_row_count=int(raw_data.get("source_row_count", len(records))),
        valid_count=int(raw_data.get("valid_count", len(records))),
        invalid_count=int(raw_data.get("invalid_count", 0)),
        valid_records=records,
        invalid_records=[],
        unexpected_columns=list(raw_data.get("unexpected_columns", [])),
        duplicate_skus=list(raw_data.get("duplicate_skus", [])),
    )


class ContentGenerationPipeline:
    """Batch M03 orchestrator with bounded concurrency, SKU ordering, and atomic exports."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        agent: ProductContentAgent,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._agent = agent
        self._logger = logger or logging.getLogger("benzara.content_pipeline")

    def generate_product_content(
        self,
        product: VendorProduct | ProductContext,
        *,
        force_regenerate: bool = False,
    ) -> ProductContent:
        """Generate validated content for a single product or ProductContext."""
        if isinstance(product, ProductContext):
            content, _ = self._agent.generate_from_context(
                product, force_regenerate=force_regenerate
            )
            return content
        content, _ = self._agent.generate_for_product(product, force_regenerate=force_regenerate)
        return content

    def generate_all_products(
        self,
        vendor_dataset: VendorDataset,
        *,
        force_regenerate: bool = False,
        max_concurrency: int | None = None,
    ) -> ContentRunBundle:
        """Process every valid SKU dynamically in bounded concurrency, preserving SKU order."""
        started_perf = time.perf_counter()
        products = list(vendor_dataset.valid_records)
        effective_workers = max(1, max_concurrency or self._settings.gemini_max_concurrency)

        self._logger.info(
            "Starting M03 content generation for %d vendor SKUs (concurrency=%d, force=%s).",
            len(products),
            effective_workers,
            force_regenerate,
        )

        ordered_results: list[ProductContent | None] = [None] * len(products)
        total_api_attempts = 0
        total_api_retries = 0

        def _process_indexed(
            idx: int, prod: VendorProduct
        ) -> tuple[int, ProductContent, dict[str, int]]:
            try:
                content, telemetry = self._agent.generate_for_product(
                    prod, force_regenerate=force_regenerate
                )
                return idx, content, telemetry
            except Exception as exc:  # Defensive isolation per SKU
                self._logger.exception("Unhandled error processing SKU '%s': %s", prod.sku, exc)
                ctx = ProductContextBuilder.build(prod)
                failed = ProductContentAgent._build_failed_or_review_empty(
                    context=ctx,
                    masked_sku=prod.masked_sku or prod.sku,
                    status=ContentStatus.FAILED,
                    review_reasons=[],
                    error_message=f"Unhandled pipeline error: {exc}",
                )
                return idx, failed, {"api_attempts": 0, "api_retries": 0}

        if effective_workers == 1 or len(products) <= 1:
            for idx, prod in enumerate(products):
                _, content, telemetry = _process_indexed(idx, prod)
                ordered_results[idx] = content
                total_api_attempts += telemetry["api_attempts"]
                total_api_retries += telemetry["api_retries"]
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                futures = [
                    pool.submit(_process_indexed, idx, prod) for idx, prod in enumerate(products)
                ]
                for future in as_completed(futures):
                    idx, content, telemetry = future.result()
                    ordered_results[idx] = content
                    total_api_attempts += telemetry["api_attempts"]
                    total_api_retries += telemetry["api_retries"]

        final_results = [item for item in ordered_results if item is not None]
        elapsed_ms = int((time.perf_counter() - started_perf) * 1000)

        succeeded = sum(1 for r in final_results if r.status == ContentStatus.SUCCESS)
        needs_review = sum(1 for r in final_results if r.status == ContentStatus.NEEDS_REVIEW)
        failed = sum(1 for r in final_results if r.status == ContentStatus.FAILED)

        prompt_tok = sum(r.token_usage.get("prompt_tokens", 0) for r in final_results)
        output_tok = sum(r.token_usage.get("output_tokens", 0) for r in final_results)
        total_tok = sum(r.token_usage.get("total_tokens", 0) for r in final_results)

        costs = [r.estimated_cost_usd for r in final_results if r.estimated_cost_usd is not None]
        total_cost = sum(costs, Decimal("0")) if costs else None

        cache_svc = self._agent.cache_service
        report = ContentPipelineReport(
            generated_at_utc=datetime.now(UTC),
            model_used=self._settings.gemini_text_model or "<UNKNOWN>",
            prompt_version=self._settings.content_prompt_version,
            schema_version=self._settings.content_schema_version,
            total_skus_discovered=len(products),
            succeeded_count=succeeded,
            needs_review_count=needs_review,
            failed_count=failed,
            cache_hits=cache_svc.hits,
            cache_misses=cache_svc.misses,
            total_api_attempts=total_api_attempts,
            total_api_retries=total_api_retries,
            total_prompt_tokens=prompt_tok,
            total_output_tokens=output_tok,
            total_tokens=total_tok,
            estimated_cost_usd=total_cost,
            total_duration_ms=elapsed_ms,
            sku_statuses=[
                {
                    "sku": r.sku,
                    "status": r.status.value,
                    "validation_status": r.validation_status.value,
                    "review_status": r.review_status.value,
                    "quality_score": str(r.quality_score) if r.quality_score is not None else "",
                    "cache_hit": str(r.cache_hit),
                }
                for r in final_results
            ],
        )

        self._logger.info(
            "M03 completed in %d ms: total=%d, success=%d, needs_review=%d, failed=%d, "
            "cache_hits=%d, cache_misses=%d, api_attempts=%d, api_retries=%d.",
            elapsed_ms,
            len(products),
            succeeded,
            needs_review,
            failed,
            cache_svc.hits,
            cache_svc.misses,
            total_api_attempts,
            total_api_retries,
        )
        return ContentRunBundle(results=final_results, report=report)

    def export_outputs(self, bundle: ContentRunBundle, output_dir: Path | str) -> dict[str, str]:
        """Atomically export product_content.json, .csv, report, and quality report."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        content_json_path = out_dir / "product_content.json"
        content_csv_path = out_dir / "product_content.csv"
        report_json_path = out_dir / "product_content_report.json"
        quality_json_path = out_dir / "content_quality_report.json"

        exported_map = {
            "product_content_json": str(content_json_path),
            "product_content_csv": str(content_csv_path),
            "product_content_report": str(report_json_path),
            "content_quality_report": str(quality_json_path),
        }
        bundle.report.exported_files = exported_map

        # 1. product_content.json
        content_payload = {
            "generated_at_utc": bundle.report.generated_at_utc.isoformat(),
            "model_used": bundle.report.model_used,
            "total_records": len(bundle.results),
            "records": [item.model_dump(mode="json") for item in bundle.results],
        }
        atomic_write_json(content_json_path, content_payload)

        # 2. product_content.csv
        csv_rows: list[dict[str, object]] = []
        for item in bundle.results:
            feats = [*item.key_features, "", "", "", "", ""][:5]
            csv_rows.append(
                {
                    "sku": item.sku,
                    "masked_sku": item.masked_sku,
                    "status": item.status.value,
                    "validation_status": item.validation_status.value,
                    "review_status": item.review_status.value,
                    "quality_score": str(item.quality_score)
                    if item.quality_score is not None
                    else "",
                    "product_title": item.product_title,
                    "product_description": item.product_description,
                    "feature_1": feats[0],
                    "feature_2": feats[1],
                    "feature_3": feats[2],
                    "feature_4": feats[3],
                    "feature_5": feats[4],
                    "brand": item.attributes.brand or "",
                    "category": item.attributes.category or "",
                    "color": item.attributes.color,
                    "material": item.attributes.material,
                    "assembly_required": item.attributes.assembly_required.value,
                    "product_dimensions": item.attributes.product_dimensions or "",
                    "seat_dimensions": item.attributes.seat_dimensions or "",
                    "weight": item.attributes.weight or "",
                    "source_references": "; ".join(item.source_references),
                    "review_reasons": "; ".join(item.review_reasons),
                    "error_message": item.error_message or "",
                }
            )
        csv_text = pd.DataFrame(csv_rows).to_csv(index=False)
        atomic_write_text(content_csv_path, csv_text)

        # 3. product_content_report.json
        atomic_write_json(report_json_path, bundle.report.model_dump(mode="json"))

        # 4. content_quality_report.json
        scores = [item.quality_score for item in bundle.results if item.quality_score is not None]
        avg_score = (
            (sum(scores, Decimal("0")) / Decimal(len(scores))).quantize(Decimal("0.01"))
            if scores
            else Decimal("0.00")
        )
        grounding_passed_count = sum(
            1
            for item in bundle.results
            if item.validation_report is not None and item.validation_report.grounding_passed
        )
        approved_count = sum(
            1 for item in bundle.results if item.review_status == ReviewStatus.APPROVED
        )
        quality_payload = {
            "generated_at_utc": bundle.report.generated_at_utc.isoformat(),
            "total_skus": len(bundle.results),
            "approved_count": approved_count,
            "grounding_passed_count": grounding_passed_count,
            "grounding_failed_count": len(bundle.results) - grounding_passed_count,
            "average_quality_score": str(avg_score),
            "thresholds": {
                "min_overall_quality_score": str(self._settings.content_min_overall_quality_score),
                "min_grounding_score": str(self._settings.content_min_grounding_score),
            },
            "sku_reports": [
                {
                    "sku": item.sku,
                    "status": item.status.value,
                    "validation_status": item.validation_status.value,
                    "review_status": item.review_status.value,
                    "quality_report": (
                        item.quality_report.model_dump(mode="json")
                        if item.quality_report is not None
                        else None
                    ),
                    "validation_report": (
                        item.validation_report.model_dump(mode="json")
                        if item.validation_report is not None
                        else None
                    ),
                    "attempt_history": [a.model_dump(mode="json") for a in item.attempt_history],
                }
                for item in bundle.results
            ],
        }
        atomic_write_json(quality_json_path, quality_payload)
        return exported_map
