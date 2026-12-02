"""M04 Lifestyle Image Generation Pipeline: filtering, concurrency, manifest & reporting."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from agents.lifestyle_image_agent import ImageSKUExecution, LifestyleImageAgent
from config import AppSettings, ConfigurationError
from schemas import (
    ImageGenerationResult,
    ImageManifestEntry,
    ImagePipelineReport,
    ImageQAApprovalStatus,
    ImageStatus,
    ProductContent,
    SourceImageStatus,
    VendorDataset,
    VendorProduct,
)
from utils.file_io import atomic_write_bytes, atomic_write_json, atomic_write_text
from utils.retry import PermanentAPIError
from utils.url_safety import safe_resolve_child, sanitize_sku_for_path


@dataclass
class ImagePipelineBundle:
    """In-memory M04 run output bundling per-SKU results and global report/manifest."""

    results: list[ImageGenerationResult]
    report: ImagePipelineReport


def load_optional_product_content(content_json_path: Path | str) -> dict[str, ProductContent]:
    """Load Phase 2 output/product_content.json if present for enriched art direction."""
    path = Path(content_json_path)
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else (raw.get("records") or raw.get("products") or [])
    mapping: dict[str, ProductContent] = {}
    for entry in items:
        model = ProductContent.model_validate(entry)
        mapping[model.sku] = model
    return mapping


class ImageGenerationPipeline:
    """Dynamic SKU-level orchestrator for Phase 5 lifestyle photography synthesis and QA."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        agent: LifestyleImageAgent,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._agent = agent
        self._logger = logger or logging.getLogger("benzara.image_pipeline")

    def run(
        self,
        vendor_dataset: VendorDataset,
        *,
        content_by_sku: dict[str, ProductContent] | None = None,
        sku_filter: list[str] | None = None,
        limit: int | None = None,
        force_regenerate: bool = False,
        dry_run: bool = False,
        use_deterministic_composite: bool = False,
        max_concurrency: int | None = None,
    ) -> ImagePipelineBundle:
        """Process selected vendor SKUs dynamically in bounded concurrency, preserving SKU order."""
        started_perf = time.perf_counter()
        self._settings.ensure_directories()

        all_products = list(vendor_dataset.valid_records)
        selected_products = self._select_products(
            all_products,
            sku_filter=sku_filter,
            limit=limit if limit is not None else self._settings.image_limit,
        )

        effective_workers = max(1, max_concurrency or self._settings.image_max_concurrency)
        content_lookup = content_by_sku or {}

        self._logger.info(
            "Starting image pipeline: discovered=%d selected=%d dry_run=%s "
            "workers=%d force_regenerate=%s",
            len(all_products),
            len(selected_products),
            dry_run,
            effective_workers,
            force_regenerate,
        )

        executions_by_idx: dict[int, ImageSKUExecution] = {}
        quota_exhausted_reason: str | None = None

        if effective_workers == 1 or len(selected_products) <= 1:
            for idx, product in enumerate(selected_products):
                if quota_exhausted_reason is not None:
                    executions_by_idx[idx] = ImageSKUExecution(
                        result=ImageGenerationResult(
                            sku=product.sku,
                            sanitized_sku=sanitize_sku_for_path(product.sku),
                            status=ImageStatus.FAILED,
                            source_image_url=product.image_url,
                            error_or_skip_reason=quota_exhausted_reason,
                            overall_approval_status=ImageQAApprovalStatus.FAILED,
                            schema_version=self._settings.image_schema_version,
                        ),
                        quota_exhausted_reason=quota_exhausted_reason,
                    )
                    continue
                sku_exec = self._process_with_boundary(
                    product=product,
                    content=content_lookup.get(product.sku),
                    force_regenerate=force_regenerate,
                    dry_run=dry_run,
                    use_deterministic_composite=use_deterministic_composite,
                )
                executions_by_idx[idx] = sku_exec
                if sku_exec.quota_exhausted_reason and sku_exec.result.status == ImageStatus.FAILED:
                    quota_exhausted_reason = sku_exec.quota_exhausted_reason
                    self._logger.warning(
                        "Halting further Cloudflare image calls after quota/budget exhaustion: %s",
                        quota_exhausted_reason,
                    )
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as executor:
                future_map = {
                    executor.submit(
                        self._process_with_boundary,
                        product=product,
                        content=content_lookup.get(product.sku),
                        force_regenerate=force_regenerate,
                        dry_run=dry_run,
                        use_deterministic_composite=use_deterministic_composite,
                    ): idx
                    for idx, product in enumerate(selected_products)
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    executions_by_idx[idx] = fut.result()

        ordered_execs = [executions_by_idx[i] for i in range(len(selected_products))]
        results = [ex.result for ex in ordered_execs]
        manifest: list[ImageManifestEntry] = [
            entry for ex in ordered_execs for entry in ex.manifest_entries
        ]

        total_duration_ms = int((time.perf_counter() - started_perf) * 1000)

        valid_source = sum(
            1
            for r in results
            if r.source_image and r.source_image.status == SourceImageStatus.DOWNLOADED
        )
        source_failures = sum(
            1
            for r in results
            if r.source_image
            and r.source_image.status
            not in {SourceImageStatus.DOWNLOADED, SourceImageStatus.MISSING_URL}
        )
        products_processed = sum(1 for r in results if r.status == ImageStatus.SUCCESS)
        products_skipped = sum(1 for r in results if r.status == ImageStatus.SKIPPED)
        products_failed = sum(1 for r in results if r.status == ImageStatus.FAILED)

        all_variants = [v for r in results for v in r.variants]
        approved_count = sum(
            1 for v in all_variants if v.qa_status == ImageQAApprovalStatus.APPROVED
        )
        needs_review_count = sum(
            1 for v in all_variants if v.qa_status == ImageQAApprovalStatus.NEEDS_REVIEW
        )
        rejected_count = sum(
            1 for v in all_variants if v.qa_status == ImageQAApprovalStatus.REJECTED
        )
        failed_count = sum(1 for v in all_variants if v.qa_status == ImageQAApprovalStatus.FAILED)

        gen_latencies = [v.latency_ms for v in all_variants if v.latency_ms > 0]
        avg_gen_ms = int(sum(gen_latencies) / len(gen_latencies)) if gen_latencies else 0

        prompt_tokens = sum(ex.prompt_tokens for ex in ordered_execs)
        output_tokens = sum(ex.output_tokens for ex in ordered_execs)
        total_tokens = sum(ex.total_tokens for ex in ordered_execs)
        costs = [ex.estimated_cost_usd for ex in ordered_execs if ex.estimated_cost_usd is not None]
        est_cost = sum(costs, Decimal("0")).quantize(Decimal("0.000001")) if costs else None
        neuron_vals = [
            ex.estimated_neurons for ex in ordered_execs if ex.estimated_neurons is not None
        ]
        est_neurons = (
            sum(neuron_vals, Decimal("0")).quantize(Decimal("0.01")) if neuron_vals else None
        )
        cf_requests = sum(
            int((v.usage_metadata or {}).get("requests", 0))
            for v in all_variants
            if v.usage_metadata
        )
        cf_in_tiles = sum(
            int((v.usage_metadata or {}).get("input_tiles", 0))
            for v in all_variants
            if v.usage_metadata
        )
        cf_out_tiles = sum(
            int((v.usage_metadata or {}).get("output_tiles", 0))
            for v in all_variants
            if v.usage_metadata
        )

        image_model_used = (
            "dry_run_composite"
            if dry_run
            else (
                "deterministic_composite"
                if use_deterministic_composite
                else (self._agent.image_model_name or self._settings.cloudflare_image_model)
            )
        )
        analysis_model_used = (
            None
            if dry_run or not self._settings.image_enable_vision_analysis
            else self._settings.gemini_text_model
        )

        report = ImagePipelineReport(
            generated_at_utc=datetime.now(UTC),
            dry_run=dry_run,
            image_model_used=image_model_used,
            analysis_model_used=analysis_model_used,
            vendor_products_discovered=len(all_products),
            eligible_products=len(selected_products),
            valid_source_images=valid_source,
            source_image_failures=source_failures,
            products_processed=products_processed,
            products_skipped=products_skipped,
            products_failed=products_failed,
            variants_generated=sum(1 for v in all_variants if v.status == ImageStatus.SUCCESS),
            approved_count=approved_count,
            needs_review_count=needs_review_count,
            rejected_count=rejected_count,
            failed_count=failed_count,
            avg_generation_time_ms=avg_gen_ms,
            total_duration_ms=total_duration_ms,
            total_retries=sum(ex.retries for ex in ordered_execs),
            cache_hits=sum(ex.cache_hits for ex in ordered_execs),
            cache_misses=sum(ex.cache_misses for ex in ordered_execs),
            usage_summary={
                "prompt_tokens": prompt_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "cloudflare_requests": cf_requests,
                "cloudflare_input_tiles": cf_in_tiles,
                "cloudflare_output_tiles": cf_out_tiles,
            },
            total_estimated_neurons=est_neurons,
            estimated_cost_usd=est_cost,
            manifest=manifest,
            exported_files={},
            schema_version=self._settings.image_schema_version,
        )
        return ImagePipelineBundle(results=results, report=report)

    def _process_with_boundary(
        self,
        *,
        product: VendorProduct,
        content: ProductContent | None,
        force_regenerate: bool,
        dry_run: bool,
        use_deterministic_composite: bool,
    ) -> ImageSKUExecution:
        try:
            return self._agent.generate_for_product(
                product,
                product_content=content,
                force_regenerate=force_regenerate,
                dry_run=dry_run,
                use_deterministic_composite=use_deterministic_composite,
            )
        except PermanentAPIError:
            raise
        except Exception as exc:
            self._logger.exception(
                "Unhandled SKU boundary exception for SKU '%s': %s", product.sku, exc
            )
            fail_res = ImageGenerationResult(
                sku=product.sku,
                status=ImageStatus.FAILED,
                source_image_url=product.image_url,
                error_or_skip_reason=f"Unhandled error: {exc}",
                overall_approval_status=ImageQAApprovalStatus.FAILED,
                schema_version=self._settings.image_schema_version,
            )
            return ImageSKUExecution(result=fail_res)

    @staticmethod
    def _select_products(
        products: list[VendorProduct],
        *,
        sku_filter: list[str] | None,
        limit: int | None,
    ) -> list[VendorProduct]:
        selected = products
        if sku_filter:
            requested = [s.strip() for s in sku_filter if s.strip()]
            requested_set = set(requested)
            available_set = {p.sku for p in products}
            missing = [s for s in requested if s not in available_set]
            if missing:
                raise ConfigurationError(
                    f"Requested --sku values not found in cleaned vendor catalog: {missing}. "
                    f"Available sample: {sorted(available_set)[:8]}"
                )
            selected = [p for p in products if p.sku in requested_set]
        if limit is not None:
            selected = selected[:limit]
        return selected

    def export_reports(
        self,
        bundle: ImagePipelineBundle,
        *,
        output_root: Path | str | None = None,
    ) -> dict[str, Path]:
        """Write consolidated M04 JSON, quality summary JSON, and Markdown executive report."""
        root = Path(output_root) if output_root is not None else self._settings.image_output_root
        root.mkdir(parents=True, exist_ok=True)

        report_json_path = root / "image_generation_report.json"
        quality_summary_path = root / "image_quality_summary.json"
        markdown_summary_path = root / "image_pipeline_summary.md"

        synced_paths = self._sync_primary_images(bundle)
        exported_map: dict[str, str] = {
            "image_generation_report_json": str(report_json_path),
            "image_quality_summary_json": str(quality_summary_path),
            "image_pipeline_summary_md": str(markdown_summary_path),
            **{key: str(path) for key, path in synced_paths.items()},
        }
        updated_report = bundle.report.model_copy(update={"exported_files": exported_map})
        bundle.report = updated_report

        atomic_write_json(
            report_json_path,
            {
                "report": updated_report.model_dump(mode="json"),
                "sku_results": [r.model_dump(mode="json") for r in bundle.results],
            },
        )

        qa_entries: list[dict[str, object]] = []
        for res in bundle.results:
            for qr in res.quality_reports:
                qa_entries.append(qr.model_dump(mode="json"))

        avg_quality = (
            round(sum(float(entry["quality_score"]) for entry in qa_entries) / len(qa_entries), 2)
            if qa_entries
            else 0.0
        )
        avg_fidelity = (
            round(sum(float(entry["fidelity_score"]) for entry in qa_entries) / len(qa_entries), 2)
            if qa_entries
            else 0.0
        )

        atomic_write_json(
            quality_summary_path,
            {
                "generated_at_utc": updated_report.generated_at_utc.isoformat(),
                "dry_run": updated_report.dry_run,
                "total_variants_evaluated": len(qa_entries),
                "approved_count": updated_report.approved_count,
                "needs_review_count": updated_report.needs_review_count,
                "rejected_count": updated_report.rejected_count,
                "failed_count": updated_report.failed_count,
                "average_quality_score": avg_quality,
                "average_fidelity_score": avg_fidelity,
                "per_variant_reports": qa_entries,
            },
        )

        md_text = self._render_markdown_summary(
            bundle=bundle, avg_quality=avg_quality, avg_fidelity=avg_fidelity
        )
        atomic_write_text(markdown_summary_path, md_text)

        return {
            "image_generation_report_json": report_json_path,
            "image_quality_summary_json": quality_summary_path,
            "image_pipeline_summary_md": markdown_summary_path,
            **synced_paths,
        }

    def _sync_primary_images(self, bundle: ImagePipelineBundle) -> dict[str, Path]:
        """Synchronize primary generated lifestyle images into top-level IMAGE_DIR named by SKU."""
        sync_dir = Path(self._settings.image_dir)
        sync_dir.mkdir(parents=True, exist_ok=True)
        synced: dict[str, Path] = {}

        for res in bundle.results:
            if res.status != ImageStatus.SUCCESS:
                continue
            if not res.generated_image_path:
                continue
            src_path = Path(res.generated_image_path)
            if not src_path.is_file():
                continue

            safe_sku = sanitize_sku_for_path(res.sku)
            suffix = src_path.suffix.lower() or ".jpg"
            dest_path = safe_resolve_child(sync_dir, f"{safe_sku}{suffix}")
            for existing in sync_dir.glob(f"{safe_sku}.*"):
                if (
                    existing.is_file()
                    and existing.name != dest_path.name
                    and existing.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                ):
                    existing.unlink(missing_ok=True)
            atomic_write_bytes(dest_path, src_path.read_bytes())
            synced[f"synced_sku_image_{safe_sku}"] = dest_path

        if synced:
            self._logger.info(
                "Synchronized %d primary SKU lifestyle image(s) to '%s'.",
                len(synced),
                sync_dir,
            )
        return synced

    @staticmethod
    def _render_markdown_summary(
        *,
        bundle: ImagePipelineBundle,
        avg_quality: float,
        avg_fidelity: float,
    ) -> str:
        rep = bundle.report
        exec_mode = "Dry Run (Deterministic Composite)" if rep.dry_run else "Live AI Generation"
        analysis_label = rep.analysis_model_used or "Deterministic Pillow"
        qa_dist = (
            f"{rep.approved_count} / {rep.needs_review_count} / "
            f"{rep.rejected_count} / {rep.failed_count}"
        )
        lines = [
            "# M04 Lifestyle Image Generation & QA Summary",
            "",
            f"- **Generated (UTC):** {rep.generated_at_utc.isoformat()}",
            f"- **Execution Mode:** {exec_mode}",
            f"- **Image Model:** `{rep.image_model_used or 'N/A'}`",
            f"- **Analysis / Vision QA Model:** `{analysis_label}`",
            f"- **Vendor Products Discovered:** {rep.vendor_products_discovered}",
            f"- **Eligible Products Processed in Run:** {rep.eligible_products}",
            f"- **Valid Source Images:** {rep.valid_source_images} "
            f"(Source Failures: {rep.source_image_failures})",
            f"- **SKUs Succeeded / Skipped / Failed:** "
            f"{rep.products_processed} / {rep.products_skipped} / {rep.products_failed}",
            f"- **Variants Generated:** {rep.variants_generated}",
            f"- **QA Distribution (Approved / Needs Review / Rejected / Failed):** {qa_dist}",
            f"- **Average Quality / Fidelity Score:** {avg_quality:.2f} / {avg_fidelity:.2f}",
            f"- **Cache Hits / Misses:** {rep.cache_hits} / {rep.cache_misses}",
            f"- **Total Retries:** {rep.total_retries}",
            f"- **Estimated Cloudflare Neurons:** {rep.total_estimated_neurons or 'N/A'}",
            f"- **Duration:** {rep.total_duration_ms} ms "
            f"(Avg Variant Gen: {rep.avg_generation_time_ms} ms)",
            "",
            "## Per-SKU Results",
            "",
            "| SKU | Status | QA Overall | Variants | Output Root |",
            "| :--- | :--- | :--- | ---: | :--- |",
        ]
        for res in bundle.results:
            overall = res.overall_approval_status.value if res.overall_approval_status else "N/A"
            out_hint = res.generated_image_path or (res.error_or_skip_reason or "N/A")
            row = (
                f"| `{res.sku}` | `{res.status.value}` | `{overall}` | "
                f"{len(res.variants)} | `{out_hint}` |"
            )
            lines.append(row)
        lines.append("")
        return "\n".join(lines)
