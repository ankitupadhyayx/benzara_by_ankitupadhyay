"""M09 Consolidated Final Report & Artifact Manifest Exporter."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from config import AppSettings
from schemas import (
    ArtifactManifestEntry,
    BusinessInsight,
    CompetitorPipelineReport,
    CompetitorResearchReport,
    CompetitorStatus,
    ContentPipelineReport,
    ContentStatus,
    DataCleaningReport,
    ExecutionStatus,
    ImageGenerationResult,
    ImagePipelineReport,
    ImageQAApprovalStatus,
    ImageStatus,
    IngestionResult,
    IngestionStatus,
    OverallPipelineStatus,
    PipelineExecutionReport,
    PipelineState,
    PipelineStateSnapshot,
    ProductContent,
    SalesAnalyticsReport,
    SalesPipelineReport,
    SKUExecutionStatus,
    StageExecutionSummary,
    VendorProduct,
)
from services.source_image_service import sanitize_sku_for_path
from utils.file_io import atomic_write_json, atomic_write_text

_ARTIFACT_TYPE_BY_SUFFIX: dict[str, str] = {
    ".json": "json",
    ".csv": "csv",
    ".md": "markdown",
    ".parquet": "parquet",
    ".png": "image_png",
    ".jpg": "image_jpeg",
    ".jpeg": "image_jpeg",
    ".webp": "image_webp",
    ".log": "log",
}


@dataclass(frozen=True)
class ConsolidatedExportResult:
    """In-memory return bundle from ConsolidatedReportExporter."""

    execution_report: PipelineExecutionReport
    state_snapshot: PipelineStateSnapshot | None
    artifact_manifest: list[ArtifactManifestEntry]
    final_report_payload: dict[str, Any]
    exported_files: dict[str, str]


def _normalized_stage_label(status: ExecutionStatus) -> str:
    if status == ExecutionStatus.PARTIAL:
        return "PARTIAL_SUCCESS"
    return status.value.upper()


def _to_relative_path(path: Path, base_dir: Path) -> str:
    resolved_path = path.resolve()
    resolved_base = base_dir.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        try:
            return Path(os.path.relpath(resolved_path, resolved_base)).as_posix()
        except ValueError:
            return resolved_path.as_posix()


def _detect_artifact_type(path: Path, logical_key: str = "") -> str:
    suffix = path.suffix.lower()
    if suffix == ".png" and "charts" in path.as_posix().lower():
        return "chart_png"
    if "checkpoint" in logical_key.lower() or "checkpoints/" in path.as_posix().lower():
        return "checkpoint_json"
    return _ARTIFACT_TYPE_BY_SUFFIX.get(suffix, "file")


def _parse_iso_datetime(value: str | None) -> datetime:
    if value:
        try:
            parsed = datetime.fromisoformat(value)
            if parsed.tzinfo is None:
                return parsed.replace(tzinfo=UTC)
            return parsed
        except ValueError:
            pass
    return datetime.now(UTC)


class ConsolidatedReportExporter:
    """Assembles and atomically writes all 7 M09 consolidated final deliverables."""

    def __init__(self, settings: AppSettings, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.report_exporter")

    def export(
        self,
        state: PipelineState,
        *,
        output_dir: Path | None = None,
    ) -> ConsolidatedExportResult:
        """Build consolidated summaries, validate contracts, and write output/final_report/."""
        base_output_dir = Path(output_dir) if output_dir is not None else self._settings.output_dir
        final_dir = base_output_dir / "final_report"
        final_dir.mkdir(parents=True, exist_ok=True)

        now_utc = datetime.now(UTC)
        started_at_utc = _parse_iso_datetime(state.get("started_at_utc"))
        if now_utc < started_at_utc:
            now_utc = started_at_utc

        dry_run = state.get("execution_mode", "live") == "dry_run"
        run_id = state.get("run_id") or f"run-{now_utc.strftime('%Y%m%d%H%M%S')}"
        input_path = state.get("input_path") or ""

        ingestion_result = state.get("ingestion_result")
        cleaning_report = state.get("cleaning_report")
        vendor_products: list[VendorProduct] = list(state.get("vendor_products") or [])
        content_results: list[ProductContent] = list(state.get("content_results") or [])
        content_report: ContentPipelineReport | None = state.get("content_report")
        image_results: list[ImageGenerationResult] = list(state.get("image_results") or [])
        image_report: ImagePipelineReport | None = state.get("image_report")
        competitor_reports: list[CompetitorResearchReport] = list(
            state.get("competitor_reports") or []
        )
        competitor_summary: CompetitorPipelineReport | None = state.get(
            "competitor_pipeline_report"
        )
        sales_analytics_report: SalesAnalyticsReport | None = state.get("sales_analytics_report")
        sales_pipeline_report: SalesPipelineReport | None = state.get("sales_pipeline_report")
        sales_metrics = state.get("sales_metrics")
        insights: list[BusinessInsight] = list(state.get("insights") or [])
        stage_summaries: list[StageExecutionSummary] = list(state.get("stage_summaries") or [])
        warnings: list[str] = list(state.get("warnings") or [])
        errors = list(state.get("errors") or [])

        # Merge stage exported file maps safely collected across parallel branches
        merged_stage_exports: dict[str, str] = {}
        for export_map in state.get("exported_files_by_stage") or []:
            if isinstance(export_map, dict):
                merged_stage_exports.update({str(k): str(v) for k, v in export_map.items()})
        if state.get("output_paths"):
            merged_stage_exports.update({str(k): str(v) for k, v in state["output_paths"].items()})

        sku_statuses, sku_csv_rows = self._build_sku_matrix(
            vendor_products=vendor_products,
            ingestion_result=ingestion_result,
            content_results=content_results,
            image_results=image_results,
            competitor_reports=competitor_reports,
            dry_run=dry_run,
            base_output_dir=base_output_dir,
        )

        overall_status = self._determine_overall_status(
            state=state,
            stage_summaries=stage_summaries,
            sku_statuses=sku_statuses,
        )

        failed_and_skipped = self._build_failed_and_skipped_records(
            stage_summaries=stage_summaries,
            sku_statuses=sku_statuses,
            ingestion_result=ingestion_result,
            content_results=content_results,
            image_results=image_results,
            competitor_reports=competitor_reports,
            errors=errors,
        )

        usage_and_cost = self._build_api_usage_and_cost(
            dry_run=dry_run,
            stage_summaries=stage_summaries,
            content_report=content_report,
            image_report=image_report,
            competitor_summary=competitor_summary,
            sales_pipeline_report=sales_pipeline_report,
        )

        provenance_summary = self._build_provenance_and_assumptions(
            dry_run=dry_run,
            stage_summaries=stage_summaries,
            content_results=content_results,
            image_results=image_results,
            image_report=image_report,
            competitor_summary=competitor_summary,
            sales_pipeline_report=sales_pipeline_report,
            ingestion_result=ingestion_result,
        )

        totals = self._build_totals(
            vendor_products=vendor_products,
            sku_statuses=sku_statuses,
            content_results=content_results,
            image_results=image_results,
            competitor_reports=competitor_reports,
            sales_pipeline_report=sales_pipeline_report,
            insights=insights,
            stage_summaries=stage_summaries,
        )

        duration_summary = {
            "total_pipeline_duration_ms": int((now_utc - started_at_utc).total_seconds() * 1000),
            "stage_durations_ms": {s.stage_name: s.duration_ms for s in stage_summaries},
        }

        # Write Stage 1 supporting exports first so final manifest captures only verified files
        sku_csv_path = final_dir / "sku_execution_summary.csv"
        stage_csv_path = final_dir / "stage_execution_summary.csv"
        dq_summary_path = final_dir / "data_quality_summary.json"
        insights_json_path = final_dir / "business_insights.json"
        report_json_path = final_dir / "final_pipeline_report.json"
        report_md_path = final_dir / "final_pipeline_report.md"
        manifest_json_path = final_dir / "artifact_manifest.json"

        self._write_sku_csv(sku_csv_path, sku_csv_rows)
        self._write_stage_csv(stage_csv_path, stage_summaries, dry_run=dry_run)

        dq_payload = self._build_data_quality_summary(
            now_utc=now_utc,
            run_id=run_id,
            ingestion_result=ingestion_result,
            cleaning_report=cleaning_report,
            content_results=content_results,
            image_report=image_report,
            image_results=image_results,
            competitor_reports=competitor_reports,
            sales_analytics_report=sales_analytics_report,
        )
        atomic_write_json(dq_summary_path, dq_payload)

        insights_payload = self._build_consolidated_insights_payload(
            now_utc=now_utc,
            run_id=run_id,
            dry_run=dry_run,
            sales_analytics_report=sales_analytics_report,
            insights=insights,
            competitor_reports=competitor_reports,
        )
        atomic_write_json(insights_json_path, insights_payload)

        existing_artifacts_preview = self._collect_verified_artifacts(
            base_output_dir=base_output_dir,
            merged_stage_exports=merged_stage_exports,
            input_path=Path(input_path) if input_path else None,
            content_results=content_results,
            image_results=image_results,
            competitor_reports=competitor_reports,
            sales_analytics_report=sales_analytics_report,
            state=state,
            dry_run=dry_run,
            now_utc=now_utc,
            extra_final_files=[
                ("final_sku_execution_summary_csv", sku_csv_path, "M09_FINAL_REPORT", None),
                ("final_stage_execution_summary_csv", stage_csv_path, "M09_FINAL_REPORT", None),
                ("final_data_quality_summary_json", dq_summary_path, "M09_FINAL_REPORT", None),
                ("final_business_insights_json", insights_json_path, "M09_FINAL_REPORT", None),
            ],
        )

        # Build finalized PipelineExecutionReport (with deterministic artifact list) BEFORE writing
        pre_manifest_rels = [entry.relative_path for entry in existing_artifacts_preview]
        for final_cand in (report_json_path, report_md_path, manifest_json_path):
            cand_rel = _to_relative_path(final_cand, base_output_dir)
            if cand_rel not in pre_manifest_rels:
                pre_manifest_rels.append(cand_rel)

        execution_report = PipelineExecutionReport(
            run_id=run_id,
            started_at_utc=started_at_utc,
            completed_at_utc=now_utc,
            input_file=input_path or "UNSPECIFIED",
            overall_status=overall_status,
            sku_statuses=sku_statuses,
            stage_summaries=stage_summaries,
            totals=totals,
            config_snapshot=self._settings.safe_summary(),
            warnings=warnings,
            generated_artifacts=pre_manifest_rels,
        )

        report_payload = self._build_final_report_payload(
            execution_report=execution_report,
            state=state,
            dry_run=dry_run,
            base_output_dir=base_output_dir,
            ingestion_result=ingestion_result,
            cleaning_report=cleaning_report,
            content_results=content_results,
            content_report=content_report,
            image_results=image_results,
            image_report=image_report,
            competitor_reports=competitor_reports,
            competitor_summary=competitor_summary,
            sales_analytics_report=sales_analytics_report,
            sales_pipeline_report=sales_pipeline_report,
            insights=insights,
            failed_and_skipped=failed_and_skipped,
            usage_and_cost=usage_and_cost,
            duration_summary=duration_summary,
            provenance_summary=provenance_summary,
            dq_payload=dq_payload,
            final_paths={
                "final_pipeline_report_json": _to_relative_path(report_json_path, base_output_dir),
                "final_pipeline_report_md": _to_relative_path(report_md_path, base_output_dir),
                "sku_execution_summary_csv": _to_relative_path(sku_csv_path, base_output_dir),
                "stage_execution_summary_csv": _to_relative_path(stage_csv_path, base_output_dir),
                "artifact_manifest_json": _to_relative_path(manifest_json_path, base_output_dir),
                "data_quality_summary_json": _to_relative_path(dq_summary_path, base_output_dir),
                "business_insights_json": _to_relative_path(insights_json_path, base_output_dir),
            },
        )

        atomic_write_json(report_json_path, report_payload)
        md_text = self._render_final_markdown(report_payload)
        atomic_write_text(report_md_path, md_text)

        self._logger.info(
            "M09 consolidated final report exported to '%s' (overall_status=%s).",
            final_dir,
            overall_status.value,
        )

        # Scan disk LAST so every byte size (including final JSON/MD and log) is immutable
        final_manifest = self._collect_verified_artifacts(
            base_output_dir=base_output_dir,
            merged_stage_exports=merged_stage_exports,
            input_path=Path(input_path) if input_path else None,
            content_results=content_results,
            image_results=image_results,
            competitor_reports=competitor_reports,
            sales_analytics_report=sales_analytics_report,
            state=state,
            dry_run=dry_run,
            now_utc=now_utc,
            extra_final_files=[
                ("final_pipeline_report_json", report_json_path, "M09_FINAL_REPORT", None),
                ("final_pipeline_report_md", report_md_path, "M09_FINAL_REPORT", None),
                ("final_sku_execution_summary_csv", sku_csv_path, "M09_FINAL_REPORT", None),
                ("final_stage_execution_summary_csv", stage_csv_path, "M09_FINAL_REPORT", None),
                ("final_data_quality_summary_json", dq_summary_path, "M09_FINAL_REPORT", None),
                ("final_business_insights_json", insights_json_path, "M09_FINAL_REPORT", None),
            ],
        )

        atomic_write_json(
            manifest_json_path,
            {
                "run_id": run_id,
                "generated_at_utc": now_utc.isoformat(),
                "execution_mode": "dry_run" if dry_run else "live",
                "output_root": str(base_output_dir),
                "total_verified_artifacts": len(final_manifest),
                "artifacts": [entry.model_dump(mode="json") for entry in final_manifest],
            },
        )

        state_snapshot: PipelineStateSnapshot | None = None
        if cleaning_report is not None:
            state_snapshot = PipelineStateSnapshot(
                run_id=run_id,
                input_path=input_path or "UNSPECIFIED",
                cleaning_report=cleaning_report,
                vendor_products=vendor_products,
                content_results=content_results,
                image_results=image_results,
                competitor_results=list(state.get("competitor_results") or []),
                sales_metrics=sales_metrics,
                insights=insights,
                execution_report=execution_report,
            )

        exported_files = {
            "final_pipeline_report_json": str(report_json_path),
            "final_pipeline_report_md": str(report_md_path),
            "sku_execution_summary_csv": str(sku_csv_path),
            "stage_execution_summary_csv": str(stage_csv_path),
            "artifact_manifest_json": str(manifest_json_path),
            "data_quality_summary_json": str(dq_summary_path),
            "business_insights_json": str(insights_json_path),
        }
        return ConsolidatedExportResult(
            execution_report=execution_report,
            state_snapshot=state_snapshot,
            artifact_manifest=final_manifest,
            final_report_payload=report_payload,
            exported_files=exported_files,
        )

    def _build_sku_matrix(
        self,
        *,
        vendor_products: list[VendorProduct],
        ingestion_result: IngestionResult | None,
        content_results: list[ProductContent],
        image_results: list[ImageGenerationResult],
        competitor_reports: list[CompetitorResearchReport],
        dry_run: bool,
        base_output_dir: Path,
    ) -> tuple[list[SKUExecutionStatus], list[dict[str, str]]]:
        content_by_sku = {c.sku: c for c in content_results}
        image_by_sku = {i.sku: i for i in image_results}
        comp_by_sku = {r.sku: r for r in competitor_reports}

        sku_statuses: list[SKUExecutionStatus] = []
        csv_rows: list[dict[str, str]] = []
        seen_skus: set[str] = set()

        for prod in vendor_products:
            if prod.sku in seen_skus:
                continue
            seen_skus.add(prod.sku)

            c_item = content_by_sku.get(prod.sku)
            c_status, c_note = self._map_content_sku_status(c_item)

            i_item = image_by_sku.get(prod.sku)
            i_status, i_note = self._map_image_sku_status(i_item)

            comp_item = comp_by_sku.get(prod.sku)
            comp_status, comp_note = self._map_competitor_sku_status(comp_item)

            overall_sku = self._roll_up_sku_status(
                content_status=c_status,
                image_status=i_status,
                competitor_status=comp_status,
            )

            artifact_refs = self._collect_sku_artifact_refs(
                base_output_dir=base_output_dir,
                c_item=c_item,
                i_item=i_item,
                comp_item=comp_item,
                image_dir=self._settings.image_dir,
            )
            notes = [n for n in (c_note, i_note, comp_note) if n]
            failure_reasons = self._collect_sku_failures(
                c_item=c_item,
                i_item=i_item,
                comp_item=comp_item,
                c_status=c_status,
                i_status=i_status,
                comp_status=comp_status,
            )
            provenance = self._sku_provenance_label(
                dry_run=dry_run,
                c_item=c_item,
                i_item=i_item,
                comp_item=comp_item,
            )

            sku_statuses.append(
                SKUExecutionStatus(
                    sku=prod.sku,
                    ingestion_status=IngestionStatus.SUCCESS,
                    content_status=c_status,
                    image_status=i_status,
                    competitor_status=comp_status,
                    overall_sku_status=overall_sku,
                    notes=notes,
                )
            )
            csv_rows.append(
                {
                    "sku": prod.sku,
                    "masked_sku": prod.masked_sku,
                    "ingestion_status": "SUCCESS",
                    "content_status": _normalized_stage_label(c_status),
                    "image_status": _normalized_stage_label(i_status),
                    "competitor_research_status": _normalized_stage_label(comp_status),
                    "overall_sku_status": _normalized_stage_label(overall_sku),
                    "provenance": provenance,
                    "generated_artifact_references": "; ".join(artifact_refs),
                    "failure_reason": "; ".join(failure_reasons),
                    "notes": " | ".join(notes),
                }
            )

        # Record quarantined invalid vendor records if ingestion caught malformed rows
        if ingestion_result is not None:
            for invalid in ingestion_result.vendor_dataset.invalid_records:
                raw_sku = str(invalid.raw_sku or f"ROW_{invalid.source_row_index}").strip()
                if not raw_sku or raw_sku in seen_skus:
                    raw_sku = f"QUARANTINED_ROW_{invalid.source_row_index}"
                if raw_sku in seen_skus:
                    continue
                seen_skus.add(raw_sku)
                reason = "; ".join(invalid.error_reasons)
                sku_statuses.append(
                    SKUExecutionStatus(
                        sku=raw_sku,
                        ingestion_status=IngestionStatus.FAILED,
                        content_status=ExecutionStatus.SKIPPED,
                        image_status=ExecutionStatus.SKIPPED,
                        competitor_status=ExecutionStatus.SKIPPED,
                        overall_sku_status=ExecutionStatus.FAILED,
                        notes=[f"Quarantined during M02 ingestion: {reason}"],
                    )
                )
                csv_rows.append(
                    {
                        "sku": raw_sku,
                        "masked_sku": "",
                        "ingestion_status": "FAILED",
                        "content_status": "SKIPPED",
                        "image_status": "SKIPPED",
                        "competitor_research_status": "SKIPPED",
                        "overall_sku_status": "FAILED",
                        "provenance": "DETERMINISTIC_LOCAL",
                        "generated_artifact_references": "",
                        "failure_reason": reason,
                        "notes": f"Quarantined row {invalid.source_row_index}",
                    }
                )

        return sku_statuses, csv_rows

    @staticmethod
    def _map_content_sku_status(item: ProductContent | None) -> tuple[ExecutionStatus, str | None]:
        if item is None:
            return ExecutionStatus.SKIPPED, "Content stage did not produce output for SKU."
        if item.status == ContentStatus.SUCCESS:
            prefix = "Cached" if item.cache_hit else "Generated"
            return ExecutionStatus.SUCCESS, f"Content {prefix}"
        if item.status == ContentStatus.NEEDS_REVIEW:
            reason = item.review_reasons[0] if item.review_reasons else "Flagged for human review"
            return ExecutionStatus.PARTIAL, f"Content NEEDS_REVIEW: {reason}"
        return ExecutionStatus.FAILED, f"Content FAILED: {item.error_message or 'Unknown error'}"

    @staticmethod
    def _map_image_sku_status(
        item: ImageGenerationResult | None,
    ) -> tuple[ExecutionStatus, str | None]:
        if item is None:
            return ExecutionStatus.SKIPPED, "Image stage did not target SKU."
        if item.status == ImageStatus.SUCCESS:
            qa_lbl = (
                item.overall_approval_status.value if item.overall_approval_status else "PROCESSED"
            )
            return ExecutionStatus.SUCCESS, f"Image {qa_lbl} ({len(item.variants)} variant(s))"
        if item.status == ImageStatus.SKIPPED:
            return ExecutionStatus.SKIPPED, f"Image SKIPPED: {item.error_or_skip_reason}"
        return ExecutionStatus.FAILED, f"Image FAILED: {item.error_or_skip_reason}"

    @staticmethod
    def _map_competitor_sku_status(
        item: CompetitorResearchReport | None,
    ) -> tuple[ExecutionStatus, str | None]:
        if item is None:
            return ExecutionStatus.SKIPPED, "Competitor research not targeted for SKU."
        if item.status == CompetitorStatus.SUCCESS:
            cnt = item.price_comparison.comparable_verified_prices_count
            return ExecutionStatus.SUCCESS, f"Competitor verified ({cnt} comparable prices)"
        if item.status == CompetitorStatus.PARTIAL:
            return ExecutionStatus.PARTIAL, "Competitor PARTIAL verification"
        if item.status == CompetitorStatus.SKIPPED:
            note = item.warnings[0] if item.warnings else "Competitor research skipped cleanly"
            return ExecutionStatus.SKIPPED, note
        err = item.errors[0] if item.errors else "Competitor research failed/unavailable"
        return ExecutionStatus.UNAVAILABLE, f"Competitor UNAVAILABLE: {err}"

    @staticmethod
    def _roll_up_sku_status(
        *,
        content_status: ExecutionStatus,
        image_status: ExecutionStatus,
        competitor_status: ExecutionStatus,
    ) -> ExecutionStatus:
        statuses = (content_status, image_status, competitor_status)
        if all(s == ExecutionStatus.SUCCESS for s in statuses):
            return ExecutionStatus.SUCCESS
        if all(
            s in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE, ExecutionStatus.SKIPPED)
            for s in statuses
        ):
            if any(s in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE) for s in statuses):
                return ExecutionStatus.FAILED
            return ExecutionStatus.PARTIAL
        return ExecutionStatus.PARTIAL

    @staticmethod
    def _collect_sku_artifact_refs(
        *,
        base_output_dir: Path,
        c_item: ProductContent | None,
        i_item: ImageGenerationResult | None,
        comp_item: CompetitorResearchReport | None,
        image_dir: Path | None = None,
    ) -> list[str]:
        candidates: list[Path] = []
        if c_item is not None and c_item.status != ContentStatus.FAILED:
            p = base_output_dir / "product_content.json"
            if p.is_file():
                candidates.append(p)
        if i_item is not None:
            for maybe in (
                i_item.local_source_path,
                i_item.generated_image_path,
                i_item.metadata_path,
                i_item.quality_report_path,
            ):
                if maybe and Path(maybe).is_file():
                    candidates.append(Path(maybe))
            for variant in i_item.variants:
                if variant.output_path and Path(variant.output_path).is_file():
                    candidates.append(Path(variant.output_path))
            if image_dir is not None and i_item.generated_image_path:
                suffix = Path(i_item.generated_image_path).suffix.lower() or ".jpg"
                synced_cand = Path(image_dir) / f"{sanitize_sku_for_path(i_item.sku)}{suffix}"
                if synced_cand.is_file():
                    candidates.append(synced_cand)
        if comp_item is not None:
            comp_dir = (
                base_output_dir / "competitor_research" / sanitize_sku_for_path(comp_item.sku)
            )
            if comp_dir.is_dir():
                for fname in ("research_profile.json", "price_comparison.json"):
                    cand = comp_dir / fname
                    if cand.is_file():
                        candidates.append(cand)

        seen: set[str] = set()
        rels: list[str] = []
        for path in candidates:
            rel = _to_relative_path(path, base_output_dir)
            if rel not in seen:
                seen.add(rel)
                rels.append(rel)
        return rels

    @staticmethod
    def _collect_sku_failures(
        *,
        c_item: ProductContent | None,
        i_item: ImageGenerationResult | None,
        comp_item: CompetitorResearchReport | None,
        c_status: ExecutionStatus,
        i_status: ExecutionStatus,
        comp_status: ExecutionStatus,
    ) -> list[str]:
        reasons: list[str] = []
        if c_status == ExecutionStatus.FAILED and c_item is not None and c_item.error_message:
            reasons.append(f"content: {c_item.error_message}")
        elif c_status == ExecutionStatus.PARTIAL and c_item is not None and c_item.review_reasons:
            reasons.append(f"content_review: {c_item.review_reasons[0]}")
        if (
            i_status == ExecutionStatus.FAILED
            and i_item is not None
            and i_item.error_or_skip_reason
        ):
            reasons.append(f"images: {i_item.error_or_skip_reason}")
        if (
            comp_status in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE)
            and comp_item is not None
        ):
            msg = (
                comp_item.errors[0]
                if comp_item.errors
                else (comp_item.warnings[0] if comp_item.warnings else "unavailable")
            )
            reasons.append(f"competitors: {msg}")
        return reasons

    @staticmethod
    def _sku_provenance_label(
        *,
        dry_run: bool,
        c_item: ProductContent | None,
        i_item: ImageGenerationResult | None,
        comp_item: CompetitorResearchReport | None,
    ) -> str:
        tags: list[str] = []
        if c_item is not None:
            tags.append(
                "content:CACHED"
                if c_item.cache_hit
                else ("content:MOCKED_DRY_RUN" if dry_run else "content:LIVE_GEMINI")
            )
        if i_item is not None:
            has_cached_v = any(v.cache_hit for v in i_item.variants)
            tags.append(
                "image:CACHED"
                if has_cached_v
                else (
                    "image:MOCKED_DRY_RUN_COMPOSITE"
                    if dry_run
                    else (
                        "image:LIVE_GEMINI"
                        if i_item.status == ImageStatus.SUCCESS
                        else f"image:{i_item.status.value.upper()}"
                    )
                )
            )
        if comp_item is not None:
            tags.append(
                "competitors:DRY_RUN_OFFLINE"
                if dry_run
                else f"competitors:{comp_item.status.value.upper()}"
            )
        return "; ".join(tags) if tags else "DETERMINISTIC_LOCAL"

    @staticmethod
    def _determine_overall_status(
        *,
        state: PipelineState,
        stage_summaries: list[StageExecutionSummary],
        sku_statuses: list[SKUExecutionStatus],
    ) -> OverallPipelineStatus:
        if not state.get("ingestion_succeeded", False) or state.get("cleaning_report") is None:
            return OverallPipelineStatus.FAILED

        v_status = state.get("vendor_branch_status")
        s_status = state.get("sales_branch_status")
        if v_status == ExecutionStatus.FAILED and s_status == ExecutionStatus.FAILED:
            return OverallPipelineStatus.FAILED

        if any(
            s.status
            in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE, ExecutionStatus.PARTIAL)
            for s in stage_summaries
        ):
            return OverallPipelineStatus.PARTIAL_SUCCESS

        if v_status in (ExecutionStatus.FAILED, ExecutionStatus.PARTIAL) or s_status in (
            ExecutionStatus.FAILED,
            ExecutionStatus.PARTIAL,
            ExecutionStatus.UNAVAILABLE,
        ):
            return OverallPipelineStatus.PARTIAL_SUCCESS

        if any(entry.ingestion_status == IngestionStatus.FAILED for entry in sku_statuses):
            return OverallPipelineStatus.PARTIAL_SUCCESS

        return OverallPipelineStatus.SUCCESS

    @staticmethod
    def _build_failed_and_skipped_records(
        *,
        stage_summaries: list[StageExecutionSummary],
        sku_statuses: list[SKUExecutionStatus],
        ingestion_result: IngestionResult | None,
        content_results: list[ProductContent],
        image_results: list[ImageGenerationResult],
        competitor_reports: list[CompetitorResearchReport],
        errors: list[Any],
    ) -> dict[str, Any]:
        failed_stages = [
            {
                "stage_name": s.stage_name,
                "status": _normalized_stage_label(s.status),
                "error_summary": s.error_summary,
            }
            for s in stage_summaries
            if s.status in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE)
        ]
        skipped_stages = [
            {
                "stage_name": s.stage_name,
                "status": _normalized_stage_label(s.status),
                "reason": s.error_summary,
            }
            for s in stage_summaries
            if s.status == ExecutionStatus.SKIPPED
        ]
        quarantined_vendor_rows = (
            [
                {
                    "source_row_index": inv.source_row_index,
                    "raw_sku": inv.raw_sku,
                    "error_reasons": inv.error_reasons,
                }
                for inv in ingestion_result.vendor_dataset.invalid_records
            ]
            if ingestion_result is not None
            else []
        )
        failed_or_partial_skus = [
            {
                "sku": s.sku,
                "content_status": _normalized_stage_label(s.content_status),
                "image_status": _normalized_stage_label(s.image_status),
                "competitor_status": _normalized_stage_label(s.competitor_status),
                "overall_sku_status": _normalized_stage_label(s.overall_sku_status),
                "notes": s.notes,
            }
            for s in sku_statuses
            if any(
                st in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE, ExecutionStatus.PARTIAL)
                for st in (
                    s.content_status,
                    s.image_status,
                    s.competitor_status,
                    s.overall_sku_status,
                )
            )
        ]
        skipped_sku_operations = {
            "content_skipped_or_review": [
                c.sku
                for c in content_results
                if c.status in (ContentStatus.FAILED, ContentStatus.NEEDS_REVIEW)
            ],
            "images_skipped": [
                {"sku": i.sku, "reason": i.error_or_skip_reason}
                for i in image_results
                if i.status == ImageStatus.SKIPPED
            ],
            "images_failed": [
                {"sku": i.sku, "reason": i.error_or_skip_reason}
                for i in image_results
                if i.status == ImageStatus.FAILED
            ],
            "competitors_skipped": [
                {"sku": r.sku, "reason": r.warnings[0] if r.warnings else "skipped"}
                for r in competitor_reports
                if r.status == CompetitorStatus.SKIPPED
            ],
            "competitors_failed": [
                {"sku": r.sku, "errors": r.errors}
                for r in competitor_reports
                if r.status == CompetitorStatus.FAILED
            ],
        }
        return {
            "failed_stages": failed_stages,
            "skipped_stages": skipped_stages,
            "quarantined_vendor_rows": quarantined_vendor_rows,
            "failed_or_partial_skus": failed_or_partial_skus,
            "skipped_sku_operations": skipped_sku_operations,
            "error_events": [e.model_dump(mode="json") for e in errors],
        }

    @staticmethod
    def _build_api_usage_and_cost(
        *,
        dry_run: bool,
        stage_summaries: list[StageExecutionSummary],
        content_report: ContentPipelineReport | None,
        image_report: ImagePipelineReport | None,
        competitor_summary: CompetitorPipelineReport | None,
        sales_pipeline_report: SalesPipelineReport | None,
    ) -> dict[str, Any]:
        total_prompt = sum(s.prompt_tokens for s in stage_summaries)
        total_output = sum(s.output_tokens for s in stage_summaries)
        total_tokens = sum(s.total_tokens for s in stage_summaries)

        cost_values: list[Decimal] = []
        for val in (
            content_report.estimated_cost_usd if content_report else None,
            image_report.estimated_cost_usd if image_report else None,
            competitor_summary.estimated_cost_usd if competitor_summary else None,
            sales_pipeline_report.estimated_cost_usd if sales_pipeline_report else None,
        ):
            if val is not None:
                cost_values.append(Decimal(str(val)))

        total_cost = (
            str(sum(cost_values, Decimal("0")).quantize(Decimal("0.000001")))
            if cost_values
            else None
        )

        per_stage: dict[str, dict[str, Any]] = {}
        for s in stage_summaries:
            if s.total_tokens > 0 or s.estimated_cost_usd is not None:
                per_stage[s.stage_name] = {
                    "model_used": s.model_used,
                    "prompt_tokens": s.prompt_tokens,
                    "output_tokens": s.output_tokens,
                    "total_tokens": s.total_tokens,
                    "estimated_cost_usd": s.estimated_cost_usd,
                }

        return {
            "execution_mode": "dry_run" if dry_run else "live",
            "paid_calls_executed": not dry_run and total_tokens > 0,
            "prompt_tokens": total_prompt,
            "output_tokens": total_output,
            "total_tokens": total_tokens,
            "cloudflare_estimated_neurons": (
                str(image_report.total_estimated_neurons)
                if image_report and image_report.total_estimated_neurons is not None
                else None
            ),
            "estimated_cost_usd": total_cost,
            "cost_availability_note": (
                "No paid Gemini API calls executed in offline dry-run mode."
                if dry_run
                else (
                    "Exact USD cost calculated only from explicitly configured pricing rates."
                    if total_cost is not None
                    else (
                        "USD pricing rates not configured or no token-billed calls recorded; "
                        "cost is None."
                    )
                )
            ),
            "per_stage_usage": per_stage,
        }

    @staticmethod
    def _build_provenance_and_assumptions(
        *,
        dry_run: bool,
        stage_summaries: list[StageExecutionSummary],
        content_results: list[ProductContent],
        image_results: list[ImageGenerationResult],
        image_report: ImagePipelineReport | None,
        competitor_summary: CompetitorPipelineReport | None,
        sales_pipeline_report: SalesPipelineReport | None,
        ingestion_result: IngestionResult | None,
    ) -> dict[str, Any]:
        cached_content = sum(1 for c in content_results if c.cache_hit)
        cached_variants = sum(1 for r in image_results for v in r.variants if v.cache_hit)
        return {
            "execution_mode": "dry_run" if dry_run else "live",
            "cross_sheet_sku_overlap_count": (
                ingestion_result.cross_sheet_sku_overlap_count
                if ingestion_result is not None
                else 0
            ),
            "stage_provenance": {s.stage_name: s.provenance for s in stage_summaries},
            "cache_reuse_counts": {
                "content_cached_skus": cached_content,
                "image_cached_variants": cached_variants,
                "sales_cache_hit": (
                    sales_pipeline_report.cache_hit if sales_pipeline_report else False
                ),
                "competitor_cache_hits": (
                    competitor_summary.cache_hits if competitor_summary else 0
                ),
            },
            "documented_assumptions": [
                (
                    "Vendor data and sales data share zero overlapping SKUs; "
                    "no cross-sheet SKU join is performed."
                ),
                (
                    "Confirmed sales metrics include ONLY orderStatus='Processed'; "
                    "Cancelled, Pending, and OJ Shipping are excluded cleanly."
                ),
                "Carrier Not Mapped is preserved verbatim inside confirmed shipping analytics.",
                "Currency remains UNSPECIFIED without verified Excel currency metadata.",
                (
                    "Dry-run content/images use local deterministic adapters or verified cached "
                    "artifacts and are labeled MOCKED_DRY_RUN; never claim as live Gemini output."
                ),
            ],
            "image_model_used": image_report.image_model_used if image_report else None,
        }

    @staticmethod
    def _build_totals(
        *,
        vendor_products: list[VendorProduct],
        sku_statuses: list[SKUExecutionStatus],
        content_results: list[ProductContent],
        image_results: list[ImageGenerationResult],
        competitor_reports: list[CompetitorResearchReport],
        sales_pipeline_report: SalesPipelineReport | None,
        insights: list[BusinessInsight],
        stage_summaries: list[StageExecutionSummary],
    ) -> dict[str, int]:
        return {
            "total_vendor_skus": len(vendor_products),
            "sku_status_rows": len(sku_statuses),
            "sku_overall_success": sum(
                1 for s in sku_statuses if s.overall_sku_status == ExecutionStatus.SUCCESS
            ),
            "sku_overall_partial": sum(
                1 for s in sku_statuses if s.overall_sku_status == ExecutionStatus.PARTIAL
            ),
            "sku_overall_failed": sum(
                1 for s in sku_statuses if s.overall_sku_status == ExecutionStatus.FAILED
            ),
            "content_succeeded": sum(
                1 for c in content_results if c.status == ContentStatus.SUCCESS
            ),
            "content_needs_review": sum(
                1 for c in content_results if c.status == ContentStatus.NEEDS_REVIEW
            ),
            "content_failed": sum(1 for c in content_results if c.status == ContentStatus.FAILED),
            "images_succeeded": sum(1 for i in image_results if i.status == ImageStatus.SUCCESS),
            "images_skipped": sum(1 for i in image_results if i.status == ImageStatus.SKIPPED),
            "images_failed": sum(1 for i in image_results if i.status == ImageStatus.FAILED),
            "competitors_succeeded": sum(
                1 for r in competitor_reports if r.status == CompetitorStatus.SUCCESS
            ),
            "competitors_partial": sum(
                1 for r in competitor_reports if r.status == CompetitorStatus.PARTIAL
            ),
            "competitors_skipped": sum(
                1 for r in competitor_reports if r.status == CompetitorStatus.SKIPPED
            ),
            "competitors_failed": sum(
                1 for r in competitor_reports if r.status == CompetitorStatus.FAILED
            ),
            "sales_eligible_rows": (
                sales_pipeline_report.eligible_rows if sales_pipeline_report else 0
            ),
            "sales_insights_generated": len(insights),
            "stages_total": len(stage_summaries),
            "stages_failed": sum(
                1
                for s in stage_summaries
                if s.status in (ExecutionStatus.FAILED, ExecutionStatus.UNAVAILABLE)
            ),
        }

    def _build_data_quality_summary(
        self,
        *,
        now_utc: datetime,
        run_id: str,
        ingestion_result: IngestionResult | None,
        cleaning_report: DataCleaningReport | None,
        content_results: list[ProductContent],
        image_report: ImagePipelineReport | None,
        image_results: list[ImageGenerationResult],
        competitor_reports: list[CompetitorResearchReport],
        sales_analytics_report: SalesAnalyticsReport | None,
    ) -> dict[str, Any]:
        content_grounding_passed = sum(
            1
            for c in content_results
            if c.validation_report is not None and c.validation_report.grounding_passed
        )
        qa_scores = [float(q.quality_score) for r in image_results for q in r.quality_reports]
        avg_img_quality = round(sum(qa_scores) / len(qa_scores), 2) if qa_scores else None
        return {
            "run_id": run_id,
            "generated_at_utc": now_utc.isoformat(),
            "ingestion_cleaning": cleaning_report.model_dump(mode="json")
            if cleaning_report
            else None,
            "workbook_quality_report": (
                ingestion_result.quality_report.model_dump(mode="json")
                if ingestion_result is not None
                else None
            ),
            "content_quality": {
                "total_skus": len(content_results),
                "grounding_passed_count": content_grounding_passed,
                "grounding_failed_count": len(content_results) - content_grounding_passed,
                "succeeded_count": sum(
                    1 for c in content_results if c.status == ContentStatus.SUCCESS
                ),
                "needs_review_count": sum(
                    1 for c in content_results if c.status == ContentStatus.NEEDS_REVIEW
                ),
                "failed_count": sum(1 for c in content_results if c.status == ContentStatus.FAILED),
            },
            "image_quality": {
                "products_processed": image_report.products_processed if image_report else 0,
                "variants_generated": image_report.variants_generated if image_report else 0,
                "approved_count": image_report.approved_count if image_report else 0,
                "needs_review_count": image_report.needs_review_count if image_report else 0,
                "rejected_count": image_report.rejected_count if image_report else 0,
                "failed_count": image_report.failed_count if image_report else 0,
                "average_quality_score": avg_img_quality,
            },
            "competitor_data_quality": {
                "skus_evaluated": len(competitor_reports),
                "total_quality_issues": sum(len(r.data_quality.issues) for r in competitor_reports),
                "per_sku_summaries": [
                    r.data_quality.model_dump(mode="json") for r in competitor_reports
                ],
            },
            "sales_data_quality": (
                sales_analytics_report.data_quality_report.model_dump(mode="json")
                if sales_analytics_report is not None
                else None
            ),
        }

    @staticmethod
    def _build_consolidated_insights_payload(
        *,
        now_utc: datetime,
        run_id: str,
        dry_run: bool,
        sales_analytics_report: SalesAnalyticsReport | None,
        insights: list[BusinessInsight],
        competitor_reports: list[CompetitorResearchReport],
    ) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "generated_at_utc": now_utc.isoformat(),
            "execution_mode": "dry_run" if dry_run else "live",
            "cross_sheet_sku_overlap_count": (
                sales_analytics_report.cross_sheet_sku_overlap_count
                if sales_analytics_report
                else 0
            ),
            "sales_observation_period": (
                sales_analytics_report.overall_metrics.observation_period
                if sales_analytics_report
                else None
            ),
            "currency_verified": (
                sales_analytics_report.overall_metrics.currency_verified
                if sales_analytics_report
                else False
            ),
            "sales_business_insights_count": len(insights),
            "sales_business_insights": [item.model_dump(mode="json") for item in insights],
            "competitor_market_insights": [
                {
                    "sku": rep.sku,
                    "status": rep.status.value,
                    "insights": [ins.model_dump(mode="json") for ins in rep.competitive_insights],
                }
                for rep in competitor_reports
                if rep.competitive_insights
            ],
            "known_limitations": (
                sales_analytics_report.known_limitations if sales_analytics_report else []
            ),
        }

    def _collect_verified_artifacts(
        self,
        *,
        base_output_dir: Path,
        merged_stage_exports: dict[str, str],
        input_path: Path | None,
        content_results: list[ProductContent],
        image_results: list[ImageGenerationResult],
        competitor_reports: list[CompetitorResearchReport],
        sales_analytics_report: SalesAnalyticsReport | None,
        state: PipelineState,
        dry_run: bool,
        now_utc: datetime,
        extra_final_files: list[tuple[str, Path, str, str | None]],
    ) -> list[ArtifactManifestEntry]:
        candidates: list[tuple[str, Path, str, str | None, str, str]] = []

        # Verify source workbook provenance cleanly without requiring relative output nesting
        if input_path and input_path.is_file():
            candidates.append(
                (
                    "source_workbook",
                    input_path,
                    "SOURCE_INPUT",
                    None,
                    "REAL_SOURCE_DATA",
                    "VALID",
                )
            )

        image_by_safe_sku = {sanitize_sku_for_path(r.sku): r for r in image_results}

        # Stage-level exported paths
        for key, raw_p in sorted(merged_stage_exports.items()):
            path = Path(raw_p)
            if key.startswith("synced_sku_image_"):
                safe_sku = key.removeprefix("synced_sku_image_")
                img_match = image_by_safe_sku.get(safe_sku)
                rel_sku = img_match.sku if img_match is not None else safe_sku
                prov, val_st = self._resolve_hero_image_provenance(img_match, dry_run=dry_run)
                candidates.append((key, path, "M04_IMAGES", rel_sku, prov, val_st))
                continue
            stage_label, prov, val_st = self._classify_exported_file(
                key=key,
                path=path,
                dry_run=dry_run,
                content_results=content_results,
                sales_analytics_report=sales_analytics_report,
            )
            candidates.append((key, path, stage_label, None, prov, val_st))

        # Per-SKU image outputs
        for img_res in image_results:
            for m_idx, var in enumerate(img_res.variants, start=1):
                if var.output_path:
                    vp = Path(var.output_path)
                    prov = (
                        "CACHED"
                        if var.cache_hit
                        else ("MOCKED_DRY_RUN" if dry_run else "LIVE_CLOUDFLARE")
                    )
                    val_st = (
                        "VALID"
                        if var.qa_status == ImageQAApprovalStatus.APPROVED
                        else var.qa_status.value.upper()
                    )
                    candidates.append(
                        (
                            f"image_{img_res.sku}_{var.variant_id.value}_{m_idx}",
                            vp,
                            "M04_IMAGES",
                            img_res.sku,
                            prov,
                            val_st,
                        )
                    )
            if img_res.generated_image_path:
                safe_sku = sanitize_sku_for_path(img_res.sku)
                suffix = Path(img_res.generated_image_path).suffix.lower() or ".jpg"
                synced_path = Path(self._settings.image_dir) / f"{safe_sku}{suffix}"
                if synced_path.is_file():
                    prov, val_st = self._resolve_hero_image_provenance(img_res, dry_run=dry_run)
                    candidates.append(
                        (
                            f"synced_sku_image_{safe_sku}",
                            synced_path,
                            "M04_IMAGES",
                            img_res.sku,
                            prov,
                            val_st,
                        )
                    )
            for label, sub_p in (
                ("metadata", img_res.metadata_path),
                ("quality", img_res.quality_report_path),
                ("source", img_res.local_source_path),
            ):
                if sub_p:
                    candidates.append(
                        (
                            f"image_{label}_{img_res.sku}",
                            Path(sub_p),
                            "M04_IMAGES",
                            img_res.sku,
                            "MOCKED_DRY_RUN"
                            if (dry_run and label == "source")
                            else "DETERMINISTIC_LOCAL",
                            "VALID",
                        )
                    )

        # Per-SKU competitor outputs
        for comp in competitor_reports:
            safe_sku = comp.sku.replace("/", "_").replace("\\", "_")
            sku_dir = base_output_dir / "competitor_research" / safe_sku
            if sku_dir.is_dir():
                for child in sorted(sku_dir.glob("*.json")):
                    candidates.append(
                        (
                            f"competitor_{comp.sku}_{child.stem}",
                            child,
                            "M05_COMPETITORS",
                            comp.sku,
                            "MOCKED_DRY_RUN" if dry_run else "LIVE_VERIFIED_WEB",
                            "VALID",
                        )
                    )

        # Sales charts (guaranteed in sales_analytics_report.chart_paths)
        if sales_analytics_report is not None:
            for c_key, c_raw in sorted(sales_analytics_report.chart_paths.items()):
                candidates.append(
                    (
                        f"sales_chart_{c_key}",
                        Path(c_raw),
                        "M06_M07_SALES",
                        None,
                        "DETERMINISTIC_LOCAL",
                        "VALID",
                    )
                )

        # Log file if present inside base_output_dir/logs
        log_file = base_output_dir / "logs" / "benzara_agent.log"
        if log_file.is_file():
            candidates.append(
                ("execution_log", log_file, "M00_LOGGING", None, "DETERMINISTIC_LOCAL", "VALID")
            )

        ckpt = state.get("checkpoint_path")
        if ckpt:
            candidates.append(
                (
                    "langgraph_run_checkpoint",
                    Path(ckpt),
                    "M08_CHECKPOINT",
                    None,
                    "DETERMINISTIC_LOCAL",
                    "VALID",
                )
            )

        for key, f_path, stage_lbl, rel_sku in extra_final_files:
            candidates.append(
                (
                    key,
                    f_path,
                    stage_lbl,
                    rel_sku,
                    "DETERMINISTIC_LOCAL",
                    "VALID",
                )
            )

        entries: list[ArtifactManifestEntry] = []
        seen_paths: set[str] = set()
        for aid, raw_path, src_stage, rel_sku, prov, val_status in candidates:
            if not raw_path.is_file():
                continue
            rel = _to_relative_path(raw_path, base_output_dir)
            if rel in seen_paths:
                continue
            seen_paths.add(rel)
            mtime = datetime.fromtimestamp(raw_path.stat().st_mtime, tz=UTC)
            entries.append(
                ArtifactManifestEntry(
                    artifact_id=aid,
                    artifact_type=_detect_artifact_type(raw_path, logical_key=aid),
                    relative_path=rel,
                    source_stage=src_stage,
                    related_sku=rel_sku,
                    generation_timestamp=mtime if mtime <= now_utc else now_utc,
                    provenance_classification=prov,
                    validation_status=val_status,
                    size_bytes=raw_path.stat().st_size,
                )
            )
        return entries

    @staticmethod
    def _resolve_hero_image_provenance(
        img_res: ImageGenerationResult | None,
        *,
        dry_run: bool,
    ) -> tuple[str, str]:
        hero_var = (
            next(
                (v for v in img_res.variants if v.output_path == img_res.generated_image_path),
                img_res.variants[0] if img_res.variants else None,
            )
            if img_res is not None
            else None
        )
        prov = (
            "CACHED"
            if (hero_var is not None and hero_var.cache_hit)
            else ("MOCKED_DRY_RUN" if dry_run else "LIVE_CLOUDFLARE")
        )
        val_st = (
            "VALID"
            if (hero_var is not None and hero_var.qa_status == ImageQAApprovalStatus.APPROVED)
            else (hero_var.qa_status.value.upper() if hero_var is not None else "VALID")
        )
        return prov, val_st

    @staticmethod
    def _classify_exported_file(
        *,
        key: str,
        path: Path,
        dry_run: bool,
        content_results: list[ProductContent],
        sales_analytics_report: SalesAnalyticsReport | None,
    ) -> tuple[str, str, str]:
        lowered = f"{key} {path.name}".lower()
        if any(
            k in lowered
            for k in (
                "cleaned_vendor",
                "cleaned_sales",
                "data_profile",
                "data_quality_report",
                "ingestion",
            )
        ):
            return "M01_M02_INGESTION", "DETERMINISTIC_LOCAL", "VALID"
        if "content" in lowered:
            any_cached = any(c.cache_hit for c in content_results)
            if dry_run and not any_cached:
                prov = "MOCKED_DRY_RUN"
            elif dry_run and any_cached:
                prov = "CACHED_AND_MOCKED_DRY_RUN"
            elif any_cached and all(c.cache_hit for c in content_results):
                prov = "CACHED"
            else:
                prov = "LIVE_GEMINI"
            return "M03_CONTENT", prov, "VALID"
        if "image" in lowered:
            prov = "MOCKED_DRY_RUN" if dry_run else "LIVE_CLOUDFLARE"
            return "M04_IMAGES", prov, "VALID"
        if "competitor" in lowered:
            prov = "MOCKED_DRY_RUN" if dry_run else "LIVE_VERIFIED_WEB"
            return "M05_COMPETITORS", prov, "VALID"
        if "business_insights" in lowered:
            src_val = (
                sales_analytics_report.insights[0].source.value.upper()
                if sales_analytics_report and sales_analytics_report.insights
                else "DETERMINISTIC_FALLBACK"
            )
            return "M06_M07_SALES", src_val, "VALID"
        return "M06_M07_SALES", "DETERMINISTIC_LOCAL", "VALID"

    def _build_final_report_payload(
        self,
        *,
        execution_report: PipelineExecutionReport,
        state: PipelineState,
        dry_run: bool,
        base_output_dir: Path,
        ingestion_result: IngestionResult | None,
        cleaning_report: DataCleaningReport | None,
        content_results: list[ProductContent],
        content_report: ContentPipelineReport | None,
        image_results: list[ImageGenerationResult],
        image_report: ImagePipelineReport | None,
        competitor_reports: list[CompetitorResearchReport],
        competitor_summary: CompetitorPipelineReport | None,
        sales_analytics_report: SalesAnalyticsReport | None,
        sales_pipeline_report: SalesPipelineReport | None,
        insights: list[BusinessInsight],
        failed_and_skipped: dict[str, Any],
        usage_and_cost: dict[str, Any],
        duration_summary: dict[str, Any],
        provenance_summary: dict[str, Any],
        dq_payload: dict[str, Any],
        final_paths: dict[str, str],
    ) -> dict[str, Any]:
        ov = sales_analytics_report.overall_metrics if sales_analytics_report else None
        return {
            "execution_report": execution_report.model_dump(mode="json"),
            "A_executive_summary": {
                "run_id": execution_report.run_id,
                "execution_mode": "dry_run" if dry_run else "live",
                "resumed_from_checkpoint": bool(state.get("resumed_from_checkpoint", False)),
                "overall_status": execution_report.overall_status.value.upper(),
                "vendor_branch_status": (
                    _normalized_stage_label(state["vendor_branch_status"])
                    if state.get("vendor_branch_status") is not None
                    else "SKIPPED"
                ),
                "sales_branch_status": (
                    _normalized_stage_label(state["sales_branch_status"])
                    if state.get("sales_branch_status") is not None
                    else "SKIPPED"
                ),
                "totals": execution_report.totals,
            },
            "B_input_workbook_info": {
                "input_file": execution_report.input_file,
                "input_file_hash_sha256": state.get("input_file_hash_sha256"),
                "workbook_metadata": (
                    ingestion_result.workbook_metadata if ingestion_result else {}
                ),
                "cross_sheet_sku_overlap_count": (
                    ingestion_result.cross_sheet_sku_overlap_count if ingestion_result else 0
                ),
            },
            "C_data_ingestion_results": {
                "ingestion_succeeded": bool(state.get("ingestion_succeeded", False)),
                "cleaning_report": cleaning_report.model_dump(mode="json")
                if cleaning_report
                else None,
                "quality_score": (
                    ingestion_result.quality_report.dataset_quality_score
                    if ingestion_result
                    else None
                ),
                "vendor_valid_count": (
                    ingestion_result.vendor_dataset.valid_count if ingestion_result else 0
                ),
                "sales_valid_row_count": (
                    ingestion_result.sales_dataset.valid_row_count if ingestion_result else 0
                ),
                "data_quality_highlights": dq_payload["ingestion_cleaning"],
            },
            "D_product_content_results": {
                "report": content_report.model_dump(mode="json") if content_report else None,
                "total_records": len(content_results),
                "provenance": ("MOCKED_DRY_RUN_OR_CACHED" if dry_run else "LIVE_GEMINI_OR_CACHED"),
                "sku_statuses": [
                    {
                        "sku": c.sku,
                        "status": c.status.value,
                        "review_status": c.review_status.value,
                        "cache_hit": c.cache_hit,
                    }
                    for c in content_results
                ],
            },
            "E_lifestyle_image_results": {
                "report": image_report.model_dump(mode="json") if image_report else None,
                "total_records": len(image_results),
                "provenance": "MOCKED_DRY_RUN_COMPOSITE" if dry_run else "LIVE_CLOUDFLARE_IMAGE",
                "sku_summaries": [
                    {
                        "sku": r.sku,
                        "status": r.status.value,
                        "overall_approval_status": (
                            r.overall_approval_status.value if r.overall_approval_status else None
                        ),
                        "variants_count": len(r.variants),
                        "generated_image_path": (
                            _to_relative_path(Path(r.generated_image_path), base_output_dir)
                            if r.generated_image_path
                            else None
                        ),
                        "error_or_skip_reason": r.error_or_skip_reason,
                    }
                    for r in image_results
                ],
            },
            "F_competitor_research_results": {
                "summary": competitor_summary.model_dump(mode="json")
                if competitor_summary
                else None,
                "total_skus_targeted": len(competitor_reports),
                "provenance": "DRY_RUN_OFFLINE" if dry_run else "LIVE_SEARCH_AND_PDP",
                "per_sku_outcomes": [
                    {
                        "sku": r.sku,
                        "status": r.status.value,
                        "verification_status": r.verification_status.value,
                        "queries_generated": len(r.search_queries),
                        "candidates_discovered": len(r.discovered_candidates),
                        "comparable_verified_prices": (
                            r.price_comparison.comparable_verified_prices_count
                        ),
                        "market_median_usd": (
                            str(r.price_comparison.median_comparable_price)
                            if r.price_comparison.median_comparable_price is not None
                            else None
                        ),
                        "benzara_price_method": r.price_comparison.price_derivation_method.value,
                    }
                    for r in competitor_reports
                ],
            },
            "G_sales_analytics_results": (
                {
                    "summary": sales_pipeline_report.model_dump(mode="json")
                    if sales_pipeline_report
                    else None,
                    "observation_period": ov.observation_period if ov else None,
                    "currency_code": ov.currency_code if ov else None,
                    "currency_verified": ov.currency_verified if ov else False,
                    "eligible_sales_rows": ov.eligible_sales_rows if ov else 0,
                    "excluded_rows": ov.excluded_rows if ov else 0,
                    "total_completed_orders": ov.total_completed_orders if ov else 0,
                    "total_units_sold": str(ov.total_units_sold) if ov else "0",
                    "gross_sales_amount": str(ov.gross_sales_amount) if ov else "0.00",
                    "unique_skus_sold": ov.unique_skus_sold if ov else 0,
                    "charts_generated": len(sales_analytics_report.chart_paths)
                    if sales_analytics_report
                    else 0,
                    "known_limitations": (
                        sales_analytics_report.known_limitations if sales_analytics_report else []
                    ),
                }
                if sales_analytics_report is not None or sales_pipeline_report is not None
                else {"status": "UNAVAILABLE", "reason": "Sales branch failed or did not execute."}
            ),
            "H_business_insights": {
                "insights_count": len(insights),
                "insight_source": (
                    sales_pipeline_report.insight_source if sales_pipeline_report else "unavailable"
                ),
                "insights": [i.model_dump(mode="json") for i in insights],
            },
            "I_failed_and_skipped_records": failed_and_skipped,
            "J_api_usage_and_cost": usage_and_cost,
            "K_execution_duration": duration_summary,
            "L_data_provenance_and_assumptions": provenance_summary,
            "M_artifact_locations": {
                "output_root": str(base_output_dir),
                "final_report_files": final_paths,
                "verified_artifact_count": len(execution_report.generated_artifacts),
                "verified_artifacts": execution_report.generated_artifacts,
            },
            "N_overall_pipeline_status": {
                "overall_status": execution_report.overall_status.value.upper(),
                "stage_summaries": [
                    {
                        "stage_name": s.stage_name,
                        "branch": s.branch,
                        "status": _normalized_stage_label(s.status),
                        "duration_ms": s.duration_ms,
                        "succeeded_count": s.succeeded_count,
                        "failed_count": s.failed_count,
                        "skipped_count": s.skipped_count,
                        "provenance": s.provenance,
                        "error_summary": s.error_summary,
                    }
                    for s in execution_report.stage_summaries
                ],
            },
        }

    @staticmethod
    def _write_sku_csv(path: Path, rows: list[dict[str, str]]) -> None:
        columns = [
            "sku",
            "masked_sku",
            "ingestion_status",
            "content_status",
            "image_status",
            "competitor_research_status",
            "overall_sku_status",
            "provenance",
            "generated_artifact_references",
            "failure_reason",
            "notes",
        ]
        df = pd.DataFrame(rows, columns=columns)
        atomic_write_text(path, df.to_csv(index=False))

    @staticmethod
    def _write_stage_csv(
        path: Path, stage_summaries: list[StageExecutionSummary], *, dry_run: bool
    ) -> None:
        rows = [
            {
                "stage_name": s.stage_name,
                "branch": s.branch or "general",
                "status": _normalized_stage_label(s.status),
                "execution_mode": s.execution_mode or ("dry_run" if dry_run else "live"),
                "provenance": s.provenance or "",
                "model_used": s.model_used or "",
                "duration_ms": s.duration_ms,
                "succeeded_count": s.succeeded_count,
                "failed_count": s.failed_count,
                "skipped_count": s.skipped_count,
                "prompt_tokens": s.prompt_tokens,
                "output_tokens": s.output_tokens,
                "total_tokens": s.total_tokens,
                "estimated_cost_usd": s.estimated_cost_usd or "",
                "error_summary": s.error_summary or "",
            }
            for s in stage_summaries
        ]
        columns = [
            "stage_name",
            "branch",
            "status",
            "execution_mode",
            "provenance",
            "model_used",
            "duration_ms",
            "succeeded_count",
            "failed_count",
            "skipped_count",
            "prompt_tokens",
            "output_tokens",
            "total_tokens",
            "estimated_cost_usd",
            "error_summary",
        ]
        df = pd.DataFrame(rows, columns=columns)
        atomic_write_text(path, df.to_csv(index=False))

    @staticmethod
    def _render_final_markdown(payload: dict[str, Any]) -> str:
        exec_sum = payload["A_executive_summary"]
        wb_info = payload["B_input_workbook_info"]
        ing = payload["C_data_ingestion_results"]
        cnt = payload["D_product_content_results"]
        img = payload["E_lifestyle_image_results"]
        comp = payload["F_competitor_research_results"]
        sales = payload["G_sales_analytics_results"]
        ins = payload["H_business_insights"]
        fail_skip = payload["I_failed_and_skipped_records"]
        api_usage = payload["J_api_usage_and_cost"]
        dur = payload["K_execution_duration"]
        prov = payload["L_data_provenance_and_assumptions"]
        arts = payload["M_artifact_locations"]
        overall = payload["N_overall_pipeline_status"]

        lines: list[str] = [
            "# Benzara AI Commerce Intelligence Agent — Consolidated Pipeline Report",
            "",
            "## A. Executive Summary",
            f"- **Run ID:** `{exec_sum['run_id']}`",
            f"- **Execution Mode:** `{exec_sum['execution_mode']}`",
            f"- **Resumed from Checkpoint:** `{exec_sum['resumed_from_checkpoint']}`",
            f"- **Overall Pipeline Status:** **`{exec_sum['overall_status']}`**",
            f"- **Vendor Branch Status:** `{exec_sum['vendor_branch_status']}`",
            f"- **Sales Branch Status:** `{exec_sum['sales_branch_status']}`",
            f"- **Vendor SKUs Processed:** {exec_sum['totals']['total_vendor_skus']}",
            "",
            "## B. Input Workbook Information",
            f"- **Workbook Path:** `{wb_info['input_file']}`",
            f"- **SHA-256 Digest:** `{wb_info.get('input_file_hash_sha256') or 'N/A'}`",
            f"- **Cross-Sheet SKU Overlap:** `{wb_info['cross_sheet_sku_overlap_count']}` "
            "(independent datasets; zero cross-sheet SKU join)",
            "",
            "## C. Data Ingestion Results",
            f"- **Ingestion Succeeded:** `{ing['ingestion_succeeded']}`",
            f"- **Valid Vendor SKUs:** {ing['vendor_valid_count']}",
            f"- **Valid Sales Lines:** {ing['sales_valid_row_count']}",
            f"- **Dataset Quality Score:** `{ing['quality_score']}`",
            "",
            "## D. Product Content Generation Results",
            f"- **Provenance:** `{cnt['provenance']}`",
            f"- **Records:** {cnt['total_records']} "
            f"(`succeeded={exec_sum['totals']['content_succeeded']}`, "
            f"`needs_review={exec_sum['totals']['content_needs_review']}`, "
            f"`failed={exec_sum['totals']['content_failed']}`)",
            "",
            "## E. Lifestyle Image Generation Results",
            f"- **Provenance:** `{img['provenance']}`",
            f"- **Targeted SKUs:** {img['total_records']} "
            f"(`succeeded={exec_sum['totals']['images_succeeded']}`, "
            f"`skipped={exec_sum['totals']['images_skipped']}`, "
            f"`failed={exec_sum['totals']['images_failed']}`)",
            "",
            "## F. Competitor Research Results",
            f"- **Provenance:** `{comp['provenance']}`",
            f"- **Targeted SKUs:** {comp['total_skus_targeted']} "
            f"(`succeeded={exec_sum['totals']['competitors_succeeded']}`, "
            f"`partial={exec_sum['totals']['competitors_partial']}`, "
            f"`skipped={exec_sum['totals']['competitors_skipped']}`, "
            f"`failed={exec_sum['totals']['competitors_failed']}`)",
            "",
            "## G. Sales Analytics Results",
        ]
        if sales.get("status") == "UNAVAILABLE":
            lines.append(f"- **Status:** `UNAVAILABLE` ({sales.get('reason')})")
        else:
            lines.extend(
                [
                    f"- **Observation Period:** `{sales.get('observation_period')}`",
                    f"- **Currency Code:** `{sales.get('currency_code')}` "
                    f"(Verified: `{sales.get('currency_verified')}`)",
                    f"- **Eligible Processed Rows / Excluded Rows:** "
                    f"{sales.get('eligible_sales_rows')} / {sales.get('excluded_rows')}",
                    f"- **Completed Orders:** {sales.get('total_completed_orders')}",
                    f"- **Completed Units Sold:** {sales.get('total_units_sold')}",
                    f"- **Gross Sales Amount:** {sales.get('gross_sales_amount')}",
                    f"- **Charts Generated:** {sales.get('charts_generated')}",
                ]
            )

        lines.extend(
            [
                "",
                "## H. Business Insights",
                f"- **Source:** `{ins['insight_source']}` ({ins['insights_count']} insights)",
            ]
        )
        for item in ins["insights"][:8]:
            lines.append(f"- **{item['title']}** (`{item['category']}`): {item['observation']}")

        lines.extend(
            [
                "",
                "## I. Failed and Skipped Records",
                f"- **Failed/Unavailable Stages:** {len(fail_skip['failed_stages'])}",
                f"- **Skipped Stages:** {len(fail_skip['skipped_stages'])}",
                f"- **Quarantined Vendor Rows:** {len(fail_skip['quarantined_vendor_rows'])}",
                f"- **Failed or Partial SKUs:** {len(fail_skip['failed_or_partial_skus'])}",
                "",
                "## J. API Usage and Cost Information",
                f"- **Paid Calls Executed:** `{api_usage['paid_calls_executed']}`",
                f"- **Tokens (Prompt / Output / Total):** {api_usage['prompt_tokens']} / "
                f"{api_usage['output_tokens']} / {api_usage['total_tokens']}",
                f"- **Estimated Cost USD:** `{api_usage['estimated_cost_usd']}` "
                f"({api_usage['cost_availability_note']})",
                "",
                "## K. Execution Duration",
                f"- **Total Duration:** {dur['total_pipeline_duration_ms']} ms",
                "",
                "## L. Data Provenance and Assumptions",
            ]
        )
        for note in prov["documented_assumptions"]:
            lines.append(f"- {note}")

        lines.extend(
            [
                "",
                "## M. Artifact Locations",
                f"- **Output Root:** `{arts['output_root']}`",
                "- **Final Report Files:** `final_report/final_pipeline_report.json`, "
                "`final_report/final_pipeline_report.md`, "
                "`final_report/sku_execution_summary.csv`, "
                "`final_report/stage_execution_summary.csv`, "
                "`final_report/artifact_manifest.json`, "
                "`final_report/data_quality_summary.json`, "
                "`final_report/business_insights.json`",
                "",
                "## N. Overall Pipeline Status",
                "",
                "| Stage | Branch | Status | Duration (ms) | Succeeded | Failed | Skipped "
                "| Provenance |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for row in overall["stage_summaries"]:
            lines.append(
                f"| `{row['stage_name']}` | `{row.get('branch') or 'general'}` | "
                f"`{row['status']}` | {row['duration_ms']} | {row['succeeded_count']} | "
                f"{row['failed_count']} | {row['skipped_count']} | "
                f"`{row.get('provenance') or ''}` |"
            )
        lines.append("")
        return "\n".join(lines)
