"""M08 Unified LangGraph StateGraph Orchestrator for the Benzara Commerce Pipeline."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import AppSettings
from pipeline.nodes import OrchestrationContext, build_pipeline_nodes, load_checkpoint
from pipeline.sales_pipeline import compute_file_sha256
from schemas import (
    ArtifactManifestEntry,
    OverallPipelineStatus,
    PipelineExecutionReport,
    PipelineState,
)
from services import (
    ConsolidatedReportExporter,
    ExchangeRateProviderProtocol,
    ImageGenerationServiceProtocol,
    SearchDiscoveryProviderProtocol,
    TextGenerationServiceProtocol,
)


@dataclass(frozen=True)
class CommercePipelineExecution:
    """Complete result bundle returned by the M08 unified LangGraph orchestrator."""

    final_state: PipelineState
    execution_report: PipelineExecutionReport
    artifact_manifest: list[ArtifactManifestEntry]
    final_report_paths: dict[str, str]
    overall_status: OverallPipelineStatus


def build_commerce_graph(
    context: OrchestrationContext,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    node_overrides: dict[str, Callable[[PipelineState], dict[str, Any]]] | None = None,
    enable_checkpointing: bool = True,
) -> CompiledStateGraph[Any]:
    """Build and compile the production M08 StateGraph DAG with parallel Vendor/Sales branches."""
    nodes = build_pipeline_nodes(context)
    if node_overrides:
        nodes.update(node_overrides)

    builder: StateGraph[PipelineState] = StateGraph(PipelineState)

    builder.add_node("ingestion", nodes["ingestion"])
    builder.add_node("validation", nodes["validation"])
    builder.add_node("vendor_content", nodes["vendor_content"])
    builder.add_node("vendor_images", nodes["vendor_images"])
    builder.add_node("vendor_competitors", nodes["vendor_competitors"])
    builder.add_node("vendor_branch_finalize", nodes["vendor_branch_finalize"])
    builder.add_node("sales_analytics", nodes["sales_analytics"])
    builder.add_node("consolidated_report", nodes["consolidated_report"])

    builder.add_edge(START, "ingestion")
    builder.add_edge("ingestion", "validation")

    # Conditional parallel fan-out across independent Vendor and Sales branches (0 SKU join)
    builder.add_conditional_edges(
        "validation",
        nodes["route_after_validation"],  # type: ignore[arg-type]
        {
            "vendor_content": "vendor_content",
            "sales_analytics": "sales_analytics",
            "consolidated_report": "consolidated_report",
        },
    )

    # Sequential stage progression within the isolated Vendor product branch
    builder.add_edge("vendor_content", "vendor_images")
    builder.add_edge("vendor_images", "vendor_competitors")
    builder.add_edge("vendor_competitors", "vendor_branch_finalize")

    # Join barrier waits for both Vendor and Sales branches before M09 reporting
    builder.add_edge(["vendor_branch_finalize", "sales_analytics"], "consolidated_report")
    builder.add_edge("consolidated_report", END)

    resolved_checkpointer = (
        (
            checkpointer
            if checkpointer is not None
            else InMemorySaver(serde=JsonPlusSerializer(pickle_fallback=True))
        )
        if enable_checkpointing
        else None
    )
    return builder.compile(checkpointer=resolved_checkpointer)


def run_commerce_pipeline(
    *,
    input_path: Path | str,
    settings: AppSettings,
    logger: logging.Logger | None = None,
    dry_run: bool = False,
    limit: int | None = None,
    sku_filter: list[str] | None = None,
    max_candidates: int | None = None,
    concurrency: int | None = None,
    force_regenerate: bool = False,
    force_refresh: bool = False,
    force_recompute: bool = False,
    resume: bool = False,
    run_id: str | None = None,
    text_service: TextGenerationServiceProtocol | None = None,
    image_service: ImageGenerationServiceProtocol | None = None,
    source_http_client: httpx.Client | None = None,
    source_dns_resolver: Callable[[str], list[str]] | None = None,
    search_discovery_provider: SearchDiscoveryProviderProtocol | None = None,
    competitor_source_client: httpx.Client | None = None,
    competitor_dns_resolver: Callable[[str], list[str]] | None = None,
    fx_provider: ExchangeRateProviderProtocol | None = None,
    report_exporter: ConsolidatedReportExporter | None = None,
    node_overrides: dict[str, Callable[[PipelineState], dict[str, Any]]] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CommercePipelineExecution:
    """Execute the complete Benzara workflow end-to-end inside LangGraph StateGraph."""
    active_logger = logger or logging.getLogger("benzara.graph")
    settings.ensure_directories()

    resolved_input = Path(input_path).expanduser().resolve()
    exec_mode = "dry_run" if dry_run else "live"

    try:
        wb_hash = compute_file_sha256(resolved_input) if resolved_input.is_file() else ""
    except OSError:
        wb_hash = ""

    loaded_ckpt: dict[str, Any] = {}
    resumed = False
    if resume and wb_hash:
        loaded_ckpt = load_checkpoint(
            settings.output_dir,
            input_sha256=wb_hash,
            execution_mode=exec_mode,
            limit=limit,
            sku_filter=sku_filter,
        )
        if loaded_ckpt.get("completed_stages"):
            resumed = True
            active_logger.info(
                "Resuming run from compatible checkpoint '%s' (completed stages: %s).",
                loaded_ckpt.get("run_id"),
                loaded_ckpt.get("completed_stages"),
            )
        else:
            active_logger.info(
                "No compatible checkpoint found for --resume; starting fresh graph run."
            )

    resolved_run_id = (
        run_id
        or (str(loaded_ckpt["run_id"]) if resumed and loaded_ckpt.get("run_id") else None)
        or f"run-{uuid.uuid4().hex[:12]}"
    )

    context = OrchestrationContext(
        settings=settings,
        logger=active_logger,
        dry_run=dry_run,
        limit=limit,
        sku_filter=sku_filter,
        max_candidates=max_candidates,
        concurrency=concurrency,
        force_regenerate=force_regenerate,
        force_refresh=force_refresh,
        force_recompute=force_recompute,
        resume=resume,
        text_service=text_service,
        image_service=image_service,
        source_http_client=source_http_client,
        source_dns_resolver=source_dns_resolver,
        search_discovery_provider=search_discovery_provider,
        competitor_source_client=competitor_source_client,
        competitor_dns_resolver=competitor_dns_resolver,
        fx_provider=fx_provider,
        report_exporter=report_exporter,
        checkpoint_data=loaded_ckpt,
    )

    compiled = build_commerce_graph(
        context,
        checkpointer=checkpointer,
        node_overrides=node_overrides,
    )

    initial_state: PipelineState = {
        "run_id": resolved_run_id,
        "input_path": str(resolved_input),
        "input_file_hash_sha256": wb_hash,
        "started_at_utc": datetime.now(UTC).isoformat(),
        "execution_mode": exec_mode,
        "resumed_from_checkpoint": resumed,
        "ingestion_succeeded": False,
        "content_results": [],
        "image_results": [],
        "competitor_results": [],
        "competitor_reports": [],
        "insights": [],
        "sku_statuses": [],
        "stage_summaries": [],
        "exported_files_by_stage": [],
        "warnings": [],
        "errors": [],
    }

    active_logger.info(
        "Starting unified LangGraph workflow (run_id=%s, mode=%s, resume=%s, input=%s).",
        resolved_run_id,
        exec_mode,
        resumed,
        resolved_input.name,
    )

    final_state: PipelineState = compiled.invoke(
        initial_state,
        config={"configurable": {"thread_id": resolved_run_id}},
    )

    exec_report = final_state["execution_report"]
    assert exec_report is not None  # Populated by terminal consolidated_report node

    return CommercePipelineExecution(
        final_state=final_state,
        execution_report=exec_report,
        artifact_manifest=list(final_state.get("artifact_manifest") or []),
        final_report_paths=dict(final_state.get("final_report_paths") or {}),
        overall_status=exec_report.overall_status,
    )
