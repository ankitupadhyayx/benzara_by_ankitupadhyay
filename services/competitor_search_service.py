"""M05 Stage A-C Competitor Discovery: profile building, query synthesis, and deduplication."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from config import AppSettings
from schemas import (
    CompetitorCandidate,
    CompetitorResearchProfile,
    CompetitorSearchQuery,
    CompetitorVerificationStatus,
    ConfidenceLevel,
    ImageAnalysis,
    LLMQuerySuggestionsOutput,
    LLMSearchExtractionOutput,
    ProductContent,
    SourceType,
    VendorProduct,
)
from services.gemini_service import (
    SearchGroundedServiceProtocol,
    SearchGroundingChunk,
    TextGenerationServiceProtocol,
)
from utils.retry import InvalidResponseError, PermanentAPIError, TransientAPIError
from utils.url_safety import extract_domain, normalize_canonical_url, sanitize_sku_for_path

_NON_PDP_URL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/search(?:/|\?|$)", re.IGNORECASE),
    re.compile(r"[?&](?:q|query|k|keyword|Ntt|searchTerm)=", re.IGNORECASE),
    re.compile(r"/(?:category|categories|browse|shop-all|collections)/[^/]*$", re.IGNORECASE),
)

_RECOGNIZED_MARKETPLACES: dict[str, tuple[str, SourceType]] = {
    "amazon.com": ("Amazon", SourceType.RECOGNIZED_MARKETPLACE),
    "walmart.com": ("Walmart", SourceType.RECOGNIZED_MARKETPLACE),
    "wayfair.com": ("Wayfair", SourceType.ESTABLISHED_RETAILER),
    "homedepot.com": ("The Home Depot", SourceType.ESTABLISHED_RETAILER),
    "lowes.com": ("Lowe's", SourceType.ESTABLISHED_RETAILER),
    "target.com": ("Target", SourceType.ESTABLISHED_RETAILER),
    "bedbathandbeyond.com": ("Bed Bath & Beyond", SourceType.ESTABLISHED_RETAILER),
    "overstock.com": ("Overstock", SourceType.ESTABLISHED_RETAILER),
    "ashleyfurniture.com": ("Ashley Furniture", SourceType.OFFICIAL_BRAND),
    "raymourflanigan.com": ("Raymour & Flanigan", SourceType.ESTABLISHED_RETAILER),
    "rooms-to-go.com": ("Rooms To Go", SourceType.ESTABLISHED_RETAILER),
    "roomstogo.com": ("Rooms To Go", SourceType.ESTABLISHED_RETAILER),
    "livingspaces.com": ("Living Spaces", SourceType.ESTABLISHED_RETAILER),
    "houzz.com": ("Houzz", SourceType.RECOGNIZED_MARKETPLACE),
    "benjara.com": ("Benjara", SourceType.OFFICIAL_BRAND),
    "liloahome.com": ("Lilola Home", SourceType.OFFICIAL_BRAND),
    "lilolahome.com": ("Lilola Home", SourceType.OFFICIAL_BRAND),
    "homethreads.com": ("HomeThreads", SourceType.AUTHORIZED_DISTRIBUTOR),
}

_RETAILER_SKU_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"/dp/([A-Z0-9]{10})(?:[/?]|$)", re.IGNORECASE),
    re.compile(r"/gp/product/([A-Z0-9]{10})(?:[/?]|$)", re.IGNORECASE),
    re.compile(r"/ip/(?:[^/]+/)?(\d{6,14})(?:[/?]|$)", re.IGNORECASE),
    re.compile(r"/p/[^/]+/(\d{6,14})(?:[/?]|$)", re.IGNORECASE),
    re.compile(r"-([A-Z0-9]{6,14})\.html(?:[/?]|$)", re.IGNORECASE),
)

_NUM_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_FORBIDDEN_UNGROUNDED_CLAIMS: tuple[str, ...] = (
    "solid oak",
    "genuine leather",
    "waterproof",
    "handmade",
)


def classify_retailer_from_domain(
    domain: str, title_hint: str | None = None
) -> tuple[str, SourceType]:
    """Identify retailer name and SourceType without inventing unknown brands."""
    clean = domain.lower().strip()
    if clean.startswith("www."):
        clean = clean[4:]
    for suffix, pair in _RECOGNIZED_MARKETPLACES.items():
        if clean == suffix or clean.endswith(f".{suffix}"):
            return pair
    # Handle Google Search redirect domain carefully by inspecting domain hint in title
    if "vertexaisearch.cloud.google.com" in clean and title_hint:
        hint_clean = title_hint.lower().strip().removeprefix("www.")
        for suffix, pair in _RECOGNIZED_MARKETPLACES.items():
            if suffix in hint_clean:
                return pair
        return title_hint.strip(), SourceType.SEARCH_SNIPPET_ONLY
    label = clean.split(".")[0].replace("-", " ").title() if "." in clean else clean
    return label or "Unknown Source", SourceType.UNCLASSIFIED


def extract_retailer_sku_from_url(url: str) -> str | None:
    """Deterministically parse well-known marketplace product IDs from URL path/query."""
    for pat in _RETAILER_SKU_REGEXES:
        match = pat.search(url)
        if match:
            return match.group(1).upper()
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    for key in ("skuId", "productId", "sku", "id"):
        vals = qs.get(key)
        if vals and vals[0].strip():
            return vals[0].strip()
    return None


def _is_non_pdp_search_or_category_url(url: str) -> str | None:
    """Detect obvious search results, affiliate trackers, or category listing URLs."""
    lowered = url.lower()
    for pat in _NON_PDP_URL_PATTERNS:
        if pat.search(url):
            return f"URL matches search/category listing pattern: {pat.pattern}"
    if any(tok in lowered for tok in ("/affiliate/", "clickserve.", "tkqlhce.", "dpbolvw.")):
        return "URL appears to be an affiliate redirect landing page."
    return None


def _classify_vendor_semantics(vendor: VendorProduct) -> dict[str, Any]:
    """Derive precise sub-type, intended use, features, bundle flag from VendorProduct."""
    corpus = " ".join(vendor.cleaned_bullets).lower()
    component_count = 1
    is_bundle = False
    characteristics: list[str] = []

    if "power reclining chair" in corpus or "power recliner" in corpus:
        ptype = "power_recliner"
        intended = "living room reclining seating"
        name_core = "Power Reclining Chair"
    elif "sofa chaise" in corpus or "chaise lounge chair" in corpus:
        ptype = "sofa_chaise"
        intended = "living room oversized lounge seating"
        name_core = "Oversized Sofa Chaise Lounge Chair"
    elif "dresser chest" in corpus:
        ptype = "dresser_chest"
        intended = "bedroom vertical garment storage"
        name_core = "Tall Dresser Chest"
    elif "three piece coffee table set" in corpus or "coffee table set" in corpus:
        ptype = "coffee_table_set"
        intended = "living room coffee and end table set"
        name_core = "3-Piece Coffee & End Table Set"
        component_count = 3
        is_bundle = True
    elif "sideboard" in corpus or "buffet" in corpus:
        ptype = "sideboard_buffet"
        intended = "dining or living room storage sideboard"
        name_core = "Sideboard Buffet Console"
    elif "coffee table" in corpus:
        ptype = "coffee_table"
        intended = "living room center coffee table"
        name_core = "Coffee Table"
    elif "tv stand" in corpus and "fireplace" in corpus:
        ptype = "fireplace_tv_stand"
        intended = "living room media console with electric fireplace"
        name_core = "Fireplace TV Stand Media Cabinet"
    elif "tv stand" in corpus or "media cabinet" in corpus:
        ptype = "tv_stand"
        intended = "living room television media console"
        name_core = "TV Stand Media Cabinet"
    else:
        ptype = "furniture_item"
        intended = "residential interior furniture"
        name_core = vendor.category or "Furniture Item"

    feature_markers = (
        ("power headrest", "power headrest"),
        ("power recline", "power recline"),
        ("led", "LED accent lighting"),
        ("usb-c", "USB-C port"),
        ("usb", "USB charging port"),
        ("cup holder", "cup holders"),
        ("bluetooth", "Bluetooth speaker"),
        ("heater", "electric fireplace heater"),
        ("fireplace", "electric fireplace insert"),
        ("faux marble", "faux marble finish"),
        ("corduroy", "corduroy upholstery"),
        ("leather aire", "leather aire upholstery"),
        ("handleless", "handleless drawer fronts"),
        ("handless", "handleless drawer fronts"),
        ("mirrored", "mirrored glass accents"),
    )
    for token, label in feature_markers:
        if token in corpus and label not in characteristics:
            characteristics.append(label)

    style_hint: str | None = None
    for st in ("contemporary", "modern", "glam", "industrial", "mid-century", "transitional"):
        if st in corpus:
            style_hint = st.title()
            break

    return {
        "product_type": ptype,
        "intended_use": intended,
        "name_core": name_core,
        "component_count": component_count,
        "is_bundle_or_set": is_bundle,
        "characteristics": characteristics,
        "style": style_hint,
    }


def load_optional_image_metadata(image_output_root: Path, sku: str) -> dict[str, Any]:
    """Load Phase 5 image metadata for SKU if available, cleanly returning {} if absent."""
    try:
        sanitized = sanitize_sku_for_path(sku)
    except ValueError:
        return {}
    meta_path = image_output_root / "lifestyle" / sanitized / "metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        out: dict[str, Any] = {}
        if raw.get("source_image"):
            out["source_image_path"] = raw["source_image"].get("local_path")
            out["studio_background_detected"] = raw["source_image"].get(
                "studio_background_detected"
            )
        if raw.get("image_analysis"):
            analysis = ImageAnalysis.model_validate(raw["image_analysis"])
            out["dominant_colors_observed"] = analysis.visible_observations.dominant_colors
            out["visible_materials_observed"] = (
                analysis.visible_observations.visible_materials_and_textures
            )
        return out
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


@dataclass(frozen=True)
class RawDiscoveryHit:
    """Single URL/snippet entry returned by a SearchDiscoveryProvider."""

    source_url: str
    title: str
    snippet: str
    retailer_name: str | None = None
    brand: str | None = None
    retailer_sku: str | None = None
    query_used: str = ""
    chunk_domain_hint: str | None = None


@dataclass(frozen=True)
class DiscoveryBatchResult:
    """Discovery provider output including API telemetry."""

    hits: list[RawDiscoveryHit] = field(default_factory=list)
    provider_name: str = "unknown"
    prompt_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    retries: int = 0
    estimated_cost_usd: Decimal | None = None
    warnings: list[str] = field(default_factory=list)


class SearchDiscoveryProviderProtocol(Protocol):
    """Pluggable provider contract decoupling discovery from HTTP/Gemini search details."""

    provider_name: str

    def search(
        self,
        *,
        sku: str,
        query: CompetitorSearchQuery,
        max_results: int,
    ) -> DiscoveryBatchResult: ...


class GeminiGoogleSearchDiscoveryProvider:
    """Live Google Search-grounded discovery provider built on GeminiService."""

    provider_name = "gemini_google_search_grounding"

    def __init__(
        self,
        *,
        settings: AppSettings,
        search_service: SearchGroundedServiceProtocol,
        structured_service: TextGenerationServiceProtocol | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._search_service = search_service
        self._structured_service = structured_service
        self._logger = logger or logging.getLogger("benzara.competitor_search")

    def search(
        self,
        *,
        sku: str,
        query: CompetitorSearchQuery,
        max_results: int,
    ) -> DiscoveryBatchResult:
        search_prompt = (
            f"Search Google for retail product pages matching: {query.query_text}\n"
            f"Return up to {max_results} reputable furniture retailer or brand product pages "
            "(include product titles, retailer domain, and page URLs). Ignore forum posts or blogs."
        )
        res = self._search_service.generate_search_grounded(
            sku=sku,
            prompt=search_prompt,
            system_instruction=(
                "You are discovering competing retail product listings. Report only actual URLs "
                "found in Google Search results. Do not invent URLs or prices."
            ),
            temperature=0.1,
        )

        p_tok = res.prompt_tokens
        o_tok = res.output_tokens
        t_tok = res.total_tokens
        cost = res.estimated_cost_usd
        retries = res.retries
        warnings: list[str] = []

        # Map ONLY verified URLs from grounding_metadata chunks
        chunk_by_url: dict[str, SearchGroundingChunk] = {c.uri: c for c in res.chunks if c.uri}
        hits: list[RawDiscoveryHit] = []

        # Optional Step 2 normalization over prose strictly constrained to Step 1 chunk URIs
        if self._structured_service is not None and res.text and chunk_by_url:
            try:
                allowed_urls_text = "\n".join(
                    f"- {c.uri} (title_hint={c.title or ''})" for c in res.chunks
                )
                ext_prompt = (
                    "Extract candidate product listings mentioned in the search summary below.\n"
                    "CRITICAL: `source_url` MUST be copied verbatim from ALLOWED GROUNDED URLS.\n\n"
                    f"ALLOWED GROUNDED URLS:\n{allowed_urls_text}\n\n"
                    f"SEARCH SUMMARY:\n{res.text}"
                )
                parsed = self._structured_service.generate_structured(
                    sku=sku,
                    system_instruction=(
                        "Extract structured product candidates using ONLY URLs present in "
                        "ALLOWED GROUNDED URLS."
                    ),
                    prompt=ext_prompt,
                    response_schema=LLMSearchExtractionOutput,
                    temperature=0.0,
                )
                p_tok += parsed.prompt_tokens
                o_tok += parsed.output_tokens
                t_tok += parsed.total_tokens
                retries += parsed.retries
                if parsed.estimated_cost_usd is not None:
                    cost = (cost or Decimal("0")) + parsed.estimated_cost_usd

                seen_uris: set[str] = set()
                for item in parsed.parsed.candidates:
                    if item.source_url not in chunk_by_url:
                        warnings.append(
                            f"Discarded ungrounded URL not in grounding_metadata: {item.source_url}"
                        )
                        continue
                    seen_uris.add(item.source_url)
                    chunk = chunk_by_url[item.source_url]
                    hits.append(
                        RawDiscoveryHit(
                            source_url=item.source_url,
                            title=item.title,
                            snippet=item.snippet or res.text[:240],
                            retailer_name=item.retailer_name,
                            brand=item.brand,
                            query_used=query.query_text,
                            chunk_domain_hint=chunk.title,
                        )
                    )
                # Ensure any grounded chunks not mapped by LLM are still preserved cleanly
                for uri, chunk in chunk_by_url.items():
                    if uri not in seen_uris:
                        hits.append(
                            RawDiscoveryHit(
                                source_url=uri,
                                title=chunk.title or uri,
                                snippet=res.text[:240],
                                query_used=query.query_text,
                                chunk_domain_hint=chunk.title,
                            )
                        )
            except (TransientAPIError, InvalidResponseError) as exc:
                warnings.append(f"Step 2 search extraction fell back to raw chunks: {exc}")

        if not hits and res.chunks:
            for chunk in res.chunks:
                hits.append(
                    RawDiscoveryHit(
                        source_url=chunk.uri,
                        title=chunk.title or chunk.uri,
                        snippet=res.text[:240] if res.text else "",
                        query_used=query.query_text,
                        chunk_domain_hint=chunk.title,
                    )
                )

        return DiscoveryBatchResult(
            hits=hits[:max_results],
            provider_name=self.provider_name,
            prompt_tokens=p_tok,
            output_tokens=o_tok,
            total_tokens=t_tok,
            retries=retries,
            estimated_cost_usd=cost,
            warnings=warnings,
        )


class CompetitorSearchService:
    """Stages A-C: grounded research profile, query generation, discovery, and deduplication."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        text_service: TextGenerationServiceProtocol | None = None,
        discovery_provider: SearchDiscoveryProviderProtocol | None = None,
        prompt_dir: Path | str = Path("prompts"),
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._text_service = text_service
        self._discovery_provider = discovery_provider
        self._logger = logger or logging.getLogger("benzara.competitor_search_service")
        q_path = Path(prompt_dir) / "competitor_query_system.txt"
        self._query_system_prompt = (
            q_path.read_text(encoding="utf-8")
            if q_path.is_file()
            else (
                "Generate concise marketplace search queries grounded strictly in verified "
                "vendor attributes. Never invent dimensions or specifications."
            )
        )

    def build_research_profile(
        self,
        vendor: VendorProduct,
        *,
        product_content: ProductContent | None = None,
    ) -> CompetitorResearchProfile:
        """Stage A: Build verified research profile (vendor data = truth, content = supplement)."""
        sem = _classify_vendor_semantics(vendor)
        color_label = vendor.color or ""
        desc_name = " ".join(part for part in (vendor.brand, color_label, sem["name_core"]) if part)
        if len(desc_name) < 3:
            desc_name = f"{vendor.sku} Furniture Item"

        primary_dim = vendor.product_dimensions[0] if vendor.product_dimensions else None
        dim_text = primary_dim.dim_text if primary_dim else None
        if dim_text is None and primary_dim and (primary_dim.length_in or primary_dim.width_in):
            dim_text = (
                f"{primary_dim.length_in or '?'}x"
                f"{primary_dim.width_in or '?'}x"
                f"{primary_dim.height_in or '?'}"
            )

        evidence: dict[str, list[str]] = {
            "sku": ["SKU"],
            "brand": ["Brand"] if vendor.brand else [],
            "color": ["Color"] if vendor.color else [],
            "material": ["Material Used"] if vendor.material_used else [],
            "dimensions": ["Dim1 / Weight1"] if primary_dim else [],
            "features": list(vendor.raw_bullets.keys())[:8] if vendor.raw_bullets else ["Bullet 1"],
        }
        image_ctx = load_optional_image_metadata(self._settings.image_output_root, vendor.sku)
        supp_title = product_content.product_title if product_content else None

        warnings: list[str] = []
        if not image_ctx:
            warnings.append(
                "No prior M04 lifestyle metadata on disk; research profile relies on verified "
                "vendor data and optional M03 copy."
            )

        return CompetitorResearchProfile(
            sku=vendor.sku,
            product_name=desc_name,
            brand=vendor.brand,
            vendor=vendor.vendor_name,
            category=vendor.category,
            product_type=sem["product_type"],
            intended_use=sem["intended_use"],
            color=vendor.color,
            material=vendor.material_used,
            style=sem["style"] or (product_content.attributes.style if product_content else None),
            dimensions=dim_text,
            length_in=primary_dim.length_in if primary_dim else None,
            width_in=primary_dim.width_in if primary_dim else None,
            height_in=primary_dim.height_in if primary_dim else None,
            weight_lbs=primary_dim.weight_lbs if primary_dim else None,
            component_count=sem["component_count"],
            is_bundle_or_set=sem["is_bundle_or_set"],
            important_product_features=list(vendor.cleaned_bullets[:6]),
            assembly_required=vendor.assembly_required,
            distinguishing_characteristics=sem["characteristics"],
            source_image_url=vendor.image_url,
            image_context=image_ctx,
            supplementary_content_title=supp_title,
            source_evidence=evidence,
            warnings=warnings,
            created_at_utc=datetime.now(UTC),
            schema_version=self._settings.competitor_schema_version,
        )

    def generate_search_queries(
        self,
        profile: CompetitorResearchProfile,
        *,
        dry_run: bool = False,
    ) -> tuple[list[CompetitorSearchQuery], dict[str, int], Decimal | None]:
        """Stage B: Build targeted, attribute-grounded search queries with optional Gemini help."""
        now = datetime.now(UTC)
        queries: list[CompetitorSearchQuery] = []
        max_q = self._settings.competitor_max_queries_per_sku

        color_clean = (profile.color or "").split(",")[0].strip()
        mat_clean = " ".join((profile.material or "").split(",")[:2]).strip()
        core_type = profile.product_type.replace("_", " ")
        top_feats = " ".join(profile.distinguishing_characteristics[:2])

        # Query 1: Category + defining features + material (core competitor discovery)
        q1_parts = [color_clean, mat_clean, core_type, top_feats]
        q1_text = " ".join(p for p in q1_parts if p).strip()
        queries.append(
            CompetitorSearchQuery(
                sku=profile.sku,
                query_id="Q1",
                query_text=q1_text or f"{profile.product_name}",
                query_strategy="product_type_material_features",
                grounding_attributes_used=[
                    k
                    for k, v in [
                        ("color", color_clean),
                        ("material", mat_clean),
                        ("product_type", core_type),
                    ]
                    if v
                ],
                generated_by="deterministic",
                created_at_utc=now,
                schema_version=self._settings.competitor_schema_version,
            )
        )

        # Query 2: Size / width class + product type synonym for dimensional peers
        if len(queries) < max_q:
            size_hint = f"{int(round(profile.length_in))} inch" if profile.length_in else ""
            q2_text = " ".join(p for p in (size_hint, core_type, color_clean, "price") if p).strip()
            queries.append(
                CompetitorSearchQuery(
                    sku=profile.sku,
                    query_id="Q2",
                    query_text=q2_text,
                    query_strategy="dimensions_category_price",
                    grounding_attributes_used=[
                        k for k, v in [("length_in", size_hint), ("product_type", core_type)] if v
                    ],
                    generated_by="deterministic",
                    created_at_utc=now,
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        # Query 3: Official brand SKU check (if verified online, enables Benzara reference check)
        if len(queries) < max_q and profile.brand:
            q3_text = f"{profile.brand} {profile.sku} {core_type}"
            queries.append(
                CompetitorSearchQuery(
                    sku=profile.sku,
                    query_id="Q3",
                    query_text=q3_text.strip(),
                    query_strategy="brand_sku_identity",
                    grounding_attributes_used=["brand", "sku", "product_type"],
                    generated_by="deterministic",
                    created_at_utc=now,
                    schema_version=self._settings.competitor_schema_version,
                )
            )

        tokens = {"prompt_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cost: Decimal | None = None

        can_refine = (
            not dry_run
            and self._settings.competitor_enable_llm_query_refinement
            and self._text_service is not None
            and len(queries) < max_q
        )
        if can_refine and self._text_service is not None:
            try:
                allowed_nums = set(_NUM_TOKEN_RE.findall(profile.dimensions or ""))
                allowed_nums.update(
                    _NUM_TOKEN_RE.findall(" ".join(profile.important_product_features))
                )
                prompt = (
                    f"Suggest up to {max_q - len(queries)} concise retail comparison queries "
                    f"for:\n{profile.model_dump_json(indent=2)}\n\n"
                    f"Existing queries: {[q.query_text for q in queries]}"
                )
                res = self._text_service.generate_structured(
                    sku=profile.sku,
                    system_instruction=self._query_system_prompt,
                    prompt=prompt,
                    response_schema=LLMQuerySuggestionsOutput,
                    temperature=0.1,
                )
                tokens["prompt_tokens"] += res.prompt_tokens
                tokens["output_tokens"] += res.output_tokens
                tokens["total_tokens"] += res.total_tokens
                cost = res.estimated_cost_usd

                for idx, suggestion in enumerate(res.parsed.queries, start=len(queries) + 1):
                    if len(queries) >= max_q:
                        break
                    q_lower = suggestion.query_text.lower()
                    # Reject hallucinated numeric dims or ungrounded hype/materials
                    q_nums = set(_NUM_TOKEN_RE.findall(q_lower))
                    if q_nums - allowed_nums:
                        continue
                    if any(
                        bad in q_lower and bad not in (profile.material or "").lower()
                        for bad in _FORBIDDEN_UNGROUNDED_CLAIMS
                    ):
                        continue
                    queries.append(
                        CompetitorSearchQuery(
                            sku=profile.sku,
                            query_id=f"Q{idx}",
                            query_text=suggestion.query_text.strip(),
                            query_strategy=suggestion.query_strategy,
                            grounding_attributes_used=suggestion.grounding_attributes,
                            generated_by=res.model_used,
                            created_at_utc=now,
                            schema_version=self._settings.competitor_schema_version,
                        )
                    )
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                self._logger.warning(
                    "LLM query refinement skipped for SKU '%s': %s", profile.sku, exc
                )

        return queries[:max_q], tokens, cost

    def discover_candidates(
        self,
        *,
        profile: CompetitorResearchProfile,
        queries: list[CompetitorSearchQuery],
        max_candidates: int,
        dry_run: bool = False,
    ) -> tuple[list[CompetitorCandidate], dict[str, Any]]:
        """Stage C: Execute discovery across queries, filter obvious non-PDPs, and deduplicate."""
        telemetry: dict[str, Any] = {
            "provider": "dry_run_disabled"
            if dry_run
            else (
                self._discovery_provider.provider_name
                if self._discovery_provider
                else "unconfigured"
            ),
            "raw_candidates_count": 0,
            "duplicate_candidates_count": 0,
            "prompt_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "retries": 0,
            "estimated_cost_usd": None,
            "warnings": [],
        }
        if dry_run or self._discovery_provider is None:
            return [], telemetry

        raw_hits: list[RawDiscoveryHit] = []
        cost_acc = Decimal("0")
        has_cost = False
        per_query_cap = max(2, max_candidates)

        for q in queries:
            try:
                batch = self._discovery_provider.search(
                    sku=profile.sku,
                    query=q,
                    max_results=per_query_cap,
                )
            except PermanentAPIError:
                raise
            except (TransientAPIError, InvalidResponseError) as exc:
                telemetry["warnings"].append(f"Discovery failed for query '{q.query_text}': {exc}")
                if isinstance(exc, TransientAPIError) and exc.quota_exhausted:
                    break
                continue

            telemetry["prompt_tokens"] += batch.prompt_tokens
            telemetry["output_tokens"] += batch.output_tokens
            telemetry["total_tokens"] += batch.total_tokens
            telemetry["retries"] += batch.retries
            telemetry["warnings"].extend(batch.warnings)
            if batch.estimated_cost_usd is not None:
                cost_acc += batch.estimated_cost_usd
                has_cost = True
            raw_hits.extend(batch.hits)

        if has_cost:
            telemetry["estimated_cost_usd"] = cost_acc.quantize(Decimal("0.000001"))

        telemetry["raw_candidates_count"] = len(raw_hits)
        deduped, dup_count = self._deduplicate_hits(
            sku=profile.sku,
            profile=profile,
            raw_hits=raw_hits,
            provider_name=self._discovery_provider.provider_name,
            max_candidates=max_candidates,
        )
        telemetry["duplicate_candidates_count"] = dup_count
        return deduped, telemetry

    def _deduplicate_hits(
        self,
        *,
        sku: str,
        profile: CompetitorResearchProfile,
        raw_hits: list[RawDiscoveryHit],
        provider_name: str,
        max_candidates: int,
    ) -> tuple[list[CompetitorCandidate], int]:
        now = datetime.now(UTC)
        by_dedup_key: dict[str, CompetitorCandidate] = {}
        dup_count = 0

        for hit in raw_hits:
            raw_url = hit.source_url.strip()
            if not raw_url.lower().startswith(("http://", "https://")):
                continue
            canonical = normalize_canonical_url(raw_url)
            domain = extract_domain(canonical)
            retailer_sku = hit.retailer_sku or extract_retailer_sku_from_url(canonical)
            retailer_label, source_type = classify_retailer_from_domain(
                domain, title_hint=hit.chunk_domain_hint
            )
            retailer_name = hit.retailer_name or retailer_label

            # Deduplicate strictly by canonical URL OR exact (domain, retailer_sku)
            dedup_key = (
                f"{domain}::sku::{retailer_sku}"
                if retailer_sku and "vertexaisearch.cloud.google.com" not in domain
                else f"url::{canonical}"
            )
            if dedup_key in by_dedup_key:
                dup_count += 1
                existing = by_dedup_key[dedup_key]
                dup_urls = list(dict.fromkeys([*existing.duplicate_source_urls, raw_url]))
                queries_merged = list(
                    dict.fromkeys(
                        [*existing.search_queries, *([hit.query_used] if hit.query_used else [])]
                    )
                )
                by_dedup_key[dedup_key] = existing.model_copy(
                    update={"duplicate_source_urls": dup_urls, "search_queries": queries_merged}
                )
                continue

            if len(by_dedup_key) >= max_candidates:
                continue

            non_pdp_reason = _is_non_pdp_search_or_category_url(canonical)
            cand_id = f"C_{hashlib.sha256(dedup_key.encode()).hexdigest()[:10]}"
            lowered_ctx = (
                f"{hit.title} {canonical} {hit.brand or ''} {hit.retailer_name or ''}".lower()
            )
            is_self = any(
                b in lowered_ctx
                for b in filter(
                    None,
                    [
                        profile.brand.lower() if profile.brand else None,
                        "benjara",
                        "lilola home",
                        profile.sku.lower(),
                    ],
                )
            )

            cand = CompetitorCandidate(
                sku=sku,
                candidate_id=cand_id,
                source_url=raw_url,  # type: ignore[arg-type]
                canonical_url=canonical,  # type: ignore[arg-type]
                domain=domain,
                title=hit.title[:300] or domain,
                snippet=hit.snippet[:600],
                retailer_name=retailer_name,
                brand=hit.brand,
                retailer_sku=retailer_sku,
                discovery_provider=provider_name,
                search_queries=[hit.query_used] if hit.query_used else [],
                source_references=[raw_url],
                retrieved_timestamp_utc=now,
                source_type=source_type,
                is_self_brand_listing=is_self,
                is_rejected_non_pdp=non_pdp_reason is not None,
                rejection_reason=non_pdp_reason,
                verification_status=(
                    CompetitorVerificationStatus.REJECTED
                    if non_pdp_reason
                    else CompetitorVerificationStatus.UNVERIFIED
                ),
                confidence=ConfidenceLevel.LOW,
                schema_version=self._settings.competitor_schema_version,
            )
            by_dedup_key[dedup_key] = cand

        return list(by_dedup_key.values()), dup_count
