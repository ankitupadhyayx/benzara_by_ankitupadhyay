"""M05 Stage 6-7: Prompt-injection-safe HTML/JSON-LD extraction and source verification."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

from config import AppSettings
from schemas import (
    CompetitorCandidate,
    CompetitorProduct,
    CompetitorSource,
    CompetitorVerificationStatus,
    ConfidenceLevel,
    SourceType,
)
from services.competitor_search_service import (
    classify_retailer_from_domain,
    extract_retailer_sku_from_url,
)
from services.competitor_source_service import FetchedPageOutcome
from utils.url_safety import normalize_canonical_url

_PROMPT_INJECTION_CLAUSE_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions[^.\n]*\.?|"
    r"system\s+prompt[^.\n]*\.?|you\s+are\s+now\s+[^.\n]*\.?|"
    r"<\s*/?\s*(?:system|assistant|tool_call)\b[^>]*>|"
    r"act\s+as\s+system[^.\n]*\.?)",
    re.IGNORECASE,
)

_WHITESPACE_RE = re.compile(r"\s+")
_DIM_TRIPLE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:in(?:ch(?:es)?)?|\"|'')?\s*(?:W|L|D|H)?\s*[x×]\s*"
    r"(\d+(?:\.\d+)?)\s*(?:in(?:ch(?:es)?)?|\"|'')?\s*(?:W|L|D|H)?\s*[x×]\s*"
    r"(\d+(?:\.\d+)?)\s*(?:in(?:ch(?:es)?)?|\"|'')?",
    re.IGNORECASE,
)
_WIDTH_SINGLE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:-|\s)?(?:in(?:ch(?:es)?)?|\"|'')\s*(?:W|wide|width)", re.IGNORECASE
)
_WEIGHT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:lbs?|pounds?)\b", re.IGNORECASE)

_SEARCH_PAGE_TITLE_HINTS: tuple[str, ...] = (
    "search results",
    "amazon.com:",
    "shop all",
    ": target",
)


def sanitize_untrusted_text(raw: str, *, max_len: int = 1200) -> str:
    """Strip HTML/control junk and neutralize prompt-injection clauses in external text."""
    cleaned_lines: list[str] = []
    for line in raw.splitlines():
        compact = _WHITESPACE_RE.sub(" ", line).strip()
        if not compact:
            continue
        sanitized_line = _PROMPT_INJECTION_CLAUSE_RE.sub(" [REMOVED_UNTRUSTED_DIRECTIVE] ", compact)
        cleaned_lines.append(_WHITESPACE_RE.sub(" ", sanitized_line).strip())
    joined = " ".join(cleaned_lines)
    return joined[:max_len].strip()


class _StructuredHTMLCollector(HTMLParser):
    """Lightweight stdlib HTML parser for title, meta, canonical, JSON-LD, and text."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.canonical_href: str | None = None
        self.meta_tags: dict[str, str] = {}
        self.jsonld_blocks: list[str] = []
        self.visible_text_parts: list[str] = []

        self._in_title = False
        self._in_jsonld = False
        self._jsonld_buf: list[str] = []
        self._skip_depth = 0
        self._h1_parts: list[str] = []
        self._in_h1 = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}

        if t in {"script", "style", "noscript", "template", "svg"}:
            if t == "script" and attr_map.get("type", "").lower() == "application/ld+json":
                self._in_jsonld = True
                self._jsonld_buf = []
            else:
                self._skip_depth += 1
            return

        if t == "title":
            self._in_title = True
        elif t == "h1":
            self._in_h1 = True
        elif t == "link":
            rel = attr_map.get("rel", "").lower()
            href = attr_map.get("href", "")
            if "canonical" in rel.split() and href and self.canonical_href is None:
                self.canonical_href = href
        elif t == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "")
            if key and content and key not in self.meta_tags:
                self.meta_tags[key] = content

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_jsonld:
            self._in_jsonld = False
            raw = "".join(self._jsonld_buf).strip()
            if raw:
                self.jsonld_blocks.append(raw)
            self._jsonld_buf = []
            return
        if t in {"script", "style", "noscript", "template", "svg"}:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif t == "h1":
            self._in_h1 = False

    def handle_data(self, data: str) -> None:
        if self._in_jsonld:
            self._jsonld_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        if self._in_h1:
            self._h1_parts.append(data)
        stripped = data.strip()
        if stripped:
            self.visible_text_parts.append(stripped)

    @property
    def page_title(self) -> str:
        return sanitize_untrusted_text(" ".join(self.title_parts), max_len=300)

    @property
    def h1_title(self) -> str:
        return sanitize_untrusted_text(" ".join(self._h1_parts), max_len=300)

    @property
    def visible_text(self) -> str:
        return sanitize_untrusted_text(" ".join(self.visible_text_parts), max_len=8000)


def _walk_jsonld_products(payload: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(payload, dict):
        raw_type = payload.get("@type")
        types = (
            [str(x).lower() for x in raw_type]
            if isinstance(raw_type, list)
            else ([str(raw_type).lower()] if raw_type else [])
        )
        if any(t == "product" or t.endswith(":product") for t in types):
            found.append(payload)
        for val in payload.values():
            if isinstance(val, (dict, list)):
                found.extend(_walk_jsonld_products(val))
    elif isinstance(payload, list):
        for item in payload:
            found.extend(_walk_jsonld_products(item))
    return found


def _extract_product_type_and_use(text: str) -> tuple[str, str, int | None, bool | None]:
    lowered = text.lower()
    comp_count: int | None = None
    is_bundle: bool | None = None

    set_match = re.search(r"\b(\d+)\s*[-\s]?\s*(?:piece|pc)\b", lowered)
    if set_match:
        comp_count = int(set_match.group(1))
        is_bundle = comp_count > 1
    elif "set of " in lowered:
        is_bundle = True

    if any(k in lowered for k in ("power recliner", "power reclining chair", "reclining chair")):
        return (
            "power_recliner",
            "living room reclining seating",
            comp_count or 1,
            is_bundle or False,
        )
    if any(k in lowered for k in ("chaise", "sofa bed", "sleeper chair", "lounge chair")):
        return (
            "sofa_chaise",
            "living room oversized lounge seating",
            comp_count or 1,
            is_bundle or False,
        )
    if any(k in lowered for k in ("dresser", "chest of drawers", "tall chest", "drawer chest")):
        return (
            "dresser_chest",
            "bedroom vertical garment storage",
            comp_count or 1,
            is_bundle or False,
        )
    if "coffee table" in lowered and (is_bundle or "set" in lowered or "end table" in lowered):
        return "coffee_table_set", "living room coffee and end table set", comp_count or 2, True
    if any(k in lowered for k in ("coffee table", "cocktail table")):
        return (
            "coffee_table",
            "living room center coffee table",
            comp_count or 1,
            is_bundle or False,
        )
    if any(k in lowered for k in ("sideboard", "buffet", "server cabinet")):
        return (
            "sideboard_buffet",
            "dining or living room storage sideboard",
            comp_count or 1,
            is_bundle or False,
        )
    if any(
        k in lowered for k in ("tv stand", "media console", "entertainment center", "media cabinet")
    ):
        if "fireplace" in lowered or "electric fireplace" in lowered:
            return (
                "fireplace_tv_stand",
                "living room media console with electric fireplace",
                1,
                False,
            )
        return "tv_stand", "living room television media console", 1, False
    if "dining chair" in lowered or "bar stool" in lowered:
        return "dining_chair", "dining seating", 1, False
    if "dining table" in lowered:
        return "dining_table", "dining table", 1, False
    return "unknown", "unknown", comp_count, is_bundle


def _parse_dimensions_from_text(
    text: str,
) -> tuple[str | None, float | None, float | None, float | None, float | None]:
    dim_text: str | None = None
    length_in: float | None = None
    width_in: float | None = None
    height_in: float | None = None
    weight_lbs: float | None = None

    m3 = _DIM_TRIPLE_RE.search(text)
    if m3:
        d1, d2, d3 = float(m3.group(1)), float(m3.group(2)), float(m3.group(3))
        if 4.0 <= d1 <= 200.0 and 4.0 <= d2 <= 200.0 and 4.0 <= d3 <= 200.0:
            length_in, width_in, height_in = d1, d2, d3
            dim_text = f"{d1:g}x{d2:g}x{d3:g} in"
    else:
        mw = _WIDTH_SINGLE_RE.search(text)
        if mw:
            w_val = float(mw.group(1))
            if 8.0 <= w_val <= 150.0:
                length_in = w_val
                dim_text = f"{w_val:g} in wide"

    wt = _WEIGHT_RE.search(text)
    if wt:
        val = float(wt.group(1))
        if 1.0 <= val <= 1000.0:
            weight_lbs = val
    return dim_text, length_in, width_in, height_in, weight_lbs


@dataclass(frozen=True)
class VerifiedPageBundle:
    """Consolidated verification outcome passed to matching and pricing services."""

    source: CompetitorSource
    product: CompetitorProduct | None
    raw_price_signals: dict[str, Any] = field(default_factory=dict)


class CompetitorVerificationService:
    """Verifies candidate webpages safely, parses JSON-LD/meta/text, and builds evidence records."""

    def __init__(self, settings: AppSettings, *, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.competitor_verification")

    def verify_from_page(
        self,
        *,
        candidate: CompetitorCandidate,
        fetched: FetchedPageOutcome | None,
    ) -> VerifiedPageBundle:
        """Produce CompetitorSource and optional CompetitorProduct strictly grounded in page."""
        # Case 1: Snippet-only (never fetched) -> remains explicitly UNVERIFIED
        if fetched is None:
            source = CompetitorSource(
                sku=candidate.sku,
                candidate_id=candidate.candidate_id,
                source_url=candidate.source_url,
                canonical_url=candidate.canonical_url,
                website_domain=candidate.domain,
                retailer_name=candidate.retailer_name or candidate.domain,
                brand=candidate.brand,
                product_title=candidate.title,
                product_identifier=candidate.retailer_sku,
                source_type=candidate.source_type,
                http_status_code=None,
                access_status="not_fetched_snippet_only",
                page_retrieval_timestamp_utc=candidate.retrieved_timestamp_utc,
                product_identity_evidence=[f"search_snippet:{candidate.title}"],
                verification_status=CompetitorVerificationStatus.UNVERIFIED,
                verification_notes=(
                    "Search discovery snippet only; destination product page not fetched."
                ),
                source_references=[str(candidate.source_url)],
                confidence=ConfidenceLevel.LOW,
                schema_version=self._settings.competitor_schema_version,
            )
            return VerifiedPageBundle(source=source, product=None)

        domain = fetched.domain or candidate.domain
        retailer_label, source_type = classify_retailer_from_domain(
            domain, title_hint=candidate.retailer_name
        )
        retailer_name = (
            retailer_label
            if source_type != SourceType.UNCLASSIFIED
            else (candidate.retailer_name or retailer_label)
        )

        # Case 2: Candidate rejected pre-fetch or HTTP/robots/CAPTCHA/SSRF inaccessible
        if candidate.is_rejected_non_pdp or fetched.verification_hint in (
            CompetitorVerificationStatus.INACCESSIBLE,
            CompetitorVerificationStatus.REJECTED,
        ):
            status = (
                CompetitorVerificationStatus.REJECTED
                if (
                    candidate.is_rejected_non_pdp
                    or fetched.verification_hint == CompetitorVerificationStatus.REJECTED
                )
                else CompetitorVerificationStatus.INACCESSIBLE
            )
            reason = candidate.rejection_reason or fetched.error_reason or fetched.access_status
            source = CompetitorSource(
                sku=candidate.sku,
                candidate_id=candidate.candidate_id,
                source_url=candidate.source_url,
                canonical_url=(fetched.canonical_url or candidate.canonical_url),  # type: ignore[arg-type]
                website_domain=domain,
                retailer_name=retailer_name,
                brand=candidate.brand,
                product_title=candidate.title,
                product_identifier=candidate.retailer_sku,
                source_type=source_type,
                http_status_code=fetched.http_status_code,
                access_status=fetched.access_status,
                page_retrieval_timestamp_utc=fetched.retrieved_timestamp_utc,
                verification_status=status,
                verification_notes=reason,
                source_references=[str(fetched.canonical_url or candidate.source_url)],
                confidence=ConfidenceLevel.INSUFFICIENT,
                errors=[reason],
                schema_version=self._settings.competitor_schema_version,
            )
            return VerifiedPageBundle(source=source, product=None)

        # Case 3: Parse HTTP 200 HTML safely
        html_text = fetched.html_text or ""
        collector = _StructuredHTMLCollector()
        collector.feed(html_text)
        collector.close()

        base_url = fetched.final_url or str(candidate.canonical_url)
        raw_canonical = (
            urljoin(base_url, collector.canonical_href) if collector.canonical_href else base_url
        )
        canonical_str = (
            normalize_canonical_url(raw_canonical)
            if raw_canonical.lower().startswith(("http://", "https://"))
            else (fetched.canonical_url or str(candidate.canonical_url))
        )

        jsonld_products: list[dict[str, Any]] = []
        for raw_block in collector.jsonld_blocks:
            try:
                decoded = json.loads(raw_block)
                jsonld_products.extend(_walk_jsonld_products(decoded))
            except json.JSONDecodeError:
                continue

        primary_jld = jsonld_products[0] if jsonld_products else {}
        jld_name = sanitize_untrusted_text(str(primary_jld.get("name") or ""), max_len=240)
        jld_brand_raw = primary_jld.get("brand")
        jld_brand = (
            sanitize_untrusted_text(str(jld_brand_raw.get("name") or ""), max_len=100)
            if isinstance(jld_brand_raw, dict)
            else sanitize_untrusted_text(str(jld_brand_raw or ""), max_len=100)
        ) or None
        jld_sku = (
            str(
                primary_jld.get("sku") or primary_jld.get("mpn") or primary_jld.get("gtin13") or ""
            ).strip()
            or None
        )
        jld_desc = sanitize_untrusted_text(str(primary_jld.get("description") or ""), max_len=800)

        meta = collector.meta_tags
        og_title = sanitize_untrusted_text(meta.get("og:title") or "", max_len=240)
        meta_desc = sanitize_untrusted_text(
            meta.get("description") or meta.get("og:description") or "", max_len=500
        )
        resolved_title = (
            jld_name or collector.h1_title or og_title or collector.page_title or candidate.title
        )
        lowered_title = resolved_title.lower()

        # Check if retrieved HTML is actually a search results or category directory page
        og_type = (meta.get("og:type") or "").lower()
        is_non_pdp_html = (
            not primary_jld
            and "product:price:amount" not in meta
            and (
                any(tok in lowered_title for tok in _SEARCH_PAGE_TITLE_HINTS)
                or (
                    og_type == "website"
                    and "add to cart" not in collector.visible_text.lower()
                    and "price" not in collector.visible_text.lower()
                )
            )
        )
        if is_non_pdp_html:
            source = CompetitorSource(
                sku=candidate.sku,
                candidate_id=candidate.candidate_id,
                source_url=candidate.source_url,
                canonical_url=canonical_str,  # type: ignore[arg-type]
                website_domain=domain,
                retailer_name=retailer_name,
                brand=jld_brand or candidate.brand,
                product_title=resolved_title,
                product_identifier=jld_sku or candidate.retailer_sku,
                source_type=source_type,
                http_status_code=fetched.http_status_code,
                access_status=fetched.access_status,
                page_retrieval_timestamp_utc=fetched.retrieved_timestamp_utc,
                verification_status=CompetitorVerificationStatus.REJECTED,
                verification_notes=(
                    "Retrieved page appears to be a search/category index rather "
                    "than a single product page."
                ),
                source_references=[canonical_str],
                confidence=ConfidenceLevel.LOW,
                errors=["Non-product category/search page rejected."],
                schema_version=self._settings.competitor_schema_version,
            )
            return VerifiedPageBundle(source=source, product=None)

        page_updated_ts = self._parse_timestamp(
            meta.get("article:modified_time")
            or meta.get("og:updated_time")
            or fetched.last_modified_header
        )
        raw_offers = primary_jld.get("offers")
        offers_list = (
            raw_offers
            if isinstance(raw_offers, list)
            else ([raw_offers] if isinstance(raw_offers, dict) else [])
        )

        identity_evidence: list[str] = []
        if primary_jld:
            identity_evidence.append(f"jsonld:Product({resolved_title[:80]})")
        if collector.h1_title:
            identity_evidence.append(f"html_h1:{collector.h1_title[:80]}")
        if jld_sku:
            identity_evidence.append(f"jsonld_sku:{jld_sku}")
        if jld_brand:
            identity_evidence.append(f"jsonld_brand:{jld_brand}")

        price_evidence: list[str] = []
        currency_evidence: list[str] = []
        availability_evidence: list[str] = []
        for idx, off in enumerate(offers_list):
            if not isinstance(off, dict):
                continue
            p_val = off.get("price") or off.get("lowPrice")
            c_val = off.get("priceCurrency")
            a_val = off.get("availability")
            if p_val is not None:
                price_evidence.append(f"jsonld_offer[{idx}].price={p_val}")
            if c_val:
                currency_evidence.append(f"jsonld_offer[{idx}].priceCurrency={c_val}")
            if a_val:
                availability_evidence.append(f"jsonld_offer[{idx}].availability={a_val}")

        if "product:price:amount" in meta:
            price_evidence.append(f"meta[product:price:amount]={meta['product:price:amount']}")
        if "product:price:currency" in meta:
            currency_evidence.append(
                f"meta[product:price:currency]={meta['product:price:currency']}"
            )

        # Strong PDP signal -> VERIFIED; HTML page without Product schema -> PARTIALLY_VERIFIED
        has_strong_pdp = bool(primary_jld and resolved_title) or (
            bool(collector.h1_title)
            and ("product:price:amount" in meta or "og:price:amount" in meta)
        )
        ver_status = (
            CompetitorVerificationStatus.VERIFIED
            if has_strong_pdp
            else CompetitorVerificationStatus.PARTIALLY_VERIFIED
        )
        conf = ConfidenceLevel.HIGH if primary_jld else ConfidenceLevel.MEDIUM

        full_text = sanitize_untrusted_text(
            f"{resolved_title}. {jld_desc}. {meta_desc}. {collector.visible_text[:3000]}",
            max_len=4000,
        )
        ptype, intended_use, comp_count, is_bundle = _extract_product_type_and_use(
            f"{resolved_title} {jld_desc}"
        )
        dim_text, l_in, w_in, h_in, wt_lbs = _parse_dimensions_from_text(full_text)

        condition = self._detect_condition(
            primary_jld=primary_jld, offers=offers_list, text=full_text
        )
        color = sanitize_untrusted_text(
            str(primary_jld.get("color") or ""), max_len=80
        ) or self._extract_color_hint(full_text)
        material = sanitize_untrusted_text(
            str(primary_jld.get("material") or ""), max_len=120
        ) or self._extract_material_hint(full_text)

        variant_options = self._extract_variant_hints(collector.visible_text)
        avail_text = self._extract_availability_text(
            offers_list=offers_list, meta=meta, visible_text=collector.visible_text
        )
        is_self = any(
            tok in f"{resolved_title} {jld_brand or ''} {canonical_str}".lower()
            for tok in ("benjara", "lilola home", candidate.sku.lower())
        )
        retailer_sku = (
            jld_sku or candidate.retailer_sku or extract_retailer_sku_from_url(canonical_str)
        )

        source = CompetitorSource(
            sku=candidate.sku,
            candidate_id=candidate.candidate_id,
            source_url=candidate.source_url,
            canonical_url=canonical_str,  # type: ignore[arg-type]
            website_domain=domain,
            retailer_name=retailer_name,
            brand=jld_brand or candidate.brand,
            product_title=resolved_title,
            product_identifier=retailer_sku,
            source_type=source_type,
            http_status_code=fetched.http_status_code,
            access_status=fetched.access_status,
            page_retrieval_timestamp_utc=fetched.retrieved_timestamp_utc,
            page_updated_timestamp_utc=page_updated_ts,
            product_identity_evidence=identity_evidence or [f"page_title:{resolved_title[:80]}"],
            price_evidence=price_evidence,
            currency_evidence=currency_evidence,
            availability_evidence=availability_evidence or ([avail_text] if avail_text else []),
            verification_status=ver_status,
            verification_notes=(
                "Verified single product page via structured JSON-LD / meta tags."
                if ver_status == CompetitorVerificationStatus.VERIFIED
                else "Accessible product page verified via title/DOM without full Product schema."
            ),
            source_references=[canonical_str],
            confidence=conf,
            schema_version=self._settings.competitor_schema_version,
        )

        features = self._extract_feature_bullets(jld_desc or meta_desc, collector.visible_text)
        comp_product = CompetitorProduct(
            sku=candidate.sku,
            candidate_id=candidate.candidate_id,
            canonical_url=canonical_str,  # type: ignore[arg-type]
            domain=domain,
            retailer_name=retailer_name,
            brand=jld_brand or candidate.brand,
            title=resolved_title,
            product_type=ptype,
            intended_use=intended_use,
            category=sanitize_untrusted_text(str(primary_jld.get("category") or ""), max_len=80)
            or None,
            color=color,
            material=material,
            dimensions_text=dim_text,
            length_in=l_in,
            width_in=w_in,
            height_in=h_in,
            weight_lbs=wt_lbs,
            component_count=comp_count,
            is_bundle_or_set=is_bundle,
            is_self_brand_listing=is_self,
            condition=condition,
            features=features,
            variant_options=variant_options,
            selected_variant=color if (color and not variant_options) else None,
            availability=avail_text,
            stock_status=avail_text,
            source_references=[canonical_str, *identity_evidence[:3]],
            retrieved_timestamp_utc=fetched.retrieved_timestamp_utc,
            verification_status=ver_status,
            confidence=conf,
            schema_version=self._settings.competitor_schema_version,
        )

        raw_price_signals = {
            "jsonld_offers": offers_list,
            "meta": meta,
            "visible_text": collector.visible_text[:4500],
            "page_title": resolved_title,
            "domain": domain,
            "canonical_url": canonical_str,
            "page_updated_ts": page_updated_ts,
            "variant_options": variant_options,
            "availability": avail_text,
        }
        return VerifiedPageBundle(
            source=source,
            product=comp_product,
            raw_price_signals=raw_price_signals,
        )

    @staticmethod
    def _parse_timestamp(raw: str | None) -> datetime | None:
        if not raw:
            return None
        cleaned = raw.strip()
        try:
            dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except ValueError:
            pass
        try:
            dt = parsedate_to_datetime(cleaned)
            return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _detect_condition(
        *, primary_jld: dict[str, Any], offers: list[dict[str, Any]], text: str
    ) -> str:
        cond_vals = [str(primary_jld.get("itemCondition") or "")]
        for off in offers:
            if isinstance(off, dict):
                cond_vals.append(str(off.get("itemCondition") or ""))
        joined = f"{' '.join(cond_vals)} {text[:600]}".lower()
        if any(
            k in joined
            for k in ("usedcondition", "pre-owned", "preowned", "secondhand", "used condition")
        ):
            return "used"
        if any(
            k in joined
            for k in ("refurbishedcondition", "refurbished", "renewed", "open-box", "open box")
        ):
            return "refurbished"
        return "new"

    @staticmethod
    def _extract_color_hint(text: str) -> str | None:
        lowered = text.lower()
        for col in (
            "ice gray",
            "dark gray",
            "light gray",
            "gray walnut",
            "white walnut",
            "light oak",
            "espresso",
            "black",
            "white",
            "walnut",
            "charcoal",
            "beige",
            "taupe",
            "brown",
            "gold",
            "silver",
        ):
            if re.search(rf"\b{re.escape(col)}\b", lowered):
                return col.title()
        return None

    @staticmethod
    def _extract_material_hint(text: str) -> str | None:
        lowered = text.lower()
        found: list[str] = []
        for mat in (
            "leather aire",
            "faux leather",
            "bonded leather",
            "velvet",
            "corduroy",
            "linen",
            "faux marble",
            "engineered wood",
            "particle board",
            "mdf",
            "solid wood",
            "metal",
            "glass",
        ):
            if mat in lowered:
                found.append(mat.title())
        return ", ".join(found) if found else None

    @staticmethod
    def _extract_variant_hints(visible_text: str) -> list[str]:
        lowered = visible_text.lower()
        hints: list[str] = []
        for pat in (
            r"select\s+(?:a\s+)?(?:color|size|style|finish|option)",
            r"available\s+in\s+\d+\s+(?:colors|sizes|finishes)",
            r"choose\s+(?:your\s+)?(?:size|color|configuration)",
        ):
            m = re.search(pat, lowered)
            if m:
                hints.append(m.group(0))
        return hints

    @staticmethod
    def _extract_availability_text(
        *, offers_list: list[dict[str, Any]], meta: dict[str, str], visible_text: str
    ) -> str | None:
        for off in offers_list:
            if isinstance(off, dict) and off.get("availability"):
                val = str(off["availability"]).rsplit("/", 1)[-1]
                return sanitize_untrusted_text(val, max_len=60)
        if "product:availability" in meta:
            return sanitize_untrusted_text(meta["product:availability"], max_len=60)
        lowered = visible_text.lower()
        if "out of stock" in lowered or "currently unavailable" in lowered:
            return "OutOfStock"
        if "in stock" in lowered or "add to cart" in lowered:
            return "InStock"
        return None

    @staticmethod
    def _extract_feature_bullets(desc_text: str, visible_text: str) -> list[str]:
        features: list[str] = []
        src = f"{desc_text}. {visible_text[:1500]}".lower()
        for tok in (
            "power recline",
            "power headrest",
            "usb",
            "led",
            "cup holder",
            "bluetooth",
            "electric fireplace",
            "heater",
            "faux marble",
            "corduroy",
            "leather",
            "drawer",
            "storage",
        ):
            if tok in src:
                features.append(tok)
        return features[:10]
