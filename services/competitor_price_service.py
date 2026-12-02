"""M05 Step 9: Deterministic Decimal price extraction, variant disambiguation & freshness check."""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from config import AppSettings
from schemas import (
    CompetitorPriceObservation,
    CompetitorProduct,
    CompetitorProductMatch,
    CompetitorSource,
    CompetitorVerificationStatus,
    ConfidenceLevel,
    PriceStatus,
)

_INSTALLMENT_CONTEXT_RE = re.compile(
    r"(?:/\s*mo\b|per\s+month|monthly|for\s+\d+\s+months|apr|financing|affirm|klarna|afterpay|zip\s+pay)",
    re.IGNORECASE,
)
_SHIPPING_OR_ADDON_CONTEXT_RE = re.compile(
    r"(?:shipping|delivery\s+fee|protection\s+plan|warranty|assembly\s+service|save\s+\$|off\s+your\s+first)",
    re.IGNORECASE,
)
_RANGE_PRICE_RE = re.compile(
    r"(?:CA\$|US\$|C\$|A\$|[$£€])\s*\d[\d,]*(?:\.\d{2})?\s*[-–—to]+\s*(?:CA\$|US\$|C\$|A\$|[$£€])?\s*\d[\d,]*(?:\.\d{2})?",
    re.IGNORECASE,
)
_PRICE_TOKEN_RE = re.compile(
    r"(?P<prefix>CAD|USD|GBP|EUR|AUD|CA\$|US\$|C\$|A\$|[$£€])\s*(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d{1,2})?",
    re.IGNORECASE,
)
_SHIPPING_FEE_RE = re.compile(
    r"(?:shipping|delivery)\s*(?:fee|cost|charge)?[:\s]+(?:CA\$|US\$|[$£€])\s*(\d+(?:\.\d{2})?)",
    re.IGNORECASE,
)
_STRIKETHROUGH_LIST_RE = re.compile(
    r"(?:was|list\s+price|msrp|reg\.?|regular\s+price|original\s+price)[:\s]*(?:CA\$|US\$|C\$|A\$|[$£€])\s*(\d[\d,]*(?:\.\d{2})?)",
    re.IGNORECASE,
)
_SALE_RE = re.compile(
    r"(?:sale\s+price|now|our\s+price|current\s+price)[:\s]*(?:CA\$|US\$|C\$|A\$|[$£€])\s*(\d[\d,]*(?:\.\d{2})?)",
    re.IGNORECASE,
)

_PREFIX_TO_CURRENCY: dict[str, str] = {
    "USD": "USD",
    "US$": "USD",
    "CAD": "CAD",
    "CA$": "CAD",
    "C$": "CAD",
    "GBP": "GBP",
    "£": "GBP",
    "EUR": "EUR",
    "€": "EUR",
    "AUD": "AUD",
    "A$": "AUD",
}


def _to_decimal_price(raw_val: Any) -> Decimal | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    cleaned = str(raw_val).replace(",", "").strip()
    if not cleaned:
        return None
    try:
        dec = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not dec.is_finite() or dec <= Decimal("0"):
        return None
    return dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _infer_currency_from_prefix_and_domain(
    prefix: str, domain: str, text_context: str
) -> str | None:
    p_upper = prefix.upper()
    if p_upper in _PREFIX_TO_CURRENCY:
        return _PREFIX_TO_CURRENCY[p_upper]
    if prefix == "$":
        if domain.endswith(".ca"):
            return (
                "CAD"
                if ("cad" in text_context.lower() or "canada" in text_context.lower())
                else None
            )
        if domain.endswith(".com.au"):
            return "AUD"
        return "USD"
    return None


class CompetitorPriceService:
    """Extracts, validates, and classifies product prices cleanly from verified competitor pages."""

    def __init__(self, settings: AppSettings, *, logger: logging.Logger | None = None) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.competitor_price")

    def extract_price_observation(
        self,
        *,
        source: CompetitorSource,
        product: CompetitorProduct | None,
        match: CompetitorProductMatch | None,
        raw_price_signals: dict[str, Any],
        observed_at_utc: datetime | None = None,
    ) -> CompetitorPriceObservation:
        """Parse current/sale/list/variant price strictly from verified source signals."""
        now = datetime.now(UTC)
        obs_ts = observed_at_utc or source.page_retrieval_timestamp_utc
        age_hours = (now - obs_ts).total_seconds() / 3600.0
        is_stale = age_hours > float(self._settings.competitor_price_freshness_hours)
        canonical_str = str(source.canonical_url or source.source_url)
        obs_digest = hashlib.sha256(
            f"{source.candidate_id}|{obs_ts.isoformat()}".encode()
        ).hexdigest()[:10]
        obs_id = f"OBS_{source.candidate_id}_{obs_digest}"

        # Base inaccessible / unverified / rejected source handling
        if (
            source.verification_status
            not in (
                CompetitorVerificationStatus.VERIFIED,
                CompetitorVerificationStatus.PARTIALLY_VERIFIED,
            )
            or product is None
        ):
            return CompetitorPriceObservation(
                sku=source.sku,
                observation_id=obs_id,
                candidate_id=source.candidate_id,
                source_url=source.source_url,
                canonical_url=canonical_str,  # type: ignore[arg-type]
                domain=source.website_domain,
                retailer_name=source.retailer_name,
                price_type="unavailable",
                price_status=PriceStatus.PRICE_UNAVAILABLE,
                observation_timestamp_utc=obs_ts,
                retrieved_timestamp_utc=source.page_retrieval_timestamp_utc,
                page_timestamp_utc=source.page_updated_timestamp_utc,
                freshness_status="stale" if is_stale else "fresh",
                freshness_ttl_hours=self._settings.competitor_price_freshness_hours,
                verification_status=source.verification_status,
                eligible_for_primary_comparison=False,
                exclusion_reason=(
                    f"Source verification status is '{source.verification_status.value}'."
                ),
                source_references=list(source.source_references),
                confidence=ConfidenceLevel.INSUFFICIENT,
                errors=list(source.errors),
                schema_version=self._settings.competitor_schema_version,
            )

        offers_list: list[dict[str, Any]] = list(raw_price_signals.get("jsonld_offers") or [])
        meta: dict[str, str] = dict(raw_price_signals.get("meta") or {})
        visible_text: str = str(raw_price_signals.get("visible_text") or "")
        variant_options: list[str] = list(
            raw_price_signals.get("variant_options") or product.variant_options or []
        )
        avail_text: str | None = raw_price_signals.get("availability") or product.availability

        shipping_charge: Decimal | None = None
        ship_match = _SHIPPING_FEE_RE.search(visible_text)
        if ship_match:
            shipping_charge = _to_decimal_price(ship_match.group(1))
        delivery_info = (
            "Free shipping mentioned"
            if "free shipping" in visible_text.lower() or "free delivery" in visible_text.lower()
            else None
        )
        tax_info = (
            "Tax excluded / calculated at checkout" if "plus tax" in visible_text.lower() else None
        )

        numeric_price: Decimal | None = None
        orig_list_price: Decimal | None = None
        sale_price: Decimal | None = None
        currency: str | None = None
        orig_displayed: str | None = None
        price_type = "unavailable"
        price_status = PriceStatus.PRICE_UNAVAILABLE
        variant_specific = False
        variant_label = product.selected_variant
        warnings: list[str] = []
        src_refs = [canonical_str]

        # 1. Inspect structured JSON-LD Offer / AggregateOffer first
        valid_offer_prices: list[tuple[Decimal, str | None, str | None]] = []
        aggregate_range = False
        for off in offers_list:
            if not isinstance(off, dict):
                continue
            off_type = str(off.get("@type") or "").lower()
            off_cur = str(off.get("priceCurrency") or "").strip().upper() or None
            if (
                "aggregateoffer" in off_type
                and off.get("lowPrice") is not None
                and off.get("highPrice") is not None
            ):
                lo_p = _to_decimal_price(off.get("lowPrice"))
                hi_p = _to_decimal_price(off.get("highPrice"))
                if lo_p and hi_p and lo_p != hi_p:
                    aggregate_range = True
                    orig_displayed = f"{off_cur or ''} {lo_p} - {hi_p}".strip()
                    currency = off_cur
                    src_refs.append("jsonld:AggregateOffer(range)")
                    break
            p_raw = off.get("price") or off.get("lowPrice")
            p_dec = _to_decimal_price(p_raw)
            if p_dec is not None:
                valid_offer_prices.append((p_dec, off_cur, str(off.get("name") or "") or None))

        distinct_offer_vals = {p for p, _, _ in valid_offer_prices}

        if aggregate_range or len(distinct_offer_vals) > 1:
            price_type = "range" if aggregate_range else "variant_specific"
            price_status = PriceStatus.VARIANT_DEPENDENT
            warnings.append(
                "Multiple variant/range prices detected without single verified selected SKU price."
            )
        elif len(valid_offer_prices) == 1:
            numeric_price, currency, offer_var_name = valid_offer_prices[0]
            orig_displayed = f"{currency or ''} {numeric_price}".strip()
            price_type = "regular"
            price_status = PriceStatus.VERIFIED_CURRENT
            if offer_var_name:
                variant_specific = True
                variant_label = offer_var_name
            src_refs.append(f"jsonld:Offer={numeric_price}")

        # 2. Fallback to OpenGraph / meta product:price:amount
        if price_status == PriceStatus.PRICE_UNAVAILABLE:
            meta_amt = _to_decimal_price(
                meta.get("product:price:amount") or meta.get("og:price:amount")
            )
            meta_cur = (
                meta.get("product:price:currency") or meta.get("og:price:currency") or ""
            ).strip().upper() or None
            if meta_amt is not None:
                numeric_price = meta_amt
                currency = meta_cur
                orig_displayed = f"{currency or ''} {numeric_price}".strip()
                price_type = "regular"
                price_status = PriceStatus.VERIFIED_CURRENT
                src_refs.append(f"meta:product:price:amount={meta_amt}")

        # 3. Fallback to cleaned visible PDP price text (rejecting installments/warranties)
        if price_status == PriceStatus.PRICE_UNAVAILABLE:
            range_hit = _RANGE_PRICE_RE.search(visible_text)
            if range_hit:
                orig_displayed = range_hit.group(0)
                price_type = "range"
                price_status = PriceStatus.VARIANT_DEPENDENT
                warnings.append(f"Displayed price is a multi-variant range '{orig_displayed}'.")
            else:
                extracted_candidates = self._extract_clean_visible_prices(
                    visible_text, source.website_domain
                )
                if len(extracted_candidates) == 1:
                    numeric_price, currency, orig_displayed = extracted_candidates[0]
                    price_type = "regular"
                    price_status = (
                        PriceStatus.VERIFIED_CURRENT if currency else PriceStatus.PRICE_AMBIGUOUS
                    )
                    src_refs.append(f"html_text_price:{orig_displayed}")
                elif len(extracted_candidates) > 1:
                    # Check explicit sale + list pair ("Was $799 Sale $599")
                    list_m = _STRIKETHROUGH_LIST_RE.search(visible_text)
                    sale_m = _SALE_RE.search(visible_text)
                    if list_m and sale_m:
                        lp = _to_decimal_price(list_m.group(1))
                        sp = _to_decimal_price(sale_m.group(1))
                        if lp and sp and sp <= lp:
                            orig_list_price = lp
                            sale_price = sp
                            numeric_price = sp
                            currency = extracted_candidates[0][1]
                            orig_displayed = extracted_candidates[0][2]
                            price_type = "sale"
                            price_status = (
                                PriceStatus.VERIFIED_SALE_PRICE
                                if currency
                                else PriceStatus.PRICE_AMBIGUOUS
                            )
                            src_refs.append(f"html_sale_pair:list={lp},sale={sp}")
                    if price_status == PriceStatus.PRICE_UNAVAILABLE:
                        price_type = "requires_selection" if variant_options else "ambiguous"
                        price_status = (
                            PriceStatus.VARIANT_DEPENDENT
                            if variant_options
                            else PriceStatus.PRICE_AMBIGUOUS
                        )
                        orig_displayed = extracted_candidates[0][2]
                        warnings.append(
                            "Multiple conflicting numeric prices found on page: "
                            f"{[c[2] for c in extracted_candidates[:3]]}."
                        )

        # Enrich list/sale distinction when JSON-LD provided numeric_price
        if price_status == PriceStatus.VERIFIED_CURRENT and numeric_price is not None:
            list_m = _STRIKETHROUGH_LIST_RE.search(visible_text)
            if list_m:
                lp = _to_decimal_price(list_m.group(1))
                if lp and lp > numeric_price:
                    orig_list_price = lp
                    sale_price = numeric_price
                    price_type = "sale"
                    price_status = PriceStatus.VERIFIED_SALE_PRICE

        # Variant ambiguity check when selector text is present without variant_label
        if (
            price_status in (PriceStatus.VERIFIED_CURRENT, PriceStatus.VERIFIED_SALE_PRICE)
            and variant_options
            and not variant_label
        ):
            warnings.append(
                f"Page has variant selectors ({variant_options[0]}); confirm exact variant pricing."
            )

        # Freshness gate (strictly separates stale cached price from current!)
        if is_stale and numeric_price is not None:
            price_status = PriceStatus.PRICE_OUTDATED
            ttl_h = self._settings.competitor_price_freshness_hours
            warnings.append(
                f"Observed price age ({age_hours:.1f}h) exceeds freshness TTL ({ttl_h}h)."
            )

        eligible_match = bool(match and match.eligible_for_primary_comparison)
        verified_fresh_price = (
            price_status
            in (
                PriceStatus.VERIFIED_CURRENT,
                PriceStatus.VERIFIED_SALE_PRICE,
                PriceStatus.VERIFIED_LIST_PRICE,
            )
            and numeric_price is not None
            and currency is not None
            and not is_stale
        )

        eligible = eligible_match and verified_fresh_price
        exclusion_reason: str | None = None
        if not eligible:
            if not eligible_match:
                exclusion_reason = (
                    match.explanation if match else "Not comparable or failed comparability check."
                )
            elif not verified_fresh_price:
                exclusion_reason = (
                    f"Price status '{price_status.value}' excluded from current verified benchmark."
                )

        conf = (
            ConfidenceLevel.HIGH
            if verified_fresh_price
            and source.verification_status == CompetitorVerificationStatus.VERIFIED
            else (ConfidenceLevel.MEDIUM if verified_fresh_price else ConfidenceLevel.LOW)
        )

        return CompetitorPriceObservation(
            sku=source.sku,
            observation_id=obs_id,
            candidate_id=source.candidate_id,
            source_url=source.source_url,
            canonical_url=canonical_str,  # type: ignore[arg-type]
            domain=source.website_domain,
            retailer_name=source.retailer_name,
            original_displayed_price=orig_displayed,
            numeric_price=numeric_price,
            original_list_price=orig_list_price,
            sale_price=sale_price,
            currency=currency,
            price_unit="each",
            price_type=price_type,
            variant_specific_price=variant_specific,
            variant_label=variant_label,
            price_status=price_status,
            availability=avail_text,
            stock_status=avail_text,
            shipping_charge=shipping_charge,
            shipping_currency=currency if shipping_charge is not None else None,
            delivery_info=delivery_info,
            tax_included=None,
            tax_info=tax_info,
            discount_info=f"List {orig_list_price} -> Sale {sale_price}"
            if (orig_list_price and sale_price)
            else None,
            total_payable_price=(
                (numeric_price + shipping_charge).quantize(Decimal("0.01"))
                if (numeric_price is not None and shipping_charge is not None)
                else None
            ),
            observation_timestamp_utc=obs_ts,
            retrieved_timestamp_utc=source.page_retrieval_timestamp_utc,
            page_timestamp_utc=source.page_updated_timestamp_utc,
            freshness_status="stale" if is_stale else "fresh",
            freshness_ttl_hours=self._settings.competitor_price_freshness_hours,
            verification_status=source.verification_status,
            eligible_for_primary_comparison=eligible,
            exclusion_reason=exclusion_reason,
            source_references=list(dict.fromkeys(src_refs)),
            confidence=conf,
            warnings=warnings,
            schema_version=self._settings.competitor_schema_version,
        )

    @staticmethod
    def _extract_clean_visible_prices(
        visible_text: str, domain: str
    ) -> list[tuple[Decimal, str | None, str]]:
        """Extract product price tokens while rejecting monthly payments, shipping & warranties."""
        hits: list[tuple[Decimal, str | None, str]] = []
        seen_vals: set[tuple[Decimal, str | None]] = set()
        for m in _PRICE_TOKEN_RE.finditer(visible_text):
            start, end = m.span()
            window = visible_text[max(0, start - 40) : min(len(visible_text), end + 45)]
            if _INSTALLMENT_CONTEXT_RE.search(window):
                continue
            if _SHIPPING_OR_ADDON_CONTEXT_RE.search(window):
                continue
            raw_num = m.group("num") + (m.group("dec") or "")
            dec = _to_decimal_price(raw_num)
            if dec is None or dec < Decimal("25.00"):
                # Furniture items here are full-size pieces; reject $5-$20 accessory snippets
                continue
            cur = _infer_currency_from_prefix_and_domain(m.group("prefix"), domain, visible_text)
            if (dec, cur) not in seen_vals:
                seen_vals.add((dec, cur))
                hits.append((dec, cur, m.group(0)))
        return hits
