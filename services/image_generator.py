"""High-level image generation factory and Cloudflare Workers AI generator facade."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx

from config import AppSettings
from schemas import ImageGenerationRequest, VendorProduct
from services.image_provider import (
    CloudflareWorkersAIImageProvider,
    ImageGenerationPayload,
    ImageGenerationServiceProtocol,
    RunGenerationBudgetTracker,
    build_flux_lifestyle_prompt,
    verify_decodable_image_bytes,
)

__all__ = [
    "CloudflareImageGenerator",
    "CloudflareWorkersAIImageProvider",
    "ImageGenerationPayload",
    "ImageGenerationServiceProtocol",
    "RunGenerationBudgetTracker",
    "build_vendor_lifestyle_prompt",
    "create_image_generation_provider",
]


def build_vendor_lifestyle_prompt(
    vendor: VendorProduct,
    *,
    room_environment: str | None = None,
    scene_hint: str | None = None,
) -> str:
    """Build a detailed furniture lifestyle generation prompt directly from vendor attributes."""
    category = vendor.category or "home furniture"
    title_hint = vendor.cleaned_bullets[0] if vendor.cleaned_bullets else category
    color_hint = f" in {vendor.color}" if vendor.color else ""
    material_hint = f" crafted with {vendor.material_used}" if vendor.material_used else ""
    env = (
        room_environment
        or "sunlit contemporary residential interior room with balanced architectural daylight"
    )
    extra = f" {scene_hint.strip()}" if scene_hint else ""
    return (
        f"Professional e-commerce interior lifestyle photograph placing the exact {title_hint}"
        f"{color_hint}{material_hint} (SKU {vendor.sku}) from the reference image cleanly as "
        f"the primary centerpiece inside a {env}.{extra} Preserve exact shape, proportions, "
        "original color, materials, legs/drawers/component layout, natural contact shadows, "
        "and crisp commercial lighting without distortion, extra parts, watermarks, or text."
    )


def create_image_generation_provider(
    settings: AppSettings,
    *,
    http_client: httpx.Client | None = None,
    budget_tracker: RunGenerationBudgetTracker | None = None,
    logger: logging.Logger | None = None,
) -> ImageGenerationServiceProtocol:
    """Instantiate the configured dedicated image provider (Cloudflare Workers AI)."""
    return CloudflareWorkersAIImageProvider(
        settings,
        http_client=http_client,
        budget_tracker=budget_tracker,
        logger=logger,
    )


class CloudflareImageGenerator:
    """Convenience generator facade combining prompt formatting, generation, and validation."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        provider: ImageGenerationServiceProtocol | None = None,
        http_client: httpx.Client | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger or logging.getLogger("benzara.image_generator")
        self._provider = provider or create_image_generation_provider(
            settings,
            http_client=http_client,
            logger=self._logger,
        )

    @property
    def provider(self) -> ImageGenerationServiceProtocol:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    def verify_model_availability(self) -> None:
        self._provider.verify_model_availability()

    def generate_lifestyle_image(
        self,
        *,
        request: ImageGenerationRequest,
        source_image_path: Path,
    ) -> ImageGenerationPayload:
        payload = self._provider.generate_lifestyle_image(
            request=request,
            source_image_path=source_image_path,
        )
        verify_decodable_image_bytes(
            payload.image_bytes,
            provider_label=getattr(self._provider, "provider_name", "image generator"),
        )
        return payload

    @staticmethod
    def format_prompt(request: ImageGenerationRequest) -> str:
        return build_flux_lifestyle_prompt(request)
