"""Deterministic Pillow image post-processing service."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from config import AppSettings
from schemas import ImageGenerationRequest
from utils.file_io import atomic_write_bytes

_PIL_FORMAT_MAP: dict[str, tuple[str, str]] = {
    "JPEG": ("JPEG", "jpg"),
    "JPG": ("JPEG", "jpg"),
    "PNG": ("PNG", "png"),
    "WEBP": ("WEBP", "webp"),
}


class ImageProcessingService:
    """Applies deterministic EXIF normalization, aspect-safe resizing, sharpening, and export."""

    def __init__(self, settings: AppSettings) -> None:
        self._settings = settings

    def process_and_export(
        self,
        *,
        image_bytes: bytes,
        request: ImageGenerationRequest,
        output_path: Path,
        apply_sharpening: bool = True,
    ) -> tuple[Path, tuple[int, int], str, int]:
        """Post-process image bytes and save atomically without upscaling or stretching.

        Returns (saved_path, (width, height), format_str, file_size_bytes).
        """
        fmt_key = request.output_format.upper()
        if fmt_key not in _PIL_FORMAT_MAP:
            raise ValueError(f"Unsupported output image format '{request.output_format}'.")
        pil_format, _ = _PIL_FORMAT_MAP[fmt_key]

        with Image.open(BytesIO(image_bytes)) as opened:
            opened.load()
            normalized = ImageOps.exif_transpose(opened)

            # Safe color profile / channel normalization
            if pil_format == "JPEG":
                if normalized.mode in ("RGBA", "LA") or (
                    normalized.mode == "P" and "transparency" in normalized.info
                ):
                    rgba = normalized.convert("RGBA")
                    canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                    canvas.paste(rgba, mask=rgba.split()[3])
                    processed = canvas
                else:
                    processed = normalized.convert("RGB")
            else:
                processed = (
                    normalized.convert("RGBA")
                    if normalized.mode in ("RGBA", "LA", "P")
                    else normalized.convert("RGB")
                )

            # Aspect-preserving downscale only (never stretch, never needlessly upscale!)
            cur_w, cur_h = processed.size
            max_w = request.target_width
            max_h = request.target_height
            if cur_w > max_w or cur_h > max_h:
                processed = processed.copy()
                processed.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)

            if apply_sharpening:
                processed = processed.filter(
                    ImageFilter.UnsharpMask(radius=1.0, percent=35, threshold=3)
                )

            # Strip EXIF/metadata cleanly without slow or deprecated getdata()
            clean_out = processed.copy()
            clean_out.info.clear()

            buf = BytesIO()
            save_kwargs: dict[str, object] = {"format": pil_format}
            if pil_format in ("JPEG", "WEBP"):
                save_kwargs["quality"] = request.output_quality
                save_kwargs["optimize"] = True
            elif pil_format == "PNG":
                save_kwargs["optimize"] = True

            clean_out.save(buf, **save_kwargs)
            exported_bytes = buf.getvalue()
            out_dims = clean_out.size

        atomic_write_bytes(output_path, exported_bytes)
        return output_path, out_dims, pil_format, len(exported_bytes)
