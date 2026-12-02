"""Deterministic foreground product extraction & lifestyle compositing service."""

from __future__ import annotations

from collections import deque
from io import BytesIO

from PIL import Image, ImageDraw, ImageFilter, ImageOps


class ImageCompositionService:
    """Preserves exact source product pixels when compositing onto lifestyle scenes."""

    @staticmethod
    def extract_studio_foreground(
        source_image: Image.Image,
        *,
        bg_threshold: int = 236,
        color_tolerance: int = 24,
    ) -> tuple[Image.Image, bool]:
        """Extract foreground RGBA mask via border flood-fill on studio-white backdrops.

        Returns (rgba_cutout, extraction_reliable). If the border is not predominantly
        clean studio white/neutral, extraction_reliable is False so callers do not cut
        into dark/complex backgrounds blindly.
        """
        rgb = ImageOps.exif_transpose(source_image).convert("RGB")
        w, h = rgb.size
        px = rgb.load()

        def _is_bg(r: int, g: int, b: int) -> bool:
            return min(r, g, b) >= bg_threshold and (max(r, g, b) - min(r, g, b)) <= color_tolerance

        visited = [[False] * w for _ in range(h)]
        queue: deque[tuple[int, int]] = deque()
        border_bg_seeds = 0
        total_border = 2 * w + 2 * h

        for x in range(w):
            for y in (0, h - 1):
                if _is_bg(*px[x, y]):
                    visited[y][x] = True
                    queue.append((x, y))
                    border_bg_seeds += 1
        for y in range(h):
            for x in (0, w - 1):
                if not visited[y][x] and _is_bg(*px[x, y]):
                    visited[y][x] = True
                    queue.append((x, y))
                    border_bg_seeds += 1

        reliable = (border_bg_seeds / max(1, total_border)) >= 0.65
        if not reliable:
            return rgb.convert("RGBA"), False

        while queue:
            cx, cy = queue.popleft()
            for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                if 0 <= nx < w and 0 <= ny < h and not visited[ny][nx]:
                    if _is_bg(*px[nx, ny]):
                        visited[ny][nx] = True
                        queue.append((nx, ny))

        alpha = Image.new("L", (w, h), 255)
        apx = alpha.load()
        for y in range(h):
            for x in range(w):
                if visited[y][x]:
                    apx[x, y] = 0

        # Feather edge lightly (1px) for natural integration
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.8))
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)
        return rgba, True

    @classmethod
    def composite_over_scene(
        cls,
        *,
        source_image: Image.Image,
        background_scene: Image.Image,
        scale_ratio: float = 0.68,
        vertical_anchor: float = 0.84,
    ) -> tuple[bytes, str]:
        """Composite exact source product pixels onto a lifestyle backdrop with contact shadow."""
        bg = ImageOps.exif_transpose(background_scene).convert("RGBA")
        bg_w, bg_h = bg.size

        cutout, reliable = cls.extract_studio_foreground(source_image)
        if not reliable:
            # Trim non-white margin gracefully if studio extraction wasn't clean
            cutout = ImageOps.exif_transpose(source_image).convert("RGBA")

        # Trim transparent border around product so scale_ratio reflects true object size
        bbox = cutout.getbbox()
        if bbox:
            cutout = cutout.crop(bbox)

        fg_w, fg_h = cutout.size
        max_fg_w = max(1, int(bg_w * scale_ratio))
        max_fg_h = max(1, int(bg_h * scale_ratio))
        scale = min(max_fg_w / fg_w, max_fg_h / fg_h)
        new_w = max(1, int(fg_w * scale))
        new_h = max(1, int(fg_h * scale))
        resized_fg = cutout.resize((new_w, new_h), Image.Resampling.LANCZOS)

        pos_x = (bg_w - new_w) // 2
        bottom_y = int(bg_h * vertical_anchor)
        pos_y = max(0, bottom_y - new_h)

        # Render subtle soft elliptical contact shadow under base of product
        shadow_layer = Image.new("RGBA", bg.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(shadow_layer)
        shadow_pad_x = max(8, int(new_w * 0.08))
        shadow_h = max(10, int(new_h * 0.08))
        shadow_box = (
            max(0, pos_x + shadow_pad_x),
            max(0, pos_y + new_h - shadow_h // 2),
            min(bg_w, pos_x + new_w - shadow_pad_x),
            min(bg_h, pos_y + new_h + shadow_h // 2),
        )
        if shadow_box[2] > shadow_box[0] and shadow_box[3] > shadow_box[1]:
            draw.ellipse(shadow_box, fill=(20, 18, 16, 85))
            shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=12))

        composed = Image.alpha_composite(bg, shadow_layer)
        composed.paste(resized_fg, (pos_x, pos_y), resized_fg)

        out_buf = BytesIO()
        composed.convert("RGB").save(out_buf, format="JPEG", quality=94, optimize=True)
        return out_buf.getvalue(), "image/jpeg"

    @staticmethod
    def build_neutral_interior_backdrop(width: int = 1024, height: int = 1024) -> Image.Image:
        """Create a deterministic warm studio/room backdrop for offline dry-run compositing."""
        img = Image.new("RGB", (width, height), (236, 232, 224))
        draw = ImageDraw.Draw(img)
        horizon = int(height * 0.66)
        # Subtle wall gradient
        for y in range(horizon):
            tone = int(238 - (y / max(1, horizon)) * 18)
            draw.line([(0, y), (width, y)], fill=(tone, tone - 4, tone - 10))
        # Subtle warm oak/stone floor tone below horizon
        for y in range(horizon, height):
            ratio = (y - horizon) / max(1, height - horizon)
            r = int(206 - ratio * 22)
            g = int(192 - ratio * 24)
            b = int(174 - ratio * 26)
            draw.line([(0, y), (width, y)], fill=(r, g, b))
        draw.line([(0, horizon), (width, horizon)], fill=(182, 170, 155), width=2)
        return img
