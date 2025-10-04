import asyncio
import os
import subprocess
import tempfile
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFont
from mcp.server.fastmcp import FastMCP


server = FastMCP("preview-paint")

# Global state shared across tool calls
_image_path: Optional[str] = None
_last_rectangle: Optional[Tuple[int, int, int, int]] = None  # (x, y, width, height)


def _ensure_font(preferred_size: int) -> ImageFont.ImageFont:
    """Return a usable font on macOS, falling back to default if truetype not available."""
    try:
        # Common macOS fonts; Arial is usually present
        arial_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
        if os.path.exists(arial_path):
            return ImageFont.truetype(arial_path, preferred_size)
    except Exception:
        pass
    return ImageFont.load_default()


def _open_in_preview(path: str) -> None:
    # Open explicitly with Preview and bring it to front
    subprocess.run(["open", "-a", "Preview", path], check=False)
    # Activate Preview (no coordinates needed; monitor-agnostic)
    subprocess.run(["osascript", "-e", 'tell application "Preview" to activate'], check=False)


@server.tool()
async def open_paint(width: int = 1280, height: int = 800, background_color: str = "white") -> str:
    """Create a blank image and open it in Preview. Returns the image path."""
    global _image_path, _last_rectangle
    _last_rectangle = None

    image = Image.new("RGB", (int(width), int(height)), color=background_color)
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    image.save(path)
    _image_path = path

    _open_in_preview(path)
    return f"Opened canvas at {_image_path}"


@server.tool()
async def draw_rectangle(x: int, y: int, width: int, height: int, outline: str = "black", outline_width: int = 4, fill: Optional[str] = None) -> str:
    """Draw a rectangle on the current image at (x,y) with size (width,height)."""
    global _image_path, _last_rectangle
    if not _image_path or not os.path.exists(_image_path):
        return "Error: No canvas is open. Call open_paint first."

    with Image.open(_image_path) as image:
        draw = ImageDraw.Draw(image)
        x0, y0 = int(x), int(y)
        x1, y1 = x0 + int(width), y0 + int(height)
        draw.rectangle([x0, y0, x1, y1], outline=outline, width=int(outline_width), fill=fill)
        image.save(_image_path)

    _last_rectangle = (int(x), int(y), int(width), int(height))
    return f"Rectangle drawn at ({x},{y}) size ({width}x{height})."


@server.tool()
async def add_text_in_paint(text: str, font_size: int = 36, color: str = "black") -> str:
    """Add text centered within the last drawn rectangle. If none, center on the image."""
    global _image_path, _last_rectangle
    if not _image_path or not os.path.exists(_image_path):
        return "Error: No canvas is open. Call open_paint first."

    with Image.open(_image_path) as image:
        draw = ImageDraw.Draw(image)
        font = _ensure_font(int(font_size))

        # Compute target area: last rectangle if available; otherwise whole image
        if _last_rectangle:
            x, y, w, h = _last_rectangle
            area = (x, y, x + w, y + h)
        else:
            area = (0, 0, image.width, image.height)

        text = str(text)
        # Compute text bounding box
        try:
            bbox = draw.textbbox((0, 0), text, font=font)
            text_w = bbox[2] - bbox[0]
            text_h = bbox[3] - bbox[1]
        except Exception:
            # Fallback if textbbox not available
            text_w, text_h = draw.textlength(text, font=font), int(font_size * 1.4)

        area_w = area[2] - area[0]
        area_h = area[3] - area[1]
        # Center within area with small padding guard
        tx = area[0] + max(0, (area_w - text_w) // 2)
        ty = area[1] + max(0, (area_h - text_h) // 2)

        draw.text((tx, ty), text, fill=color, font=font)
        image.save(_image_path)

    return f"Added text inside target area: '{text}'."


if __name__ == "__main__":
    server.run()


