"""Image and PDF processing utilities."""
import asyncio
import io
from pathlib import Path
from typing import Iterator

import aiofiles
from pdf2image import convert_from_bytes
from PIL import Image


async def load_image_bytes(file_path: str | Path) -> bytes:
    """Load image file as bytes asynchronously."""
    async with aiofiles.open(file_path, "rb") as f:
        return await f.read()


def pdf_to_images(
    pdf_data: bytes,
    dpi: int = 200,
    first_page: int | None = None,
    last_page: int | None = None,
) -> Iterator[bytes]:
    """
    Convert PDF bytes to image bytes.

    Args:
        pdf_data: Raw PDF file bytes
        dpi: Resolution for conversion (higher = better quality but slower)
        first_page: First page to convert (1-indexed, None = first page)
        last_page: Last page to convert (1-indexed, None = last page)

    Yields:
        Image bytes for each page
    """
    images = convert_from_bytes(
        pdf_data,
        dpi=dpi,
        first_page=first_page,
        last_page=last_page,
    )

    for img in images:
        output = io.BytesIO()
        img.save(output, format="PNG")
        yield output.getvalue()


async def pdf_to_images_async(
    pdf_data: bytes,
    dpi: int = 200,
    first_page: int | None = None,
    last_page: int | None = None,
) -> list[bytes]:
    """
    Async wrapper for PDF to image conversion.

    Args:
        pdf_data: Raw PDF file bytes
        dpi: Resolution for conversion
        first_page: First page to convert (1-indexed)
        last_page: Last page to convert (1-indexed)

    Returns:
        List of image bytes for each page
    """
    # Run in thread pool to avoid blocking
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        None,
        lambda: list(pdf_to_images(pdf_data, dpi, first_page, last_page)),
    )


def validate_image_format(filename: str, allowed_formats: tuple[str, ...]) -> bool:
    """Check if file has valid image format."""
    ext = filename.lower().split(".")[-1]
    return ext in allowed_formats


def is_pdf(filename: str) -> bool:
    """Check if file is a PDF."""
    return filename.lower().endswith(".pdf")


def get_image_info(image_data: bytes) -> dict[str, int]:
    """Get image dimensions and format info."""
    img = Image.open(io.BytesIO(image_data))
    return {
        "width": img.width,
        "height": img.height,
        "format": img.format or "UNKNOWN",
        "mode": img.mode,
    }


async def optimize_image(
    image_data: bytes,
    max_size: int = 2048,
    quality: int = 95,
) -> bytes:
    """
    Optimize image for processing - resize if too large.

    Args:
        image_data: Raw image bytes
        max_size: Maximum dimension
        quality: JPEG quality (if converting to JPEG)

    Returns:
        Optimized image bytes
    """
    loop = asyncio.get_event_loop()

    def _optimize() -> bytes:
        img = Image.open(io.BytesIO(image_data))
        width, height = img.size

        if max(width, height) <= max_size:
            return image_data

        # Calculate new dimensions
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))

        resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        resized.save(output, format="PNG", optimize=True)
        return output.getvalue()

    return await loop.run_in_executor(None, _optimize)
