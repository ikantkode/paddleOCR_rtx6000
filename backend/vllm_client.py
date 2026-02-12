"""vLLM client for PaddleOCR-VL-1.5 Vision Language Model interactions."""
import asyncio
import base64
import io
import time
from typing import Any

import httpx
from PIL import Image
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from .config import get_settings


class VLMClient:
    """Client for interacting with PaddleOCR-VL-1.5 via vLLM API."""

    # PaddleOCR-VL-1.5 task prompts
    TASK_PROMPTS = {
        "ocr": "OCR:",
        "table": "Table Recognition:",
        "formula": "Formula Recognition:",
        "chart": "Chart Recognition:",
        "spotting": "Spotting:",
        "seal": "Seal Recognition:",
    }

    def __init__(self) -> None:
        """Initialize the VLM client."""
        self.settings = get_settings()
        self._client: httpx.AsyncClient | None = None
        self._semaphore = asyncio.Semaphore(self.settings.max_concurrent_requests)

    async def __aenter__(self) -> "VLMClient":
        """Async context manager entry."""
        await self._ensure_client()
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Async context manager exit."""
        await self.close()

    async def _ensure_client(self) -> None:
        """Ensure HTTP client is initialized."""
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(self.settings.timeout_seconds, connect=30.0)
            self._client = httpx.AsyncClient(
                timeout=timeout,
                limits=httpx.Limits(
                    max_keepalive_connections=32,
                    max_connections=64,
                    keepalive_expiry=600,
                ),
            )

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _encode_image(self, image_data: bytes, format: str = "PNG") -> str:
        """Encode image bytes to base64 string (non-blocking)."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: base64.b64encode(image_data).decode("utf-8")
        )

    async def _resize_image_if_needed(
        self, image_data: bytes, max_size: int | None = None
    ) -> bytes:
        """Resize image if it exceeds max dimension with compression."""
        max_size = max_size or self.settings.image_max_size

        try:
            image = Image.open(io.BytesIO(image_data))
            width, height = image.size

            # Always convert to RGB for JPEG compression
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Calculate new dimensions maintaining aspect ratio
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))

            # Resize if needed
            if width != new_width or height != new_height:
                image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Save as JPEG with compression for smaller size
            output = io.BytesIO()
            image.save(output, format='JPEG', quality=self.settings.image_jpeg_quality, optimize=True)
            return output.getvalue()
        except Exception:
            # Return original if resize fails
            return image_data

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
    )
    async def _make_request(
        self, messages: list[dict[str, Any]], max_tokens: int | None = None
    ) -> str:
        """Make request to vLLM API with retry logic."""
        await self._ensure_client()

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.settings.vllm_api_key}",
        }

        payload = {
            "model": self.settings.vllm_model_name,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.max_generation_tokens,
            "temperature": self.settings.temperature,
            "top_p": self.settings.top_p,
        }

        async with self._semaphore:
            response = await self._client.post(
                self.settings.vllm_api_url,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()

        return data["choices"][0]["message"]["content"]

    async def ocr_page(
        self,
        image_data: bytes,
        task: str = "ocr",
        custom_prompt: str | None = None,
    ) -> str:
        """
        Perform OCR/recognition on a single image page using PaddleOCR-VL-1.5.

        Args:
            image_data: Raw image bytes
            task: Task type - "ocr", "table", "formula", "chart", "spotting", "seal"
            custom_prompt: Optional custom prompt (overrides task prompt)

        Returns:
            Extracted/recognition result
        """
        # Use custom prompt if provided, otherwise use task-specific prompt
        prompt = custom_prompt if custom_prompt is not None else self.TASK_PROMPTS.get(task, "OCR:")

        resized_image = await self._resize_image_if_needed(image_data)
        base64_image = await self._encode_image(resized_image)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ]

        return await self._make_request(
            messages, max_tokens=self.settings.max_generation_tokens_ocr
        )

    async def batch_process(
        self,
        items: list[tuple[bytes, str, str]],
        task: str = "ocr",
    ) -> tuple[list[str], list[float]]:
        """
        Process multiple images in batches with controlled concurrency.

        Args:
            items: List of (image_data, context, task) tuples
                    task is the specific OCR task type for this item
            task: Default task type - "ocr", "table", "formula", "chart", "spotting", "seal"

        Returns:
            Tuple of (results list, timings list) in the same order as input
        """
        results: list[str | None] = [None] * len(items)
        timings: list[float] = [0.0] * len(items)
        batch_size = self.settings.max_batch_size

        async def process_with_timing(idx: int, image_data: bytes, item_task: str) -> tuple[str, float]:
            """Process a single item and return result with timing."""
            start = time.time()

            try:
                result = await self.ocr_page(image_data, task=item_task)
                elapsed = time.time() - start
                return result, elapsed
            except Exception as e:
                elapsed = time.time() - start
                return f"Error: {e}", elapsed

        async def process_batch(batch_indices: list[int]) -> None:
            tasks = []
            for idx in batch_indices:
                image_data, _, item_task = items[idx]
                tasks.append(process_with_timing(idx, image_data, item_task))

            # Execute batch concurrently
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)

            for idx, result in enumerate(batch_results):
                actual_idx = batch_indices[idx]
                if isinstance(result, Exception):
                    results[actual_idx] = f"Error processing page {actual_idx + 1}: {result}"
                    timings[actual_idx] = 0.0
                else:
                    results[actual_idx], timings[actual_idx] = result

        # Process in batches
        for i in range(0, len(items), batch_size):
            batch_indices = list(range(i, min(i + batch_size, len(items))))
            await process_batch(batch_indices)

        return (
            [r if r is not None else "Processing failed" for r in results],
            timings,
        )


async def get_vlm_client() -> VLMClient:
    """Get or create VLM client instance."""
    client = VLMClient()
    await client._ensure_client()
    return client
