"""Batch accumulator with time-based flushing for continuous GPU feeding.

This module separates concerns:
- Page accumulation from CPU rendering
- Batch flushing to GPU workers
- Proper producer-consumer decoupling
- Backpressure signaling via queue exhaustion

Key improvements over naive batching:
- Time-based flushing (not just size-based)
- Non-blocking for producers
- Dedicated output queue for consumers
- Graceful shutdown signaling
"""
import asyncio
import time
import logging
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PageTask:
    """A single page processing task."""
    page_id: str
    file_index: int
    page_number: int
    image_data: bytes
    context: str | None
    filename: str


class BatchAccumulator:
    """
    Accumulates pages into time-bounded batches for continuous GPU feeding.

    This solves:
    - GPU starvation between batches
    - Unnecessary waiting for exact batch count
    - Poor backpressure handling

    Flushing criteria (OR logic):
    1. Batch size reached (32 pages)
    2. Max wait time exceeded (0.3 seconds)
    """

    def __init__(
        self,
        batch_job_id: str,
        batch_size: int = 32,
        max_wait_seconds: float = 0.3,
        page_queue: asyncio.Queue,
        output_queue: Optional[asyncio.Queue] = None,
        active: bool = True,
        flush_count: int = 0,
    ):
        """
        Args:
            batch_job_id: Job ID for tracking
            batch_size: Target batch size (default 32)
            max_wait_seconds: Maximum seconds to wait before flushing (default 0.3s)
            page_queue: Input queue for pages
            output_queue: Dedicated queue for GPU workers (created in start_processing)
        """
        self.batch_job_id = batch_job_id
        self.batch_size = batch_size
        self.max_wait_seconds = max_wait_seconds
        self.page_queue = page_queue
        self.output_queue = output_queue
        self._lock = asyncio.Lock()
        self.pages: list[PageTask] = []
        self.last_flush: float = time.monotonic()
        self.logger = logging.getLogger(f"{__name__}.{batch_job_id}")

    async def add_page(self, page: PageTask) -> None:
        """
        Add a page to the accumulator (non-blocking).

        Producers call this - it never waits for pages to be available.
        The accumulator manages flushing independently.
        """
        async with self._lock:
            if not self.active:
                return
            self.pages.append(page)

            # Check flush conditions
            current_time = time.monotonic()
            wait_time = current_time - self.last_flush

            should_flush = (
                len(self.pages) >= self.batch_size or
                wait_time >= self.max_wait_seconds
            )

            if should_flush:
                await self._flush()

    async def _flush(self) -> None:
        """
        Flush current batch to output queue (internal - assumes lock held).

        This is the CRITICAL method that keeps GPU fed.
        """
        if not self.pages:
            return

        batch = self.pages.copy()
        self.pages.clear()
        self.last_flush = time.monotonic()
        self.flush_count += 1

        # Send to output queue (GPU workers will pull from this)
        for page in batch:
            await self.output_queue.put(page)

        self.logger.debug(f"Flush {self.flush_count}: {len(batch)} pages")

    async def stop(self) -> None:
        """
        Signal accumulator to stop (graceful shutdown).

        Flushes remaining pages and sends shutdown signals.
        """
        async with self._lock:
            self.active = False

            # Flush remaining pages
            if self.pages:
                await self._flush()

            # Send shutdown signals (2 for 2 workers)
            if self.output_queue:
                for _ in range(2):
                    await self.output_queue.put(None)

            self.logger.info("Accumulator stopped")

    async def run(self):
        """
        Run the accumulator - main entry point.

        This method:
        1. Monitors accumulator health
        2. Processes pages from page_queue
        3. Flushes batches to output_queue
        4. Handles shutdown signaling
        """
        self.logger.info("Accumulator started")

        # Start monitor task
        monitor_task = asyncio.create_task(self._run_monitor())

        # Process pages until shutdown
        while self.active:
            try:
                # Wait for page with generous timeout
                page = await asyncio.wait_for(
                    self.page_queue.get(),
                    timeout=5.0  # Long timeout for shutdown detection
                )

                # None means accumulator shutting down
                if page is None:
                    self.logger.info("Accumulator received shutdown signal")
                    break

                self.pages.append(page)

            except asyncio.CancelledError:
                self.logger.info("Accumulator cancelled")
                break

        # Final flush
        if self.pages:
            await self._flush()

        # Signal workers (2 of them)
        if self.output_queue:
            for _ in range(2):
                await self.output_queue.put(None)

        # Wait for monitor
        await monitor_task

    async def _run_monitor(self) -> None:
        """
        Monitor accumulator health and log stats.

        Logs every 10 flushes (every ~3 seconds of operation).
        """
        while self.active:
            await asyncio.sleep(0.3)  # Check every 300ms

            async with self._lock:
                if not self.active:
                    break

                page_count = len(self.pages)

            # Log stats periodically (manage log verbosity)
            if self.flush_count % 10 == 0:
                self.logger.info(f"Accumulator: {page_count} pages buffered, {self.flush_count} batches sent")
