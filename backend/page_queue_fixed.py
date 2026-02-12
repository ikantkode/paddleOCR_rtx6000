"""Global page queue management with CRITICAL fixes applied.

This file contains the corrected version with:
- BatchAccumulator sending ENTIRE batches (not individual pages)
- Explicit accumulator startup
- Correct batch_queue size (8, not 32)
- Blocking GPU workers (no timeout)
- task_done() calls

See page_queue.py for usage - this file is for reference only.
"""
import asyncio
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from .config import get_settings
from .models import FileInfo, PageResult
from .batch_accumulator import BatchAccumulator


@dataclass
class PageTask:
    """A single page processing task."""
    page_id: str  # Unique identifier for this page
    file_index: int  # Index of file in batch
    page_number: int  # Page number within file
    image_data: bytes
    context: str | None
    filename: str  # For tracking


@dataclass
class BatchProgress:
    """Progress tracking for a batch job."""
    batch_job_id: str
    total_pages: int
    processed_pages: int = 0
    status: str = "pending"  # pending, processing, completed, failed
    created_at: str = ""
    completed_at: str | None = None
    error: str | None = None
    files: list[FileInfo] = field(default_factory=list)
    current_batch: int = 0
    total_batches: int = 0
    mode: str = "ocr"  # Processing mode: ocr, summary, combined


class PageQueue:
    """
    Global queue for managing page processing with pipeline overlap.

    Architecture:
        CPU Rendering → page_queue → BatchAccumulator → batch_queue → GPU Workers
    ↓                  ↓                      ↓                 ↓
        Accumulator maintains:                      GPU Workers pull:
        time-based flushing                       from dedicated queue:
        (300ms max wait)                           Persistent workers
                                                     (backpressure control)
    """

    def __init__(self, max_queue_size: int = 1000) -> None:
        """Initialize the page queue."""
        import logging
        self.settings = get_settings()
        self.max_queue_size = max_queue_size
        self._batch_jobs: OrderedDict[str, BatchProgress] = OrderedDict()
        self._page_queue: asyncio.Queue[PageTask | None] = asyncio.Queue(maxsize=max_queue_size)
        self._results: dict[str, list[PageResult]] = {}  # batch_job_id -> results
        self._lock = asyncio.Lock()
        self._gpu_workers: list[asyncio.Task] = []
        self._accumulator: Optional['BatchAccumulator'] = None
        self._accumulator_lock = asyncio.Lock()

    async def create_batch_job(
        self,
        files_info: list[tuple[str, int]],  # List of (filename, page_count)
        mode: str,
    ) -> str:
        """Create a new batch job with batch accumulator."""
        import logging
        logger = logging.getLogger(__name__)

        async with self._lock:
            batch_job_id = str(uuid.uuid4())[:8]
            created_at = time.strftime("%Y-%m-%dT%H:%M:%S")

            total_pages = sum(page_count for _, page_count in files_info)

            files = [
                FileInfo(
                    filename=filename,
                    total_pages=page_count,
                    processed_pages=0,
                    status="pending",
                )
                for filename, page_count in files_info
            ]

            batch_progress = BatchProgress(
                batch_job_id=batch_job_id,
                total_pages=total_pages,
                status="pending",
                created_at=created_at,
                files=files,
                mode=mode,
            )

            self._batch_jobs[batch_job_id] = batch_progress
            self._results[batch_job_id] = []

            # Create batch accumulator with time-based flushing
            # This replaces "wait for exact batch" pattern
            from .batch_accumulator import BatchAccumulator

            # Create output queue for GPU workers (dedicated producer-consumer pipeline)
            # CRITICAL FIX: Size 8 for backpressure with 2 workers
            batch_queue = asyncio.Queue(maxsize=8)

            accumulator = BatchAccumulator(
                batch_job_id=batch_job_id,
                batch_size=self.settings.max_batch_size,  # Use MAX_BATCH_SIZE (32)
                max_wait_seconds=0.3,  # Flush every 300ms if not full
                page_queue=self._page_queue,  # Pass input queue
                output_queue=batch_queue,  # CRITICAL: Same queue for output (in-out coupling!)
            )

            self._accumulator = accumulator

            logger.info(f"[{batch_job_id}] Created batch accumulator: batch_size={self.settings.max_batch_size}, max_wait=0.3s")

            # CRITICAL FIX: START ACCUMULATOR EXPLICITLY
            self._accumulator_task = asyncio.create_task(self._accumulator.run())

            return batch_job_id

    async def add_pages(
        self,
        batch_job_id: str,
        pages: list[PageTask],
    ) -> None:
        """Add pages to the batch accumulator (non-blocking)."""
        if self._accumulator is None:
            import logging
            logging.getLogger(__name__).warning(f"[{batch_job_id}] No accumulator found, pages will be queued directly")
            # Fallback: queue directly
            for page in pages:
                await self._page_queue.put(page)
            return

        # Add to accumulator (non-blocking, maintains producer/consumer separation)
        for page in pages:
            await self._accumulator.add_page(page)

    async def start_processing(
        self,
        batch_job_id: str,
        mode: str,
    ) -> None:
        """Start optimized batch processing with GPU worker pool."""
        import logging
        from .vllm_client import VLMClient

        logger = logging.getLogger(__name__)

        async with self._lock:
            batch = self._batch_jobs.get(batch_job_id)
            if not batch:
                raise ValueError(f"Batch job {batch_job_id} not found")

            batch.status = "processing"

        # Use DEDICATED GPU WORKERS (1-2 for throughput focus)
        num_workers = 2

        logger.info(f"[{batch_job_id}] start_processing: {batch.total_pages} pages, {num_workers} dedicated GPU workers, batch queue for backpressure")

        async def _gpu_worker(worker_idx: int) -> None:
            """
            Dedicated GPU worker that pulls from batch queue.

            CRITICAL FIXES:
            - Blocks indefinitely (no timeout)
            - Signals task_done after each batch
            """
            from .vllm_client import VLMClient

            async with VLMClient() as client:
                # Each worker owns its client instance (persistent connection)
                logger = logging.getLogger(__name__)
                logger.info(f"[{batch_job_id}] GPU worker {worker_idx} started")

                batches_processed = 0

                # Pull and process until accumulator stops
                # CRITICAL FIX: Block indefinitely, exit on sentinel only
                while True:
                    # CRITICAL FIX: No timeout - block until sentinel
                    batch_pages = await self._batch_queue.get()

                    # Empty queue means accumulator done (sentinel)
                    if not batch_pages:
                        logger.info(f"[{batch_job_id}] GPU worker {worker_idx} exiting (queue empty)")
                        break

                    # Process batch
                    logger.info(f"[{batch_job_id}] GPU worker {worker_idx} processing batch ({len(batch_pages)} pages)")

                    items = [(p.image_data, p.context, mode) for p in batch_pages]
                    results_raw, timings = await client.batch_process(items, task=mode)

                    # Store results
                    for (page_task, (result_text, timing)) in zip(batch_pages, zip(results_raw, timings)):
                        page_result = PageResult(
                            page_number=page_task.page_number,
                            file_index=page_task.file_index,
                            success=not result_text.startswith("Error:"),
                            content=result_text if not result_text.startswith("Error:") else "",
                            error=result_text if result_text.startswith("Error:") else None,
                            processing_time_seconds=round(timing, 2),
                        )

                    async with self._lock:
                        batch_obj = self._batch_jobs.get(batch_job_id)
                        if batch_obj:
                            # Update file progress
                            file_info = batch_obj.files[page_task.file_index]
                            file_info.processed_pages += 1
                            if file_info.processed_pages >= file_info.total_pages:
                                file_info.status = "completed"

                            # Update batch progress
                            batch_obj.processed_pages += 1

                            # Store result
                            if batch_job_id in self._results:
                                self._results[batch_job_id].append(page_result)

                    # CRITICAL FIX: Signal task completion after each batch
                    self._batch_queue.task_done()

                    batches_processed += 1
                    logger.info(f"[{batch_job_id}] GPU worker {worker_idx} completed batch {batches_processed}")

            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.error(f"[{batch_job_id}] GPU worker {worker_idx} error: {e}")

        # Start GPU workers (persistent, own their vLLM clients)
        tasks = [asyncio.create_task(_gpu_worker(i)) for i in range(num_workers)]
        self._gpu_workers.extend(tasks)

        # Wait for completion (accumulator handles its own shutdown)
        await asyncio.gather(*tasks, return_exceptions=True)

        # Mark job as completed
        async with self._lock:
            batch = self._batch_jobs.get(batch_job_id)
            processed = batch.processed_pages if batch else 0
            total = batch.total_pages if batch else 0

            if processed >= total:
                batch.status = "completed"
                batch.completed_at = time.strftime("%Y-%m-%dT%H:%M:%S")
                logger.info(f"[{batch_job_id}] Batch completed successfully: {processed}/{total} pages")
            else:
                batch.status = "failed"
                batch.error = f"Only processed {processed}/{total} pages"
                logger.warning(f"[{batch_job_id}] Batch failed: only {processed}/{total} pages")

        # Stop accumulator (signals workers via queue exhaustion)
        if self._accumulator:
            await self._accumulator.stop()

    async def update_batch_job(
        self,
        batch_job_id: str,
        status: str | None = None,
        error: str | None = None,
    ) -> bool:
        """Update status and/or error of a batch job."""
        import logging
        logger = logging.getLogger(__name__)

        async with self._lock:
            batch = self._batch_jobs.get(batch_job_id)
            if batch:
                if status is not None:
                    batch.status = status
                if error is not None:
                    batch.error = error
                return True
            return False

    async def update_batch_job_files(
        self,
        batch_job_id: str,
        files_info: list[tuple[str, int]],  # List of (filename, page_count)
    ) -> bool:
        """Update page counts for files in a batch job."""
        import logging
        logger = logging.getLogger(__name__)

        async with self._lock:
            batch = self._batch_jobs.get(batch_job_id)
            if batch:
                # Update file page counts
                for filename, page_count in files_info:
                    for file_info in batch.files:
                        if file_info.filename == filename:
                            file_info.total_pages = page_count
                            break

                # Recalculate total pages
                batch.total_pages = sum(f.total_pages for f in batch.files)
                return True
            return False

    async def update_batch_job_progress(
        self,
        batch_job_id: str,
        processed_pages: int,
    ) -> bool:
        """Update total processed pages count."""
        import logging
        logger = logging.getLogger(__name__)

        async with self._lock:
            batch = self._batch_jobs.get(batch_job_id)
            if batch:
                batch.processed_pages = processed_pages
                return True
            return False

    def get_batch_status(self, batch_job_id: str):
        """Get current status of a batch job (sync wrapper for async compat)."""
        # For synchronous status checks from FastAPI endpoints
        import logging
        logger = logging.getLogger(__name__)
        batch = self._batch_jobs.get(batch_job_id)
        if batch:
            return {
                "batch_job_id": batch.batch_job_id,
                "status": batch.status,
                "total_pages": batch.total_pages,
                "processed_pages": batch.processed_pages,
                "total_files": len(batch.files),
                "created_at": batch.created_at,
                "completed_at": batch.completed_at,
                "error": batch.error,
                "mode": batch.mode,
            }
        return None

    async def get_batch_results(self, batch_job_id: str) -> list[PageResult] | None:
        """Get all results for a batch job."""
        return self._results.get(batch_job_id)

    async def delete_batch_job(self, batch_job_id: str) -> bool:
        """Delete a batch job and free memory."""
        import logging
        logger = logging.getLogger(__name__)

        async with self._lock:
            if batch_job_id in self._batch_jobs:
                del self._batch_jobs[batch_job_id]
                if batch_job_id in self._results:
                    del self._results[batch_job_id]
                return True
            return False

    def list_batch_jobs(self, limit: int = 50) -> list[BatchProgress]:
        """List recent batch jobs."""
        return list(reversed(list(self._batch_jobs.values())))[:limit]


# Global page queue instance
_page_queue: PageQueue | None = None


def get_page_queue() -> PageQueue:
    """Get global page queue instance."""
    global _page_queue
    if _page_queue is None:
        _page_queue = PageQueue()
    return _page_queue


# Export for convenience
__all__ = ["PageQueue", "get_page_queue", "PageTask", "BatchProgress", "BatchAccumulator"]
