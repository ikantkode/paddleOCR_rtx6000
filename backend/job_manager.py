"""Job management for async processing tasks."""
import asyncio
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .models import JobStatus, PageResult


@dataclass
class Job:
    """Processing job state."""

    job_id: str
    filename: str
    mode: str
    total_pages: int
    created_at: str
    status: str = "pending"
    processed_pages: int = 0
    progress: float = 0.0
    completed_at: str | None = None
    error: str | None = None
    results: list[PageResult] = field(default_factory=list)

    def to_status(self) -> JobStatus:
        """Convert to JobStatus model."""
        return JobStatus(
            job_id=self.job_id,
            status=self.status,  # type: ignore
            progress=self.progress,
            total_pages=self.total_pages,
            processed_pages=self.processed_pages,
            filename=self.filename,
            mode=self.mode,
            created_at=self.created_at,
            completed_at=self.completed_at,
            error=self.error,
        )


class JobManager:
    """Manages concurrent processing jobs with LRU eviction."""

    def __init__(self, max_jobs: int = 100, ttl_seconds: int = 3600) -> None:
        """Initialize job manager.

        Args:
            max_jobs: Maximum number of jobs to keep in memory
            ttl_seconds: Time to live for completed jobs
        """
        self.max_jobs = max_jobs
        self.ttl_seconds = ttl_seconds
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = asyncio.Lock()

    def _cleanup_expired(self) -> None:
        """Remove expired completed jobs."""
        now = time.time()
        expired_ids = []

        for job_id, job in self._jobs.items():
            if job.status in ("completed", "failed"):
                if job.completed_at:
                    completed_time = time.mktime(
                        time.strptime(job.completed_at, "%Y-%m-%dT%H:%M:%S")
                    )
                    if now - completed_time > self.ttl_seconds:
                        expired_ids.append(job_id)

        for job_id in expired_ids:
            del self._jobs[job_id]

    def _evict_if_needed(self) -> None:
        """Evict oldest jobs if over limit."""
        self._cleanup_expired()

        while len(self._jobs) > self.max_jobs:
            # Remove oldest completed/failed job first
            for job_id in list(self._jobs.keys()):
                if self._jobs[job_id].status in ("completed", "failed"):
                    del self._jobs[job_id]
                    break
            else:
                # Remove oldest job
                self._jobs.popitem(last=False)

    async def create_job(
        self,
        filename: str,
        mode: str,
        total_pages: int,
    ) -> Job:
        """Create a new job."""
        async with self._lock:
            job_id = str(uuid.uuid4())[:8]
            created_at = time.strftime("%Y-%m-%dT%H:%M:%S")

            job = Job(
                job_id=job_id,
                filename=filename,
                mode=mode,
                total_pages=total_pages,
                created_at=created_at,
            )

            self._jobs[job_id] = job
            self._evict_if_needed()

            return job

    async def get_job(self, job_id: str) -> Job | None:
        """Get job by ID."""
        async with self._lock:
            return self._jobs.get(job_id)

    async def update_job(
        self,
        job_id: str,
        **updates: Any,
    ) -> Job | None:
        """Update job fields."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None

            for key, value in updates.items():
                if hasattr(job, key):
                    setattr(job, key, value)

            # Update progress if processed_pages changed
            if "processed_pages" in updates and job.total_pages > 0:
                job.progress = job.processed_pages / job.total_pages

            # Move to end (most recently used)
            self._jobs.move_to_end(job_id)

            return job

    async def add_result(self, job_id: str, result: PageResult) -> None:
        """Add a page result to job."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return

            job.results.append(result)
            job.processed_pages = len(job.results)
            job.progress = job.processed_pages / job.total_pages if job.total_pages > 0 else 1.0
            self._jobs.move_to_end(job_id)

    async def complete_job(
        self,
        job_id: str,
        status: str = "completed",
        error: str | None = None,
    ) -> Job | None:
        """Mark job as completed."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None

            job.status = status
            job.completed_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            job.error = error
            job.progress = 1.0
            self._jobs.move_to_end(job_id)

            return job

    async def list_jobs(self, limit: int = 50) -> list[Job]:
        """List recent jobs."""
        async with self._lock:
            jobs = list(reversed(self._jobs.values()))
            return jobs[:limit]

    async def delete_job(self, job_id: str) -> bool:
        """Delete a job."""
        async with self._lock:
            if job_id in self._jobs:
                del self._jobs[job_id]
                return True
            return False


# Global job manager instance
_job_manager: JobManager | None = None


def get_job_manager() -> JobManager:
    """Get global job manager instance."""
    global _job_manager
    if _job_manager is None:
        _job_manager = JobManager()
    return _job_manager
