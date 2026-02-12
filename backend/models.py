"""Pydantic models for API requests and responses."""
from pydantic import BaseModel, Field
from typing import Literal, Optional
from datetime import datetime


class OCRRequest(BaseModel):
    """Request model for OCR processing."""

    task: Literal["ocr", "table", "formula", "chart", "spotting", "seal"] = Field(
        default="ocr",
        description="OCR task type: ocr (general), table (table recognition), formula (formula recognition), chart (chart recognition), spotting (text spotting), seal (seal recognition)",
    )
    context: str | None = Field(
        default=None,
        description="Optional context (project name, section, etc.)",
    )
    dpi: int | None = Field(
        default=200,
        description="DPI for PDF to image conversion",
    )
    first_page: int | None = Field(
        default=None,
        description="First page to process (for PDFs, 1-indexed)",
    )
    last_page: int | None = Field(
        default=None,
        description="Last page to process (for PDFs, 1-indexed)",
    )


class PageResult(BaseModel):
    """Result for a single page."""

    page_number: int
    file_index: int  # Index of the file in batch
    success: bool
    content: str
    error: str | None = None
    image_info: dict | None = None
    processing_time_seconds: float = 0.0  # Time taken for this page


class OCRResponse(BaseModel):
    """Response model for OCR processing."""

    job_id: str
    filename: str
    task: str
    total_pages: int
    processed_pages: int
    results: list[PageResult]
    combined_markdown: str | None = None  # Combined markdown output
    processing_time_seconds: float
    page_timings: list[float] | None = None  # List of timings per page


class JobStatus(BaseModel):
    """Status of a processing job."""

    job_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    progress: float  # 0.0 to 1.0
    total_pages: int
    processed_pages: int
    filename: str
    task: str
    created_at: str
    completed_at: str | None = None
    error: str | None = None


class JobListResponse(BaseModel):
    """Response for listing jobs."""

    jobs: list[JobStatus]
    total: int


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str
    detail: str | None = None


class FileInfo(BaseModel):
    """Information about a file in a batch job."""

    filename: str
    total_pages: int
    processed_pages: int = 0
    status: Literal["pending", "processing", "completed", "failed"] = "pending"
    error: str | None = None


class BatchJobStatus(BaseModel):
    """Status of a batch processing job."""

    batch_job_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    total_files: int
    total_pages: int
    processed_pages: int
    progress: float  # 0.0 to 1.0
    task: str
    files: list[FileInfo]
    created_at: str
    completed_at: Optional[str] = None
    error: str | None = None
    current_batch: int = 0
    total_batches: int = 0


class BatchJobRequest(BaseModel):
    """Request model for batch job processing."""

    task: Literal["ocr", "table", "formula", "chart", "spotting", "seal"] = Field(
        default="ocr",
        description="OCR task type: ocr (general), table (table recognition), formula (formula recognition), chart (chart recognition), spotting (text spotting), seal (seal recognition)",
    )
    context: str | None = Field(
        default=None,
        description="Optional context (project name, section, etc.)",
    )
    dpi: int | None = Field(
        default=200,
        description="DPI for PDF to image conversion",
    )


class BatchJobResponse(BaseModel):
    """Response model for batch job creation."""

    batch_job_id: str
    status: str
    total_files: int
    total_pages: int
