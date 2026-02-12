"""FastAPI application for PaddleOCR-VL-1.5 OCR processing."""
import asyncio
import time
from io import BytesIO
from typing import Any, AsyncGenerator

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from .config import get_settings
from .image_utils import (
    get_image_info,
    is_pdf,
    pdf_to_images_async,
    validate_image_format,
)
from .job_manager import get_job_manager
from .models import (
    BatchJobRequest,
    BatchJobResponse,
    BatchJobStatus,
    ErrorResponse,
    JobListResponse,
    JobStatus,
    OCRRequest,
    OCRResponse,
    PageResult,
)
from .page_queue import PageTask, get_page_queue
from .vllm_client import VLMClient

# Initialize FastAPI app
app = FastAPI(
    title="PaddleOCR-VL Service",
    description="PaddleOCR-VL-1.5 Document OCR and Analysis Service",
    version="1.0.0",
)

# Get settings
settings = get_settings()

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get job manager
job_manager = get_job_manager()

# Valid task types for PaddleOCR-VL-1.5
VALID_TASKS = ("ocr", "table", "formula", "chart", "spotting", "seal")


@app.get("/")
async def root() -> dict[str, Any]:
    """Root endpoint with service info."""
    return {
        "service": "PaddleOCR-VL OCR Service",
        "version": "1.0.0",
        "model": settings.vllm_model_name,
        "max_tokens": settings.max_generation_tokens,
        "tasks": list(VALID_TASKS),
    }


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/api/v1/process", response_model=OCRResponse)
async def process_file(
    file: UploadFile = File(...),
    task: str = Form(default="ocr"),
    context: str | None = Form(default=None),
    dpi: int | None = Form(default=200),
    first_page: int | None = Form(default=None),
    last_page: int | None = Form(default=None),
) -> OCRResponse:
    """
    Process an uploaded file (image or PDF) for OCR.

    Tasks:
    - **ocr**: General OCR text extraction (default)
    - **table**: Table structure recognition
    - **formula**: Mathematical formula recognition
    - **chart**: Chart/graph recognition
    - **spotting**: Text line localization and recognition
    - **seal**: Seal/stamp recognition
    """
    # Validate task
    if task not in VALID_TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task: {task}. Must be one of: {', '.join(VALID_TASKS)}",
        )

    # Read file content
    file_content = await file.read()

    # Check file size
    file_size_mb = len(file_content) / (1024 * 1024)
    if file_size_mb > settings.max_upload_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large: {file_size_mb:.1f}MB. Max: {settings.max_upload_size_mb}MB",
        )

    filename = file.filename or "unknown"

    # Process images
    try:
        start_time = time.time()

        # Check if PDF
        if is_pdf(filename):
            # Convert PDF to images
            images = await pdf_to_images_async(
                file_content,
                dpi=dpi or 200,
                first_page=first_page,
                last_page=last_page,
            )
        else:
            # Validate image format
            if not validate_image_format(filename, settings.supported_image_formats):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file format. Supported: {settings.supported_image_formats}",
                )
            images = [file_content]

        total_pages = len(images)

        # Create job
        job = await job_manager.create_job(
            filename=filename,
            mode=task,  # Store task in mode field for compatibility
            total_pages=total_pages,
        )
        await job_manager.update_job(job.job_id, status="processing")

        # Process images
        async with VLMClient() as client:
            items = [(img, context, task) for img in images]
            results_raw, page_timings = await client.batch_process(items, task=task)

        # Build results
        results: list[PageResult] = []
        combined_parts: list[str] = []

        for i, ((result_text, timing), img_data) in enumerate(zip(zip(results_raw, page_timings), images)):
            try:
                image_info = get_image_info(img_data)

                # Add page header for combined markdown
                page_header = f"\n\n---\n\n# Page {i + 1}\n\n"
                combined_parts.append(page_header)
                combined_parts.append(result_text)

                results.append(
                    PageResult(
                        page_number=i + 1,
                        file_index=0,  # Single file processing
                        success=True,
                        content=result_text,
                        image_info=image_info,
                        processing_time_seconds=round(timing, 2),
                    )
                )
            except Exception as e:
                results.append(
                    PageResult(
                        page_number=i + 1,
                        file_index=0,  # Single file processing
                        success=False,
                        content="",
                        error=str(e),
                        processing_time_seconds=round(page_timings[i], 2) if i < len(page_timings) else 0.0,
                    )
                )

        # Combine results as markdown
        combined_markdown = "".join(combined_parts)

        # Complete job
        await job_manager.complete_job(job.job_id, status="completed")

        processing_time = time.time() - start_time

        return OCRResponse(
            job_id=job.job_id,
            filename=filename,
            task=task,
            total_pages=total_pages,
            processed_pages=len(results),
            results=results,
            combined_markdown=combined_markdown,
            processing_time_seconds=round(processing_time, 2),
            page_timings=[round(t, 2) for t in page_timings],
        )

    except HTTPException:
        raise
    except Exception as e:
        # Clean up job if exists
        if "job" in locals():
            await job_manager.complete_job(job.job_id, status="failed", error=str(e))

        raise HTTPException(
            status_code=500,
            detail=f"Processing error: {str(e)}",
        )


@app.post("/api/v1/process/async")
async def process_file_async(
    file: UploadFile = File(...),
    task: str = Form(default="ocr"),
    context: str | None = Form(default=None),
    dpi: int | None = Form(default=200),
    first_page: int | None = Form(default=None),
    last_page: int | None = Form(default=None),
) -> dict[str, str]:
    """
    Submit file for async processing. Returns job_id for status checking.

    Use this for large files or when you want to process in background.
    """
    # Validate task
    if task not in VALID_TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task: {task}. Must be one of: {', '.join(VALID_TASKS)}",
        )

    file_content = await file.read()
    filename = file.filename or "unknown"

    # Create job immediately
    if is_pdf(filename):
        # Just count pages for job creation
        try:
            images = await pdf_to_images_async(file_content, dpi=dpi or 200)
            total_pages = len(images)
        except Exception:
            total_pages = 1
    else:
        total_pages = 1

    job = await job_manager.create_job(
        filename=filename,
        mode=task,  # Store task in mode field
        total_pages=total_pages,
    )

    # Start processing in background using asyncio.create_task
    asyncio.create_task(
        _process_background(
            job_id=job.job_id,
            file_content=file_content,
            filename=filename,
            task=task,
            context=context,
            dpi=dpi,
            first_page=first_page,
            last_page=last_page,
        )
    )

    return {"job_id": job.job_id, "status": "pending"}


async def _process_background(
    job_id: str,
    file_content: bytes,
    filename: str,
    task: str,
    context: str | None,
    dpi: int | None,
    first_page: int | None,
    last_page: int | None,
) -> None:
    """Background task for async processing."""
    try:
        await job_manager.update_job(job_id, status="processing")

        # Convert to images
        if is_pdf(filename):
            images = await pdf_to_images_async(
                file_content,
                dpi=dpi or 200,
                first_page=first_page,
                last_page=last_page,
            )
        else:
            images = [file_content]

        # Process with client
        async with VLMClient() as client:
            items = [(img, context, task) for img in images]
            results_raw, page_timings = await client.batch_process(items, task=task)

        # Add results to job
        for i, ((result_text, timing), img_data) in enumerate(zip(zip(results_raw, page_timings), images)):
            try:
                image_info = get_image_info(img_data)
                await job_manager.add_result(
                    job_id,
                    PageResult(
                        page_number=i + 1,
                        file_index=0,  # Single file processing
                        success=True,
                        content=result_text,
                        image_info=image_info,
                        processing_time_seconds=round(timing, 2),
                    ),
                )
            except Exception as e:
                await job_manager.add_result(
                    job_id,
                    PageResult(
                        page_number=i + 1,
                        file_index=0,  # Single file processing
                        success=False,
                        content="",
                        error=str(e),
                        processing_time_seconds=round(page_timings[i], 2) if i < len(page_timings) else 0.0,
                    ),
                )

        await job_manager.complete_job(job_id, status="completed")

    except Exception as e:
        await job_manager.complete_job(job_id, status="failed", error=str(e))


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatus)
async def get_job_status(job_id: str) -> JobStatus:
    """Get status of a processing job."""
    job = await job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_status()


@app.get("/api/v1/jobs", response_model=JobListResponse)
async def list_jobs(limit: int = 50) -> JobListResponse:
    """List recent processing jobs."""
    jobs = await job_manager.list_jobs(limit=limit)
    return JobListResponse(
        jobs=[j.to_status() for j in jobs],
        total=len(jobs),
    )


@app.get("/api/v1/jobs/{job_id}/results")
async def get_job_results(job_id: str) -> dict:
    """Get full results including all page content."""
    job = await job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Job not completed. Status: {job.status}",
        )

    # Combine markdown
    combined_parts: list[str] = []
    for r in job.results:
        if r.success:
            combined_parts.append(f"\n\n---\n\n# Page {r.page_number}\n\n")
            combined_parts.append(r.content)

    combined = "".join(combined_parts)

    return {
        "job_id": job.job_id,
        "filename": job.filename,
        "task": job.mode,  # Stored in mode field
        "total_pages": job.total_pages,
        "results": [
            {
                "page_number": r.page_number,
                "success": r.success,
                "content": r.content,
                "error": r.error,
            }
            for r in job.results
        ],
        "combined_markdown": combined,
    }


@app.delete("/api/v1/jobs/{job_id}")
async def delete_job(job_id: str) -> dict[str, str]:
    """Delete a job and free memory."""
    deleted = await job_manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found")
    return {"message": f"Job {job_id} deleted"}


@app.get("/api/v1/config")
async def get_config() -> dict:
    """Get current configuration."""
    return {
        "model": settings.vllm_model_name,
        "max_generation_tokens": settings.max_generation_tokens,
        "max_batch_size": settings.max_batch_size,
        "max_concurrent_requests": settings.max_concurrent_requests,
        "supported_tasks": list(VALID_TASKS),
        "supported_formats": list(settings.supported_image_formats) + ["pdf"],
        "max_upload_size_mb": settings.max_upload_size_mb,
        "image_max_size": settings.image_max_size,
    }


@app.post("/api/v1/jobs/clear")
async def clear_jobs() -> dict[str, Any]:
    """Clear all completed and failed jobs to free memory."""
    jobs = await job_manager.list_jobs(limit=1000)
    cleared_count = 0

    for job in jobs:
        if job.status in ("completed", "failed"):
            await job_manager.delete_job(job.job_id)
            cleared_count += 1

    return {
        "message": f"Cleared {cleared_count} jobs",
        "cleared_count": cleared_count,
    }


@app.post("/api/v1/jobs/clear-all")
async def clear_all_jobs_force() -> dict[str, Any]:
    """Clear ALL jobs including pending/processing ones."""
    jobs = await job_manager.list_jobs(limit=1000)
    cleared_count = 0

    for job in jobs:
        await job_manager.delete_job(job.job_id)
        cleared_count += 1

    return {
        "message": f"Force cleared {cleared_count} jobs",
        "cleared_count": cleared_count,
    }


# ============================================================================
# Batch Processing Endpoints
# ============================================================================

@app.post("/api/v1/process/batch", response_model=BatchJobResponse)
async def process_batch(
    files: list[UploadFile] = File(...),
    task: str = Form(default="ocr"),
    context: str | None = Form(default=None),
    dpi: int | None = Form(default=200),
) -> BatchJobResponse:
    """
    Process multiple files in parallel with global progress tracking.

    This endpoint:
    1. Accepts multiple files (PDFs or images)
    2. Returns immediately with a batch_job_id
    3. Converts files to pages in background
    4. Processes batches in parallel (configurable concurrency)
    5. Progress tracking shows global progress across ALL files (e.g., "45/86 pages")

    NOTE: Large file batches may take time to convert. Check progress using the batch_job_id.
    """
    # Validate task
    if task not in VALID_TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task: {task}. Must be one of: {', '.join(VALID_TASKS)}",
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="At least one file must be provided",
        )

    page_queue = get_page_queue()

    # Read all files into memory upfront (faster than async for multiple files)
    file_data_list: list[tuple[str, bytes, str]] = []  # (filename, content, filename_for_storage)

    for file_idx, file in enumerate(files):
        file_content = await file.read()
        filename = file.filename or f"unknown_{file_idx}"

        # Check file size
        file_size_mb = len(file_content) / (1024 * 1024)
        if file_size_mb > settings.max_upload_size_mb:
            raise HTTPException(
                status_code=413,
                detail=f"File {filename} too large: {file_size_mb:.1f}MB. Max: {settings.max_upload_size_mb}MB",
            )

        file_data_list.append((filename, file_content, filename))

    # Create batch job immediately
    total_files = len(files)
    batch_job_id = await page_queue.create_batch_job(
        [(name, 0) for name, _, _ in file_data_list],  # Will update counts after conversion
        task  # Pass task instead of mode
    )

    # Start conversion and processing in background using asyncio.create_task
    # This is more reliable than FastAPI BackgroundTasks for long-running tasks
    asyncio.create_task(
        _convert_and_process_batch(
            batch_job_id,
            file_data_list,
            task,
            context,
            dpi or 200,
        )
    )

    # Return immediately with batch_job_id
    return BatchJobResponse(
        batch_job_id=batch_job_id,
        status="pending",
        total_files=total_files,
        total_pages=0,  # Will be updated as pages are converted
    )


async def _convert_and_process_batch(
    batch_job_id: str,
    file_data_list: list[tuple[str, bytes, str]],  # (filename, content, storage_name)
    task: str,
    context: str | None,
    dpi: int,
) -> None:
    """Background task to convert files to pages and start processing."""
    import logging
    logger = logging.getLogger(__name__)
    page_queue = get_page_queue()

    try:
        logger.info(f"[{batch_job_id}] Starting batch conversion of {len(file_data_list)} files")
        await page_queue.update_batch_job(batch_job_id, status="processing")

        all_pages: list[PageTask] = []
        files_info: list[tuple[str, int]] = []

        # Convert all files to pages
        for file_idx, (filename, file_content, _) in enumerate(file_data_list):
            try:
                logger.info(f"[{batch_job_id}] Converting {filename} ({file_idx+1}/{len(file_data_list)})")
                # Convert to images
                if is_pdf(filename):
                    images = await pdf_to_images_async(
                        file_content,
                        dpi=dpi,
                    )
                else:
                    # Validate image format
                    if not validate_image_format(filename, settings.supported_image_formats):
                        raise ValueError(f"Unsupported format: {filename}")
                    images = [file_content]

                page_count = len(images)
                files_info.append((filename, page_count))
                logger.info(f"[{batch_job_id}] {filename}: {page_count} pages")

                # Update job with page counts
                await page_queue.update_batch_job_files(batch_job_id, files_info)

                # Create page tasks
                for page_num, image_data in enumerate(images, start=1):
                    page_task = PageTask(
                        page_id=f"{filename}_p{page_num}",
                        file_index=file_idx,
                        page_number=page_num,
                        image_data=image_data,
                        context=context,
                        filename=filename,
                    )
                    all_pages.append(page_task)

            except Exception as e:
                # Log error but continue with other files
                logger.error(f"[{batch_job_id}] Error converting {filename}: {e}")
                files_info.append((filename, 0))

        logger.info(f"[{batch_job_id}] Converted {len(all_pages)} pages total, adding to queue")
        # Add all pages to queue
        await page_queue.add_pages(batch_job_id, all_pages)

        logger.info(f"[{batch_job_id}] Starting parallel processing")
        # Start processing in background
        await page_queue.start_processing(batch_job_id, task)
        logger.info(f"[{batch_job_id}] Processing complete")

    except Exception as e:
        logger.error(f"[{batch_job_id}] Batch failed: {e}")
        await page_queue.update_batch_job(batch_job_id, status="failed", error=str(e))


@app.get("/api/v1/batch/{batch_job_id}", response_model=BatchJobStatus)
async def get_batch_job_status(batch_job_id: str) -> BatchJobStatus:
    """Get status of a batch processing job with global progress."""
    page_queue = get_page_queue()
    batch = page_queue.get_batch_status(batch_job_id)

    if not batch:
        raise HTTPException(status_code=404, detail="Batch job not found")

    return BatchJobStatus(
        batch_job_id=batch.batch_job_id,
        status=batch.status,  # type: ignore
        total_files=len(batch.files),
        total_pages=batch.total_pages,
        processed_pages=batch.processed_pages,
        progress=batch.get_progress(),
        task=batch.mode,  # Stored in mode field
        files=batch.files,
        created_at=batch.created_at,
        completed_at=batch.completed_at,
        error=batch.error,
        current_batch=batch.current_batch,
        total_batches=batch.total_batches,
    )


@app.get("/api/v1/batch/{batch_job_id}/results")
async def get_batch_job_results(batch_job_id: str) -> dict:
    """Get full results for a batch job including all page content."""
    page_queue = get_page_queue()
    batch = page_queue.get_batch_status(batch_job_id)

    if not batch:
        raise HTTPException(status_code=404, detail="Batch job not found")

    if batch.status != "completed":
        raise HTTPException(
            status_code=400,
            detail=f"Batch job not completed. Status: {batch.status}",
        )

    results = page_queue.get_batch_results(batch_job_id)
    if not results:
        raise HTTPException(status_code=404, detail="Results not found")

    # Group results by file using file_index
    files_results: list[dict] = []

    for file_idx, file_info in enumerate(batch.files):
        file_pages = [
            {
                "page_number": r.page_number,
                "success": r.success,
                "content": r.content,
                "error": r.error,
                "processing_time_seconds": r.processing_time_seconds,
            }
            for r in results
            if r.file_index == file_idx
        ]

        if file_pages:
            files_results.append({
                "filename": file_info.filename,
                "pages": file_pages,
            })

    return {
        "batch_job_id": batch_job_id,
        "status": batch.status,
        "task": batch.mode,  # Stored in mode field
        "total_files": len(batch.files),
        "total_pages": batch.total_pages,
        "processed_pages": batch.processed_pages,
        "created_at": batch.created_at,
        "completed_at": batch.completed_at,
        "files": files_results,
    }


@app.get("/api/v1/batch")
async def list_batch_jobs(limit: int = 50) -> dict:
    """List recent batch jobs."""
    page_queue = get_page_queue()
    batches = page_queue.list_batch_jobs(limit=limit)

    return {
        "batch_jobs": [
            {
                "batch_job_id": b.batch_job_id,
                "status": b.status,
                "total_files": len(b.files),
                "total_pages": b.total_pages,
                "processed_pages": b.processed_pages,
                "progress": b.get_progress(),
                "task": b.mode,  # Stored in mode field
                "created_at": b.created_at,
                "completed_at": b.completed_at,
            }
            for b in batches
        ],
        "total": len(batches),
    }


@app.delete("/api/v1/batch/{batch_job_id}")
async def delete_batch_job(batch_job_id: str) -> dict[str, str]:
    """Delete a batch job and free memory."""
    page_queue = get_page_queue()
    deleted = await page_queue.delete_batch_job(batch_job_id)

    if not deleted:
        raise HTTPException(status_code=404, detail="Batch job not found")

    return {"message": f"Batch job {batch_job_id} deleted"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8001)
