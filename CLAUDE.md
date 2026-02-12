# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository contains a PaddleOCR-VL-1.5 Document OCR Service optimized for RTX 6000 Blackwell GPU (98GB VRAM). The system uses vLLM to serve the PaddlePaddle/PaddleOCR-VL-1.5 vision language model for high-performance document OCR and recognition tasks.

**Three-Component Architecture**:
1. **vLLM Service** (`/vllm/`) - Inference server running PaddleOCR-VL-1.5 on port 10024
2. **Backend Application** (`/backend/`) - FastAPI service on port 8001 for processing and job management
3. **Frontend** (`frontend.py`) - Streamlit UI on port 8502 for file upload and results display

## Repository Structure

```
paddleOCR/
├── backend/                  # FastAPI backend application
│   ├── __init__.py
│   ├── main.py              # FastAPI endpoints (single file, batch, async processing)
│   ├── config.py            # Pydantic Settings for environment-based config
│   ├── models.py            # Pydantic models for API requests/responses
│   ├── vllm_client.py      # Async vLLM API client with batching, retry logic
│   ├── job_manager.py       # In-memory job state management with LRU eviction
│   ├── page_queue.py        # Global batch processing queue with accumulator
│   ├── batch_accumulator.py # Time-based batch accumulator for continuous GPU feeding
│   └── image_utils.py      # PDF/image processing utilities (pdf2image, PIL)
├── vllm/                   # vLLM inference service (must start first)
│   └── docker-compose.yml   # Docker config for PaddleOCR-VL-1.5
├── frontend.py              # Streamlit UI with LAN auto-detection
├── docker-compose.yml       # Application Docker config
├── run.sh                  # Local development startup script
├── requirements.txt         # Python dependencies
└── .env                    # Environment configuration
```

## Development Commands

### Docker Deployment (Recommended)

**Order matters**: vLLM service must start before the application.

```bash
# 1. Create Docker network (first time only)
docker network create paddle-network

# 2. Start vLLM service (PaddleOCR-VL-1.5 model)
cd vllm
docker-compose up -d

# 3. Wait for vLLM to load model (~2-3 minutes), then verify
curl http://localhost:10024/v1/models

# 4. Start application services (from root directory)
cd ..
docker-compose up -d

# 5. Verify all services
curl http://localhost:8001/health  # Backend
curl http://localhost:10024/v1/models  # vLLM
# Frontend: http://localhost:8502

# Stop everything
docker-compose down  # Stop app
cd vllm && docker-compose down  # Stop vLLM
```

### Local Development (Non-Docker)

For active development of the backend/frontend:

```bash
# 1. Ensure vLLM is running in Docker
cd vllm && docker-compose up -d

# 2. Run application locally
cd ..
./run.sh  # Starts both backend and frontend

# Or run separately (two terminals):
./run.sh --backend-only   # Terminal 1: FastAPI on :8001
./run.sh --frontend-only  # Terminal 2: Streamlit on :8502
```

The `run.sh` script automatically creates venv, installs dependencies, and creates required directories (`uploads/`, `outputs/`, `temp/`).

### Testing Commands

```bash
# Test vLLM connection
curl http://localhost:10024/v1/models

# Health checks
curl http://localhost:8001/health      # Backend API
curl http://localhost:8001/           # Service info
curl http://localhost:8001/api/v1/config  # Configuration

# View logs
docker-compose logs -f backend
docker-compose logs -f frontend
cd vllm && docker-compose logs -f
```

## System Architecture

### Component Interaction

```
┌──────────────┐
│   Frontend   │  Streamlit UI (port 8502)
│   :8502      │  - File upload, task selection, progress display
└──────┬───────┘  - Auto-detects backend URL for LAN access
       │
       ▼
┌──────────────┐
│   Backend    │  FastAPI (port 8001)
│   :8001      │  - PDF/image processing, job management
└──────┬───────┘  - Time-based batch accumulation
       │           - Concurrency-controlled vLLM requests
       ▼
┌──────────────┐
│    vLLM      │  Inference server (port 10024)
│   :10024     │  - PaddleOCR-VL-1.5 model
└──────────────┘  - GPU-optimized batching
```

### Data Flow

1. User uploads PDF/images via Streamlit frontend (port 8502)
2. Backend converts PDFs to images using `pdf2image` (async, thread-pool)
3. Backend batches images and sends to vLLM API via `VLMClient`
4. `BatchAccumulator` provides time-based flushing (0.3s max wait) to keep GPU fed
5. vLLM processes images with PaddleOCR-VL-1.5
6. Backend aggregates results in `JobManager`
7. Frontend displays results (markdown/JSON export available)

### OCR Task Types

PaddleOCR-VL-1.5 supports multiple recognition tasks:
- **ocr**: General OCR text extraction (default)
- **table**: Table structure recognition
- **formula**: Mathematical formula recognition
- **chart**: Chart/graph recognition
- **spotting**: Text line localization and recognition
- **seal**: Seal/stamp recognition

## Configuration

### Environment Variables (.env)

**vLLM Service** (`vllm/docker-compose.yml`):
```yaml
--gpu-memory-utilization 0.95    # GPU memory limit
--max-model-len 32768            # Context length
--max-num-seqs 256               # Concurrent sequences
--enable-prefix-caching          # Cache prompt prefixes
--max-num-batched-tokens 32768   # Batched tokens limit
```

**Backend Application** (`.env`):
```bash
VLLM_API_URL=http://localhost:10024/v1/chat/completions
VLLM_MODEL_NAME=PaddlePaddle/PaddleOCR-VL-1.5
MAX_GENERATION_TOKENS_OCR=2048    # Output tokens per page
MAX_BATCH_SIZE=32                 # Images per batch
MAX_CONCURRENT_REQUESTS=128        # Parallel API calls
MAX_PARALLEL_BATCHES=16           # Batch job workers
BATCH_JOB_PAGES_PER_BATCH=16      # Pages per batch for batch jobs
IMAGE_MAX_SIZE=1536              # Max image dimension (pixels)
IMAGE_JPEG_QUALITY=85            # Compression quality
TIMEOUT_SECONDS=60               # Request timeout
```

### Performance Tuning

| Issue | Solution |
|-------|----------|
| GPU OOM errors | Reduce `MAX_BATCH_SIZE` and `IMAGE_MAX_SIZE` |
| Slow processing | Increase `MAX_BATCH_SIZE` and `MAX_CONCURRENT_REQUESTS` |
| Batch jobs stuck | Check `MAX_PARALLEL_BATCHES` and vLLM `--max-num-seqs` |
| GPU starvation | Reduce `max_wait_seconds` in BatchAccumulator (default 0.3s) |

### Working with Different GPUs

For smaller GPUs, adjust these values:
```bash
# Example: 24GB GPU (RTX 3090/4090)
MAX_BATCH_SIZE=8
MAX_CONCURRENT_REQUESTS=32
MAX_PARALLEL_BATCHES=4
IMAGE_MAX_SIZE=1024
MAX_GENERATION_TOKENS_OCR=1024
```

## Key Implementation Details

### Backend Modules (`backend/`)

**main.py** - FastAPI application with endpoints:
- `/api/v1/process` - Single file processing (synchronous)
- `/api/v1/process/async` - Async job submission
- `/api/v1/process/batch` - Multi-file batch processing
- `/api/v1/jobs/{job_id}` - Job status and results
- `/api/v1/batch/{batch_job_id}` - Batch job status and results

**vllm_client.py** - Async vLLM API client:
- `VLMClient` class with context manager support
- Automatic image resizing and JPEG compression
- Base64 encoding via thread pool executor
- Tenacity-based retry with exponential backoff
- Semaphore-controlled concurrency (`max_concurrent_requests`)
- Batch processing with parallel page requests

**page_queue.py** - Global batch processing queue:
- `PageQueue` class manages batch job state
- Integrates with `BatchAccumulator` for time-based batching
- Worker pools (2 workers) process batches in parallel
- Progress tracking across multiple files

**batch_accumulator.py** - Time-based batch accumulator:
- Flushes when batch size reached OR max wait time exceeded
- Separates accumulation from processing (producer-consumer pattern)
- Dedicated output queue for GPU workers
- Graceful shutdown signaling

**job_manager.py** - In-memory job management:
- LRU eviction for memory management
- TTL-based cleanup (default 3600s)
- Progress tracking (processed_pages / total_pages)

**image_utils.py** - PDF/image processing:
- `pdf2image` for PDF to image conversion (async via thread pool)
- PIL-based image optimization
- Format validation for supported formats

**config.py** - Pydantic Settings:
- Environment variable loading with `.env`
- Type-safe configuration with defaults
- Cached via `@lru_cache`

**models.py** - Pydantic models:
- Request/response models for API
- `PageResult`, `JobStatus`, `BatchJobStatus`
- Literal types for task validation

### Async Processing Patterns

The application uses async/await throughout:
- All I/O operations are async (file reading, HTTP requests to vLLM)
- Background tasks use `asyncio.create_task()` (not FastAPI BackgroundTasks)
- PDF conversion runs in thread pool via `loop.run_in_executor()`
- Batching with semaphore-controlled concurrency
- Retry logic with exponential backoff (Tenacity library)

### Image Processing Pipeline

1. PDF conversion: `pdf2image` with DPI control (default: 200)
2. Validation: Check format (PNG, JPG, WebP, BMP, TIFF)
3. Resize: Max dimension `IMAGE_MAX_SIZE` (maintains aspect ratio)
4. Compression: JPEG encoding at `IMAGE_JPEG_QUALITY` (default: 85)
5. Batch: Group images by `MAX_BATCH_SIZE`
6. Send to vLLM with concurrent requests via `VLMClient`

## API Endpoints

### Single File Processing

```bash
POST http://localhost:8001/api/v1/process
Content-Type: multipart/form-data

file: <file>
task: ocr | table | formula | chart | spotting | seal
context: optional string
dpi: 200
first_page: optional
last_page: optional
```

### Batch Processing

```bash
# Submit batch
POST http://localhost:8001/api/v1/process/batch

# Check status
GET http://localhost:8001/api/v1/batch/{batch_job_id}

# Get results
GET http://localhost:8001/api/v1/batch/{batch_job_id}/results
```

### Job Management

```bash
GET /api/v1/jobs/{job_id}       # Job status
GET /api/v1/jobs                 # List jobs
DELETE /api/v1/jobs/{job_id}     # Delete job
POST /api/v1/jobs/clear          # Clear completed jobs
```

Full API docs: http://localhost:8001/docs

## Model Information

**Model**: PaddlePaddle/PaddleOCR-VL-1.5

Key features:
- Vision-language model for OCR tasks
- Native support for high-resolution images
- Multiple recognition tasks (ocr, table, formula, chart, spotting, seal)
- Max context: 32,768 tokens (vLLM configuration)

**Model weights** are cached in Docker volumes:
- `paddleocr-model-cache` - Model weights
- `paddleocr-hf-cache` - HuggingFace cache

## Troubleshooting

### vLLM Won't Start

```bash
# Check GPU visibility
nvidia-smi

# Check vLLM logs
cd vllm && docker-compose logs -f

# Verify network exists
docker network ls | grep paddle-network

# Recreate network if missing
docker network create paddle-network
```

### Backend Can't Connect to vLLM

```bash
# Verify vLLM is responding
curl http://localhost:10024/v1/models

# Check backend logs
docker-compose logs -f backend

# If using Docker, ensure host.docker.internal resolves
# Backend uses: http://host.docker.internal:10024
```

### Slow Processing or Timeouts

1. Check GPU utilization: `nvidia-smi -l 1`
2. Reduce batch sizes in `.env`
3. Lower image resolution: `IMAGE_MAX_SIZE=1024`
4. Check vLLM `--max-num-seqs` (should be >= `MAX_BATCH_SIZE`)
5. Monitor vLLM logs for queue buildup

### Out of Memory

1. Reduce `MAX_BATCH_SIZE` in `.env`
2. Lower `IMAGE_MAX_SIZE` (e.g., 1024 instead of 1536)
3. Reduce vLLM `--gpu-memory-utilization` (e.g., 0.80 instead of 0.95)
4. Lower `--max-num-seqs` in vLLM config

## Working Directory Context

When running commands, be aware of working directory:
- **vLLM commands**: Run from `/vllm/` directory
- **Application commands**: Run from root directory (contains `docker-compose.yml`)
- **Docker network**: Created at system level (accessible from anywhere)

The `run.sh` script handles directory creation (`uploads/`, `outputs/`, `temp/`) automatically.
