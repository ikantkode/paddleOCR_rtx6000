"""Configuration settings for PaddleOCR-VL-1.5 application."""
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # vLLM API Settings
    vllm_api_url: str = "http://localhost:10024/v1/chat/completions"
    vllm_api_key: str = "unused"
    vllm_model_name: str = "PaddlePaddle/PaddleOCR-VL-1.5"

    # Model Generation Settings - OCR-only
    max_generation_tokens_ocr: int = 512
    max_generation_tokens: int = 2048  # Fallback for backwards compatibility
    temperature: float = 0.3
    top_p: float = 0.90

    # Concurrency Settings - Higher for smaller 0.9B model
    max_batch_size: int = 32
    max_concurrent_requests: int = 64

    # Batch Job Settings
    max_parallel_batches: int = 12  # Number of batches to process concurrently
    batch_job_pages_per_batch: int = 4  # Pages per batch for batch jobs

    # Image Processing Settings - Higher quality for PaddleOCR-VL
    image_max_size: int = 2048
    image_jpeg_quality: int = 95  # JPEG quality for compression
    supported_image_formats: tuple = ("png", "jpg", "jpeg", "webp", "bmp", "tiff")

    # Request Settings
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_delay: float = 1.0

    # File Upload Settings
    max_upload_size_mb: int = 100
    chunk_size: int = 8192

    # Default OCR task
    default_ocr_task: str = "ocr"  # ocr, table, formula, chart, seal, spotting


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
