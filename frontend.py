"""Streamlit frontend for PaddleOCR-VL-1.5 OCR application."""
import io
import os
import time
import threading
from typing import Literal

import httpx
import streamlit as st
from PIL import Image

# Page config
st.set_page_config(
    page_title="PaddleOCR VL - Document OCR",
    page_icon="📄",
    layout="wide",
)

# Configuration
def get_backend_url() -> str:
    """Get the backend URL from various sources."""
    # Check query parameters first (for LAN access)
    query_params = st.query_params if hasattr(st, 'query_params') else {}
    if 'backend_url' in query_params:
        return str(query_params['backend_url'])

    # Fall back to environment variable
    env_url = os.getenv("BACKEND_URL")
    if env_url:
        return env_url

    # Default to localhost (port 8001 for PaddleOCR)
    return "http://localhost:8001"

BACKEND_URL = get_backend_url()

# Inject JavaScript to auto-detect and set backend URL for LAN access
def inject_backend_url_detector() -> None:
    """Inject JavaScript to auto-detect backend URL from browser and reload with correct URL."""
    # Only inject on initial load to avoid infinite loops
    if 'backend_detected' not in st.session_state:
        st.session_state['backend_detected'] = True

        # Detect current host
        detected_script = """
        <script>
        (function() {
            const currentHost = window.location.hostname;
            const backendPort = '8001';
            const urlParams = new URLSearchParams(window.location.search);

            // Only auto-detect if not explicitly set and not localhost
            if (currentHost !== 'localhost' && currentHost !== '127.0.0.1' &&
                !urlParams.has('backend_url')) {

                // Construct backend URL based on current host
                const detectedBackendUrl = 'http://' + currentHost + ':' + backendPort;

                // Set the query parameter and reload
                urlParams.set('backend_url', detectedBackendUrl);
                const newUrl = window.location.pathname + '?' + urlParams.toString() + window.location.hash;
                window.location.href = newUrl;
            }
        })();
        </script>
        """
        st.markdown(detected_script, unsafe_allow_html=True)

inject_backend_url_detector()

# Display backend URL in sidebar for debugging
with st.sidebar:
    st.subheader("Connection Info")
    st.info(f"Backend: {BACKEND_URL}")
    if st.query_params.get('backend_url'):
        st.caption("Auto-detected from browser")


class APIClient:
    """Client for communicating with backend API."""

    def __init__(self, base_url: str = BACKEND_URL) -> None:
        """Initialize API client."""
        self.base_url = base_url
        self.timeout = 300  # 5 minutes

    async def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: object,
    ) -> dict:
        """Make API request."""
        import asyncio

        async with httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=10)
        ) as client:
            response = await client.request(
                method,
                f"{self.base_url}{endpoint}",
                **kwargs,
            )
            response.raise_for_status()
            return response.json()

    def health_check(self) -> dict:
        """Check if backend is healthy."""
        import asyncio
        return asyncio.run(self._request("GET", "/health"))

    def get_config(self) -> dict:
        """Get backend configuration."""
        import asyncio
        return asyncio.run(self._request("GET", "/api/v1/config"))

    def process_file(
        self,
        file: io.BytesIO,
        filename: str,
        task: Literal["ocr", "table", "formula", "chart", "spotting", "seal"],
        context: str | None = None,
        dpi: int = 200,
        first_page: int | None = None,
        last_page: int | None = None,
    ) -> dict:
        """Process file synchronously."""
        import asyncio

        files = {"file": (filename, file, "application/octet-stream")}
        data = {
            "task": task,
            "context": context,
            "dpi": dpi,
        }
        if first_page:
            data["first_page"] = first_page
        if last_page:
            data["last_page"] = last_page

        async def _post() -> dict:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/v1/process",
                    files=files,
                    data=data,
                )
                response.raise_for_status()
                return response.json()

        return asyncio.run(_post())

    def process_file_async(
        self,
        file: io.BytesIO,
        filename: str,
        task: Literal["ocr", "table", "formula", "chart", "spotting", "seal"],
        context: str | None = None,
        dpi: int = 200,
        first_page: int | None = None,
        last_page: int | None = None,
    ) -> dict:
        """Submit file for async processing."""
        import asyncio

        files = {"file": (filename, file, "application/octet-stream")}
        data = {
            "task": task,
            "context": context,
            "dpi": dpi,
        }
        if first_page:
            data["first_page"] = first_page
        if last_page:
            data["last_page"] = last_page

        async def _post() -> dict:
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    f"{self.base_url}/api/v1/process/async",
                    files=files,
                    data=data,
                )
                response.raise_for_status()
                return response.json()

        return asyncio.run(_post())

    def get_job_status(self, job_id: str) -> dict:
        """Get job status."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/jobs/{job_id}"))

    def get_job_results(self, job_id: str) -> dict:
        """Get job results."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/jobs/{job_id}/results"))

    def list_jobs(self, limit: int = 20) -> dict:
        """List recent jobs."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/jobs?limit={limit}"))

    def poll_job(self, job_id: str, interval: float = 1.0) -> dict:
        """Poll job until completion."""
        while True:
            status = self.get_job_status(job_id)
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(interval)
        return self.get_job_results(job_id)

    def clear_jobs(self) -> dict:
        """Clear completed/failed jobs."""
        import asyncio
        return asyncio.run(self._request("POST", "/api/v1/jobs/clear"))

    def clear_all_jobs(self) -> dict:
        """Clear ALL jobs."""
        import asyncio
        return asyncio.run(self._request("POST", "/api/v1/jobs/clear-all"))

    # Batch job methods

    def process_batch(
        self,
        files: list[tuple[io.BytesIO, str]],
        task: Literal["ocr", "table", "formula", "chart", "spotting", "seal"],
        context: str | None = None,
        dpi: int = 200,
    ) -> dict:
        """Process multiple files in a batch job."""
        import asyncio

        async def _post() -> dict:
            data = {
                "task": task,
                "context": context,
                "dpi": dpi,
            }

            files_data = [
                ("files", (filename, file_obj, "application/octet-stream"))
                for file_obj, filename in files
            ]

            # Increase timeout to 5 minutes for large file conversions
            async with httpx.AsyncClient(timeout=300) as client:
                response = await client.post(
                    f"{self.base_url}/api/v1/process/batch",
                    files=files_data,
                    data=data,
                )
                response.raise_for_status()
                return response.json()

        return asyncio.run(_post())

    def get_batch_job_status(self, batch_job_id: str) -> dict:
        """Get batch job status."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/batch/{batch_job_id}"))

    def get_batch_job_results(self, batch_job_id: str) -> dict:
        """Get batch job results."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/batch/{batch_job_id}/results"))

    def list_batch_jobs(self, limit: int = 20) -> dict:
        """List recent batch jobs."""
        import asyncio
        return asyncio.run(self._request("GET", f"/api/v1/batch?limit={limit}"))

    def poll_batch_job(self, batch_job_id: str, interval: float = 0.5) -> dict:
        """Poll batch job until completion."""
        while True:
            status = self.get_batch_job_status(batch_job_id)
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(interval)
        return self.get_batch_job_results(batch_job_id)


# Initialize API client
api = APIClient()


def render_header() -> None:
    """Render application header."""
    st.title("📄 PaddleOCR VL - Document OCR Service")
    st.markdown(
        """
        Process documents with PaddleOCR-VL-1.5 Vision Language Model.

        **Task Types:**
        - **OCR**: General text extraction (default)
        - **Table**: Table structure recognition
        - **Formula**: Mathematical formula recognition
        - **Chart**: Chart/graph recognition
        - **Spotting**: Text line localization and recognition
        - **Seal**: Seal/stamp recognition

        PaddleOCR-VL-1.5 achieves 94.5% accuracy on OmniDocBench v1.5.
        """
    )


def render_sidebar() -> tuple[str, str | None, int, int | None, int | None]:
    """Render sidebar controls."""
    st.sidebar.header("⚙️ Settings")

    task = st.sidebar.selectbox(
        "OCR Task Type",
        ["ocr", "table", "formula", "chart", "seal", "spotting"],
        format_func=lambda x: {
            "ocr": "📄 General OCR",
            "table": "📊 Table Recognition",
            "formula": "🔢 Formula Recognition",
            "chart": "📈 Chart Recognition",
            "seal": "🖋️ Seal Recognition",
            "spotting": "🔍 Text Spotting",
        }[x],
        help="Select the type of OCR/recognition to perform",
    )

    context = st.sidebar.text_input(
        "Context (optional)",
        placeholder="e.g., Project ABC, Section 03300 - Cast-in-Place Concrete",
        help="Additional context to improve accuracy",
    )

    st.sidebar.subheader("PDF Settings")
    dpi = st.sidebar.slider(
        "DPI for PDF conversion",
        min_value=100,
        max_value=400,
        value=200,
        step=50,
        help="Higher DPI = better quality but slower processing",
    )

    page_range = st.sidebar.checkbox(
        "Specify page range",
        value=False,
    )

    first_page = None
    last_page = None

    if page_range:
        col1, col2 = st.sidebar.columns(2)
        with col1:
            first_page = st.sidebar.number_input(
                "First page",
                min_value=1,
                value=1,
                step=1,
            )
        with col2:
            last_page = st.sidebar.number_input(
                "Last page",
                min_value=1,
                value=1,
                step=1,
            )

    return task, context, dpi, first_page if page_range else None, last_page if page_range else None


def render_file_upload() -> tuple[list[tuple[bytes, str]] | None, int]:
    """Render file upload section with multi-file support."""
    st.header("📤 Upload Document(s)")

    col1, col2 = st.columns([2, 1])

    with col1:
        uploaded_files = st.file_uploader(
            "Select file(s)",
            type=["pdf", "png", "jpg", "jpeg", "webp", "bmp", "tiff"],
            help="Upload PDF or image files",
            accept_multiple_files=True,
        )

    with col2:
        if uploaded_files:
            total_size = sum(f.size for f in uploaded_files)
            st.info(f"**Files:** {len(uploaded_files)}\n\n**Total Size:** {total_size / 1024 / 1024:.2f} MB")

            # Preview first image
            for f in uploaded_files:
                if not f.name.lower().endswith(".pdf"):
                    try:
                        image = Image.open(f)
                        st.image(image, caption=f.name, use_container_width=True)
                        f.seek(0)
                        break  # Only show first image preview
                    except Exception:
                        pass

    if uploaded_files:
        files_data = [(f.getvalue(), f.name) for f in uploaded_files]
        return files_data, len(uploaded_files)

    return None, 0


def render_processing_progress() -> st.status:
    """Show processing progress placeholder."""
    return st.status("Processing...", expanded=True)


def render_batch_progress(batch_status: dict) -> None:
    """Render global progress for batch processing."""
    st.subheader("Global Progress")

    # Main progress bar
    progress = batch_status["progress"]
    processed = batch_status["processed_pages"]
    total = batch_status["total_pages"]

    st.progress(progress)
    st.markdown(f"**{processed}/{total} pages** ({progress * 100:.1f}%)")

    # Batch info
    if batch_status.get("total_batches", 0) > 0:
        st.caption(
            f"Processing batch {batch_status.get('current_batch', 0)}/{batch_status['total_batches']}"
        )

    # Per-file breakdown
    st.markdown("---")
    st.markdown("### Per-File Progress")

    for file_info in batch_status.get("files", []):
        file_progress = (
            file_info["processed_pages"] / file_info["total_pages"]
            if file_info["total_pages"] > 0
            else 1.0
        )

        status_emoji = {
            "pending": "⏳",
            "processing": "🔄",
            "completed": "✅",
            "failed": "❌",
        }.get(file_info["status"], "❓")

        st.markdown(
            f"{status_emoji} **{file_info['filename']}** "
            f"({file_info['processed_pages']}/{file_info['total_pages']} pages)"
        )

        st.progress(file_progress)


def render_results(results: dict) -> None:
    """Render processing results with timing details."""
    st.header("📊 Results")

    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Pages", results.get("total_pages", len(results.get("results", []))))
    with col2:
        st.metric("Processed", results.get("processed_pages", results.get("total_pages", len(results.get("results", [])))))
    with col3:
        st.metric("Task", results.get("task", "unknown").upper())
    with col4:
        total_time = results.get("processing_time_seconds", 0)
        st.metric("Total Time", f'{total_time}s')
    with col5:
        # Calculate average time per page
        page_timings = results.get("page_timings", [])
        if page_timings:
            avg_time = sum(page_timings) / len(page_timings)
            st.metric("Avg/Page", f'{avg_time:.1f}s')

    # Download button
    st.markdown("---")

    # Tabs for different views
    tab1, tab2, tab3 = st.tabs(["📝 Combined Markdown", "📄 Individual Pages", "💾 Export"])

    with tab1:
        if results.get("combined_markdown"):
            st.markdown(results["combined_markdown"])
            st.download_button(
                label="Download Markdown",
                data=results["combined_markdown"],
                file_name=f'{results["filename"]}_{results["job_id"]}.md',
                mime="text/markdown",
            )
        else:
            st.info("No combined markdown available.")

    with tab2:
        for page_result in results["results"]:
            page_time = page_result.get("processing_time_seconds", 0)
            title = f'Page {page_result["page_number"]} ({page_time}s)' if page_time else f'Page {page_result["page_number"]}'
            with st.expander(title, expanded=page_result["success"]):
                if page_result["success"]:
                    st.markdown(page_result["content"])
                    if page_result.get("image_info"):
                        st.caption(
                            f'Dimensions: {page_result["image_info"]["width"]}x{page_result["image_info"]["height"]} '
                            f'• Format: {page_result["image_info"]["format"]} '
                            f'• Time: {page_time}s'
                        )
                else:
                    st.error(f'Error: {page_result.get("error", "Unknown error")}')

    with tab3:
        st.subheader("Export Options")

        # Full markdown export
        if results.get("combined_markdown"):
            st.download_button(
                label="📥 Download Full Markdown",
                data=results["combined_markdown"],
                file_name=f'{results["filename"]}_{results["job_id"]}.md',
                mime="text/markdown",
            )

        # JSON export
        import json

        st.download_button(
            label="📥 Download JSON (Structured)",
            data=json.dumps(results, indent=2),
            file_name=f'{results["filename"]}_{results["job_id"]}.json',
            mime="application/json",
        )


def render_jobs_list() -> None:
    """Render recent jobs section."""
    with st.expander("📋 Recent Jobs & Cleanup", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🧹 Clear Completed", use_container_width=True):
                try:
                    result = api.clear_jobs()
                    st.success(f"{result.get('message', 'Cleared')}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to clear: {e}")
        with col2:
            if st.button("⚠️ Clear All Jobs", use_container_width=True):
                try:
                    result = api.clear_all_jobs()
                    st.success(f"{result.get('message', 'Cleared')}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to clear: {e}")

        st.markdown("---")
        try:
            jobs = api.list_jobs(limit=10)
            if jobs["jobs"]:
                for job in jobs["jobs"][:5]:
                    status_emoji = {
                        "pending": "⏳",
                        "processing": "🔄",
                        "completed": "✅",
                        "failed": "❌",
                    }.get(job["status"], "❓")

                    st.markdown(
                        f"{status_emoji} **{job['filename']}** "
                        f"({job['task']}) - {job['status'].capitalize()} "
                        f"• Pages: {job['processed_pages']}/{job['total_pages']}"
                    )

                    if job["status"] == "completed":
                        if st.button(f"View Results", key=f'view_{job["job_id"]}'):
                            results = api.get_job_results(job["job_id"])
                            st.session_state["view_results"] = results
                            st.rerun()
            else:
                st.info("No recent jobs")
        except Exception as e:
            st.warning(f"Could not load jobs: {e}")


def main() -> None:
    """Main application."""
    render_header()
    task, context, dpi, first_page, last_page = render_sidebar()

    # Check for multiple results in session state
    if "all_results" in st.session_state:
        st.header(f"📊 {len(st.session_state['all_results'])} Files Processed")

        for i, results in enumerate(st.session_state["all_results"]):
            with st.expander(f'{i + 1}. {results.get("filename", "Unknown")} ({results.get("processing_time_seconds", 0)}s)', expanded=True):
                render_results(results)

        if st.button("← Back to Upload"):
            del st.session_state["all_results"]
            st.rerun()
        return

    # Check for single result in session state
    if "view_results" in st.session_state:
        render_results(st.session_state["view_results"])
        if st.button("← Back to Upload"):
            del st.session_state["view_results"]
            st.rerun()
        return

    # Check backend health
    try:
        health = api.health_check()
        st.sidebar.success(f"✅ Backend Connected")
    except Exception as e:
        st.sidebar.error(f"❌ Backend Error: {e}")
        st.error(
            """
            **Cannot connect to backend service.**

            Make sure the FastAPI server is running:
            ```bash
            cd backend && python -m uvicorn main:app --reload --port 8001
            ```
            """
        )
        return

    # Show config
    with st.sidebar.expander("🔧 Backend Configuration"):
        try:
            config = api.get_config()
            st.json(config)
        except Exception:
            pass

    # File upload
    files_data, num_files = render_file_upload()

    # Process button
    if files_data and num_files > 0:
        st.markdown("---")

        col1, col2 = st.columns([1, 1])

        use_batch = st.checkbox(
            "Use batch processing (recommended for multiple files)",
            value=num_files > 1,  # Auto-enable for multiple files
            help="Process all files in parallel with global progress tracking",
        )

        if st.button(f"🚀 Process {num_files} File(s)", type="primary", use_container_width=True):
            if num_files > 1 and use_batch:
                # Use new batch processing endpoint
                st.markdown(f"### Processing {num_files} Files with Batch Mode")

                try:
                    # Submit batch job
                    with st.spinner("Converting files and creating batch job..."):
                        batch_job = api.process_batch(
                            files_data,
                            task,  # type: ignore
                            context=context,
                            dpi=dpi,
                        )
                        batch_job_id = batch_job["batch_job_id"]
                        total_pages = batch_job["total_pages"]

                    st.info(f"Created batch job: {batch_job_id} ({total_pages} total pages)")

                    # Poll for completion with live progress
                    with st.status("Processing files...", expanded=True) as status_container:
                        placeholder = st.empty()

                        while True:
                            try:
                                batch_status = api.get_batch_job_status(batch_job_id)
                            except httpx.HTTPStatusError as e:
                                # Handle 404 (job not found) gracefully
                                if e.response.status_code == 404:
                                    status_container.error(
                                        "❌ Batch job not found. "
                                        "The job may have been lost due to a server restart. "
                                        "Please refresh and re-submit your files."
                                    )
                                    results = None
                                    break
                                # Re-raise other HTTP errors
                                raise
                            except httpx.ConnectError as e:
                                # Handle connection errors
                                status_container.error(
                                    f"❌ Connection error: Unable to reach backend server. "
                                    f"Please check if the backend is running."
                                )
                                results = None
                                break

                            # Clear and update progress
                            placeholder.empty()
                            with placeholder.container():
                                render_batch_progress(batch_status)

                            if batch_status["status"] == "completed":
                                status_container.success("All files processed successfully!")
                                try:
                                    results = api.get_batch_job_results(batch_job_id)
                                except httpx.HTTPStatusError as e:
                                    if e.response.status_code == 404:
                                        status_container.warning(
                                            "⚠️ Results no longer available (job may have expired)"
                                        )
                                        results = batch_status  # Show what we have
                                break
                            elif batch_status["status"] == "failed":
                                status_container.error(
                                    f'Batch processing failed: {batch_status.get("error", "Unknown error")}'
                                )
                                results = None
                                break

                            time.sleep(0.5)

                    # Display results
                    if results:
                        st.session_state["batch_results"] = results
                        st.success(
                            f"Processed {results['total_files']} files with "
                            f"{results['processed_pages']}/{results['total_pages']} pages"
                        )
                        st.rerun()

                except Exception as e:
                    st.error(f"❌ Batch processing error: {e}")
                    import traceback
                    st.exception(e)

            else:
                # Use original sequential processing for single files or if batch is disabled
                all_results = []

                for i, (file_data, filename) in enumerate(files_data):
                    st.markdown(f"### Processing {i + 1}/{num_files}: {filename}")

                    try:
                        file_obj = io.BytesIO(file_data)

                        # Synchronous processing
                        with st.spinner(f"Processing {filename}..."):
                            results = api.process_file(
                                file_obj,
                                filename,
                                task,  # type: ignore
                                context=context,
                                dpi=dpi,
                                first_page=first_page,
                                last_page=last_page,
                            )

                        all_results.append(results)
                        st.success(
                            f"✅ {filename}: {results['total_pages']} pages in {results['processing_time_seconds']}s"
                        )

                    except Exception as e:
                        st.error(f"❌ {filename}: {e}")

                    st.markdown("---")

                # Show all results
                if len(all_results) == 1:
                    st.session_state["view_results"] = all_results[0]
                    st.rerun()
                elif all_results:
                    st.session_state["all_results"] = all_results
                    st.success(f"Processed {len(all_results)} files successfully!")

    # Show batch results if available
    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]

        st.header(f"📊 Batch Results: {results['total_files']} Files")

        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Files", results["total_files"])
        with col2:
            st.metric("Total Pages", results["total_pages"])
        with col3:
            if results.get("completed_at"):
                st.metric("Status", "Completed")

        st.markdown("---")

        # Calculate timing statistics
        all_page_times = []
        for file_result in results.get("files", []):
            for page in file_result["pages"]:
                if page.get("processing_time_seconds"):
                    all_page_times.append(page["processing_time_seconds"])

        if all_page_times:
            avg_time = sum(all_page_times) / len(all_page_times)
            min_time = min(all_page_times)
            max_time = max(all_page_times)

            st.subheader("⏱️ Timing Statistics")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Pages", len(all_page_times))
            with col2:
                st.metric("Avg Time/Page", f"{avg_time:.1f}s")
            with col3:
                st.metric("Fastest Page", f"{min_time:.1f}s")
            with col4:
                st.metric("Slowest Page", f"{max_time:.1f}s")
            st.markdown("---")

        # Show results per file
        for file_result in results.get("files", []):
            filename = file_result["filename"]
            pages = file_result["pages"]

            # Calculate file timing
            file_times = [p.get("processing_time_seconds", 0) for p in pages if p.get("processing_time_seconds")]
            file_total_time = sum(file_times) if file_times else 0

            with st.expander(f"📄 {filename} ({len(pages)} pages, {file_total_time:.1f}s total)", expanded=True):
                # Use tabs to avoid nested expanders
                tab1, tab2 = st.tabs(["📝 All Pages", "⏱️ Timing Breakdown"])

                with tab1:
                    for page in pages:
                        page_num = page.get("page_number", "?")
                        status = "✅" if page.get("success", False) else "❌"
                        # Safely get timing and content with defaults
                        time_str = f" ({page.get('processing_time_seconds', 0):.1f}s)" if page.get("processing_time_seconds") else ""
                        content = page.get("content", "")
                        error_msg = page.get("error", "Unknown error")

                        st.markdown(f"**{status} Page {page_num}{time_str}**")
                        if page.get("success", False):
                            with st.container():
                                st.markdown(content)
                                st.markdown("---")
                        else:
                            st.error(f"Error: {error_msg}")
                            st.markdown("---")

                with tab2:
                    for page in pages:
                        if page.get("processing_time_seconds"):
                            st.markdown(f"**Page {page.get('page_number', '?')}:** {page['processing_time_seconds']:.1f}s")

        if st.button("← Back to Upload"):
            del st.session_state["batch_results"]
            st.rerun()

        return

    # Show recent jobs at bottom
    render_jobs_list()


if __name__ == "__main__":
    main()
