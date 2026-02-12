#!/bin/bash
set -e

echo "========================================="
echo " PaddleOCR-VL - Document OCR Service"
echo "========================================="
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# Create necessary directories
mkdir -p uploads outputs temp

# Parse arguments
BACKEND_ONLY=false
FRONTEND_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --backend-only)
            BACKEND_ONLY=true
            shift
            ;;
        --frontend-only)
            FRONTEND_ONLY=true
            shift
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: ./run.sh [--backend-only|--frontend-only]"
            exit 1
            ;;
    esac
done

# Run services
if [ "$BACKEND_ONLY" = true ]; then
    echo ""
    echo "Starting FastAPI Backend only..."
    echo "API will be available at http://localhost:8001"
    echo "API Docs at http://localhost:8001/docs"
    echo ""
    exec uvicorn backend.main:app --host 0.0.0.0 --port 8001 --reload
elif [ "$FRONTEND_ONLY" = true ]; then
    echo ""
    echo "Starting Streamlit Frontend only..."
    echo "Make sure backend is running at http://localhost:8001"
    echo "Frontend will be available at http://localhost:8502"
    echo ""
    exec streamlit run frontend.py --server.port 8502
else
    # Run both (start backend in background, then frontend)
    echo ""
    echo "Starting FastAPI Backend..."
    uvicorn backend.main:app --host 0.0.0.0 --port 8001 &
    BACKEND_PID=$!
    echo "Backend PID: $BACKEND_PID"

    # Wait for backend to be ready
    echo "Waiting for backend to start..."
    until curl -s http://localhost:8001/health > /dev/null 2>&1; do
        sleep 1
    done
    echo "Backend is ready!"

    echo ""
    echo "Starting Streamlit Frontend..."
    echo ""
    echo "========================================="
    echo "  Services Ready!"
    echo "========================================="
    echo "  Backend API:  http://localhost:8001"
    echo "  API Docs:     http://localhost:8001/docs"
    echo "  Frontend:      http://localhost:8502"
    echo "========================================="
    echo ""
    echo "Press Ctrl+C to stop all services"
    echo ""

    # Start frontend in foreground
    trap "kill $BACKEND_PID 2>/dev/null" EXIT
    exec streamlit run frontend.py --server.port 8502
fi
