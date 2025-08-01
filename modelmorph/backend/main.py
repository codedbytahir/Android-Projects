import os
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import logging

from converter import (
    simulate_task_creation,
    download_from_hf,
    save_upload_file,
    cleanup_temp_files,
    TEMP_DIR
)

# --- App Configuration ---
app = FastAPI(
    title="ModelMorph API",
    description="API for converting AI models to the .task format for Google AI Edge.",
    version="0.1.0",
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- CORS Middleware ---
# Allow requests from the frontend (adjust origin as needed for production)
origins = [
    "http://localhost",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "null", # Allow requests from file:// protocol (local HTML file)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Helper Functions ---
def run_cleanup(background_tasks: BackgroundTasks):
    """Adds the cleanup task to be run in the background."""
    background_tasks.add_task(cleanup_temp_files)

# --- API Endpoints ---

@app.on_event("startup")
async def on_startup():
    """Create the temporary directory on application startup."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Temporary file directory is {TEMP_DIR}")

@app.post("/convert/upload")
async def convert_from_upload(
    background_tasks: BackgroundTasks,
    model_file: UploadFile = File(...),
    model_type: str = Form("PyTorch"),
    quantization: str = Form("None"),
    target_device: str = Form("CPU"),
):
    """
    Accepts a model file via upload, 'converts' it, and returns a .task file.
    """
    if not model_file:
        raise HTTPException(status_code=400, detail="No file uploaded.")

    logger.info(f"Received upload: {model_file.filename}, Type: {model_type}, Quant: {quantization}")

    try:
        # Save the uploaded file to a temporary location
        source_path = save_upload_file(model_file)

        # Simulate the conversion process
        task_path = simulate_task_creation(source_path, model_type, quantization, target_device)

        # Schedule cleanup of temp files
        run_cleanup(background_tasks)

        # Return the generated .task file
        return FileResponse(
            path=task_path,
            filename=task_path.name,
            media_type="application/octet-stream"
        )
    except Exception as e:
        logger.error(f"Error during file upload conversion: {e}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


@app.post("/convert/hf")
async def convert_from_huggingface(
    background_tasks: BackgroundTasks,
    repo_id: str = Form(...),
    filename: str = Form(None), # Optional: specify a particular file in the repo
    model_type: str = Form("PyTorch"),
    quantization: str = Form("None"),
    target_device: str = Form("CPU"),
):
    """
    Accepts a Hugging Face repo ID, downloads the model, 'converts' it, and returns a .task file.
    """
    if not repo_id:
        raise HTTPException(status_code=400, detail="Hugging Face repository ID is required.")

    logger.info(f"Received HF request: {repo_id}, File: {filename}, Type: {model_type}, Quant: {quantization}")

    try:
        # Download the model from Hugging Face
        source_path = download_from_hf(repo_id, filename)

        # Simulate the conversion process
        task_path = simulate_task_creation(source_path, model_type, quantization, target_device)

        # Schedule cleanup of temp files
        run_cleanup(background_tasks)

        # Return the generated .task file
        return FileResponse(
            path=task_path,
            filename=task_path.name,
            media_type="application/octet-stream"
        )
    except FileNotFoundError as e:
        logger.error(f"File not found for HF repo {repo_id}: {e}")
        raise HTTPException(status_code=404, detail=str(e))
    except (IOError, Exception) as e:
        logger.error(f"Error during Hugging Face conversion: {e}")
        raise HTTPException(status_code=500, detail=f"An error occurred: {e}")

# To run the app locally:
# uvicorn main:app --reload --app-dir modelmorph/backend
# The frontend should be opened as a file in the browser or served via a simple HTTP server.
