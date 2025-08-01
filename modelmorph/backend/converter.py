import os
import time
import uuid
from pathlib import Path
from huggingface_hub import hf_hub_download
from huggingface_hub.utils import HfHubHTTPError
from tqdm import tqdm

# --- Configuration ---
TEMP_DIR = Path("/tmp/modelmorph")
LIFETIME_MINUTES = 30

# --- Core Functions ---

def simulate_task_creation(model_path: Path, model_type: str, quantization: str, target_device: str) -> Path:
    """
    Simulates the conversion of a model file to a .task file.
    In a real implementation, this would involve:
    1. Loading the model (PyTorch, TF, etc.).
    2. Converting it to a TFLite model (`.tflite`).
    3. Using FlatBuffers to package the TFLite model and metadata into a `.task` archive.
    """
    print(f"Starting simulated conversion for {model_path.name}...")

    # Simulate work being done
    for i in tqdm(range(5), desc="Simulating conversion..."):
        time.sleep(0.5)

    # Create a unique name for the output file
    task_filename = f"{model_path.stem}_{uuid.uuid4().hex[:8]}.task"
    task_path = model_path.parent / task_filename

    # Create dummy .task file with metadata
    metadata = f"""
    // Mock Task File Metadata
    // Original Model: {model_path.name}
    // Model Type: {model_type}
    // Quantization: {quantization}
    // Target Device: {target_device}
    // Conversion Timestamp: {time.ctime()}
    """
    task_path.write_text(f"This is a simulated .task file.\n{metadata}")

    print(f"Simulated conversion complete. Output: {task_path}")
    return task_path

def download_from_hf(repo_id: str, filename: str = None) -> Path:
    """
    Downloads a model file from the Hugging Face Hub.
    """
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{filename or 'model'}' from Hugging Face repo: {repo_id}")

    try:
        # hf_hub_download will show its own progress bar
        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            cache_dir=TEMP_DIR / "hf_cache",
            local_dir=TEMP_DIR,
            local_dir_use_symlinks=False, # Avoid symlinks to keep files in temp dir
        )
        # The file is downloaded to a versioned folder, move it to the root of TEMP_DIR
        # For simplicity, we'll just work with the path returned, but a real app might move it
        return Path(downloaded_path)
    except HfHubHTTPError as e:
        print(f"Error downloading from Hugging Face: {e}")
        # More specific error messages can be returned to the user
        if "404" in str(e):
            raise FileNotFoundError(f"Model or file not found on Hugging Face Hub: {repo_id}/{filename}") from e
        raise IOError(f"Failed to download from Hugging Face: {e}") from e


def save_upload_file(upload_file) -> Path:
    """Saves an uploaded file to the temporary directory."""
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    # Use a unique name to prevent collisions
    filename = f"{uuid.uuid4().hex}_{upload_file.filename}"
    file_path = TEMP_DIR / filename

    with open(file_path, "wb") as buffer:
        buffer.write(upload_file.file.read())

    print(f"File '{upload_file.filename}' saved to '{file_path}'")
    return file_path

def cleanup_temp_files():
    """
    Removes files in the temporary directory that are older than LIFETIME_MINUTES.
    """
    if not TEMP_DIR.exists():
        return

    print(f"Running cleanup in {TEMP_DIR}...")
    now = time.time()
    cutoff = now - (LIFETIME_MINUTES * 60)

    for file_path in TEMP_DIR.glob("**/*"):
        if file_path.is_file():
            try:
                if file_path.stat().st_mtime < cutoff:
                    os.remove(file_path)
                    print(f"Removed old temp file: {file_path}")
            except OSError as e:
                print(f"Error removing file {file_path}: {e}")
    print("Cleanup complete.")
