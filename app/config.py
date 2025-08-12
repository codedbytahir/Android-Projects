import os
from pydantic import BaseModel


class AppConfig(BaseModel):
    model_device: str = os.getenv("MODEL_DEVICE", "cuda")
    torch_dtype: str = os.getenv("TORCH_DTYPE", "float16")
    enable_xformers: bool = os.getenv("ENABLE_XFORMERS", "1") == "1"
    enable_cpu_offload: bool = os.getenv("ENABLE_CPU_OFFLOAD", "1") == "1"
    default_resolution: str = os.getenv("DEFAULT_RESOLUTION", "512p")
    hf_token: str | None = os.getenv("HUGGINGFACE_HUB_TOKEN")
    cache_dir: str = os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    work_dir: str = os.getenv("WORK_DIR", "/workspace/out")
    enable_enhance: bool = os.getenv("ENABLE_ENHANCE", "1") == "1"
    enable_interpolation: bool = os.getenv("ENABLE_INTERP", "1") == "1"


CONFIG = AppConfig()