from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, Optional

import torch

from app.config import CONFIG


DType = Literal["float16", "bfloat16", "float32"]


def get_torch_dtype(name: DType) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


@dataclass
class GenerationRequest:
    mode: Literal["text", "image", "video"]
    prompt: Optional[str] = None
    negative_prompt: Optional[str] = None
    num_frames: int = 16
    fps: int = 12
    guidance_scale: float = 5.0
    seed: Optional[int] = None
    resolution: Literal["256p", "512p", "1024p"] = CONFIG.default_resolution
    input_image_path: Optional[str] = None
    input_video_path: Optional[str] = None


def select_hw_accel() -> tuple[torch.device, torch.dtype]:
    device = torch.device(CONFIG.model_device if torch.cuda.is_available() else "cpu")
    dtype = get_torch_dtype(CONFIG.torch_dtype) if device.type == "cuda" else torch.float32
    return device, dtype


def set_seed(seed: Optional[int]):
    if seed is None:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)