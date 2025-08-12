from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List
import os

import numpy as np
from PIL import Image

from app.config import CONFIG
from app.pipelines.base import select_hw_accel, ensure_dir
from app.pipelines.video_utils import save_frames_as_video
from app.pipelines.enhancer import VideoEnhancer


def _resolution_to_wh(resolution: str) -> Tuple[int, int]:
    if resolution == "256p":
        return 456, 256
    if resolution == "512p":
        return 912, 512
    if resolution == "1024p":
        return 1824, 1024
    return 912, 512


@dataclass
class ImageToVideoConfig:
    img2vid_model_id: str = os.getenv("IMG2VID_MODEL_ID", "stabilityai/stable-video-diffusion-img2vid-xt")


class ImageToVideoGenerator:
    def __init__(self, cfg: Optional[ImageToVideoConfig] = None):
        self.cfg = cfg or ImageToVideoConfig()
        self._img2vid = None
        self.device, self.dtype = select_hw_accel()
        self.enhancer = VideoEnhancer(enable_interpolation=CONFIG.enable_interpolation, enable_upscale=CONFIG.enable_enhance)

    def _lazy_load_img2vid(self):
        if self._img2vid is not None:
            return
        from diffusers import StableVideoDiffusionPipeline
        import torch
        self._img2vid = StableVideoDiffusionPipeline.from_pretrained(
            self.cfg.img2vid_model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            cache_dir=CONFIG.cache_dir,
            variant="fp16" if self.dtype == torch.float16 else None,
        )
        if CONFIG.enable_xformers:
            try:
                self._img2vid.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        if CONFIG.enable_cpu_offload and self.device.type == "cuda":
            try:
                self._img2vid.enable_model_cpu_offload()
            except Exception:
                self._img2vid = self._img2vid.to(self.device)
        else:
            self._img2vid = self._img2vid.to(self.device)

    def generate_from_image(
        self,
        image_path: str,
        num_frames: int = 16,
        fps: int = 12,
        resolution: str = CONFIG.default_resolution,
        output_path: Optional[str] = None,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
        decode_chunk_size: int = 8,
    ) -> str:
        self._lazy_load_img2vid()
        width, height = _resolution_to_wh(resolution)
        image = Image.open(image_path).convert("RGB").resize((width, height))
        out = self._img2vid(
            image=image,
            num_frames=num_frames,
            fps=fps,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            decode_chunk_size=decode_chunk_size,
        )
        frames_pil: List[Image.Image] = out.frames[0]
        frames_np = [np.array(f.convert("RGB")) for f in frames_pil]

        frames_np = self.enhancer.enhance(frames_np, target_resolution=(width, height), target_fps=fps)

        ensure_dir(CONFIG.work_dir)
        path = output_path or os.path.join(CONFIG.work_dir, f"i2v_{os.path.basename(image_path).split('.')[0]}.mp4")
        save_frames_as_video(frames_np, path, fps=fps)
        return path