from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List
import os

import numpy as np
from PIL import Image

from app.config import CONFIG
from app.pipelines.base import select_hw_accel, set_seed, ensure_dir
from app.pipelines.video_utils import save_frames_as_video
from app.pipelines.enhancer import VideoEnhancer


def _resolution_to_wh(resolution: str) -> Tuple[int, int]:
    # Default 16:9
    if resolution == "256p":
        return 456, 256  # keep width multiple of 8
    if resolution == "512p":
        return 912, 512
    if resolution == "1024p":
        return 1824, 1024
    return 912, 512


@dataclass
class TextToVideoConfig:
    text2img_model_id: str = os.getenv("TEXT2IMG_MODEL_ID", "stabilityai/sdxl-turbo")
    img2vid_model_id: str = os.getenv("IMG2VID_MODEL_ID", "stabilityai/stable-video-diffusion-img2vid-xt")


class TextToVideoGenerator:
    def __init__(self, cfg: Optional[TextToVideoConfig] = None):
        self.cfg = cfg or TextToVideoConfig()
        self._text2img = None
        self._img2vid = None
        self.device, self.dtype = select_hw_accel()
        self.enhancer = VideoEnhancer(enable_interpolation=CONFIG.enable_interpolation, enable_upscale=CONFIG.enable_enhance)

    def _lazy_load_text2img(self):
        if self._text2img is not None:
            return
        from diffusers import AutoPipelineForText2Image
        import torch
        self._text2img = AutoPipelineForText2Image.from_pretrained(
            self.cfg.text2img_model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            cache_dir=CONFIG.cache_dir,
            variant="fp16" if self.dtype == torch.float16 else None,
        )
        if CONFIG.enable_xformers:
            try:
                self._text2img.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        if CONFIG.enable_cpu_offload and self.device.type == "cuda":
            try:
                self._text2img.enable_model_cpu_offload()
            except Exception:
                self._text2img = self._text2img.to(self.device)
        else:
            self._text2img = self._text2img.to(self.device)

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

    def _generate_base_image(self, prompt: str, negative_prompt: Optional[str], width: int, height: int, seed: Optional[int]) -> Image.Image:
        set_seed(seed)
        self._lazy_load_text2img()
        result = self._text2img(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=4 if "turbo" in self.cfg.text2img_model_id.lower() else 20,
            guidance_scale=0.0 if "turbo" in self.cfg.text2img_model_id.lower() else 5.0,
            width=width,
            height=height,
        )
        image: Image.Image = result.images[0]
        return image

    def _img_to_video_frames(
        self,
        image: Image.Image,
        num_frames: int,
        fps: int,
        motion_bucket_id: int = 127,
        noise_aug_strength: float = 0.02,
        decode_chunk_size: int = 8,
    ) -> List[Image.Image]:
        self._lazy_load_img2vid()
        video = self._img2vid(
            image=image,
            num_frames=num_frames,
            fps=fps,
            motion_bucket_id=motion_bucket_id,
            noise_aug_strength=noise_aug_strength,
            decode_chunk_size=decode_chunk_size,
        )
        frames: List[Image.Image] = video.frames[0]
        return frames

    def generate_from_text(
        self,
        prompt: str,
        negative_prompt: Optional[str] = None,
        num_frames: int = 16,
        fps: int = 12,
        resolution: str = CONFIG.default_resolution,
        seed: Optional[int] = None,
        output_path: Optional[str] = None,
        guidance_scale: float = 5.0,
    ) -> str:
        width, height = _resolution_to_wh(resolution)
        base_image = self._generate_base_image(prompt, negative_prompt, width, height, seed)
        frames_pil = self._img_to_video_frames(base_image, num_frames=num_frames, fps=fps)
        frames_np = [np.array(f.convert("RGB")) for f in frames_pil]

        # Optional enhancement
        frames_np = self.enhancer.enhance(frames_np, target_resolution=(width, height), target_fps=fps)

        ensure_dir(CONFIG.work_dir)
        path = output_path or os.path.join(CONFIG.work_dir, f"t2v_{abs(hash(prompt)) % 10**8}.mp4")
        save_frames_as_video(frames_np, path, fps=fps)
        return path