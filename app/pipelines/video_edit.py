from __future__ import annotations

from typing import Optional, List
import os

import cv2
import numpy as np
from PIL import Image

from app.config import CONFIG
from app.pipelines.base import select_hw_accel, ensure_dir
from app.pipelines.video_utils import save_frames_as_video


class VideoEditor:
    def __init__(self, image2image_model_id: str = "stabilityai/sdxl-turbo"):
        self.image2image_model_id = image2image_model_id
        self._i2i = None
        self.device, self.dtype = select_hw_accel()

    def _lazy_load_i2i(self):
        if self._i2i is not None:
            return
        from diffusers import AutoPipelineForImage2Image
        import torch
        self._i2i = AutoPipelineForImage2Image.from_pretrained(
            self.image2image_model_id,
            torch_dtype=self.dtype,
            use_safetensors=True,
            cache_dir=CONFIG.cache_dir,
            variant="fp16" if self.dtype == torch.float16 else None,
        )
        try:
            if CONFIG.enable_xformers:
                self._i2i.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        if CONFIG.enable_cpu_offload and self.device.type == "cuda":
            try:
                self._i2i.enable_model_cpu_offload()
            except Exception:
                self._i2i = self._i2i.to(self.device)
        else:
            self._i2i = self._i2i.to(self.device)

    def stylize_video(
        self,
        input_video_path: str,
        prompt: str,
        strength: float = 0.4,
        guidance_scale: float = 2.0,
        num_inference_steps: int = 6,
        output_path: Optional[str] = None,
        target_fps: Optional[int] = None,
        max_frames: Optional[int] = None,
    ) -> str:
        self._lazy_load_i2i()

        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_video_path}")
        fps = target_fps or cap.get(cv2.CAP_PROP_FPS) or 12
        frames: List[np.ndarray] = []
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                break
        cap.release()

        out_frames: List[np.ndarray] = []
        for arr in frames:
            pil = Image.fromarray(arr)
            result = self._i2i(
                prompt=prompt,
                image=pil,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
            )
            out_img: Image.Image = result.images[0]
            out_frames.append(np.array(out_img.convert("RGB")))

        ensure_dir(CONFIG.work_dir)
        out_path = output_path or os.path.join(CONFIG.work_dir, f"vedit_{os.path.basename(input_video_path).split('.')[0]}.mp4")
        save_frames_as_video(out_frames, out_path, fps=int(fps))
        return out_path