from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, Literal

from app.moderation.moderation import check_prompt_safe
from app.pipelines.text_to_video import TextToVideoGenerator
from app.pipelines.image_to_video import ImageToVideoGenerator
from app.pipelines.video_edit import VideoEditor


router = APIRouter()

_text_gen = TextToVideoGenerator()
_image_gen = ImageToVideoGenerator()
_video_editor = VideoEditor()


class GenerateRequest(BaseModel):
    mode: Literal["text", "image"] = "text"
    prompt: Optional[str] = None
    input_image_path: Optional[str] = None
    resolution: Literal["256p", "512p", "1024p"] = "512p"
    num_frames: int = 16
    fps: int = 12
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None


class GenerateResponse(BaseModel):
    ok: bool
    output_path: Optional[str] = None
    error: Optional[str] = None


@router.get("/health")
async def health():
    return {"ok": True}


@router.post("/generate_video", response_model=GenerateResponse)
async def generate_video(req: GenerateRequest):
    if req.mode == "text":
        if not req.prompt:
            raise HTTPException(status_code=400, detail="prompt is required for text mode")
        safe, reason = check_prompt_safe(req.prompt)
        if not safe:
            return GenerateResponse(ok=False, error=reason)
        try:
            path = _text_gen.generate_from_text(
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                num_frames=req.num_frames,
                fps=req.fps,
                resolution=req.resolution,
                seed=req.seed,
            )
            return GenerateResponse(ok=True, output_path=path)
        except Exception as e:
            return GenerateResponse(ok=False, error=str(e))

    if req.mode == "image":
        if not req.input_image_path:
            raise HTTPException(status_code=400, detail="input_image_path is required for image mode")
        try:
            path = _image_gen.generate_from_image(
                image_path=req.input_image_path,
                num_frames=req.num_frames,
                fps=req.fps,
                resolution=req.resolution,
            )
            return GenerateResponse(ok=True, output_path=path)
        except Exception as e:
            return GenerateResponse(ok=False, error=str(e))

    raise HTTPException(status_code=400, detail="unsupported mode")


class EditRequest(BaseModel):
    input_video_path: str
    prompt: str
    strength: float = 0.4
    guidance_scale: float = 2.0
    steps: int = 6
    target_fps: Optional[int] = None
    max_frames: Optional[int] = None


@router.post("/edit_video", response_model=GenerateResponse)
async def edit_video(req: EditRequest):
    safe, reason = check_prompt_safe(req.prompt)
    if not safe:
        return GenerateResponse(ok=False, error=reason)
    try:
        path = _video_editor.stylize_video(
            input_video_path=req.input_video_path,
            prompt=req.prompt,
            strength=req.strength,
            guidance_scale=req.guidance_scale,
            num_inference_steps=req.steps,
            target_fps=req.target_fps,
            max_frames=req.max_frames,
        )
        return GenerateResponse(ok=True, output_path=path)
    except Exception as e:
        return GenerateResponse(ok=False, error=str(e))