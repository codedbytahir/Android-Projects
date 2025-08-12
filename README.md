# AI Video Generator (Open-Source Models)

High-performance video generation from text, image, or video using open-source models (SVD, AnimateDiff, Real-ESRGAN, RIFE). Backend: FastAPI; UI: Gradio; CLI included.

## Features
- Text-to-Video, Image-to-Video, and Video Editing (style/extend)
- 256p/512p/1024p outputs
- RIFE frame interpolation and Real-ESRGAN upscaling hooks
- Batch processing with Redis/RQ
- Docker + NVIDIA runtime support

## Quickstart
1. Install NVIDIA drivers + CUDA runtime.
2. Clone repo and install dependencies:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Install torch with CUDA wheels per your GPU, e.g. CUDA 11.8:
pip install --index-url https://download.pytorch.org/whl/cu118 torch torchvision torchaudio
```
3. Start API and UI:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
Open the Gradio UI printed in logs.

## CLI Example
```bash
python generate.py --prompt "sunset over mountains" --resolution 512p --output out/video.mp4
```

## API Example
```bash
curl -X POST "http://localhost:8000/generate_video" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "robot dancing in rain", "resolution": "1024p"}'
```

## Models
- Stability AI Stable Video Diffusion (img2vid-xt)
- AnimateDiff for image-to-video motion
- Real-ESRGAN for upscaling
- RIFE for interpolation

Models download at first run via Hugging Face. Set `HUGGINGFACE_HUB_TOKEN` if needed.

## Performance
- Target: 5s 512p < 120s on RTX 3060
- Use flags: FP16, xFormers, CPU offload

## Docker
```bash
docker build -t ai-video .
# NVIDIA runtime required
docker run --gpus all -p 8000:8000 -e HUGGINGFACE_HUB_TOKEN=$HUGGINGFACE_HUB_TOKEN ai-video
```

## Ethics & Safety
- Basic prompt moderation hook included
- Optional invisible watermarking (stegastamp placeholder)

## Repository Structure
```
app/
  main.py            # FastAPI app + Gradio UI
  api.py             # REST endpoints
  pipelines/
    base.py          # common utilities & base class
    text_to_video.py # text-to-video via CogVideo/SVD route
    image_to_video.py# image-to-video via SVD/AnimateDiff
    enhancer.py      # RIFE + Real-ESRGAN
    video_utils.py   # ffmpeg assembly, IO
  workers/
    queue.py         # Redis/RQ workers
  moderation/
    moderation.py    # content moderation hooks
  config.py          # global config

generate.py          # CLI entry
requirements.txt
Dockerfile
README.md
```

## Notes
- For xFormers: install a version compatible with your CUDA and torch.
- Some models require >8GB VRAM at 1024p; prefer 256/512p and upscale.
