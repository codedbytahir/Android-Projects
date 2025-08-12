from __future__ import annotations

import gradio as gr
from fastapi import FastAPI

from app.api import router as api_router
from app.pipelines.text_to_video import TextToVideoGenerator
from app.pipelines.image_to_video import ImageToVideoGenerator


app = FastAPI(title="AI Video Generator")
app.include_router(api_router)

t2v = TextToVideoGenerator()
i2v = ImageToVideoGenerator()


def gradio_generate(prompt, image, mode, resolution, num_frames, fps):
    if mode == "text":
        if not prompt:
            return "", "Prompt required"
        try:
            path = t2v.generate_from_text(prompt=prompt, num_frames=num_frames, fps=fps, resolution=resolution)
            return path, None
        except Exception as e:
            return "", str(e)
    else:
        if image is None:
            return "", "Image required"
        try:
            # Gradio gives a PIL image, save temp
            import tempfile
            from PIL import Image
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                Image.fromarray(image).save(tmp.name)
                path = i2v.generate_from_image(tmp.name, num_frames=num_frames, fps=fps, resolution=resolution)
            return path, None
        except Exception as e:
            return "", str(e)


def mount_gradio(app: FastAPI):
    with gr.Blocks() as demo:
        gr.Markdown("# AI Video Generator")
        with gr.Row():
            prompt = gr.Textbox(label="Prompt", placeholder="a cat in a spacesuit floating")
            image = gr.Image(label="Input Image", type="numpy")
        with gr.Row():
            mode = gr.Radio(["text", "image"], value="text", label="Mode")
            resolution = gr.Dropdown(["256p", "512p", "1024p"], value="512p", label="Resolution")
        with gr.Row():
            num_frames = gr.Slider(8, 32, value=16, step=1, label="Frames")
            fps = gr.Slider(6, 24, value=12, step=1, label="FPS")
        generate_btn = gr.Button("Generate")
        output_video = gr.Video(label="Output Video")
        error_box = gr.Textbox(label="Error", interactive=False)

        def _on_click(prompt, image, mode, resolution, num_frames, fps):
            path, err = gradio_generate(prompt, image, mode, resolution, int(num_frames), int(fps))
            if err:
                return None, err
            return path, ""

        generate_btn.click(_on_click, inputs=[prompt, image, mode, resolution, num_frames, fps], outputs=[output_video, error_box])

    app = gr.mount_gradio_app(app, demo, path="/")
    return app


app = mount_gradio(app)