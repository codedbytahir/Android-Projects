from __future__ import annotations

import os
import subprocess
from typing import List

import imageio
import numpy as np

from app.pipelines.base import ensure_dir


def save_frames_as_video(frames: List[np.ndarray], output_path: str, fps: int = 12, crf: int = 18):
    ensure_dir(os.path.dirname(output_path) or ".")
    tmp_dir = os.path.join(os.path.dirname(output_path) or ".", "_tmp_frames")
    ensure_dir(tmp_dir)

    # Save numbered PNG frames
    for idx, frame in enumerate(frames):
        imageio.imwrite(os.path.join(tmp_dir, f"frame_{idx:05d}.png"), frame)

    # Assemble with ffmpeg for broad compatibility
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-i", os.path.join(tmp_dir, "frame_%05d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
        output_path,
    ]
    subprocess.run(cmd, check=True)

    # Cleanup tmp frames
    for f in os.listdir(tmp_dir):
        os.remove(os.path.join(tmp_dir, f))
    os.rmdir(tmp_dir)