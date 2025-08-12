from __future__ import annotations

import argparse

from app.pipelines.text_to_video import TextToVideoGenerator
from app.pipelines.image_to_video import ImageToVideoGenerator


def main():
    parser = argparse.ArgumentParser(description="AI Video Generator")
    parser.add_argument("--mode", choices=["text", "image"], default="text")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--input_image", type=str, default=None)
    parser.add_argument("--resolution", choices=["256p", "512p", "1024p"], default="512p")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--output", type=str, default=None)

    args = parser.parse_args()

    if args.mode == "text":
        if not args.prompt:
            raise SystemExit("--prompt required for text mode")
        gen = TextToVideoGenerator()
        path = gen.generate_from_text(
            prompt=args.prompt,
            num_frames=args.num_frames,
            fps=args.fps,
            resolution=args.resolution,
            output_path=args.output,
        )
        print(path)
    else:
        if not args.input_image:
            raise SystemExit("--input_image required for image mode")
        gen = ImageToVideoGenerator()
        path = gen.generate_from_image(
            image_path=args.input_image,
            num_frames=args.num_frames,
            fps=args.fps,
            resolution=args.resolution,
            output_path=args.output,
        )
        print(path)


if __name__ == "__main__":
    main()