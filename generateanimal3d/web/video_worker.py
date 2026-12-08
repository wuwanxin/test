"""Run the locally deployed Wan 2.2 image-to-video checkpoint for one job."""

import json
import math
import subprocess
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video
from PIL import Image


def run(directory, model):
    job = json.loads((directory / "job.json").read_text(encoding="utf-8"))
    stages = {}

    def update(stage, status, progress=None):
        stages[stage] = {"status": status}
        temporary = directory / "video-state.tmp"
        temporary.write_text(json.dumps({"stages": stages, "progress": progress}), encoding="utf-8")
        temporary.replace(directory / "video-state.json")

    update("preparation", "running")
    image = Image.open(directory / "photo.jpg").convert("RGB")
    ratio = min(2, max(.5, image.width / image.height))
    width = max(256, round(math.sqrt(512 * 384 * ratio) / 32) * 32)
    height = max(256, round(math.sqrt(512 * 384 / ratio) / 32) * 32)
    image.thumbnail((width, height), Image.Resampling.LANCZOS)
    centered = Image.new("RGB", (width, height), "white")
    centered.paste(image, ((width - image.width) // 2, (height - image.height) // 2))
    update("preparation", "completed")
    update("video", "running")
    vae = AutoencoderKLWan.from_pretrained(str(model), subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = WanImageToVideoPipeline.from_pretrained(str(model), vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    pipe.vae.enable_tiling()
    pipe.enable_model_cpu_offload()
    steps = 24

    def on_step(_pipe, index, _timestep, tensors):
        update("video", "running", {"step": index + 1, "total": steps})
        return tensors

    frames = pipe(image=centered, prompt=job["prompt"],
                  negative_prompt="deformed animal, extra limbs, morphing face, duplicate animal, text, watermark",
                  height=height, width=width, num_frames=73, num_inference_steps=steps, guidance_scale=5.0,
                  generator=torch.Generator(device="cuda").manual_seed(42),
                  output_type="pil", callback_on_step_end=on_step).frames[0]
    update("video", "completed")
    update("encoding", "running")
    temporary = directory / "video-raw.mp4"
    export_to_video(frames, str(temporary), fps=24, macro_block_size=1)
    destination = directory / "video-ready.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(temporary),
                    "-c", "copy", "-movflags", "+faststart", str(destination)], check=True)
    destination.replace(directory / "generated.mp4")
    temporary.unlink()
    update("encoding", "completed")


if __name__ == "__main__":
    run(*(Path(arg) for arg in sys.argv[1:]))
