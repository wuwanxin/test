"""Unmodified upstream inference; isolated process and environment per stage."""
import json
import os
import runpy
import sys
import time
from pathlib import Path
from _context import B, CONFIG
import torch

torch.set_num_threads(8)
cfg = CONFIG["animallift"]
source = Path(cfg["source"])
sys.path.insert(0, str(source))
os.chdir(source)
sys.argv = ["test.py", "--input_dir", str(B / "prepared"), "--output_dir", str(B / "outputs"),
            "--checkpoint", cfg["checkpoint"], "--batch_size", "1", "--seed", "42",
            "--vae_local_path", cfg["vae"], "--vae_local_files_only"]
started = time.monotonic()
torch.cuda.reset_peak_memory_stats()
runpy.run_path(str(source / "test.py"), run_name="__main__")
report = {"completed": True, "model": "AnimalLift", "source_commit": "5d364cfc06d65e18cfa18f94a5883641075d862f",
          "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "skeleton_conditioning": False,
          "elapsed_seconds": time.monotonic() - started,
          "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3}
(B / "reports/generation.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
