"""Create a local CLI wrapper without changing any existing model environment."""
from pathlib import Path
import os
import sys

root = Path(__file__).resolve().parents[1]
if os.name == "nt":
    raise SystemExit("Run this installer on the Linux server")
target = root / "bin/generateanimal3d"
target.parent.mkdir(exist_ok=True)
target.write_text("#!/bin/sh\nexec " + str(Path(sys.executable).resolve()) + " " + str(root / "tools/launch.py") + ' "$@"\n')
target.chmod(0o755)
print(target)
