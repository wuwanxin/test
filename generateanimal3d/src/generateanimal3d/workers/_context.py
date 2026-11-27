import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

TASK = json.loads(Path(os.environ["GANIMAL_TASK"]).read_text(encoding="utf-8"))
B = Path(TASK["job_dir"])
CONFIG = TASK["config"]
BASE = Path(CONFIG["animallift"]["base"])
ANIMALS = [item["id"] for item in TASK["spec"]["subjects"]]
