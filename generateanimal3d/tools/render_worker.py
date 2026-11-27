"""Windows Godot worker. Pull one request, run a fixed renderer, upload evidence.

Requires Pillow (for preview GIFs), SSH key/config, and official Godot >=4.7.
The server must be trusted: the package contains native TressFX libraries.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generateanimal3d.adapters import execute, ProcessFailure
from generateanimal3d.storage import digest, inside, inventory, read, write


def extract(archive, destination):
    with zipfile.ZipFile(archive) as bundle:
        if sum(i.file_size for i in bundle.infolist()) > 3 * 1024 ** 3:
            raise ValueError("Oversize renderer package")
        for item in bundle.infolist():
            inside(destination, item.filename)
            if (item.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symlinks are not accepted")
        bundle.extractall(destination)


def capture(project, out, engine, request):
    from PIL import Image
    for attempt in range(2):
        try:
            execute([engine, "--headless", "--path", project, "--editor", "--import"],
                    out / ("import.log" if attempt == 0 else "import-retry.log"), 180)
            break
        except ProcessFailure as exc:
            # Windows native shader importer occasionally exits with access violation.
            # Retry only this process crash once; keep both logs and never mask a scene error.
            if attempt or "3221225477" not in str(exc):
                raise
    execute([engine, "--path", project, "--rendering-method", "forward_plus", "--rendering-driver", "vulkan",
        "--resolution", "1280x720", "--position", "-30000,-30000", "--audio-driver", "Dummy", "--disable-vsync",
        "--fixed-fps", "30", "--", "--capture=" + str(out / "captures")], out / "render.log", 300)
    text = (out / "render.log").read_text(encoding="utf-8", errors="replace")
    if any(word in text for word in ("ERROR:", "SCRIPT ERROR", "not found in skeleton", "fallback to bone")):
        raise RuntimeError("Godot reported an error or missing bone; see render.log")
    data = read(out / "captures/validation.json")
    assert data["passed"]
    motion = {}
    previews = out / "preview"
    previews.mkdir(exist_ok=True)
    for clip, expected in zip(request["clips"], request["frames"]):
        paths = sorted((out / "captures").glob(clip + "_*.png"))
        assert len(paths) == expected and len({digest(p) for p in paths}) > 10
        snapshots = [s for s in data["snapshots"] if s["clip"] == clip]
        changed = []
        for i in range(len(data["subjects"])):
            first = snapshots[0]["poses"][i]
            changed.append(sum(any(s["poses"][i][j]["pose"] != bone["pose"] for s in snapshots[1:]) for j, bone in enumerate(first)))
        assert min(changed) > 0
        motion[clip] = {"frames": len(paths), "changed_bones": changed}
        frames = []
        for path in paths:
            with Image.open(path) as im:
                frames.append(im.convert("RGB").resize((960, 540), Image.Resampling.LANCZOS).quantize(colors=128, dither=Image.Dither.NONE))
        durations = [60 if i % 3 == 0 else 70 for i in range(len(frames))]
        frames[0].save(previews / (clip.lower() + ".gif"), save_all=True, append_images=frames[1:], duration=durations, loop=0, disposal=2)
    write(out / "worker-report.json", {"passed": True, "subjects": data["subjects"], "hair_nodes": data["hair_nodes"],
        "gpu": data["gpu"], "motion": motion, "manual_motion": False, "performance_benchmark": False,
        "wind_collision_tested": False})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True, help="Trusted host in SSH config")
    p.add_argument("--job", required=True, help="Absolute server task directory")
    p.add_argument("--godot", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--pillow-dir", help="Optional existing Pillow import directory")
    args = p.parse_args()
    if args.pillow_dir:
        sys.path.insert(0, args.pillow_dir)
    if not re.fullmatch(r"[a-zA-Z0-9_.@-]+", args.host) or not re.fullmatch(r"/[a-zA-Z0-9_./-]+", args.job) or ".." in args.job.split("/"):
        raise ValueError("Unsafe host/job identifier")
    base = Path(args.work_dir).resolve()
    base.mkdir(parents=True, exist_ok=True)
    # scp uses the user's existing SSH credentials; no password is stored here.
    def pull(name, dest):
        subprocess.run(["scp", "-q", "-o", "BatchMode=yes", f"{args.host}:{args.job}/{name}", str(dest)], check=True)
    request_file = base / "render_request.json"
    pull("render_request.json", request_file)
    request = read(request_file)
    if request.get("kind") != "godot_tressfx_v1" or request.get("schema_version") != 1:
        raise ValueError("Unsupported renderer request")
    if not re.fullmatch(r"[a-f0-9]{32}", request.get("request_id", "")):
        raise ValueError("Invalid request identifier")
    job = base / request["request_id"]
    job.mkdir(exist_ok=True)
    package = job / "package.zip"
    pull("render_package.zip", package)
    if digest(package) != request["package_sha256"]:
        raise ValueError("Render package hash mismatch")
    project = job / "project"
    if project.exists():
        shutil.rmtree(project)
    project.mkdir()
    extract(package, project)
    out = job / "result"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    capture(project, out, args.godot, request)
    files = inventory(out, [path for path in out.rglob("*") if path.is_file()])
    write(out / "result.json", {"schema_version": 1, "request_id": request["request_id"],
        "package_sha256": request["package_sha256"], "passed": True, "artifacts": files})
    # An incomplete upload never exposes result.json; the server waits for the commit marker.
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, f"mkdir -p {args.job}/render_submission"], check=True)
    for entry in out.iterdir():
        if entry.name != "result.json":
            subprocess.run(["scp", "-q", "-r", "-o", "BatchMode=yes", str(entry), f"{args.host}:{args.job}/render_submission/"], check=True)
    subprocess.run(["scp", "-q", "-o", "BatchMode=yes", str(out / "result.json"), f"{args.host}:{args.job}/render_submission/result.tmp"], check=True)
    subprocess.run(["ssh", "-o", "BatchMode=yes", args.host, f"mv {args.job}/render_submission/result.tmp {args.job}/render_submission/result.json"], check=True)
    print(json.dumps({"uploaded": True, "request_id": request["request_id"], "local_result": str(out)}))


if __name__ == "__main__":
    main()
