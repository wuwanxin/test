"""Single-process internal workbench for the deployed model and video pipelines."""

import fcntl
import io
import json
import logging
import os
import queue
import re
import secrets
import shutil
import threading
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from generateanimal3d import adapters, model_build, workflow
from generateanimal3d.storage import read, write


WEB = Path(__file__).resolve().parent
PROJECT = WEB.parent
DATA = Path(os.environ.get("GANIMAL_WEB_DATA", PROJECT / "web-runs")).resolve()
CONFIG = Path(os.environ.get("GANIMAL_WEB_CONFIG", PROJECT / "configs/server.json"))
VIDEO_PYTHON = Path(os.environ.get("GANIMAL_VIDEO_PYTHON", PROJECT / "studies/pet-video-20261202/env/bin/python"))
VIDEO_MODEL = Path(os.environ.get("GANIMAL_VIDEO_MODEL", PROJECT / "studies/pet-video-20261202/models/wan5b"))
VENDOR = Path(os.environ.get("GANIMAL_WEB_VENDOR", PROJECT / "web-deps/three"))
COOKIE = "ganimal_session"
OWNER = re.compile(r"[0-9a-f]{48}")
JOB = re.compile(r"[0-9a-f]{32}")
MAX_IMAGE = 10 * 1024 * 1024
MAX_PENDING = 8
DEFAULT_PROMPT = "A realistic pet gently turns its head toward the camera, blinks and breathes naturally. Keep the same animal, exact markings and background. A fixed camera with subtle movement."
VIDEO_STAGES = ("preparation", "video", "encoding")
MODEL_STAGES = tuple(model_build.MODULES)
MEDIA = {
    "photo": ("photo.jpg", "image/jpeg"),
    "model": ("exports/pet/character.glb", "model/gltf-binary"),
    "bundle": ("character-assets.zip", "application/zip"),
    "video": ("generated.mp4", "video/mp4"),
    "prepared": ("prepared/pet.png", "image/png"),
    "groom": ("web-hair.bin", "application/octet-stream"),
}
log = logging.getLogger(__name__)


def photo_bytes(data):
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as source:
            if source.width * source.height > 24_000_000 or getattr(source, "n_frames", 1) != 1:
                raise ValueError("图片最多 2400 万像素，且需为单张静态照片。")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
            rgba.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            rgb = Image.new("RGB", rgba.size, "white")
            rgb.paste(rgba, mask=rgba.getchannel("A"))
            result = io.BytesIO()
            rgb.save(result, format="JPEG", quality=94)
            return result.getvalue()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("请上传有效的 JPG、PNG 或 WebP 照片。") from exc


def job_info(directory):
    return read(directory / "job.json")


def modify(directory, **change):
    job = job_info(directory)
    job.update(change, updated=workflow.now())
    write(directory / "job.json", job)


def work_path(directory, job):
    run = job.get("run")
    return directory / "workflow" / run if run else None


def motion_file(species):
    return DATA / "motions" / f"{species}-run.json"


def prepare_web_groom(package, glb, directory, blender):
    groom = directory / MEDIA["groom"][0]
    adapters.execute(
        [blender, "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", WEB / "encode_groom.py", "--", package, glb, groom],
        directory / "web-hair.log", timeout=180,
    )
    if not groom.is_file():
        raise RuntimeError("Missing Web groom output")


def run_model(directory, job):
    run = work_path(directory, job)
    if run is None:
        config = read(CONFIG)
        config["runs_dir"] = str(directory / "workflow")
        config["gpu"]["wait_seconds"] = 180
        subject = {"id": "pet", "photo": str(directory / "photo.jpg")}
        if job["breed"]:
            subject.update(species="dog", breed=job["breed"])
        write(directory / "config.json", config)
        write(directory / "spec.json", {"schema_version": 1, "subjects": [subject]})
        run = workflow.create(directory / "config.json", directory / "spec.json")
        modify(directory, run=run.name)
    result = workflow.run(run)
    if result["status"] != "completed":
        raise RuntimeError("Workflow did not finish")
    package = run / "exports/pet"
    modify(directory, web_groom="running")
    try:
        prepare_web_groom(package, package / "character.glb", directory, read(CONFIG)["blender"])
    except Exception:
        log.exception("Web groom conversion %s failed", directory.name)
        modify(directory, web_groom="failed")
    else:
        modify(directory, web_groom="completed")
    with zipfile.ZipFile(directory / "character-assets.tmp", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(package.iterdir()):
            if source.is_file():
                archive.write(source, source.name)
    (directory / "character-assets.tmp").replace(directory / "character-assets.zip")


def run_video(directory, job):
    if not VIDEO_PYTHON.is_file() or not (VIDEO_MODEL / "model_index.json").is_file():
        raise RuntimeError("Video model unavailable")
    config = read(CONFIG)
    config["gpu"].update(minimum_free_mib=32000, wait_seconds=180)
    with adapters.gpu_lease(config) as gpu:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "8",
               "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        adapters.execute([VIDEO_PYTHON, WEB / "video_worker.py", directory, VIDEO_MODEL],
                         directory / "video.log", timeout=1800, env=env)
    if not (directory / "generated.mp4").is_file():
        raise RuntimeError("Video worker did not produce an MP4")


def public_job(directory):
    job = job_info(directory)
    is_model = job["mode"] == "model"
    run = work_path(directory, job)
    state_path = (run / "state.json" if run else None) if is_model else directory / "video-state.json"
    state = read(state_path) if state_path and state_path.is_file() else {}
    stages = {name: {"status": entry.get("status"), "error_code": entry.get("error_code")}
              for name, entry in state.get("stages", {}).items()}
    if is_model and job.get("web_groom"):
        stages["web_groom"] = {"status": job["web_groom"], "error_code": None}
    if is_model and run and stages.get("refinement", {}).get("status") == "completed":
        report = run / "reports/refinement.json"
        if report.is_file() and any(entry.get("applied") is False for entry in read(report).get("subjects", [])):
            stages["refinement"]["status"] = "skipped"
    paths = {"photo": directory / "photo.jpg"}
    if run:
        paths["prepared"] = run / MEDIA["prepared"][0]
    if job["status"] == "completed":
        paths.update({"model": run / MEDIA["model"][0], "bundle": directory / MEDIA["bundle"][0],
                      "groom": directory / MEDIA["groom"][0]} if is_model
                     else {"video": directory / MEDIA["video"][0]})
    result = {name: job[name] for name in ("id", "mode", "status", "created", "updated", "breed")}
    code = next((entry["error_code"] for entry in stages.values() if entry["error_code"]), None)
    if job["status"] == "failed":
        result["message"] = ("无法识别清晰的猫或狗，请换一张全身可见的照片。"
                             if code and next(iter(stages), None) == "recognition" and stages["recognition"]["status"] == "failed"
                             else job.get("message", "生成失败，可以重新提交。"))
    result["stages"] = stages
    result["progress"] = state.get("progress")
    result["files"] = {name: f"/api/jobs/{job['id']}/files/{name}" for name, path in paths.items() if path.is_file()}
    if is_model and job["status"] == "completed":
        recognition = read(run / "reports/recognition.json")
        species = next((entry.get("species") for entry in recognition["subjects"] if entry["id"] == "pet"), None)
        if species in ("cat", "dog") and motion_file(species).is_file():
            result["run_motion"] = f"/motions/{species}/run"
    return result


class Worker:
    def __init__(self):
        self.pending = queue.Queue()
        self.guard = threading.Lock()

    def boot(self):
        for path in sorted(DATA.glob("jobs/*/*/job.json"), key=lambda item: item.stat().st_mtime):
            if job_info(path.parent)["status"] in ("queued", "running"):
                self.pending.put(path.parent)
        threading.Thread(target=self.process, name="workbench-worker", daemon=True).start()

    def process(self):
        while True:
            directory = self.pending.get()
            try:
                job = job_info(directory)
                modify(directory, status="running")
                (run_model if job["mode"] == "model" else run_video)(directory, job)
                modify(directory, status="completed")
            except Exception as exc:
                log.exception("Generation job %s failed", directory.name)
                message = ("GPU 暂时没有足够显存，请稍后再试。" if isinstance(exc, adapters.BusyError)
                           else "生成失败，请尝试更换照片或稍后重试。")
                modify(directory, status="failed", message=message)
            finally:
                self.pending.task_done()


worker = Worker()


@asynccontextmanager
async def lifespan(_app):
    DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (DATA / ".worker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        worker.boot()
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/assets", StaticFiles(directory=WEB / "static"), name="assets")
app.mount("/vendor", StaticFiles(directory=VENDOR, check_dir=False), name="vendor")


@app.middleware("http")
async def limit_upload(request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "请从当前工作台页面提交任务。"}, 403)
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or int(size) > MAX_IMAGE + 65536:
            return JSONResponse({"detail": "照片大小不能超过 10 MB。"}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path.startswith("/api/jobs"):
        response.headers["Cache-Control"] = "private, no-store"
    return response


def owner_dir(request):
    owner = request.cookies.get(COOKIE, "")
    if not OWNER.fullmatch(owner):
        raise HTTPException(401, "请重新打开工作台。")
    return DATA / "jobs" / owner


def find_job(request, identifier):
    folder = owner_dir(request) / identifier
    if not JOB.fullmatch(identifier) or not (folder / "job.json").is_file():
        raise HTTPException(404, "任务不存在。")
    return folder


@app.get("/")
def index(request: Request):
    response = FileResponse(WEB / "static/index.html", headers={"Cache-Control": "no-store"})
    if not OWNER.fullmatch(request.cookies.get(COOKIE, "")):
        response.set_cookie(COOKIE, secrets.token_hex(24), httponly=True, samesite="lax",
                            secure=request.url.scheme == "https", max_age=30 * 86400)
    return response


@app.get("/health")
def health():
    return {"status": "ok", "video_ready": VIDEO_PYTHON.is_file() and (VIDEO_MODEL / "model_index.json").is_file(),
            "model_ready": CONFIG.is_file(), "viewer_ready": (VENDOR / "build/three.module.min.js").is_file()}


@app.get("/api/jobs")
def jobs(request: Request):
    paths = sorted(owner_dir(request).glob("*/job.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    return [public_job(path.parent) for path in paths[:30]]


@app.post("/api/jobs", status_code=202)
def submit(request: Request, mode: str = Form(), photo: UploadFile = File(),
           breed: str = Form(""), prompt: str = Form("")):
    parent = owner_dir(request)
    if mode not in ("model", "video") or breed not in ("", "corgi") or len(prompt) > 600:
        raise HTTPException(422, "生成类型或参数无效。")
    data = photo.file.read(MAX_IMAGE + 1)
    if len(data) > MAX_IMAGE:
        raise HTTPException(413, "照片大小不能超过 10 MB。")
    try:
        normalized = photo_bytes(data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with worker.guard:
        if worker.pending.qsize() >= MAX_PENDING:
            raise HTTPException(429, "任务队列已满，请稍后提交。")
        identifier = uuid.uuid4().hex
        directory = parent / identifier
        directory.mkdir(mode=0o700, parents=True)
        try:
            (directory / "photo.jpg").write_bytes(normalized)
            now = workflow.now()
            write(directory / "job.json", {"id": identifier, "mode": mode, "status": "queued", "created": now,
                                            "updated": now, "breed": breed if mode == "model" else "",
                                            "prompt": prompt.strip() or DEFAULT_PROMPT})
        except Exception:
            shutil.rmtree(directory)
            raise
        worker.pending.put(directory)
    return public_job(directory)


@app.get("/api/jobs/{identifier}")
def get_job(request: Request, identifier: str):
    return public_job(find_job(request, identifier))


@app.get("/api/jobs/{identifier}/files/{kind}")
def job_file(request: Request, identifier: str, kind: str):
    directory = find_job(request, identifier)
    job = public_job(directory)
    if kind not in job["files"]:
        raise HTTPException(404, "结果尚不可用。")
    name, mime = MEDIA[kind]
    base = work_path(directory, job_info(directory)) if kind in ("model", "prepared") else directory
    return FileResponse(base / name, media_type=mime, filename=Path(name).name if kind == "bundle" else None)


@app.get("/samples/{animal}/{kind}")
def sample_file(animal: str, kind: str):
    names = {"model-photo": ("model-photo.jpg", "image/jpeg"), "model-poster": ("model-poster.jpg", "image/jpeg"),
             "video-photo": ("video-photo.jpg", "image/jpeg"), "video-poster": ("video-poster.jpg", "image/jpeg"),
             "model": ("character.glb", "model/gltf-binary"), "video": ("generated.mp4", "video/mp4"),
             "groom": MEDIA["groom"]}
    if animal not in ("corgi", "longhair") or kind not in names:
        raise HTTPException(404)
    name, mime = names[kind]
    path = DATA / "samples" / animal / name
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type=mime)


@app.get("/motions/{species}/run")
def preset_run(species: str):
    if species not in ("cat", "dog") or not motion_file(species).is_file():
        raise HTTPException(404)
    return FileResponse(motion_file(species), media_type="application/json")
