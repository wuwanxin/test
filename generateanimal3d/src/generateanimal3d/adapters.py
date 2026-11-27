"""Only fixed worker entrypoints can be executed. Models do not produce commands."""
import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from .storage import lock, BusyError


class ProcessFailure(RuntimeError):
    pass


def execute(argv, log, timeout, env=None, cwd=None):
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    options = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen([str(a) for a in argv], stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, cwd=cwd, **options)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
            else:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.wait()
            raise
    if code:
        raise ProcessFailure(f"Worker exit {code}; see {log}")


@contextmanager
def gpu_lease(config):
    config = config["gpu"]
    deadline = time.monotonic() + config.get("wait_seconds", 0)
    while True:
        for index in config["allowed"]:
            try:
                with lock(Path(config["lock_dir"]) / f"gpu-{index}.lock"):
                    free = int(subprocess.check_output(["nvidia-smi", f"--id={index}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                    if free < config.get("minimum_free_mib", 20000):
                        continue
                    yield str(index)
                    return
            except BusyError:
                continue
        if time.monotonic() >= deadline:
            raise BusyError("No eligible GPU has enough free memory; no other process was stopped")
        time.sleep(min(2, max(0, deadline - time.monotonic())))


def worker(task_path, config, name, gpu=False, blender=False):
    script = Path(__file__).parent / "workers" / (name + ".py")
    if not script.is_file():
        raise ValueError(f"Unknown fixed worker: {name}")
    from .storage import read
    task = read(task_path)
    env = os.environ.copy()
    env.update(GANIMAL_TASK=str(task_path), OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_XET="1",
               HF_HOME=config["animallift"]["hf_home"], PYTHONUNBUFFERED="1")
    key = "tokenrig" if name == "run_template_tokenrig" else "animallift"
    argv = [config[key]["python"], script]
    if blender:
        argv = [config["blender"], "--background", "--python-exit-code", "1", "--python", script]
    log = Path(task["job_dir"]) / "logs" / (name + ".log")
    def run():
        from .routing import RoutingError
        failure = Path(task["job_dir"]) / "reports" / (name + "-failure.json")
        failure.unlink(missing_ok=True)
        try:
            execute(argv, log, config.get("stage_timeout_seconds", 900), env=env)
        except ProcessFailure:
            if failure.is_file():
                value = read(failure)
                raise RoutingError(value["code"], value["message"], **value.get("details", {}))
            raise
    if gpu:
        with gpu_lease(config) as index:
            env["CUDA_VISIBLE_DEVICES"] = index
            run()
    else:
        run()
