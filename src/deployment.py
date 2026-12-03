"""Start and stop the FastAPI inference service (src/serve.py) as a local uvicorn process."""
import atexit
import os
import socket
import subprocess
import sys
import time

import requests

from config import ARTIFACTS, MODEL_NAME, SERVING_ALIAS, SRC, TRACKING_URI


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stop_api(proc):
    """Terminate the server process if it is still running."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def start_api(expected_version, port=None, timeout_s=60):
    """Launch uvicorn serving models:/MODEL_NAME@SERVING_ALIAS and wait until /health reports the
    expected registry version. Returns (process, base_url).

    The process is also stopped at interpreter exit, so a crash never leaves an orphan server.
    """
    port = port or _free_port()
    url = f"http://127.0.0.1:{port}"
    env = {**os.environ, "MLFLOW_TRACKING_URI": TRACKING_URI, "MODEL_NAME": MODEL_NAME, "MODEL_ALIAS": SERVING_ALIAS}
    log_path = ARTIFACTS / "server.log"
    with log_path.open("w") as log:
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serve:app", "--app-dir", str(SRC),
                                 "--host", "127.0.0.1", "--port", str(port)],
                                cwd=ARTIFACTS, env=env, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(stop_api, proc)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"API server exited during startup:\n{log_path.read_text()}")
        try:
            health = requests.get(f"{url}/health", timeout=1).json()
            if health["model_version"] != expected_version:
                stop_api(proc)
                raise RuntimeError(f"API serves v{health['model_version']}, expected v{expected_version}")
            print(f"FastAPI ready at {url}: {health}")
            return proc, url
        except requests.RequestException:
            time.sleep(0.25)
    stop_api(proc)
    raise TimeoutError(f"API server did not become healthy within {timeout_s}s; see {log_path}")
