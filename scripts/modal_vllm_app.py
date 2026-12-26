"""Modal app: the DeepInfra mode's dedicated Qwen3.8-27B on vLLM.

Deployed and driven by scripts/modal_gpu.py -- do not run by hand. Used only
when DeepInfra refuses to create a dedicated deployment.

Why a tunnel and not @modal.web_server: Modal's web endpoints cut every
HTTP request at 150 s (then 303-redirect), and class_proposal / match_dedup /
table_profile replies run for minutes. `modal.forward` exposes the vLLM port
directly over TLS with no per-request limit.

`deadline` (seconds since 1970, from `cli ingest`): the server exits at it, and
exits at once when Modal starts it again after it, so a restart never begins a
new 24 hours. One container at most, no retries. Without a deadline (from
modal_gpu.py) it runs until that script stops the app, or 24 hours.

Settings arrive as arguments of `serve.spawn(...)` (GPU type is fixed at
deploy time from MODAL_VLLM_GPU). The vLLM API key is an argument too and is
put in the container's environment as VLLM_API_KEY, which vLLM enforces on
every /v1 route; it is never on a command line.
"""
from __future__ import annotations

import os
import subprocess
import time

import modal

APP_NAME = "yegi-qwen27b"
ENDPOINT_DICT = "yegi-qwen27b-endpoint"
PORT = 8000
VLLM_VERSION = "0.21.0"
GPU = os.environ.get("MODAL_VLLM_GPU", "H200:2")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    # DeepGEMM kernel warmup took 2.5 min of the first start (2026-12-06);
    # kernels compile lazily instead.
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_DEEP_GEMM_WARMUP": "skip"})
)
hf_cache = modal.Volume.from_name("yegi-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("yegi-vllm-cache", create_if_missing=True)
endpoint = modal.Dict.from_name(ENDPOINT_DICT, create_if_missing=True)

app = modal.App(APP_NAME)


@app.function(image=image, timeout=3 * 3600, volumes={"/root/.cache/huggingface": hf_cache})
def download(repo: str) -> str:
    """Fetch the weights into the volume on a CPU container, so GPU billing
    starts with the weights already local (31 GB FP8; once per repo). Returns the
    snapshot's path, which holds the repo name and commit; `serve` loads it."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, ignore_patterns=["*.pt", "*.bin", "original/*"])
    hf_cache.commit()
    return path


@app.function(
    image=image,
    gpu=GPU,
    timeout=24 * 3600,
    retries=0,
    max_containers=1,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache},
)
def serve(*, run_id: str, api_key: str, repo: str, served_model: str,
          tensor_parallel: int, max_model_len: int, max_num_seqs: int, deadline: float | None = None) -> int:
    call_id = modal.current_function_call_id()
    if deadline is not None and time.time() >= deadline - 60:
        endpoint[run_id] = {"call": call_id, "state": "exited", "at": time.time(), "why": "started after its deadline"}
        print("[yegi] started after the rental's deadline; exiting", flush=True)
        return 0
    env = {**os.environ, "VLLM_API_KEY": api_key}
    cmd = [
        "vllm", "serve", repo,
        "--served-model-name", served_model,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--tensor-parallel-size", str(tensor_parallel),
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.92",
    ]
    import threading
    import urllib.request

    def persist_compile_cache() -> None:
        # torch.compile / CUDA-graph artifacts land in /root/.cache/vllm; commit
        # them once the server is up so the next start reuses them. The app is
        # stopped (not exited) at the end of a run, so an exit-time commit
        # would never happen.
        for _ in range(720):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                    if r.status == 200:
                        endpoint[run_id] = {**endpoint.get(run_id, {}), "state": "ready", "at": time.time()}
                        vllm_cache.commit()
                        print("[yegi] server ready; compile cache committed", flush=True)
                        return
            except Exception:
                pass
            time.sleep(5)

    def stop_at_deadline(proc: subprocess.Popen) -> None:
        while proc.poll() is None:
            if time.time() >= deadline:
                print("[yegi] the rental's deadline has come; stopping", flush=True)
                proc.terminate()
                for _ in range(30):  # vLLM still loading ignored SIGTERM (live test 2026-12-21)
                    if proc.poll() is not None:
                        return
                    time.sleep(1)
                print("[yegi] vLLM did not stop; killing it", flush=True)
                proc.kill()
                return
            time.sleep(5)

    with modal.forward(PORT) as tunnel:
        endpoint[run_id] = {"url": tunnel.url, "call": call_id, "state": "loading", "at": time.time(),
                            "max_num_seqs": max_num_seqs}
        print(f"[yegi] container up {time.strftime('%H:%M:%S')}; starting vLLM", flush=True)
        proc = subprocess.Popen(cmd, env=env)
        threading.Thread(target=persist_compile_cache, daemon=True).start()
        if deadline is not None:
            threading.Thread(target=stop_at_deadline, args=(proc,), daemon=True).start()
        try:
            return proc.wait()
        finally:
            endpoint[run_id] = {"url": tunnel.url, "call": call_id, "state": "exited", "at": time.time(),
                            "max_num_seqs": max_num_seqs}
