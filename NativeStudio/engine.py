"""Render only on this computer with a temporary, isolated ComfyUI process."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time
import requests

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / ".runtime"
OUT = ROOT / "outputs"
DESKTOP = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Comfy-Desktop"
MAIN = Path(os.getenv("GZ_COMFY_MAIN", DESKTOP / "ComfyUI-Installs/ComfyUI/ComfyUI/main.py"))
MODELS = Path(os.getenv("GZ_COMFY_MODELS", DESKTOP / "ComfyUI-Shared/models"))
PROFILE = Path(os.getenv("GZ_COMFY_PROFILE", Path.home() / "Documents/ComfyUI"))
PY = Path(os.getenv("GZ_COMFY_PY", PROFILE / ".venv/Scripts/python.exe"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), "utf8")


@contextmanager
def worker(preview=False, cpu=False, narration=False):
    for folder in ("input", "temp", "user", "custom_nodes"):
        (RUNTIME / folder).mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    paths = {"local": {"custom_nodes": str(PROFILE / "custom_nodes")}}
    write(RUNTIME / "paths.yaml", paths)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [str(PY), "-B", "-u", str(MAIN), "--listen", "127.0.0.1", "--port", str(port),
            "--base-directory", str(RUNTIME), "--models-directory", str(MODELS),
            "--extra-model-paths-config", str(RUNTIME / "paths.yaml"),
            "--output-directory", str(OUT), "--user-directory", str(RUNTIME / "user"),
            "--disable-all-custom-nodes", "--whitelist-custom-nodes", "comfyui-ollama",
            "--offline", "--disable-auto-launch", "--disable-assets", "--database-url", "sqlite:///:memory:"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1",
               NO_PROXY="localhost,127.0.0.1")
    if preview:
        args[args.index("--disable-auto-launch")] = "--auto-launch"
    if cpu:
        args += ["--cpu"]
    if narration:
        args.insert(args.index("--offline"), "qingzhou_gpt_sovits")
    env.pop("MODEL_API_KEY", None)
    with (RUNTIME / "comfy.log").open("ab") as log, requests.Session() as api:
        api.trust_env = False
        proc = subprocess.Popen(args, cwd=RUNTIME, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError("启动失败，详见 .runtime/comfy.log")
                try:
                    r = api.get(url + "/system_stats", timeout=3, allow_redirects=False)
                    if r.ok and "system" in r.json():
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("本地 ComfyUI 启动超时")
            yield api, url
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def schema(api, url, kinds, filename="schema.json"):
    obj = api.get(url + "/object_info", timeout=60).json()
    missing = set(kinds).difference(obj)
    if missing:
        raise RuntimeError(f"本机缺少节点 {sorted(missing)}")
    result = {k: {f: obj[k][f] for f in ("input", "output", "output_name", "input_order")
                  if f in obj[k]} for k in sorted(kinds)}
    write(RUNTIME / filename, result)
    return result


def render(api, url, graph, workflow=None):
    payload = {"prompt":graph}
    if workflow:
        payload["extra_data"] = {"extra_pnginfo": {"workflow":workflow}}
    start = time.monotonic()
    r = api.post(url + "/prompt", json=payload, timeout=60, allow_redirects=False)
    if not r.ok:
        raise RuntimeError(r.text[:1400])
    uid = r.json()["prompt_id"]
    print("开始渲染", uid, flush=True)
    while time.monotonic() - start < 3600:
        time.sleep(2)
        job = api.get(url + "/history/" + uid, timeout=30).json().get(uid)
        if not job:
            continue
        if not job["status"]["completed"]:
            for name, msg in job["status"].get("messages", []):
                if name == "execution_error":
                    print(msg.get("node_type"), str(msg.get("exception_message"))[:900], flush=True)
            raise RuntimeError("渲染失败，详见 .runtime/comfy.log")
        print("完成", round(time.monotonic() - start), "秒", str(job["outputs"])[:400], flush=True)
        return job["outputs"]
    raise TimeoutError("单个视频超时")
