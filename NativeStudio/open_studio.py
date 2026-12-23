"""Start the user's local ComfyUI workflow library and reopen it without a test timeout."""
import os
import json
import socket
import subprocess
import sys
import time
import traceback
from urllib.parse import quote

import requests

from engine import ROOT, PROFILE, MAIN, MODELS, PY

BASE = ROOT / ".local-studio"
PORT = 8193
HOST = "127.0.0.1"
URL = f"http://{HOST}:{PORT}/"
GROUP = "轻舟-本地视频"
FOLDER = PROFILE / "user/default/workflows" / GROUP
STUDIO = URL + "?workflows=" + quote(GROUP)


def listening():
    with socket.socket() as connection:
        connection.settimeout(.4)
        return connection.connect_ex((HOST,PORT))==0


def ready(api):
    try:
        result = api.get(URL+"object_info/QingzhouSovitsMix",timeout=3,allow_redirects=False)
        return result.ok and "QingzhouSovitsMix" in result.json()
    except (ValueError, requests.RequestException):
        return False


def start(api):
    if not any(FOLDER.glob("03 *H3*.json")):
        raise FileNotFoundError(f"找不到第 03 套工作流，请查看 {FOLDER}")
    if ready(api):
        return
    proc = None
    if not listening():
        for path in [PY, MAIN, MODELS, PROFILE/"custom_nodes/qingzhou_gpt_sovits/__init__.py"]:
            if not path.exists():
                raise FileNotFoundError(path)
        (BASE/"temp").mkdir(exist_ok=True)
        args = [str(PY),"-B","-u",str(MAIN),"--listen",HOST,"--port",str(PORT),
                "--base-directory",str(PROFILE),"--models-directory",str(MODELS),
                "--user-directory",str(PROFILE/"user"),"--input-directory",str(PROFILE/"input"),
                "--output-directory",str(PROFILE/"output"),"--temp-directory",str(BASE/"temp"),
                "--offline","--disable-auto-launch","--disable-assets","--database-url","sqlite:///:memory:",
                "--disable-all-custom-nodes","--whitelist-custom-nodes","comfyui-ollama","qingzhou_gpt_sovits"]
        env = dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUTF8="1",
                   NO_PROXY="localhost,127.0.0.1")
        env.pop("MODEL_API_KEY",None)
        with (BASE/"comfy.log").open("ab") as log:
            proc = subprocess.Popen(args, cwd=BASE, stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                    env=env,creationflags=subprocess.CREATE_NO_WINDOW)
            (BASE/"started.pid").write_text(str(proc.pid),encoding="ascii")
    deadline = time.monotonic()+180
    while time.monotonic()<deadline:
        if ready(api):
            return
        if proc is not None and proc.poll() is not None:
            if not listening():
                raise RuntimeError(f"启动失败，请查看 {BASE/'comfy.log'}")
        if listening():
            try:
                r=api.get(URL+"system_stats",timeout=3,allow_redirects=False)
                if r.status_code in (200,403,404) and not ready(api):
                    raise RuntimeError(f"端口 {PORT} 的服务没有加载轻舟配音节点，请查看 {BASE/'comfy.log'}")
            except requests.RequestException:
                pass
        time.sleep(1)
    raise TimeoutError(f"启动超时，请查看 {BASE/'comfy.log'}")


if __name__=="__main__":
    BASE.mkdir(exist_ok=True)
    try:
        with requests.Session() as client:
            client.trust_env=False
            start(client)
        target=STUDIO
        if "--h3" in sys.argv:
            data=json.loads(next(FOLDER.glob("03 *H3*.json")).read_text("utf-8-sig"))
            if data.get("id"):
                target=URL+"#"+quote(data["id"])
        if sys.stdout is not None:
            print(target,flush=True)
        if "--check" not in sys.argv:
            os.startfile(target)
    except Exception as err:
        (BASE/"launch-error.log").write_text(traceback.format_exc(),encoding="utf8")
        if sys.stdout is not None:
            raise
        import ctypes
        ctypes.windll.user32.MessageBoxW(0,str(err),"轻舟 · 启动提示",0x10)
