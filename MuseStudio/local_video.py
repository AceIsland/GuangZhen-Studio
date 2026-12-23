"""Run the installed ComfyUI engine as a private, temporary loopback worker."""
import atexit
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import requests
from plan import ROOT, OUTPUT, session

COMFY = Path(os.getenv("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Comfy-Desktop"
MAIN = Path(os.getenv("GZ_COMFY_MAIN", COMFY / "ComfyUI-Installs/ComfyUI/ComfyUI/main.py"))
MODELS = Path(os.getenv("GZ_COMFY_MODELS", COMFY / "ComfyUI-Shared/models"))
FILES = [
    "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors",
    "text_encoders/Gemma-4-12B-it-uncensored-heretic%20-%20DeepNeuralNerd%20-LTX%202.5-ComfyUI-int8convrot.safetensors",
    "vae/ltx-2.5-video-vae-bf16.safetensors",
    "vae/ltx-2.5-audio-vae-bf16.safetensors",
]
SIZES = {"16:9": (576, 320), "9:16": (320, 576), "1:1": (448, 448)}
SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"


def missing():
    return [p.name for p in (MAIN, *(MODELS / f for f in FILES)) if not p.is_file()]


def graph(prompt, seconds, ratio, seed, prefix):
    if not (4 <= seconds <= 10 and ratio in SIZES):
        raise ValueError("本地模式每镜支持 4 至 10 秒。")
    width, height = SIZES[ratio]
    frames = seconds * 24 + 1
    unet, clip, vae, audio = [Path(f).name for f in FILES]
    nodes = {}

    def add(name, **inputs):
        uid = str(len(nodes) + 1)
        nodes[uid] = {"class_type": name, "inputs": inputs}
        return [uid, 0]

    model = add("UNETLoader", unet_name=unet, weight_dtype="default")
    encoder = add("CLIPLoader", clip_name=clip, type="ltxv", device="default")
    v = add("VAELoader", vae_name=vae)
    a = add("VAELoader", vae_name=audio)
    pos = add("CLIPTextEncode", clip=encoder, text=prompt)
    neg = add("CLIPTextEncode", clip=encoder, text="")
    cond = add("LTXVConditioning", positive=pos, negative=neg, frame_rate=24.0)
    guide = add("LTXVDualCFGGuider", model=model, positive=cond, negative=[cond[0], 1],
                video_cfg=1., audio_cfg=1.)
    picture = add("EmptyLTXVLatentVideo", width=width, height=height, length=frames, batch_size=1)
    sound = add("LTXVEmptyLatentAudio", audio_vae=a, frames_number=frames, frame_rate=24, batch_size=1)
    latent = add("LTXVConcatAVLatent", video_latent=picture, audio_latent=sound)
    noise = add("RandomNoise", noise_seed=seed)
    sampler = add("KSamplerSelect", sampler_name="euler_ancestral")
    sigmas = add("ManualSigmas", sigmas=SIGMAS)
    result = add("SamplerCustomAdvanced", noise=noise, guider=guide, sampler=sampler,
                 sigmas=sigmas, latent_image=latent)
    separated = add("LTXVSeparateAVLatent", av_latent=result)
    images = add("VAEDecodeTiled", samples=separated, vae=v, tile_size=512, overlap=64,
                 temporal_size=64, temporal_overlap=16)
    soundtrack = add("LTXVAudioVAEDecode", samples=[separated[0], 1], audio_vae=a)
    video = add("CreateVideo", images=images, audio=soundtrack, fps=24.0)
    add("SaveVideo", video=video, filename_prefix=prefix, format="mp4", **{"format.codec": "h264"})
    return nodes


@contextmanager
def worker(folder):
    if missing():
        raise FileNotFoundError("本机缺少 " + "、".join(missing()))
    runtime = ROOT / ".runtime"
    for directory in ["input", "temp", "user", "custom_nodes"]:
        (runtime / directory).mkdir(exist_ok=True, parents=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    args = [sys.executable, "-B", "-u", str(MAIN), "--listen", "127.0.0.1", "--port", str(port),
            "--base-directory", str(runtime), "--models-directory", str(MODELS),
            "--output-directory", str(folder), "--user-directory", str(runtime / "user"),
            "--disable-all-custom-nodes", "--offline", "--disable-auto-launch", "--disable-assets",
            "--disable-metadata", "--database-url", "sqlite:///:memory:"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1")
    env.pop("MODEL_API_KEY", None)
    with (folder / "comfy.log").open("ab") as log, session() as api:
        proc = subprocess.Popen(args, cwd=runtime, env=env, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)

        def stop():
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=20)
        atexit.register(stop)
        try:
            deadline = time.monotonic() + 180
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("ComfyUI 启动失败，请查看输出目录中的 comfy.log。")
                try:
                    res = api.get(url + "/system_stats", timeout=3, allow_redirects=False)
                    if res.status_code == 200 and "system" in res.json():
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("本地引擎未能在 3 分钟内启动。")
            yield api, url
        finally:
            stop()
            atexit.unregister(stop)


def render(folder, shots, seconds, ratio, report, seed):
    report("正在启动本地 ComfyUI，首次加载模型需要一些时间")
    with worker(folder) as (api, url):
        for i, shot in enumerate(shots, 1):
            dst = folder / f"shot-{i:02d}.mp4"
            if dst.exists():
                continue
            prefix = f"render-{i:02d}"
            workflow = graph(shot["prompt"], seconds, ratio, seed + i - 1, prefix)
            (folder / f"{prefix}.api.json").write_text(json.dumps(workflow, ensure_ascii=False, indent=2), "utf8")
            r = api.post(url + "/prompt", json={"prompt": workflow}, timeout=45, allow_redirects=False)
            if r.status_code != 200:
                raise RuntimeError("本地工作流校验失败 " + r.text[:800])
            uid = r.json()["prompt_id"]
            start = time.monotonic()
            while time.monotonic() - start < 3600:
                report(f"本地生成第 {i}/{len(shots)} 镜 · 已用 {int(time.monotonic()-start)} 秒")
                time.sleep(2)
                r = api.get(url + "/history/" + uid, timeout=30, allow_redirects=False)
                r.raise_for_status()
                status = r.json().get(uid)
                if not status:
                    continue
                if not status["status"].get("completed"):
                    errors = [m[1].get("exception_message", "") for m in status["status"].get("messages", [])
                              if m[0] == "execution_error"]
                    raise RuntimeError("本地生成失败，请查看 comfy.log。" + " ".join(errors)[:500])
                original = max(folder.glob(prefix + "*.mp4"), key=lambda p: p.stat().st_mtime, default=None)
                if not original:
                    raise RuntimeError("引擎完成，但没有找到视频文件。")
                original.replace(dst)
                break
            else:
                raise TimeoutError("单镜头运行超时。已停止本次本地渲染。")


if __name__ == "__main__":
    from finish import assemble
    shots = json.loads((ROOT / "example.json").read_text("utf8"))
    folder = OUTPUT / datetime.now().strftime("%Y%m%d-%H%M%S-demo")
    folder.mkdir(exist_ok=False, parents=True)
    (folder / "storyboard.json").write_text(json.dumps(shots, indent=2, ensure_ascii=False), "utf8")
    print(folder, flush=True)
    render(folder, shots, 4, "16:9", lambda x: print(x, flush=True), 4090)
    print(assemble(folder, shots, 4), flush=True)
