"""Qingzhou local Mandarin narration and mixing for ComfyUI."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np
import torch

HOME = Path(__file__).resolve().parent
TTS = Path(os.getenv("GZ_GPT_SOVITS", Path.home() / "GPT-SoVITS"))
PYTHON = TTS/"runtime/python.exe"
LINE = "一叶纸船，载着晨光出发了。"


def speak(text, speed):
    if not PYTHON.exists():
        raise FileNotFoundError("找不到 GPT-SoVITS 的 runtime/python.exe，请检查 GZ_GPT_SOVITS。")
    if not (HOME/"reference.wav").is_file() or not (HOME/"reference.txt").is_file():
        raise FileNotFoundError("轻舟合成参考音色缺失。")
    env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1", CUDA_VISIBLE_DEVICES="", G2PW="0", PYTHONDONTWRITEBYTECODE="1")
    for k in ("PYTHONHOME","PYTHONPATH","VIRTUAL_ENV","CONDA_PREFIX"):
        env.pop(k, None)
    with tempfile.TemporaryDirectory(prefix="qingzhou-") as temp:
        job = Path(temp)/"speech.json"
        job.write_text(json.dumps({"text":text,"speed":speed},ensure_ascii=False),"utf8")
        proc = subprocess.run([str(PYTHON),"-X","utf8","-B",str(HOME/"speak.py"),str(job)],
                              cwd=TTS,env=env,timeout=480,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        if proc.returncode:
            raise RuntimeError("GPT-SoVITS 配音失败。"+(proc.stdout+proc.stderr).decode("utf8","replace")[-1700:])
        with wave.open(str(job.with_suffix(".wav")),"rb") as f:
            rate=f.getframerate()
            x=np.frombuffer(f.readframes(f.getnframes()),"<i2").astype(np.float32)/32768.
    # Discard excess generated silence, keeping the natural word attacks and releases.
    active=np.flatnonzero(abs(x)>max(0.0004,float(abs(x).max())*0.008))
    if not len(active):
        raise ValueError("GPT-SoVITS 没有输出有效旁白。")
    return x[max(0,active[0]-int(rate*.06)):active[-1]+int(rate*.12)],rate


def level(signal,target,limit):
    rms=float(np.mean(signal**2))**0.5
    return signal*min(limit,10**(target/20)/max(rms,1e-7))


def fit(x,sr,rate,duration):
    from scipy.signal import resample_poly
    common=math.gcd(sr,rate)
    x=resample_poly(x,rate//common,sr//common).astype(np.float32)
    ratio=len(x)/round(rate*duration)
    if ratio>1.35:
        raise ValueError("旁白过长，请缩短台词、调高语速或延长成片时长。")
    if ratio>1:
        # Compress time while preserving pitch. Never cut a spoken word to fit.
        cmd=[str(TTS/"runtime/ffmpeg.exe"),"-hide_banner","-loglevel","error","-f","f32le",
             "-ar",str(rate),"-ac","1","-i","pipe:0","-af",f"atempo={ratio*1.035:.6f}",
             "-f","f32le","pipe:1"]
        result=subprocess.run(cmd,input=x.tobytes(),capture_output=True,timeout=30,
                              check=True,creationflags=subprocess.CREATE_NO_WINDOW)
        x=np.frombuffer(result.stdout,"<f4").copy()
    if not len(x) or len(x)>round(rate*duration):
        raise ValueError("无法完整放下这句旁白，请缩短台词。")
    fade=min(len(x)//3,round(rate*.012))
    if fade:
        x[:fade]*=np.linspace(0,1,fade)
        x[-fade:]*=np.linspace(1,0,fade)
    return x


class QingzhouSovitsMix:
    CATEGORY="轻舟/本地配音"
    FUNCTION="mix"
    RETURN_TYPES=("AUDIO","AUDIO")
    RETURN_NAMES=("混合音轨","单独旁白")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{
            "ambience":("AUDIO",{"display_name":"H3 原声"}),
            "narration":("STRING",{"multiline":True,"default":LINE,"display_name":"中文旁白"}),
            "speed":("FLOAT",{"default":1.0,"min":0.7,"max":1.5,"step":.05,"display_name":"语速"}),
            "water_db":("INT",{"default":-34,"min":-60,"max":-20,"step":1,"display_name":"环境声目标 dBFS"}),
        }}

    def mix(self,ambience,narration,speed,water_db):
        y=ambience["waveform"].detach().float().cpu().numpy()
        rate=int(ambience["sample_rate"])
        if y.ndim!=3 or y.shape[0]!=1 or y.shape[-1]<rate*.5:
            raise ValueError("需要一条至少半秒的 H3 原声音轨。")
        def audio(a):
            return {"waveform":torch.from_numpy(np.ascontiguousarray(a,dtype=np.float32)),
                    "sample_rate":rate}
        if not narration.strip():
            return ambience,audio(np.zeros_like(y))
        if len(narration)>250 or not .7<=speed<=1.5:
            raise ValueError("请缩短台词并检查语速。")
        x,sr=speak(narration.strip(),speed)
        duration=y.shape[-1]/rate
        x=fit(x,sr,rate,duration-.36)
        position=round((y.shape[-1]-len(x))*.43)
        voice=np.zeros_like(y)
        voice[...,position:position+len(x)]=level(x,-19.,20.)
        background=level(y,water_db,32.)
        mixed=background+voice
        gain=min(1.,.87/max(float(np.max(abs(mixed))),float(np.max(abs(voice))),.0001))
        return audio(mixed*gain),audio(voice*gain)


NODE_CLASS_MAPPINGS={"QingzhouSovitsMix":QingzhouSovitsMix}
NODE_DISPLAY_NAME_MAPPINGS={"QingzhouSovitsMix":"轻舟 · GPT-SoVITS 中文旁白与混音"}
