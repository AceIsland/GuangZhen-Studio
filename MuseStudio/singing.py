"""Audio-guided portrait shots. Audio stays local and the user's performance is preserved."""
from datetime import datetime
from pathlib import Path
import io
import json
import math
import secrets
import shutil
import sys
import tempfile
import wave

import av
import numpy as np

from plan import ROOT, OUTPUT

PHOTO = ROOT / ".runtime/singer.png"
MAX_SIZE = 64*1024**2
RATE = 32000
FPS = 24


def prepare_audio(blob, start, destination):
    try:
        start=float(start)
        if not math.isfinite(start) or not 0<=start<=3600:
            raise ValueError
    except (TypeError,ValueError):
        raise ValueError("请选择有效的起始秒数。") from None
    skip=round(start*RATE)
    left=RATE*10
    pieces=[]
    try:
        with av.open(io.BytesIO(blob),options={"protocol_whitelist":"pipe"}) as source:
            if not source.streams.audio:
                raise ValueError("文件里没有音轨。")
            conv=av.AudioResampler(format="s16",layout="stereo",rate=RATE)
            def receive(frame):
                nonlocal skip,left
                for chunk in conv.resample(frame):
                    samples=chunk.to_ndarray().reshape(-1,2)
                    advance=min(len(samples),skip)
                    skip-=advance
                    samples=samples[advance:advance+left]
                    if len(samples):
                        pieces.append(samples.copy())
                        left-=len(samples)
            for frame in source.decode(audio=0):
                receive(frame)
                if not left:
                    break
            if left:
                receive(None)
    except (av.error.FFmpegError, EOFError, OSError) as e:
        raise ValueError("无法读取这段录音，请选 WAV、MP3、M4A 或带声音的 MP4。") from e
    count=RATE*10-left
    if count<2*RATE:
        raise ValueError("所选起点后请至少保留 2 秒清唱。")
    seconds=round(count*FPS/RATE)/FPS
    length=round(seconds*RATE)
    x=np.concatenate(pieces,axis=0)
    if np.abs(x.astype(np.int32)).max()<32:
        raise ValueError("这段音轨没有可用的人声，请重新选择。")
    if len(x)<length:
        x=np.pad(x,((0,length-len(x)),(0,0)))
    with wave.open(str(destination),"wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(x[:length].astype("<i2").tobytes())
    return seconds


def generate(blob,start,report):
    if not PHOTO.is_file():
        raise FileNotFoundError("工作台缺少已选的人像照片。")
    native=str(ROOT.parent/"NativeStudio")
    if native not in sys.path:
        sys.path.insert(0,native)
    import engine
    from portrait_stage import portrait
    report("正在读取本机清唱录音")
    name=datetime.now().strftime("%Y%m%d-%H%M%S-")+secrets.token_hex(4)
    folder=OUTPUT/name
    incoming=engine.RUNTIME/"input"
    incoming.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=incoming,prefix="solo-") as directory:
        temp=Path(directory)
        seconds=prepare_audio(blob,start,temp/"vocal.wav")
        del blob
        shutil.copyfile(PHOTO,temp/"portrait.png")
        graph=portrait(temp.name+"/portrait.png",temp.name+"/vocal.wav",seconds,
                       prefix="Guangzhen/"+name)
        report(f"清唱 {seconds:.2f} 秒，正在启动本机 H3")
        with engine.worker() as (api,url):
            report("正在用录音引导 H3 生成对口型画面，请保留本机服务")
            outputs=engine.render(api,url,graph)
        mp4=next((engine.OUT/item["subfolder"]/item["filename"] for result in outputs.values()
                  for item in result.get("images",[]) if item.get("type")=="output"
                  and item["filename"].endswith(".mp4")),None)
        if not mp4 or not mp4.is_file() or mp4.resolve().parent!=(engine.OUT/"Guangzhen").resolve():
            raise RuntimeError("本机引擎未输出预期的对口型视频。")
        with av.open(str(mp4)) as video:
            if not video.streams.video or not video.streams.audio:
                raise RuntimeError("生成的文件缺少画面或声音。")
            vs=video.streams.video[0]
            if abs(float(vs.duration*vs.time_base)-seconds)>.06:
                raise RuntimeError("输出时长和清唱时长不一致，请重试。")
        folder.mkdir(exist_ok=False,parents=True)
        shutil.copyfile(mp4,folder/"final.mp4")
        engine.write(folder/"settings.json",dict(mode="sing",ratio="4:5",seconds=round(seconds,2),
                                                 seed=4090,start=float(start)))
        engine.write(folder/"storyboard.json",[dict(title="清唱对口型",caption="",
            prompt="正面近景，保持照片中的五官、黑色衬衫和柔和的背景。跟随清唱的节奏演唱，自然眨眼，轻微点头。")])
    return name
