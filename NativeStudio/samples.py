"""Check real frontend values, audition the first renders through the native audio/export nodes."""
import json
import math
import shutil
from pathlib import Path

import av
import numpy as np

from build import decode, FOLDER
from shots import NAMES
from engine import ROOT, OUT, RUNTIME, worker, render


def inspect(file):
    with av.open(str(file)) as f:
        video, audio = f.streams.video[0], f.streams.audio[0]
        assert video.width == 768 and video.height == 432 and video.average_rate == 24
        assert abs(audio.duration*audio.time_base - 4) < 0.04
        assert abs(video.duration*video.time_base - 4) < 0.01
        frames = [v.to_ndarray(format="rgb24")[::8,::8].astype(float) for v in f.decode(video=0)]
        assert len(frames)==96 and np.mean(abs(frames[0]-frames[-1]))>1
    with av.open(str(file)) as f:
        waveform = np.concatenate([frame.to_ndarray() for frame in f.decode(audio=0)], axis=-1)
    peak = float(np.max(abs(waveform)))
    rms = 20*math.log10(float(np.mean(waveform**2))**0.5)
    print(file.name, len(frames), "frames", round(rms,2), "dBFS", round(peak,3), "peak")
    assert np.isfinite(rms) and 0<peak<=1
    return math.floor(min(-29-rms, -4-20*math.log10(peak)))


def audition(key, filename, api, url):
    canvas=json.loads((FOLDER/(NAMES[key]+".json")).read_text("utf8"))
    prompt = decode(canvas)
    submitted = RUNTIME/(key+"-frontend.json")
    if submitted.exists():
        actual=json.loads(submitted.read_text("utf8"))
        assert set(prompt)==set(actual)
        for i,n in prompt.items():
            assert actual[i]["class_type"] == n["class_type"]
            assert all(actual[i]["inputs"][p] == v for p,v in n["inputs"].items())
        prompt=actual
    src = OUT / "Qingzhou" / (filename+"_00001_.mp4")
    gain = inspect(src)
    shutil.copyfile(src,RUNTIME/"input"/src.name)
    choose = ["112","19","109","20"] if key=="ltx" else ["112","13","14","15"]
    graph={i:prompt[i] for i in choose}
    graph["201"]={"class_type":"LoadVideo","inputs":{"file":src.name}}
    graph["202"]={"class_type":"GetVideoComponents","inputs":{"video":["201",0]}}
    graph[choose[0]]["inputs"].update(audio=["202",1],volume=gain)
    graph[choose[1]]["inputs"]["images"]=["202",0]
    graph[choose[2]]["inputs"]["duration"]=4.0
    graph[choose[3]]["inputs"]["filename_prefix"]="samples/"+filename
    print("试听增益",gain,"dB")
    job=render(api,url,graph)
    output=OUT/"samples"/job[choose[3]]["images"][0]["filename"]
    inspect(output)


if __name__ == "__main__":
    with worker(cpu=True) as (api,url):
        audition("ltx","LTX25",api,url)
        audition("h3","H3",api,url)
