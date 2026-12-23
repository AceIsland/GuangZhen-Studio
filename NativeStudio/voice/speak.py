"""Run one Mandarin line with the v2ProPlus base model in its bundled environment."""
import os
import sys
import json
import wave
from pathlib import Path


def main():
    job_path = Path(sys.argv[1]).resolve()
    data = json.loads(job_path.read_text("utf8"))
    here = Path(__file__).resolve().parent
    reference = here / "reference.wav"
    transcript = (here / "reference.txt").read_text("utf8").strip()
    # The caller sets cwd to the user's own GPT-SoVITS installation.
    root = Path.cwd()
    sys.path.insert(0, str(root))
    if (root / "tools/portable_runtime.py").is_file():
        from tools.portable_runtime import activate
        activate(change_cwd=True)
    else:
        sys.path.insert(0, str(root / "GPT_SoVITS"))
    import torch
    import numpy as np
    torch.set_num_threads(min(8, max(1, (os.cpu_count() or 8)//2)))
    from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
    from copy import deepcopy
    settings = deepcopy(TTS_Config.default_configs["v2ProPlus"])
    settings.update(device="cpu", is_half=False, version="v2ProPlus",
                    t2s_weights_path="GPT_SoVITS/pretrained_models/s1v3.ckpt",
                    vits_weights_path="GPT_SoVITS/pretrained_models/v2Pro/s2Gv2ProPlus.pth")
    config = TTS_Config({"custom":settings})
    # The bundled engine writes model selections on initialization. Keep these private.
    config.configs_path = str(job_path.with_suffix(".yaml"))
    tts = TTS(config)
    rate, audio = next(tts.run({
        "text":data["text"],"text_lang":"zh","prompt_text":transcript,"prompt_lang":"zh",
        "ref_audio_path":str(reference),"text_split_method":"cut0","speed_factor":data["speed"],
        "seed":127,"batch_size":1,"top_k":10,"top_p":0.95,"temperature":0.85,
        "use_cuda_graph":False,"use_flash_attention":False,"parallel_infer":True,
        "fragment_interval":0.1,"sample_steps":32,"return_fragment":False,
    }))
    if audio.dtype != np.int16:
        audio = (np.clip(audio,-1.,1.)*32767).astype("<i2")
    if audio.size<rate*.15 or np.max(np.abs(audio.astype(float)))<50:
        raise RuntimeError("未合成有效的旁白。")
    with wave.open(str(job_path.with_suffix(".wav")),"wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(audio.astype("<i2").tobytes())


if __name__=="__main__":
    main()
