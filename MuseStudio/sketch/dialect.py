"""Offline delivery guides. Runs inside the dedicated Qwen3-TTS environment."""

import json
import os
from pathlib import Path
import sys

if __package__:
    from . import layout, roster
else:
    import layout
    import roster


HUB = Path(os.getenv("GZ_HF_HUB", Path.home() / ".cache/huggingface/hub"))
SNAPSHOTS = HUB / "models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/snapshots"
BASE_SNAPSHOTS = HUB / "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots"
SPEECH_PY = Path(os.getenv("GZ_SPEECH_PY", Path.home() / "speech-to-speech/.venv/Scripts/python.exe"))
VC = Path(os.getenv("GZ_SEED_VC", Path.home() / "seed-vc"))
VC_PY = Path(os.getenv("GZ_VC_PY", VC / ".venv/Scripts/python.exe"))
REFERENCE = Path(os.getenv("GZ_VOICE_REFERENCE", Path(__file__).resolve().parents[1] / ".runtime/voice-reference.wav"))
DIALECTS = {
    "beijing": {
        "label": "北京话",
        "speaker": "Dylan",
        "id": "beijing_dialect",
        "style": "地道北京话，京腔京韵，儿化音自然，松弛口语化，像当面聊天。",
        "words": "用地道北京话，按语境用您、今儿、甭、合着、得嘞等，儿化音要自然。",
    },
    "sichuan": {
        "label": "四川话",
        "speaker": "Eric",
        "id": "sichuan_dialect",
        "style": "地道四川成都方言，语气亲切自然，像跟熟人摆龙门阵。",
        "words": "成都口语，按语境自然用啥子、莫得、咋个、巴适、要得、噻、咯等词，别硬堆。",
    },
    "dongbei": {
        "label": "东北口语（试验）",
        "speaker": "Dylan",
        "id": "beijing_dialect",
        "style": "用东北沈阳一带的口音，像跟老铁唠嗑，语调有起伏，爽快逗趣，少儿化。",
        "words": "自然东北话，按语境选用咋整、寻思、合着、老铁、瞅、贼、整挺好、干啥、嘎嘎等，避免京腔和四川词，不要堆砌。",
    },
}


def model_path():
    for config in sorted(SNAPSHOTS.glob("*/config.json")):
        if any(config.parent.glob("*.safetensors")):
            return config.parent
    raise FileNotFoundError("本机缺少 Qwen3-TTS 1.7B CustomVoice 权重。")


def reference_path():
    for weights in sorted(BASE_SNAPSHOTS.glob("*/model.safetensors")):
        if (weights.parent / "speech_tokenizer/model.safetensors").is_file():
            return weights.parent
    raise FileNotFoundError("双人模板复用女声需要本机的 Qwen3-TTS 1.7B Base 及其语音编码器。")


def check(dialect):
    if dialect not in DIALECTS:
        raise ValueError("请选择工作台支持的方言。")
    voice = DIALECTS[dialect]
    model = model_path()
    talker = json.loads((model / "config.json").read_text("utf8"))["talker_config"]
    if talker["spk_is_dialect"].get(voice["speaker"].lower()) != voice["id"]:
        raise ValueError("本机语音模型缺少对应的方言基础音色。")
    return model


def parts(plan):
    """Reuse the loaded TTS model for every distinct voice in a shared line."""
    if "turns" in plan:
        for i, turn in enumerate(plan["turns"]):
            for j, (voice, key) in enumerate(roster.files(plan, turn).items()):
                yield i, key, turn["start"], turn["end"], voice, j
    else:
        for i, (key, start, end) in enumerate(layout.slots(plan["duration"])):
            yield i, key, start, end, "me", 0


def anchored_roles(plan):
    """Reference only this project's selected synthetic voice, including secondary unison files."""
    if plan.get("template") != "cafe":
        return {}
    voices = roster.voice_map(plan)
    groups = {}
    for i, key, start, end, voice, _ in parts(plan):
        if voice in ("serena", "vivian"):
            role = next(k for k in plan["turns"][i]["role"] if voices[k] == voice)
            groups.setdefault(role, []).append((i, key, end - start - 0.18))
    return {role: rows for role, rows in groups.items() if len(rows) > 1}


def load_tts(work, model):
    scratch = work.parent / ".speech-cache"
    scratch.mkdir(exist_ok=True)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(scratch / "hf"),
        TORCH_HOME=str(scratch / "torch"),
        NUMBA_CACHE_DIR=str(scratch / "numba"),
        TMP=str(scratch),
        TEMP=str(scratch),
        TMPDIR=str(scratch),
        CUDA_CACHE_PATH=str(scratch / "cuda"),
    )
    import torch
    from qwen_tts import Qwen3TTSModel

    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3-TTS 无法使用本机 GPU。")
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 6.8 * 1024**3 / total), 0)
    return Qwen3TTSModel.from_pretrained(
        str(model),
        local_files_only=True,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )


def speak(work):
    plan = json.loads((work / "script.json").read_text("utf8"))
    voice = DIALECTS[plan["dialect"]]
    tts = load_tts(work, check(plan["dialect"]))
    import numpy as np
    import soundfile as sf
    import torch

    anchored = {key for group in anchored_roles(plan).values() for _, key, _ in group}
    duo = "turns" in plan
    problem = work / "speech-line.txt"
    problem.unlink(missing_ok=True)
    for i, key, start, end, timbre, variant in parts(plan):
        speaker = voice["speaker"] if timbre in ("host", "me") else timbre
        limit = end - start - (0.18 if duo else 0.28)
        text = plan["turns"][i]["text"] if duo else plan[key]
        direction = {
            "intro": "像在家里跟人说句心里话，开头认真，带点无奈。",
            "punch": "一本正经地说出最后的笑点，强调关键词，语气俏皮，收尾干脆。",
        }.get(key, "像跟熟人聊天，带一丝自嘲的笑意，语气有起伏，一口气说完。")
        if duo:
            path = work / (key + ".wav")
            if path.is_file():
                try:
                    if 0.39 <= sf.info(path).duration <= limit * 1.46:
                        continue
                except RuntimeError:
                    pass
            direction = plan["turns"][i]["instruction"]
        best = None
        for attempt in range(3):
            torch.manual_seed(plan["seed"] + 100 * i + variant * 10 + attempt)
            pace = "语速自然，咬字清楚。" if not attempt else "语速稍快，连贯流畅，别拖长音。"
            if len(text) < limit * 3 and not attempt:
                pace = "稍稍放慢语速，逐字说清，有停顿。"
            with torch.inference_mode():
                wavs, sr = tts.generate_custom_voice(
                    text=text,
                    language="Chinese",
                    speaker=speaker,
                    instruct=voice["style"] + direction + pace,
                    temperature=0.80,
                    top_p=0.95,
                    max_new_tokens=128 if duo else 94,
                    non_streaming_mode=True,
                )
            x = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            peak = float(np.abs(x).max(initial=0))
            if not np.isfinite(peak) or peak < 0.001:
                continue
            active = np.flatnonzero(np.abs(x) > 0.006 * peak)
            x = x[max(0, active[0] - round(sr * 0.06)) : active[-1] + round(sr * 0.11)]
            duration = len(x) / sr
            if max(0.40 if duo else 0.47, len(text) * 0.088) <= duration <= limit * 1.46:
                if best is None or (
                    abs(duration - limit) < abs(len(best) / sr - limit)
                    if duo
                    else duration < len(best) / sr
                ):
                    best = 0.76 * x / peak
                if duration < limit * 1.15 and (not duo or duration >= limit * 0.66):
                    break
        if best is None:
            if key in anchored:
                # The reference pass can recover a missing take with the same words.
                continue
            problem.write_text(str(i + 1), "ascii")
            raise ValueError(f"第 {i + 1} 句时长异常，请缩短台词或增加时长。")
        sf.write(work / (key + ".wav"), best, sr, subtype="PCM_16")
        print(key, round(len(best) / sr, 3), flush=True)


if __name__ == "__main__":
    speak(Path(sys.argv[1]).resolve())
