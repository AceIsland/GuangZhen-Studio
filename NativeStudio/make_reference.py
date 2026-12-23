"""Run in the dedicated Qwen3-TTS Python environment. Uses the synthetic Vivian preset."""
import os
from pathlib import Path
import sys
import tempfile


TEXT = "清晨的阳光洒在湖面上，远处的小船正缓缓驶来。"
STYLE = "请用温暖、自然、平静的普通话旁白朗读，语速适中，吐字清楚，不要夸张。"
HUB = Path(os.getenv("GZ_HF_HUB", Path.home() / ".cache/huggingface/hub"))
MODEL = HUB / "models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/snapshots/0c0e3051f131929182e2c023b9537f8b1c68adfe"
DEST = Path(__file__).resolve().parent / "voice" / "reference.wav"


def main():
    if DEST.exists() or DEST.with_suffix(".txt").exists():
        raise FileExistsError("Reference already present. Move both files before generating a new pair.")
    if not (MODEL / "model.safetensors").is_file():
        raise FileNotFoundError(MODEL)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      NUMBA_CACHE_DIR=str(Path(tempfile.gettempdir()) / "vivian-numba"),
                      HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True
    import torch
    import numpy as np
    import soundfile as sf
    from qwen_tts import Qwen3TTSModel

    device = "cuda:0" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    torch.set_num_threads(6)
    print(f"Qwen3-TTS / Vivian / {device}", flush=True)
    tts = Qwen3TTSModel.from_pretrained(
        str(MODEL), device_map=device, dtype=dtype, local_files_only=True,
        attn_implementation="sdpa",
    )
    with torch.inference_mode():
        for seed in (27, 76, 390):
            torch.manual_seed(seed)
            samples, rate = tts.generate_custom_voice(
                text=TEXT, speaker="Vivian", language="Chinese", instruct=STYLE,
                max_new_tokens=110,
            )
            audio = np.asarray(samples[0], dtype=np.float32).reshape(-1)
            length = audio.size / rate
            if (4 <= length <= 7 and np.isfinite(audio).all()
                    and np.max(np.abs(audio)) > .02):
                DEST.parent.mkdir(exist_ok=True)
                sf.write(DEST, audio * (.85 / np.max(np.abs(audio))), rate, subtype="PCM_16")
                DEST.with_suffix(".txt").write_text(TEXT, encoding="utf8")
                print(f"{rate} Hz / {length:.3f} s / seed={seed} / {DEST}")
                return
    raise RuntimeError("No usable 4–7 second sample was generated.")


if __name__ == "__main__":
    main()
