"""Offline consistency pass for the cafe cast. Run after the CustomVoice process exits."""

import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

if __package__:
    from . import dialect
else:
    import dialect

RATE = 24000


def usable(audio, text, limit):
    if not len(audio) or not np.isfinite(audio).all():
        return False
    seconds = len(audio) / RATE
    return (
        max(0.40, 0.088 * len(text)) <= seconds <= limit * 1.46
        and np.max(np.abs(audio)) > 0.001
        and np.count_nonzero(np.abs(audio) > 0.005) > RATE * 0.045
    )


def read(path):
    if path.is_file():
        try:
            x, sr = sf.read(path, dtype="float32")
            if sr == RATE and x.ndim == 1:
                return x
        except RuntimeError:
            pass
    return np.empty(0, np.float32)


def normalize(wav):
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = np.max(np.abs(x), initial=0)
    if not np.isfinite(peak) or peak <= 0.001:
        return np.empty(0, np.float32)
    ids = np.flatnonzero(np.abs(x) > peak * 0.005)
    return (0.76 / peak) * x[max(0, ids[0] - 1440) : ids[-1] + 1920]


def score(features, anchor, previous, duration, limit):
    """Use both a fixed character reference and, on a split line, the actual preceding take."""
    similarity = float(features @ anchor)
    if previous is not None:
        similarity = 0.42 * similarity + 0.58 * float(features @ previous)
    # Small penalty for voices that would require conspicuous stretching.
    return similarity - 0.035 * max(0, duration / limit - 1.08, 0.70 - duration / limit)


class ReferenceModel:
    def __init__(self, tts):
        self.tts = tts
        self.prompts = {}

    def embed(self, audio):
        v = self.tts.model.extract_speaker_embedding(audio, RATE)
        v = v.detach().float().cpu().numpy().ravel()
        if not np.isfinite(v).all() or not np.linalg.norm(v):
            raise ValueError("无法提取本次女声特征。")
        return v / np.linalg.norm(v)

    def perform(self, key, audio, transcript, text, seed, attempt):
        import torch

        if key not in self.prompts:
            self.prompts[key] = self.tts.create_voice_clone_prompt(
                ref_audio=(audio, RATE), ref_text=transcript, x_vector_only_mode=False
            )
        torch.manual_seed(seed)
        wavs, sr = self.tts.generate_voice_clone(
            text=text,
            language="Chinese",
            voice_clone_prompt=self.prompts[key],
            non_streaming_mode=attempt == 1,
            max_new_tokens=128,
            temperature=(0.65, 0.72, 0.78)[attempt],
            top_p=0.90,
        )
        if sr != RATE:
            raise ValueError("本机参考配音的采样率不正确。")
        return normalize(wavs[0])


def stabilize(work, plan, model):
    folder = work / "cafe-voices"
    folder.mkdir(exist_ok=True)
    turns = plan["turns"]
    log = {}
    for role, lines in dialect.anchored_roles(plan).items():
        originals = {}
        for i, key, limit in lines:
            wav = read(work / (key + ".wav"))
            if usable(wav, turns[i]["text"], limit):
                originals[key] = (wav, model.embed(wav))
        if not originals:
            (work / "speech-line.txt").write_text(str(lines[0][0] + 1), "ascii")
            raise ValueError(f"找不到角色 {role} 有效的本地女声参考。")
        # Prefer an early complete line over a short exclamation or joint line.
        candidates = [(i, key) for i, key, _ in lines if key in originals]
        anchor_i, anchor_key = max(
            candidates,
            key=lambda item: (
                len(originals[item[1]][0]) >= RATE * 1.25,
                turns[item[0]]["role"] == role,
                min(len(originals[item[1]][0]), RATE * 1.8),
            ),
        )
        anchor_wav, anchor_vec = originals[anchor_key]
        prior = None
        for i, key, limit in lines:
            text = turns[i]["text"]
            contiguous = (
                prior is not None and prior[0] + 1 == i and turns[i]["role"] == turns[i - 1]["role"] == role
            )
            previous = prior[3] if contiguous else None
            ref = (anchor_i, anchor_key, anchor_wav)
            if contiguous and len(prior[2]) >= RATE and prior[4] == "original":
                ref = prior[:3]
            options = []
            if key in originals:
                options.append(("original", *originals[key]))
            if key != anchor_key:
                for attempt in range(3):
                    ref_i, ref_key, ref_wav = ref
                    seed = plan["seed"] + 100 * i + 10 * ord(role) + attempt
                    take = model.perform(ref_key, ref_wav, turns[ref_i]["text"], text, seed, attempt)
                    if usable(take, text, limit):
                        vector = model.embed(take)
                        options.append((ref_key, take, vector))
                        if float(vector @ anchor_vec) >= 0.965 and 0.68 <= len(take) / RATE / limit <= 1.13:
                            break
                    ref = (anchor_i, anchor_key, anchor_wav)
            if not options:
                (work / "speech-line.txt").write_text(str(i + 1), "ascii")
                raise ValueError(f"角色 {role} 第 {i + 1} 句没有可用配音。")
            quality = [score(vec, anchor_vec, previous, len(wav) / RATE, limit) for _, wav, vec in options]
            idx = int(np.argmax(quality))
            source, chosen, vec = options[idx]
            tmp = folder / (key + ".part.wav")
            sf.write(tmp, chosen, RATE, subtype="PCM_24")
            tmp.replace(folder / (key + ".wav"))
            prior = i, key, chosen, vec, source
            log[key] = dict(
                role=role, anchor=anchor_key, selected=source, scores=[round(s, 5) for s in quality]
            )
            print(key, role, anchor_key, source, log[key]["scores"], flush=True)
    (folder / "choices.json").write_text(json.dumps(log, indent=2), "utf8")


if __name__ == "__main__":
    job = Path(sys.argv[1]).resolve()
    script = json.loads((job / "script.json").read_text("utf8"))
    (job / "speech-line.txt").unlink(missing_ok=True)
    engine = dialect.load_tts(job, dialect.reference_path())
    import torch

    with torch.inference_mode():
        stabilize(job, script, ReferenceModel(engine))
