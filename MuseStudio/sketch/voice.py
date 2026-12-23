"""Convert one continuous performance and supply a sample-aligned guide for each shot."""

import json
import math
import os
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
import pyloudnorm
from scipy import signal
import soundfile as sf

from . import dialect, layout, roster

SR = 48000


def get(path):
    audio, rate = sf.read(path, always_2d=True, dtype="float32")
    x = audio.mean(1)
    if rate != SR:
        gcd = math.gcd(SR, rate)
        x = signal.resample_poly(x, SR // gcd, rate // gcd)
    if len(x) < 0.4 * SR or not np.isfinite(x).all():
        raise ValueError("本机生成的语音为空或不完整。")
    return x.astype(float)


def norm(x, db):
    loud = pyloudnorm.Meter(SR).integrated_loudness(x)
    if not np.isfinite(loud):
        raise ValueError("合成语音没有有效音量。")
    return x * 10 ** ((db - loud) / 20)


def edge(x):
    y = x.copy()
    y[:480] *= np.linspace(0, 1, 480)
    y[-1200:] *= np.linspace(1, 0, 1200)
    return y


def pace(path, limit):
    x = get(path)
    energy = signal.fftconvolve(x * x, np.ones(480) / 480, mode="same")
    nz = np.flatnonzero(energy > energy.max() * 0.00022)
    if not nz.size:
        raise ValueError("台词为空，请重新生成。")
    x = x[max(0, nz[0] - 1200) : nz[-1] + 2400]
    ratio = len(x) / SR / limit
    if 0.83 <= ratio <= 1:
        return x
    if ratio < 0.83:
        ratio = max(0.87, ratio / 0.83)
    if ratio > 1.5:
        raise ValueError("台词太长，请用更短的句子。")
    proc = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(SR),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            f"atempo={ratio:.6f}",
            "-f",
            "f32le",
            "pipe:1",
        ],
        capture_output=True,
        input=x.astype("<f4").tobytes(),
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        timeout=45,
    )
    return np.frombuffer(proc.stdout, "<f4").astype(float)


def write(path, x):
    sf.write(path, x * min(0.89 / (np.max(abs(x)) + 1e-7), 1.0), SR, subtype="PCM_24")


def line_file(work, key, clock):
    if isinstance(clock, layout.Schedule):
        groups = dialect.anchored_roles(clock.script)
        if any(key == part[1] for rows in groups.values() for part in rows):
            return work / "cafe-voices" / (key + ".wav")
    return work / (key + ".wav")


def timeline(work, total, clock=layout):
    x = np.zeros(SR * total)
    times = []
    for key, a, b in clock.slots(total):
        margin = 0.18 if clock is not layout else 0.28
        y = pace(line_file(work, key, clock), b - a - margin)
        if len(y) < 0.4 * SR or len(y) > (b - a - margin * 0.5) * SR:
            raise ValueError("单句时长不适合镜头，请精简台词后重试。")
        gap = b - a - len(y) / SR
        lead = min(0.62, gap * 0.45) if key != "punch" else max(0.10, gap - min(0.48, gap * 0.45))
        start = round((a + lead) * SR)
        x[start : start + len(y)] = edge(norm(y, -17.5))
        times.append([start / SR, (start + len(y)) / SR])
    (work / "timing.json").write_text(json.dumps(times), "utf8")
    write(work / "delivery.wav", x)


def check_performance(work, total, clock=layout):
    speech = get(work / "dialog.wav")
    limits = json.loads((work / "timing.json").read_text("utf8"))
    expected = list(clock.slots(total))
    if len(limits) != len(expected) or len(speech) != SR * total:
        raise ValueError("对白长度与镜头时间轴不一致。")
    for (key, a, b), (s, e) in zip(expected, limits, strict=True):
        samples = speech[round(s * SR) : round(e * SR)]
        if not a <= s < e <= b or len(samples) < 0.4 * SR or np.sqrt(np.mean(samples**2)) < 0.002:
            raise ValueError(f"有一段配音缺失（{a:g} 至 {b:g} 秒），请重新合成。")
    return speech


def personal_keys(clock):
    if not isinstance(clock, layout.Schedule):
        return None
    return {t["key"] for t in clock.script["turns"] if roster.primary(clock.script, t) == "me"}


def finish(work, source, total, clock=layout):
    x = get(source)
    personal = personal_keys(clock)
    if personal is not None and len(personal) < len(clock.script["turns"]):
        original = get(work / "delivery.wav")
        if abs(len(x) - len(original)) <= 0.15 * SR:
            x = np.pad(x[: len(original)], (0, max(0, len(original) - len(x))))
            for key, a, b in clock.slots(total):
                if key not in personal:
                    span = slice(round(a * SR), round(b * SR))
                    x[span] = original[span]
    limits = json.loads((work / "timing.json").read_text("utf8"))
    if abs(len(x) / SR - total) > 0.15:
        raise RuntimeError("音色转换后时长异常，请重试。")
    out = np.zeros(SR * total)
    x = signal.sosfilt(signal.butter(2, 72, fs=SR, btype="highpass", output="sos"), x)
    for (_, left, right), (s, e) in zip(clock.slots(total), limits, strict=True):
        a = int(max(left, s - 0.08) * SR)
        b = min(len(x), int(min(right, e + 0.08) * SR))
        out[a:b] = edge(norm(x[a:b], -17.3))
    write(work / "dialog.wav", out)
    speech = check_performance(work, total, clock)
    mono = signal.resample_poly(speech, 2, 3)
    mono *= min(0.90 / np.max(np.abs(mono)), 1.0)
    stereo = np.column_stack([mono, mono])
    for shot in clock.shots(total):
        part = stereo[shot.start * 32000 : (shot.start + shot.seconds) * 32000]
        sf.write(work / f"guide-{shot.key}.wav", part, 32000, subtype="PCM_16")


def run(work, name, cmd, cwd, timeout):
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        PYTHONUTF8="1",
        NO_PROXY="localhost,127.0.0.1",
    )
    env.pop("MODEL_API_KEY", None)
    with (work / (name + ".log")).open("ab") as log:
        try:
            subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=timeout,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            failed_line = work / "speech-line.txt"
            if name in ("Qwen3-TTS", "Qwen3-TTS-Base") and failed_line.is_file():
                index = failed_line.read_text("ascii")
                if index.isdigit() and len(index) <= 2:
                    raise RuntimeError(
                        f"第 {index} 句的配音时长不合适。请缩短这句或增加时长，再重新生成。"
                    ) from exc
            raise RuntimeError(
                f"{name} 运行失败，请检查显存和本机环境。详见 .runtime/sketch-jobs/{work.name}/{name}.log"
            ) from exc


def check(personal=True):
    for path, name in [
        (dialect.SPEECH_PY, "Qwen3-TTS 环境"),
        (dialect.VC_PY, "Seed-VC 环境"),
        (dialect.VC / "inference.py", "Seed-VC 程序"),
        (dialect.REFERENCE, "个人参考录音。请配置 GZ_VOICE_REFERENCE 或使用 .runtime/voice-reference.wav"),
    ]:
        if (personal or path == dialect.SPEECH_PY) and not path.is_file():
            raise FileNotFoundError(f"本机缺少{name}。请检查原安装目录。")


def generate(work, label, total, report, clock=layout):
    # A marker is written only after a subprocess and its complete output have been checked.
    personal = personal_keys(clock)
    parts = list(dialect.parts(clock.script)) if personal is not None else []
    groups = dialect.anchored_roles(clock.script) if personal is not None else {}
    revision = "cafe-v3" if groups else "v2"
    voice_ready = work / f"voice-{revision}.ready"
    delivery_ready = work / f"delivery-{revision}.ready"
    extras_ready = all(
        line_file(work, key, clock).is_file() for _, key, _, _, _, variant in parts if variant
    )
    if extras_ready and voice_ready.is_file():
        try:
            check_performance(work, total, clock)
            for shot in clock.shots(total):
                wav = work / f"guide-{shot.key}.wav"
                if sf.info(wav).frames != shot.seconds * 32000 or sf.info(wav).samplerate != 32000:
                    raise ValueError("引导音轨时长不正确。")
            return
        except (OSError, ValueError, RuntimeError):
            pass
    check(personal is None or bool(personal))
    report("2/7 · 正在合成" + label + "台词")
    if not extras_ready or not all(
        f.is_file() for f in (delivery_ready, work / "delivery.wav", work / "timing.json")
    ):
        if groups:
            dialect.reference_path()
        run(
            work,
            "Qwen3-TTS",
            [dialect.SPEECH_PY, "-B", "-u", "-X", "utf8", Path(dialect.__file__), work],
            work,
            max(420, 55 * (len(parts) or len(list(clock.slots(total))))),
        )
        if groups:
            report("2/7 · 按角色复用女声参考，逐句核对音色")
            run(
                work,
                "Qwen3-TTS-Base",
                [
                    dialect.SPEECH_PY,
                    "-B",
                    "-u",
                    "-X",
                    "utf8",
                    Path(__file__).with_name("cafe_voice.py"),
                    work,
                ],
                work,
                max(420, 90 * sum(map(len, groups.values()))),
            )
        timeline(work, total, clock)
        delivery_ready.touch()
    source = work / "delivery.wav"
    if personal is not None:
        if not personal:
            report("3/7 · 正在对齐各个角色的合成配音")
            finish(work, source, total, clock)
            voice_ready.touch()
            return
        if len(personal) != len(clock.script["turns"]):
            isolated = get(source)
            for key, a, b in clock.slots(total):
                if key not in personal:
                    isolated[round(a * SR) : round(b * SR)] = 0
            source = work / "personal-delivery.wav"
            write(source, isolated)
    report("3/7 · 正在将指定台词转换为你的音色")
    dest = work / "custom"
    dest.mkdir(exist_ok=True)
    run(
        work,
        "Seed-VC",
        [
            dialect.VC_PY,
            "-B",
            "-u",
            "-X",
            "utf8",
            "inference.py",
            "--source",
            source,
            "--target",
            dialect.REFERENCE,
            "--output",
            dest,
            "--f0-condition",
            "True",
            "--auto-f0-adjust",
            "True",
            "--semi-tone-shift",
            "0",
            "--diffusion-steps",
            "40",
            "--length-adjust",
            "1.0",
            "--inference-cfg-rate",
            "0.7",
            "--fp16",
            "True",
        ],
        dialect.VC,
        720,
    )
    ref = dialect.REFERENCE.name.split(".")[0]
    prefix = f"vc_{source.stem}_{ref}_"
    converted = [f for f in dest.glob("*.wav") if f.name.startswith(prefix)]
    if not converted:
        raise RuntimeError("未找到本次音色转换的结果，请检查 Seed-VC。")
    finish(work, max(converted, key=lambda f: f.stat().st_mtime), total, clock)
    voice_ready.touch()
