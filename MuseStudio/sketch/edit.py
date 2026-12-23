"""Frame-accurate portrait assembly with locally typeset Chinese captions."""

import json
import subprocess

import av
import imageio_ffmpeg
import numpy as np
from scipy import signal

from . import layout
from .voice import SR, check_performance

from .soundtrack import mix
from .story import clean


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 576
PlayResY: 1024
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Talk,Microsoft YaHei,45,&H00FFFFFF,&H00FFFFFF,&H00181518,&H63000000,-1,0,0,0,100,100,1,0,1,2.7,1.5,5,8,8,8,1
Style: Title,Microsoft YaHei,56,&H0053D9FF,&H00FFFFFF,&H001E1921,&H65000000,-1,0,0,0,100,100,1,0,1,3.5,2,5,4,4,4,1
Style: End,Microsoft YaHei,48,&H0053D9FF,&H00FFFFFF,&H001E1921,&H60000000,-1,0,0,0,100,100,1,0,1,3,2,5,8,8,8,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
POP = r"\fscx91\fscy91\t(0,95,\fscx104\fscy104)\t(95,180,\fscx100\fscy100)\fad(10,65)"


def stamp(t, ass=True):
    scale = 100 if ass else 1000
    seconds, ticks = divmod(round(t * scale), scale)
    if ass:
        return f"0:00:{seconds:02d}.{ticks:02d}"
    return f"00:00:{seconds:02d},{ticks:03d}"


def split(text):
    if len(text) <= 10:
        return [text]
    # Prefer a clause boundary near the midpoint and keep punctuation with its clause.
    stops = "，、。？！,!?…"
    options = range(max(3, len(text) - 10), min(10, len(text) - 3) + 1)
    index = min(options, key=lambda i: (text[i] in stops, text[i - 1] not in stops, abs(i - len(text) / 2)))
    return [text[:index], text[index:]]


def baked_text(work, total, times, clock=layout):
    """Find stray model subtitles independently for every line of every shot."""
    import cv2

    kernel = np.ones((11, 11), np.uint8)
    groups = [[] for _ in times]
    seams = [0] + [(a[1] + b[0]) / 2 for a, b in zip(times, times[1:])] + [total]
    pos = 0
    for shot in clock.shots(total):
        path = work / (shot.key + ".mp4")
        if not path.is_file():
            continue
        with av.open(str(path)) as f:
            for index, frame in enumerate(f.decode(video=0)):
                t = shot.start + index / 24
                while pos + 1 < len(times) and t >= seams[pos + 1]:
                    pos += 1
                band = frame.to_ndarray(format="gray")[630:777, 16:-16]
                strokes = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, kernel)
                mask = ((strokes > 110) & (band > 180))[15:-15]
                rows = np.flatnonzero(mask.sum(axis=1) >= 25) + 645
                if len(rows) >= 10:
                    groups[pos].append((t, float(np.median(rows))))
    result = []
    for i, frames in enumerate(groups):
        if len(frames) < 3:
            result.append(None)
        else:
            center = round(float(np.median([y for _, y in frames])))
            result.append(
                (max(seams[i], frames[0][0] - 1 / 24), min(seams[i + 1], frames[-1][0] + 2 / 24), center)
            )
    return result


def captions(work, script):
    times = json.loads((work / "timing.json").read_text("utf8"))
    total = script["duration"]
    covered = baked_text(work, total, times)
    events, cues = [HEADER], []

    def event(start, end, style, y, text, size, animation):
        size = min(size, int(490 / max(len(text), 1)))
        head = f"Dialogue: 1,{stamp(start)},{stamp(end)},{style},,0,0,0,,"
        events.append(head + f"{{\\pos(288,{y})\\fs{size}{animation}}}{text}\n")

    event(0, 2.30, "Title", 105, clean(script["title"]), 56, POP)
    for i, (key, left, right) in enumerate(layout.slots(total)):
        start, end = times[i]
        start, end = max(left, start - 0.065), min(right, end + 0.14)
        if key == "punch":
            end = total
        style = "End" if key == "punch" else "Talk"
        if covered[i]:
            start = min(start, covered[i][0])
            end = max(end, covered[i][1])
            center = covered[i][2]
            events.append(
                f"Dialogue: 0,{stamp(start)},{stamp(end)},Talk,,0,0,0,,"
                rf"{{\an7\pos(22,{center - 36})\bord0\shad0\1c&H211B1A&\p1}}"
                "m 11 0 l 521 0 b 527 0 532 5 532 11 l 532 61 b 532 67 527 72 521 72 "
                "l 11 72 b 5 72 0 67 0 61 l 0 11 b 0 5 5 0 11 0\n"
            )
        text = clean(script[key])
        pos = 0
        for part in split(text):
            a = start + (end - start) * pos / len(text)
            pos += len(part)
            b = start + (end - start) * pos / len(text)
            cues.append((a, b, part))
            if covered[i]:
                event(a, b, style, center, part.rstrip("。，"), 45, r"\bord0\shad0")
            else:
                event(a, b, style, 737, part.rstrip("。，"), 45, POP if key == "punch" else r"\fad(28,28)")
    (work / "type.ass").write_text("".join(events), "utf-8-sig")
    srt = "\n\n".join(
        f"{i}\n{stamp(a, False)} --> {stamp(b, False)}\n{t}" for i, (a, b, t) in enumerate(cues, 1)
    )
    (work / "captions.srt").write_text(srt + "\n", "utf-8-sig")


def verify(path, total):
    with av.open(str(path)) as f:
        v, a = f.streams.video[0], f.streams.audio[0]
        if (
            (v.width, v.height, v.average_rate, v.frames, v.duration * v.time_base)
            != (1080, 1920, 24, 24 * total, total)
            or abs(float(a.duration * a.time_base) - total) > 0.025
            or a.sample_rate != 48000
            or sum(1 for _ in f.decode(video=0)) != 24 * total
        ):
            raise RuntimeError("成片未通过画面帧数或音画时长校验，请继续原任务。")


def verify_dialogue(path, work, total, clock=layout):
    """Require the encoded mix to contain each actual spoken cue, not just music."""
    with av.open(str(path)) as f:
        audio = np.concatenate([frame.to_ndarray().mean(axis=0) for frame in f.decode(audio=0)])
    source = check_performance(work, total, clock)
    spans = json.loads((work / "timing.json").read_text("utf8"))
    scores = []
    for a, b in spans:
        start, end = round(a * SR), round(b * SR)
        ref, decoded = source[start:end], audio[start:end].astype(float)
        if len(decoded) != len(ref):
            raise RuntimeError("成片对白未完整编码，请继续原任务。")
        # Allow a few milliseconds of codec alignment variation.
        corr = signal.correlate(decoded, ref, mode="full", method="fft")
        center = len(ref) - 1
        norm = np.linalg.norm(ref) * np.linalg.norm(decoded)
        score = float(np.max(corr[center - 240 : center + 241]) / max(norm, 1e-10))
        if not np.isfinite(score) or score < 0.45:
            raise RuntimeError(f"成片 {a:.1f} 至 {b:.1f} 秒缺少对应人声，请继续原任务。")
        scores.append(round(score, 4))
    (work / "audio-check.json").write_text(
        json.dumps(dict(seconds=total, spoken=spans, correlation=scores)), "utf8"
    )


def finish(work, folder, script, stems=None):
    if stems is not None:
        from . import duet_edit

        clock = layout.Schedule(script)
        duet_edit.mix(work, script, stems)
        duet_edit.captions(work, script, clock)
    else:
        clock = layout
        mix(work, script)
        captions(work, script)
    args = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-nostdin", "-hide_banner", "-loglevel", "warning"]
    total = script["duration"]
    takes = clock.shots(total)
    n = len(takes)
    prefix = "lips/" if stems is not None else ""
    for media in [prefix + s.key + ".mp4" for s in takes] + ["master.wav"]:
        args += ["-i", media]
    filters = "".join(f"[{i}:v]setpts=N/(24*TB),setsar=1[v{i}];" for i in range(n))
    filters += "".join(f"[v{i}]" for i in range(n))
    filters += f"concat=n={n}:v=1:a=0,setpts=N/(24*TB),scale=1080:1920:flags=lanczos,setsar=1,format=yuv420p,ass=type.ass[v]"
    args += [
        "-filter_complex",
        filters,
        "-map",
        "[v]",
        "-map",
        f"{n}:a:0",
        "-c:v",
        "libx264",
        "-threads",
        "8",
        "-preset",
        "fast",
        "-crf",
        "16",
        "-r",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-ar",
        "48000",
        "-t",
        str(total),
        "-metadata",
        "title=" + clean(script["title"]),
        "-metadata",
        "comment=光帧 · AI 合成短剧",
        "-movflags",
        "+faststart",
        "preview.mp4",
    ]
    with (work / "edit.log").open("ab") as log:
        try:
            subprocess.run(
                args,
                cwd=work,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=240,
            )
        except subprocess.SubprocessError as exc:
            raise RuntimeError("合成出错，请查看本次任务的 edit.log 后继续。") from exc
    verify(work / "preview.mp4", total)
    verify_dialogue(work / "preview.mp4", work, total, clock)
    (work / "captions.srt").replace(folder / "captions.srt")
    (work / "preview.mp4").replace(folder / "final.mp4")
