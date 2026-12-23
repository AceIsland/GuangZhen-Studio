"""Stereo blocking and captions for one performer playing both sides of a routine."""

import json
import re
import numpy as np
import soundfile as sf
from scipy import signal
from . import edit, foley, voice, roster
from .voice import SR
from .duet import chunks


def flashes(script, times):
    result = []
    if script["reveal"]:
        result.append(script["reveal"] - 0.125)
    if len(script["turns"][-1]["role"]) > 1 and not script.get("template"):
        a = times[-2][1]
        b = times[-1][0]
        result.append(max(a - 0.01, (a + b) * 0.5 - 0.095))
    return result


def shutter(rng):
    x = np.zeros_like(foley.timeline(0.29))
    u = foley.timeline(0.118)
    for dt, scale, amp in [
        (0, 1.22, 0.76),
        (0.009, 1.48, 0.42),
        (0.020, 0.93, 1),
        (0.084, 0.76, 0.87),
        (0.093, 1.4, 0.38),
        (0.105, 0.81, 0.32),
    ]:
        hits = foley.partials(
            u,
            [
                (330 * scale, 0.49, 0.012),
                (995 * scale, 0.36, 0.007),
                (1840 * scale, 0.23, 0.005),
                (4214 * scale, 0.23, 0.015),
                (6892 * scale, 0.16, 0.008),
            ],
        )
        hits += foley.grain(rng, u, 520, 12500) * 0.91 * np.exp(-u / 0.0057)
        foley.add(x, dt, amp * hits * (1 - np.exp(-u / 0.0002)))
    foley.add(x, 0.106, 0.16 * foley.grain(rng, u, 3600, 7000) * np.exp(-u / 0.023))
    return x


def stereo(script, stems):
    letters = roster.keys(script)
    voices = roster.voice_map(script)
    locations = np.linspace(-1, 1, len(letters))
    out = np.zeros((len(stems), 2))
    for turn in script["turns"]:
        s, e = round(SR * turn["start"]), round(SR * turn["end"])
        n = len(turn["role"])
        anchor = next(k for k in turn["role"] if voices[k] == roster.primary(script, turn))
        for role in turn["role"]:
            i = letters.index(role)
            pan = locations[i] * (0.32 if n > 1 else 0.23) if turn["duo"] else 0
            gain = 1 if n == 1 else 0.69 if role == anchor else 0.56 / np.sqrt(n - 1)
            out[s:e] += stems[s:e, i : i + 1] * np.sqrt([1 - pan, 1 + pan]) * gain
    return out


def register(rng):
    """Two mechanical key strikes and a brass bell with a short drawer rattle."""
    x = foley.timeline(0.74) * 0
    tick = foley.timeline(0.09)
    for dt, level, pitch in ((0, 0.66, 280), (0.041, 0.55, 450), (0.096, 0.3, 520), (0.22, 0.23, 170)):
        click = foley.grain(rng, tick, 740, 8700) * np.exp(-tick / 0.009)
        click += foley.partials(tick, [(pitch, 0.87, 0.015), (pitch * 3.1, 0.56, 0.009)])
        foley.add(x, dt, level * click)
    t = foley.timeline(0.64)
    ring = foley.partials(
        t,
        [
            (1528, 1, 0.26),
            (1531, 0.51, 0.23),
            (3222, 0.48, 0.147),
            (4359, 0.18, 0.082),
            (6170, 0.08, 0.044),
        ],
    )
    foley.add(x, 0.086, ring * (1 - np.exp(-t / 0.0015)))
    return x


def earpiece(rng):
    t = foley.timeline(0.145)
    hiss = foley.grain(rng, t, 1800, 6700) * np.exp(-t / 0.03)
    tone = np.sin(2 * np.pi * 1160 * t) * np.clip(np.minimum(t, 0.082 - t) / 0.008, 0, 1)
    return 0.4 * hiss + tone


def mix(work, script, stems):
    rng = np.random.default_rng(script["seed"])
    times = json.loads((work / "timing.json").read_text("utf8"))
    out = stereo(script, stems)
    mono = out.mean(1)
    for i in range(2):
        h = rng.normal(size=round(SR * 0.31)) * np.exp(-np.arange(round(SR * 0.31)) / (SR * 0.042))
        h[: round(SR * 0.015)] = 0
        h /= np.linalg.norm(h)
        h[round((0.018 + i * 0.006) * SR)] += 0.54
        out[:, i] += 0.039 * signal.fftconvolve(mono, h)[: len(mono)]
        out[:, i] += 0.0009 * foley.grain(rng, np.arange(len(mono)), 160, 2850)

    def sound(t, x, db, pan=0):
        first = round(t * SR)
        n = min(len(x), len(mono) - first)
        out[first : first + n] += (
            10 ** (db / 20) * (x[:n, None] / max(1e-5, np.max(abs(x)))) * np.sqrt([1 - pan, 1 + pan])
        )

    def pick(t, n, db):
        sound(t, foley.pluck(rng, 440 * 2 ** ((n - 69) / 12), 0.76, 0.155, color=1.08), db, 0.16)

    pick(0.013, 50, -20)
    pick(0.084, 57, -23)
    last_pick = 0
    for i, (_, e) in enumerate(times[:-1]):
        if script.get("foley_marks") and (
            e - last_pick < 3.1 or any(abs(e - mark[1]) < 1.15 for mark in script["foley_marks"])
        ):
            continue
        if e >= (script["reveal"] or times[-2][0]) - 0.36:
            break
        last_pick = e
        pick(e + 0.015, (69, 64, 62, 57, 52)[i % 5], -24)
        if times[i + 1][0] - e > 0.29:
            pick(e + 0.136, (71, 62, 57, 55, 50)[i % 5], -25)
    for t in flashes(script, times):
        sound(t, shutter(rng), -10, 0.16)
    if script.get("foley_marks"):
        sounds = {
            "till": (register, -11, 0),
            "comm": (earpiece, -23, 0.4),
            "boing": (foley.dong, -17, -0.23),
        }
        for cue, time in script["foley_marks"]:
            if cue in sounds and 0 <= time < script["duration"]:
                fn, level, pan = sounds[cue]
                sound(time, fn(rng), level, pan)
    else:
        pick(min(script["duration"] - 0.135, times[-1][1] + 0.03), 43, -19)
    out[:400] *= np.linspace(0, 1, 400)[:, None]
    out[-2100:] *= np.linspace(1, 0, 2100)[:, None]
    out = voice.norm(out, -16.3)
    out = np.sign(out) * np.where(
        abs(out) > 0.69, 0.69 + 0.21 * np.tanh((abs(out) - 0.69) / 0.21), abs(out)
    )
    sf.write(work / "master.wav", out, SR, subtype="PCM_24")


def cut_points(wav, text, start, end, breaks=None):
    """Find a short low-energy break near each long caption's natural split."""
    parts = breaks if breaks and "".join(breaks) == text else list(chunks(text, 11))
    points = [start]
    for i in range(1, len(parts)):
        fraction = sum(len(p) for p in parts[:i]) / len(text)
        mid = start + (end - start) * fraction
        lo = max(points[-1] + 0.22, mid - 0.16)
        hi = min(end - (len(parts) - i) * 0.22, mid + 0.16)
        if lo >= hi:
            return [text], [start, end]
        block = wav[round(lo * SR) : round(hi * SR)]
        size = SR // 100
        if len(block) > size * 2:
            rms = np.mean(block[: len(block) // size * size].reshape(-1, size) ** 2, 1)
            mid = lo + (0.5 + np.argmin(rms)) / 100
        points.append(mid)
    return parts, points + [end]


def captions(work, script, clock):
    times = json.loads((work / "timing.json").read_text("utf8"))
    total = script["duration"]
    mask = edit.baked_text(work, total, times, clock)
    wav = voice.get(work / "dialog.wav")
    events = [edit.HEADER]
    cues = []
    cue_file = work / "subtitle-cues.json"
    manual = json.loads(cue_file.read_text("utf8")) if cue_file.is_file() else {}
    closing_at = min(total - 0.5, times[-1][1] + 0.04)

    def put(a, b, layer, txt, style="Talk"):
        events.append(f"Dialogue: {layer},{edit.stamp(a)},{edit.stamp(b)},{style},,0,0,0,," + txt + "\n")

    def rect(a, b, x, y, w, h, props, layer=0):
        put(a, b, layer, rf"{{\an7\pos({x},{y})\bord0\shad0{props}\p1}}m 0 0 l {w} 0 {w} {h} 0 {h} 0 0")

    if script.get("heading"):
        title = script["heading"]
        put(
            0,
            min(2.1, times[0][1] + 0.15),
            1,
            rf"{{\pos(288,69)\fs{min(50, 480 // len(title))}{edit.POP}}}" + title,
            "Title",
        )
    for t in flashes(script, times):
        if script["reveal"] and t < script["reveal"]:
            for x in (33, 543):
                for y in (98, 880):
                    prop = r"\1c&HFFFFFF&\alpha&H36&\fad(40,4)"
                    rect(max(0.01, t - 0.98), t, x if x < 200 else x - 33, y, 36, 3, prop, 2)
                    rect(max(0.01, t - 0.98), t, x, y if y < 400 else y - 33, 3, 36, prop, 2)
        rect(t, t + 0.19, -4, -4, 584, 1032, r"\1c&HFFFFFF&\alpha&H35&\fad(25,157)", 4)
    seams = [0] + [(a[1] + b[0]) * 0.5 for a, b in zip(times, times[1:])] + [total]
    for i, (turn, (start, end)) in enumerate(zip(script["turns"], times, strict=True)):
        a, b = max(seams[i], start - 0.06), min(seams[i + 1], end + 0.15)
        last = i == len(times) - 1
        if last and not script.get("closing_card"):
            b = total
        y = max(110, min(860, int(manual.get("caption_y", 735))))
        if mask[i]:
            x1, x2, y = mask[i]
            a, b = min(a, x1), max(b, x2)
            rect(a, b, 17, y - 36, 542, 72, r"\1c&H211B1A&")
        if last and script.get("closing_card"):
            b = min(b, closing_at)
        cue = manual.get(turn["key"], {})
        parts, points = cut_points(wav, turn["text"], a, b, cue.get("parts"))
        cuts = cue.get("cuts", [])
        if len(cuts) == len(parts) - 1 and all(a < x < b for x in cuts) and cuts == sorted(set(cuts)):
            points = [a, *cuts, b]
        for j, txt in enumerate(parts):
            left, right = points[j : j + 2]
            cues.append(f"{len(cues) + 1}\n{edit.stamp(left, False)} --> {edit.stamp(right, False)}\n{txt}")
            text = txt.rstrip("。，,；;") or txt
            accent = {"A": "53D9FF", "B": "FFEC83", "C": "CDA1FF", "D": "A6F68C"}.get(
                turn["role"], "53D9FF"
            )
            highlight = manual.get("emphasis", {}).get(text)
            tail = re.search(re.escape(highlight), text) if highlight else None
            if not tail:
                tail = re.search(r"[\u3400-\u9fff\w]{1,4}(?=[^\w]*$)", text)
            size = min(54 if last else 47, int(506 / max(1, len(text))))
            if tail:
                text = (
                    text[: tail.start()]
                    + "{\\c&H"
                    + accent
                    + "&}"
                    + tail[0]
                    + r"{\c&HFFFFFF&}"
                    + text[tail.end() :]
                )
            effect = edit.POP if last and not j else r"\fad(12,24)"
            if last:
                effect = effect.replace(r"\fad(10,65)", r"\fad(10,0)")
            put(left, right, 2, rf"{{\pos(288,{y})\fs{size}\bord3\shad1.4{effect}}}" + text)
    if script.get("closing_card"):
        card = edit.clean(script["closing_card"])[:10]
        at = closing_at
        put(
            at,
            total,
            5,
            rf"{{\pos(288,675)\frz5\fs{min(81, 470 // max(1, len(card)))}\bord5\shad3"
            r"\fscx133\fscy133\t(0,90,\fscx94\fscy94)\t(90,158,\fscx100\fscy100)}" + card,
            "End",
        )
        cues.append(f"{len(cues) + 1}\n{edit.stamp(at, False)} --> {edit.stamp(total, False)}\n{card}")
    (work / "type.ass").write_text("".join(events), "utf-8-sig")
    (work / "captions.srt").write_text("\n\n".join(cues) + "\n", "utf-8-sig")
