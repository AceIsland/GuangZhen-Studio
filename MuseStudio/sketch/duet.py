"""Turn a pasted routine into a local performance. Never rewrite the user's dialogue."""

import json
import os
import math
import re
from . import cafe, layout, story, roster

MODES = ("reveal", "duo")
NAMES = {"A": "左", "B": "右", "AB": "合"}
LABELS = {
    "A": ("左", "左边", "左边的你", "左边的我", "左侧", "甲", "A", "我", "逗哏", "主角", "独白"),
    "B": ("乙", "B", "另一个我", "捧哏", "分身", "搭档"),
    "C": ("丙", "C"),
    "D": ("丁", "D"),
    "right": ("右", "右边", "右边的你", "右边的我", "右侧"),
    "center": ("中", "中间", "中间的我"),
    "mid_l": ("左中", "中左"),
    "mid_r": ("右中", "中右"),
    "ABC": ("ABC", "三人", "三人齐声", "A+B+C"),
    "ABCD": ("ABCD", "四人", "四人齐声", "A+B+C+D"),
    "AB": (
        "合",
        "合说",
        "合声",
        "一起",
        "一起说",
        "齐说",
        "齐声",
        "两人",
        "两人齐声",
        "两个人",
        "两个你",
        "两人一起",
        "AB",
        "A+B",
        "同声",
        "全体",
        "大家",
        "所有人",
        "合唱",
    ),
}
LOOKUP = {name: role for role, names in LABELS.items() for name in names}
ROLE = re.compile(
    r"(?<!\w)(" + "|".join(map(re.escape, sorted(LOOKUP, key=len, reverse=True))) + r")\s*[:：]", re.I
)
HAN = r"[\u3400-\u9fff0-9a-zA-Z]"
WORKFLOW = "duet-v1"


def units(text):
    return max(1, len(re.findall(HAN, text)) - 0.8 * text.count("儿"))


def chunks(text, limit=21):
    """Split only at natural boundaries when possible, without discarding characters."""
    while len(text) > limit:
        cuts = [i + 1 for i, c in enumerate(text[:limit]) if c in "，、。！？；：,!?; " and i >= 4]
        n = cuts[-1] if cuts else min(limit, len(text) - 4)
        yield text[:n].strip()
        text = text[n:].strip()
    if text:
        yield text


def resolve_role(label, count):
    letters = roster.KEYS[:count]
    token = LOOKUP[label.upper()]
    if token == "right":
        return letters[-1]
    if token in ("mid_l", "mid_r", "center"):
        if count != (3 if token == "center" else 4):
            raise ValueError(f"当前 {count} 人没有“{label}”这个位置，请使用 {'、'.join(letters)}。")
        return "C" if token == "mid_r" else "B"
    if token == "AB" and label.upper() not in (
        "AB",
        "A+B",
        "两人",
        "两人齐声",
        "两个人",
        "两个你",
        "两人一起",
    ):
        return letters
    if token not in letters:
        raise ValueError(f"角色“{label}”还没加入，请先添加角色。")
    return token


def parse(raw, count=2, *, paired=False):
    if not isinstance(raw, str) or not 1 <= len(raw.strip()) <= 800 or "\0" in raw:
        raise ValueError("请粘贴一段 1 至 800 字的中文段子。")
    raw = raw.strip().replace("\r", "\n").replace("**", "").replace("📸", "")
    raw = re.sub(r"【[^】\n]*】|\[[^]\n]*\]|（[^）\n]*）|\([^)\n]*\)", "", raw)
    raw = re.sub(r"(?m)^\s*(?:#{1,6}\s*|[-•]\s*|\d+[.、]\s*)", "", raw)
    raw = re.sub(
        r"(?m)^[ \t]*(?:咔嚓[！!。…]*|(?:两个你|两人|两个人)(?:同时|一起)(?:扭头|看向|望向)[^\n]*)[ \t]*$",
        "",
        raw,
    )
    title = ""
    match = re.match(r"\s*《([^》\n]+)》", raw)
    if match:
        title = story.clean(match.group(1))[:20]
        raw = raw[match.end() :]
    if paired:
        raw = cafe.speakers(raw)
    # A role belongs to all sentences on its line, up to the next explicit marker.
    rows = []
    multiline = sum(bool(re.search(HAN, x)) for x in raw.splitlines()) > 1
    for line in raw.splitlines():
        parts = ROLE.split(line)
        for i in range(0, len(parts), 2):
            role = resolve_role(parts[i - 1], count) if i else None
            text = story.clean(parts[i]).strip(" \t·—-")
            if not re.search(HAN, text):
                continue
            if role or multiline:
                rows.append((role, text))
            else:
                for phrase in re.split(r"(?<=[。？！!?；;])", text):
                    if not re.search(HAN, phrase):
                        if rows and phrase.strip():
                            rows[-1] = (rows[-1][0], rows[-1][1] + phrase.strip())
                    else:
                        rows.append((None, phrase.strip()))
    if not rows:
        raise ValueError("段子里还没有可朗读的台词，试试填入示例。")
    if len(rows) == 1 and not rows[0][0]:
        text = rows[0][1]
        clauses = [s.strip() for s in re.split(r"(?<=[，,：])", text) if re.search(HAN, s)]
        if len(clauses) > 1:
            rows = [(None, s) for s in clauses]
        elif not paired and units(text) >= 6:
            split = len(text) // 2
            rows = [(None, text[:split]), (None, text[split:])]
    if len(rows) < 2 or not re.search(r"[\u3400-\u9fff]", raw):
        raise ValueError("请给两个人各写一句中文台词，或点“填入示例”。")
    return title, rows


def roles(rows, mode, count=2, *, auto_unison=True):
    letters = roster.KEYS[:count]
    first = 0 if mode == "duo" else max(0, len(rows) - count - 1)
    explicit = next((i for i, (who, _) in enumerate(rows) if who and who != "A"), None)
    if explicit is not None:
        if mode == "reveal":
            # A final unison cue alone leaves the previous unmarked lines to the whole cast.
            lead_in = count if rows[explicit][0] == letters else 1
            first = max(0, explicit - lead_in)
    elif all(who == "A" for who, _ in rows):
        raise ValueError("只有左边的台词。请给右边加一句，或用“合”标记齐声。")
    prev = None
    assigned = []
    for i, (who, text) in enumerate(rows):
        if not who:
            if i < first:
                who = "A"
            elif auto_unison and i == len(rows) - 1 and i - first >= count and explicit is None:
                who = letters
            else:
                who = letters[(letters.index(prev) + 1) % count] if prev and len(prev) == 1 else "A"
        if i >= first:
            prev = who
        assigned.append((who, text))
    if len(set("".join(who for who, _ in assigned))) < 2:
        raise ValueError("请给左、右两人各留一句台词，或加一句合说。")
    return first, assigned


def plan(text, mode, seconds=None, cast=None, template=""):
    if mode not in MODES:
        raise ValueError("请选择同框表演方式。")
    cast = roster.validate(cast)
    cafe.validate(template, mode, cast)
    paired = template == cafe.ID
    count = len(cast or roster.DEFAULT)
    title, rows = parse(text, count, paired=paired)
    first, assigned = roles(rows, mode, count, auto_unison=not paired)
    turns = []
    for i, (who, line) in enumerate(assigned):
        for part in cafe.phrases(line) if paired else chunks(line):
            if not re.search(HAN, part):
                continue
            turns.append(dict(role=who, text=part, duo=i >= first))
    if len(turns) > 24:
        raise ValueError("台词太密了，请合并短句，最多 24 句。")
    need = [max(1.02, 0.29 + units(t["text"]) / 4.8) for t in turns]
    minimum = [max(0.95, 0.19 + units(t["text"]) / 6.0) for t in turns]
    split = next(i for i, t in enumerate(turns) if t["duo"])
    first_min = max(2, math.ceil(sum(minimum[:split]))) if split else 0
    hold = cafe.HOLD if paired else 0
    last_min = max(3, math.ceil(sum(minimum[split:]) + hold))
    required = max(6, first_min + last_min)
    if required > 30:
        raise ValueError("30 秒说不完这些台词，请精简或分成两条。不会自动删掉结尾。")
    total = (
        min(30, max(required, math.ceil(sum(need) + hold)))
        if seconds in (None, "", "auto")
        else layout.duration(seconds)
    )
    if total < required:
        raise ValueError(f"这段台词至少需要 {required} 秒，请调长时长或留空自动选择。")
    reveal = 0
    if split:
        reveal = min(total - last_min, max(first_min, round(total * sum(need[:split]) / sum(need))))
    if total > max(9, math.ceil(sum(need) * 1.75)):
        raise ValueError("这段台词太短，留空让时长自动匹配，或再加几句，避免画面长时间无声。")
    for lo, hi, a, b in [(0, split, 0, reveal), (split, len(turns), reveal, total - hold)]:
        if lo == hi:
            continue
        rest = b - a - sum(minimum[lo:hi])
        cursor = a
        for i in range(lo, hi):
            end = b if i == hi - 1 else round(cursor + minimum[i] + rest * need[i] / sum(need[lo:hi]), 5)
            turns[i].update(start=cursor, end=end, key=f"line{i + 1:02d}")
            cursor = end
    script = dict(
        title=title or turns[0]["text"].rstrip("！，。…")[:16],
        heading=title,
        casting=mode,
        duration=total,
        turns=turns,
        reveal=reveal,
        **({"cast": cast} if cast else {}),
    )
    if paired:
        cafe.arrange(script, text, seconds)
    return script


def board(script):
    panels = []
    names = roster.names(script)
    count = len(roster.members(script))
    for i, shot in enumerate(layout.Schedule(script).shots(script["duration"])):
        both = shot.start >= script["reveal"]
        lines = [t for t in script["turns"] if t["key"] in shot.lines]
        caption = "\n".join(
            (names.get(t["role"], t["role"]) + " · " if both else "") + t["text"] for t in lines
        )
        panels.append(
            dict(
                title=script["title"] if not i else (f"{count} 人同框" if both else "单人口播"),
                start=shot.start,
                seconds=shot.seconds,
                caption=caption,
                prompt=script.get("shot_notes", {}).get(shot.key)
                or (f"{count} 人同框，按角色分别对口型。" if both else "主角正对镜头，讲述段子。"),
            )
        )
    return panels


def direction(script, i):
    turns = script["turns"]
    t = turns[i]
    if len(t["role"]) > 1:
        return "跟搭档异口同声接最后的包袱，略带无奈，收尾干脆。"
    if t["role"] != "A":
        return "像相声里的捧哏，干脆地接茬儿，一本正经地回应对方。"
    if not i:
        return "开场直接跟人搭话，带点儿委屈和好奇。"
    if t["duo"]:
        return "见到搭档后兴奋地打招呼，像跟熟人现场说相声。"
    return "说相声逗哏的口吻，语调有起伏，像跟熟人当面聊天。"


def group_prompt(script, retry=False):
    members = roster.members(script)
    n = len(members)
    count = {2: "TWO", 3: "THREE", 4: "FOUR"}[n]
    seats = {
        2: ["LEFT", "RIGHT"],
        3: ["LEFT", "CENTER", "RIGHT"],
        4: ["FAR LEFT", "INNER LEFT", "INNER RIGHT", "FAR RIGHT"],
    }[n]
    refs = []
    for i, (seat, member) in enumerate(zip(seats, members, strict=True), 1):
        note = " wearing the burgundy dress" if member["source"] == "red" else ""
        refs.append(f"{seat} is the person in <Picture {i}>{note}.")
    acting = (
        "Still frontal poses, parallel gaze and a subtle nod in unison."
        if retry
        else "Take turns addressing the audience, amused reactions with natural blinks and small eyebrow movements."
    )
    return (
        f"A locked frontal live action medium close group shot of exactly {count} comedy presenters in ONE shared studio. "
        f"Keep exactly {count} full faces in a horizontal row, all equally large, close shoulder to shoulder. "
        + " ".join(refs)
        + " Each matches their assigned reference face, hairstyle and clothing. Each stays in the same seat. "
        "All look directly into the lens continuously, as if reading one teleprompter. Both eyes and lips of every "
        "presenter are fully visible. Hands low, heads separate, facing forward. "
        + acting
        + " Soft front light, blue-grey wall, amber desk lamp on the left, no other people. Clean photorealistic 9:16 footage."
    )


def stage(script, shot):
    room = (
        "Portrait 9:16 live action Chinese comedy. Cozy recording studio, soft amber practical lamp "
        "on left, blue-grey backdrop and cool blue rim light. Soft frontal key light, natural skin, "
        "sharp lips and eyes. Clean original footage. "
    )
    if shot.start < script["reveal"]:
        if shot.start + shot.seconds == script["reveal"]:
            move = "Leans toward us with a conspiratorial grin and looks screen right at the very end."
            if any(
                x in "".join(t["text"] for t in script["turns"]) for x in ("相机", "自拍", "照片", "快门")
            ):
                move += " Hands make a camera gesture below the chin."
        elif not shot.start:
            move = "Starts a surprised question, gestures at self and raises eyebrows. Slow push in."
        else:
            move = "Emphatic small gestures below the chin, deadpan dry humor and a raised eyebrow."
        return (
            room
            + "Exactly one person. <Picture 1> speaks directly to us. Keep the portrait face, hairstyle, outfit and accessories. Eye-level chest-up portrait. "
            + move
        )
    if len(roster.members(script)) > 2 or any(m["source"] != "lead" for m in roster.members(script)):
        return group_prompt(script)
    turns = [t for t in script["turns"] if t["end"] > shot.start and t["start"] < shot.start + shot.seconds]
    actions = {
        "A": "The presenter on the LEFT addresses the viewer while the other smiles at the camera",
        "B": "The presenter on the RIGHT delivers a deadpan line to the viewer with a small hand gesture",
        "AB": "BOTH address the camera in unison, eyebrows raised in comic disbelief",
    }
    return room + (
        "A locked frontal medium close TWO SHOT of TWO identical twin comedy presenters, "
        "seated side by side facing straight ahead like TV news anchors reading one teleprompter. "
        "The LEFT host is the person in <Picture 1>. The RIGHT host is the identical twin from <Picture 2>. "
        "Same hairstyle and outfit from the portrait, shoulders almost touching, upper bodies in one room. "
        "Both keep looking directly INTO THE LENS from the first to the last frame. Heads stay front-facing "
        "as in passport photos. Both complete faces equally large, sharp, clearly separated, four eyes visible. "
        "Small expressive eyebrow movements, natural blinks, hands low. "
        + " Then ".join(actions[t["role"]] + "." for t in turns)
    )


def tracks(work, script):
    """One guide per performer. Keep music, foley and other voices out of the mouth inputs."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    from . import voice

    clock = layout.Schedule(script)
    sr = voice.SR
    x = voice.check_performance(work, script["duration"], clock)
    letters = roster.keys(script)
    voices = roster.voice_map(script)
    times = json.loads((work / "timing.json").read_text("utf8"))
    stems = np.zeros((len(x), len(letters)))
    for turn, (spoken_start, spoken_end) in zip(script["turns"], times, strict=True):
        s, e = round(sr * turn["start"]), round(sr * turn["end"])
        files = roster.files(script, turn)
        anchors = {}
        for role in turn["role"]:
            i = letters.index(role)
            timbre = voices[role]
            if timbre in anchors:
                # Duplicate characters get distinct attacks, using their own voice only.
                origin = stems[s:e, anchors[timbre]]
                line = resample_poly(origin, 1000, 1000 + (0, 31, 17, 42)[i])
                lag = min(e - s - len(line), round((0.023 + 0.011 * i) * sr))
                stems[s + lag : s + lag + len(line), i] = line
                continue
            anchors[timbre] = i
            if files[timbre] == turn["key"]:
                stems[s:e, i] = x[s:e]
            else:
                # Each new timbre has its own TTS line, even on a shared cue.
                line = voice.pace(
                    voice.line_file(work, files[timbre], clock), turn["end"] - turn["start"] - 0.18
                )
                if not 0.4 * sr <= len(line) <= e - s:
                    raise ValueError(f"角色 {role} 的合说台词时长异常，请增加时长。")
                offset = min(
                    e - len(line), max(s, round((spoken_start + spoken_end) * sr / 2 - len(line) / 2))
                )
                stems[offset : offset + len(line), i] = voice.edge(voice.norm(line, -17.3))
        for role in turn["role"]:
            line = stems[s:e, letters.index(role)]
            if not np.isfinite(line).all() or np.max(np.abs(line)) < 0.002:
                raise ValueError(f"角色 {role} 缺少对白，请检查本次配音。")
    for shot in clock.shots(script["duration"]):
        s = shot.start * sr
        for i, key in enumerate(letters):
            sf.write(
                work / f"{shot.key}-{key}.wav", stems[s : s + shot.seconds * sr, i], sr, subtype="PCM_24"
            )
    return stems


def check_models(native=False):
    from pathlib import Path
    from plan import ROOT

    face = Path(os.getenv("GZ_COMFY_PROFILE", Path.home() / "Documents/ComfyUI")) / "models/insightface/models/buffalo_l"
    required = [face / "det_10g.onnx", face / "1k3d68.onnx"]
    if not native:
        required.append(ROOT / ".runtime/wav2lip_gan_96.onnx")
    for file in required:
        if not file.is_file():
            raise FileNotFoundError(f"缺少本地口型模型 {file.name}。")


def native_ready(path, seconds):
    """Legacy patch renders lack an edit list. Never reuse them as native video."""
    size = 24 * seconds
    try:
        data = json.loads(path.read_text("utf8"))
        if data["version"] != roster.NATIVE_VERSION or data["frames"] != size:
            return False
        for role in "AB":
            seq = data["tracks"][role]
            if len(seq) != size or seq[0] != 0 or not all(type(i) is int and 0 <= i < size for i in seq):
                return False
            if not all(0 <= b - a <= 2 for a, b in zip(seq, seq[1:])):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return False


def render(work, folder, script, actor, report):
    from . import camera, edit, voice
    from pathlib import Path
    import sys

    native = script.get("template") == cafe.ID
    check_models(native)
    clock = layout.Schedule(script)
    total = script["duration"]
    voice.generate(work, script["dialect_label"], total, report, clock)
    if native:
        from . import save

        times = json.loads((work / "timing.json").read_text("utf8"))
        cafe.direct(script, times)
        script["foley_marks"] = cafe.effects(script, times)
        save(work / "subtitle-cues.json", cafe.captions(script))
        save(work / "script.json", script)
    stems = tracks(work, script)
    shots = clock.shots(total)
    reshot = set()
    while True:
        camera.shoot(work, script, actor, report)
        for i, shot in enumerate(shots):
            key = shot.key
            out = work / "lips" / (key + ".mp4")
            raw = work / (key + ".mp4")
            mapping = out.with_suffix(".native.json")
            reusable = not native or native_ready(mapping, shot.seconds)
            if (
                reusable
                and camera.valid(out, shot.seconds)
                and out.stat().st_mtime_ns
                >= max(raw.stat().st_mtime_ns, (work / "dialog.wav").stat().st_mtime_ns)
            ):
                continue
            people = len(roster.members(script)) if shot.start >= script["reveal"] else 1
            role = f"分别校正 {people} 人的口型" if people > 1 else "校正单人口型"
            if native:
                role = "保留原生口型，分别对齐两人对白"
            report(f"6/7 · 第 {i + 1}/{len(shots)} 镜 · {role}")
            retry = work / (key + ".retry")
            retry.unlink(missing_ok=True)
            try:
                voice.run(
                    work,
                    "NativeDuet" if native else "Wav2Lip",
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        "-X",
                        "utf8",
                        Path(__file__).with_name("lips.py"),
                        work,
                        key,
                        str(people),
                    ],
                    work,
                    max(300, 120 * people),
                )
                if not camera.valid(out, shot.seconds) or (
                    native and not native_ready(mapping, shot.seconds)
                ):
                    raise RuntimeError("口型视频校验失败，请继续原任务。")
            except RuntimeError:
                if not retry.exists():
                    raise
                index = len(list(work.glob(key + "-rejected-*.mp4")))
                raw.replace(work / f"{key}-rejected-{index}.mp4")
                if key in reshot:
                    raise RuntimeError(
                        f"第 {i + 1} 镜人脸或说话动作未通过检查。点“继续原任务”只补拍缺少的镜头。"
                    ) from None
                reshot.add(key)
                report(f"4/7 · 第 {i + 1} 镜人脸或口型未通过检查，自动补拍")
                break
        else:
            report("7/7 · 混合各角色对白、配乐和字幕，逐句核对成片")
            edit.finish(work, folder, script, stems)
            return
