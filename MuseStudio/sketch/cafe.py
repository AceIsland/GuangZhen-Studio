"""Two seated performers in one cafe. All timing is relative to this project's lines."""

import re
from . import layout, roster

ID = "cafe"
NAME = "咖啡厅双人同框"
HOLD = 0.5
EXAMPLE = """《八千八的恋爱培训班》
A：我花八千八报了个恋爱培训班，约不出姑娘来，全额退款！
B：嚯！那您拿我练练呗。
A：第一步，夸人！您这身儿红裙子，忒漂亮了！
B：谢谢！第二步呢？
A：找共同点。咱俩呀，眼光都挺高！
B：这您怎么看出来的？
A：我瞧上您了，您没瞧上我。
B：那您打算约我上哪儿啊？
A：陪我退钱去呗……
B：成啊！走！
A：哎？我这算约出来了？
B：校长，八千八保住了。下一位！"""
# Authored beats for the included example only. New routines use the automatic schedule.
EXAMPLE_ENDS = (2.83, 5.36, 7.27, 10.86, 12.36, 15.15, 17.06, 19.65, 21.9, 23.5, 24.62, 26.65, 29.49)
MONEY = re.compile(
    "块钱|\\d+元|八千八|退钱|退款|工资|发钱|奖金|收费|买单|结账|到账|收款|罚款|饭钱|转账|余额|支付"
)
RADIO = re.compile("耳麦|耳机|对讲机|收到收到|报告总部|呼叫|校长，八千八")
SEATS = {"A": "LEFT", "B": "RIGHT", "AB": "BOTH"}
ROOM = (
    "Vertical 9:16 photorealistic live-action cafe sitcom. One steady eye-level medium close two-shot of "
    "exactly TWO people seated shoulder to shoulder behind one small walnut cafe table. "
    "The person on screen LEFT matches <Picture 1>. The person on screen RIGHT matches <Picture 2>. "
    "Preserve each distinct face, hairstyle, clothing, accessories and original appearance separately. "
    "Warm intimate cafe, amber pendant bokeh against a deep midnight blue wall, soft daylight on both faces, "
    "two small white coffee cups low on the table. Locked camera, both stay in their seats and fully in frame, "
    "chest up, faces equally large and clearly separated. Both faces nearly frontal, eye glances only, hands "
    "low, eyes and lips unobstructed. Keep a narrow clear gap between their heads. "
    "Follow the dialogue audio. Only the named speaker articulates each line. The listener reacts with "
    "eyes and brows, lips at rest. No background people, graphic overlays, captions or lettering. "
)


def validate(template, mode, cast):
    if template not in ("", ID):
        raise ValueError("请选择工作台内的短剧模板。")
    if template == ID and (
        mode != "duo" or not cast or len(cast) != 2 or cast[1]["source"] not in ("upload", "red")
    ):
        raise ValueError("咖啡厅模板需要两位全程同框的角色，请为 A 和 B 分别选择照片和音色。")


def speakers(raw):
    # Avoid interpreting a reported question such as “老板问我：...” as a new cue.
    tags = {
        "男": "A",
        "男生": "A",
        "男方": "A",
        "他": "A",
        "女": "B",
        "女生": "B",
        "女方": "B",
        "她": "B",
        "美女": "B",
        "红裙美女": "B",
        "红裙搭档": "B",
    }
    return re.sub(r"(?<!\w)(" + "|".join(tags) + r")\s*[:：]", lambda m: tags[m[1]] + "：", raw)


def phrases(text, limit=21):
    """Divide long speech on a balanced punctuation break without changing the speaker."""
    end = "，、。！？；：,!?; "
    while len(text) > limit:
        target = len(text) / ((len(text) + limit - 1) // limit)
        cuts = [i for i, c in enumerate(text[:limit], 1) if c in end and 4 <= i <= len(text) - 3]
        if limit == 11:
            sentences = [i for i in cuts if text[i - 1] in "。！？?!" and len(text) - i <= limit]
            prices = [
                m.end()
                for m in re.finditer(r"[零〇一二两三四五六七八九十百千万亿\d]{2,}(?:块钱|元|块)?", text)
                if 3 <= m.end() <= limit and 3 <= len(text) - m.end() <= limit
            ]
            cuts = sentences or cuts or prices
        pos = min(cuts, key=lambda i: abs(i - target)) if cuts else round(target)
        # Do not strand punctuation or split a written price in a caption.
        while pos > 3 and text[pos - 1].isdigit() and text[pos].isdigit():
            pos -= 1
        while pos < len(text) and text[pos] in "。？！…，；.,!?":
            pos += 1
        yield text[:pos]
        text = text[pos:]
    if text:
        yield text


def delivery(t, index, last, voices):
    text = t["text"]
    if t["role"] == "AB":
        return "跟搭档默契地一起说，咬字清楚，同步收尾。"
    tone = {"serena": "嗓音温柔，语气自然。", "vivian": "声音明快。", "uncle_fu": "沉稳松弛。"}.get(
        voices[t["role"]], ""
    )
    if RADIO.search(text):
        return tone + "忽然收起笑意，像通过耳麦简短汇报，语气干练，最后一句单独说清。"
    if last:
        return tone + "一本正经地揭开笑点，逗号处稍顿，最后几个字清楚利落。"
    if not index:
        return tone + "像坐在咖啡厅跟熟人开聊，认真又有点得意，开场直接。"
    if "？" in text or "?" in text:
        return tone + "顺着对方的话好奇地追问，尾音微扬，像当面聊天。"
    if "退钱" in text or "没瞧上" in text:
        return tone + "带点自嘲，前半句得意，后半句突然泄气。"
    if "！" in text or "!" in text:
        return tone + "带着笑意爽快地接话，语气轻快。"
    return tone + "自然接茬儿，轻松又有点俏皮，像跟熟人当面聊天。"


def blocking(t, final):
    seat = SEATS[t["role"]]
    if seat == "BOTH":
        return "Both speak together, a small coordinated nod.", "两人齐声接话"
    other = "RIGHT" if seat == "LEFT" else "LEFT"
    text = t["text"]
    if RADIO.search(text):
        return (
            f"{seat} discreetly touches the outer ear with a fingertip, lips clear, reporting into a hidden "
            f"earpiece, suddenly businesslike. {other} looks stunned.",
            "抬手按住耳麦，搭档愣住",
        )
    if final:
        return (
            f"{seat} delivers the punchline with a straight face. {other} stops smiling, eyes widen "
            "in comic disbelief. Hold the reaction.",
            "一本正经抖包袱，搭档愣住",
        )
    if "漂亮" in text or "夸人" in text:
        return f"{seat} straightens up for a compliment. {other} smiles.", "坐直了夸人，搭档微笑"
    if "退钱" in text or "没瞧上" in text:
        return f"{seat} gives a self-deprecating smile. {other} tries not to laugh.", "自嘲，搭档忍笑"
    if re.search("[?？]", text):
        return f"{seat} raises one eyebrow to ask a question. {other} listens.", "挑眉追问"
    return f"{seat} speaks with a wry smile. {other} listens with lips at rest.", "笑着接话"


def arrange(script, raw, seconds):
    turns = script["turns"]
    demo = raw.strip().replace("\r\n", "\n") == EXAMPLE
    if demo and seconds in ("", None, "auto"):
        script["duration"] = 30
    if demo and script["duration"] == 30 and len(turns) == len(EXAMPLE_ENDS):
        for t, a, b in zip(turns, (0, *EXAMPLE_ENDS[:-1]), EXAMPLE_ENDS, strict=True):
            t.update(start=a, end=b)
    script.update(template=ID, freeze=script["duration"] - HOLD)
    if demo:
        script["closing_card"] = "全是托儿！"
    voices = roster.voice_map(script)
    for i, turn in enumerate(turns):
        turn["instruction"] = delivery(turn, i, turn is turns[-1], voices)
    direct(script)


def direct(script, times=None):
    """Use measured delivery times for filming, estimated ones for the draft storyboard."""
    turns = script["turns"]
    if times is None:
        times = [(t["start"], t["end"]) for t in turns]
    cues, retries, notes = {}, {}, {}
    for shot in layout.Schedule(script).shots(script["duration"]):
        moves, actions, speaking = [], [], []
        for t, (start, end) in zip(turns, times, strict=True):
            if end <= shot.start or start >= shot.start + shot.seconds:
                continue
            cue, note = blocking(t, t is turns[-1])
            at = max(0, start - shot.start)
            until = min(shot.seconds, end - shot.start)
            span = f"{at:.2f}-{until:.2f}s"
            seat = SEATS[t["role"]]
            who = "BOTH speak." if seat == "BOTH" else f"Only {seat} speaks."
            speaking.append(f"{span} {who}")
            moves.append(f"{speaking[-1]} {cue}")
            actions.append(roster.names(script)[t["role"]] + " · " + note)
        cues[shot.key] = ROOM + " ".join(moves) + " Natural blinks and expressions."
        retries[shot.key] = (
            ROOM
            + (
                "Both faces stay entirely frontal. Small eyebrow movement only, hands below the frame. "
                "The silent listener keeps lips at rest. Gentle dry humor."
            )
            + " "
            + " ".join(speaking)
        )
        notes[shot.key] = "咖啡厅双人同框，" + "，".join(actions) + "。"
    script.update(shot_directions=cues, retry_directions=retries, shot_notes=notes)


def effects(script, times):
    """Place each sound around the measured speech, independent of the number of takes."""
    text = "".join(t["text"] for t in script["turns"])
    end = times[-1][1]
    marks = [["till" if MONEY.search(text) else "boing", min(end + 0.025, script["duration"] - 0.48)]]
    if RADIO.search(script["turns"][-1]["text"]):
        marks.append(["comm", times[-2][1] + 0.015])
    if end >= 10 and len(times) >= 4:
        candidates = [(i, b) for i, (_, b) in enumerate(times[:-2]) if end * 0.36 < b < end * 0.79]
        if candidates:
            i, b = min(candidates, key=lambda pair: abs(pair[1] - end * 0.66))
            marks.append(["boing", b + min(0.10, (times[i + 1][0] - b) * 0.35)])
    return marks


def captions(script):
    # The editor searches for the quiet break nearest each split in the actual voice track.
    result = {"caption_y": 644, "emphasis": {}}
    for t in script["turns"]:
        text = t["text"]
        parts = list(phrases(text, 11))
        if len(parts) == 1 and re.search("[，。！？!?]", text[3:-3]) and len(text) >= 9:
            at = next(i + 1 for i, c in enumerate(text) if c in "，。！？!?" and 3 <= i < len(text) - 3)
            parts = [text[:at], text[at:]]
        result[t["key"]] = {"parts": parts}
        for part in parts:
            clean = part.rstrip("。，,；;") or part
            # Highlight a whole clause or a price, never an arbitrary suffix of a word.
            price = re.search(r"[零〇一二两三四五六七八九十百千万亿\d]{2,}(?:块钱|元|块)?", clean)
            clause = re.split(r"[，,。！？!?；;：、…]", clean.rstrip("！？!?…"))[-1]
            result["emphasis"][clean] = price[0] if price else clause or clean
    return result
