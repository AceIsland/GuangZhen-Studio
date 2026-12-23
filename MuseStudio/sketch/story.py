"""Local Ollama screenplay, with bounded speech and separate visual directions."""

import json
import os
from pathlib import Path
import re
import subprocess
import time

import requests

from plan import MODEL, OLLAMA, session
from .dialect import DIALECTS


from . import layout

EFFECTS = ("slide", "bowl", "kibble", "swish", "bell", "knock")


def fields(seconds):
    names = dict(title=12, scene=165)
    for shot in layout.shots(seconds):
        names[shot.key] = 135
        for key in shot.lines:
            names[key] = 18
    names["effect"] = 12
    return names


def schema(seconds):
    keys = fields(seconds)
    return dict(
        type="object",
        required=list(keys),
        additionalProperties=False,
        properties={
            key: dict(type="string", enum=list(EFFECTS)) if key == "effect" else dict(type="string")
            for key in keys
        },
    )


def ready(api):
    def tags():
        response = api.get(OLLAMA + "/tags", timeout=4, allow_redirects=False)
        response.raise_for_status()
        return response.json()["models"]

    try:
        models = tags()
    except requests.ConnectionError:
        exe = Path.home() / "AppData/Local/Programs/Ollama/ollama.exe"
        if not exe.is_file():
            raise RuntimeError("请启动本机 Ollama 后继续原任务。") from None
        env = dict(os.environ, OLLAMA_NO_CLOUD="1", OLLAMA_HOST="127.0.0.1:11434")
        env.pop("MODEL_API_KEY", None)
        subprocess.Popen(
            [exe, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        for _ in range(35):
            time.sleep(0.5)
            try:
                models = tags()
                break
            except requests.ConnectionError:
                pass
        else:
            raise RuntimeError("本机 Ollama 没有响应，请启动后继续原任务。")
    if not any(
        m.get("name") == MODEL and not m.get("remote_host") and not m.get("remote_model") for m in models
    ):
        raise RuntimeError(f"本机 Ollama 缺少离线模型 {MODEL}。")


def clean(value):
    if not isinstance(value, str):
        raise ValueError("缺少文字")
    return re.sub(r"[\x00-\x1f\x7f{}\\<>《》「」“”\"]", "", value).strip()


def validate(raw, seconds):
    if not isinstance(raw, dict):
        raise ValueError("请返回 JSON 对象")
    out = {}
    slots = {key: layout.capacity(b - a) for key, a, b in layout.slots(seconds)}
    for k, limit in fields(seconds).items():
        text = clean(raw.get(k))
        if not text or len(text) > limit:
            raise ValueError(f"{k} 请写 1 到 {limit} 字")
        if k in slots:
            count = len(re.findall(r"[\u3400-\u9fff0-9a-zA-Z]", text))
            if not 3 <= count <= slots[k] or not re.search(r"[\u3400-\u9fff]", text):
                raise ValueError(f"{k} 应有 3 至 {slots[k]} 个汉字")
        elif k not in ("title", "effect") and text[-1] not in "！？，。" and len(text) < limit:
            text += "。"
        out[k] = text
    if out["effect"] not in EFFECTS:
        raise ValueError("音效无效")
    return out


def fixed_lines(idea):
    """Allow an optional pair of quoted lines, without requiring a screenplay form."""
    fixed = {}
    pair = re.search(r'台词[：: ]*\s*[“"]([^”"]+)[”"]\s*[，、,]?\s*[“"]([^”"]+)[”"]', idea)
    ending = re.search(r'结尾字幕[：: ]*\s*[“"]([^”"]+)[”"]', idea)
    if pair:
        fixed["intro"], fixed["line"] = pair.groups()
    if ending:
        fixed["punch"] = ending.group(1)
    return fixed


def write_script(idea, dialect, seed, seconds):
    fixed = fixed_lines(idea)
    rules = (
        f"你是竖屏生活喜剧编剧。按用户创意写{seconds}秒单场景短剧。照片中的主角是唯一说话的人。"
        "用第一人称，全程都要有自然口语对白，后半段继续说，最后一句是主角亲口说出的笑点。"
        "只输出指定字段的中文 JSON。不得添加无关的动物、人物和动作。"
        + DIALECTS[dialect]["words"]
        + "title 为4到8字悬念标题，scene 约40字说明固定地点、光线和主体位置，别提前露出反转的道具。"
        "动作字段只写画面，不写时间和台词。主角脸部、嘴唇清楚可见，别假设性别发型服装。"
        "每镜的台词字段都要有实际说出口的中文短句，各不重复，不写角色名、括号或场景说明。"
        "动作和说话不冲突。咀嚼喝水等动作只在停顿时进行。"
        "effect 从 slide 滑动、bowl 陶瓷、kibble 颗粒、swish 快速移动、bell 提示音、knock 敲击选一个英文名。"
    )
    for shot in layout.shots(seconds):
        purpose = {"opening": "建立情境", "reaction": "做出反转动作", "ending": "笑点和表情收尾"}.get(
            shot.key, "发展剧情"
        )
        rules += f"\n{shot.key} 为第{shot.start}至{shot.start + shot.seconds}秒的动作描述，{purpose}。"
        size = round(3.45 * shot.seconds / len(shot.lines))
        for k in shot.lines:
            rules += f"{k} 为这段的台词，约{size - 1}至{size}个汉字，" + (
                "是口头包袱。" if k == "punch" else "承接上文。"
            )
    rules += "\n用户如有指定台词或结尾字幕，请照录到相应台词中，其他句子自然补全，不要提前说出结尾。"
    with session() as api:
        try:
            ready(api)
            correction = ""
            for attempt in range(3):
                messages = [
                    dict(role="system", content=rules + correction),
                    dict(role="user", content=idea),
                ]
                response = api.post(
                    OLLAMA + "/chat",
                    json=dict(
                        model=MODEL,
                        messages=messages,
                        stream=False,
                        keep_alive=0,
                        format=schema(seconds),
                        options=dict(
                            num_ctx=4096, num_predict=1800, seed=seed + attempt, temperature=0.46
                        ),
                    ),
                    timeout=(5, 240),
                    allow_redirects=False,
                )
                response.raise_for_status()
                try:
                    raw = json.loads(response.json()["message"]["content"])
                    if fixed and isinstance(raw, dict):
                        # Leave the model's shorter adaptation in place if the provided
                        # dialogue would not fit the selected duration.
                        try:
                            return dict(
                                validate({**raw, **fixed}, seconds),
                                dialect=dialect,
                                seed=seed,
                                duration=seconds,
                            )
                        except ValueError:
                            pass
                    return dict(validate(raw, seconds), dialect=dialect, seed=seed, duration=seconds)
                except (KeyError, TypeError, ValueError) as exc:
                    correction = "\n请缩短文字，特别注意：" + str(exc)[:90]
            raise ValueError("本机生成的台词长度或格式多次不合要求，请精简创意后重试。")
        except (requests.RequestException, KeyError) as exc:
            raise RuntimeError("本地分镜服务异常，请检查 Ollama 并继续原任务。") from exc


def shots(script):
    result = []
    for i, shot in enumerate(layout.shots(script["duration"])):
        result.append(
            dict(
                title=script["title"]
                if i == 0
                else {"reaction": "反转", "ending": "收尾"}.get(shot.key, f"发展 {i}"),
                prompt=script["scene"] + script[shot.key],
                caption=" ".join(script[k] for k in shot.lines),
                start=shot.start,
                seconds=shot.seconds,
            )
        )
    return result
