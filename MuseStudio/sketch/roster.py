"""Shared casting rules for the web app, the standalone voice process and the editor."""

KEYS = "ABCD"
NATIVE_VERSION = 1
PLACES = {2: ("左", "右"), 3: ("左", "中", "右"), 4: ("左", "左中", "右中", "右")}
VOICES = {
    "me": "我的音色",
    "serena": "温柔女声",
    "vivian": "明亮女声",
    "host": "方言男声",
    "uncle_fu": "沉稳男声",
}
DEFAULT = ({"source": "lead", "voice": "me"},) * 2


def validate(cast):
    if cast is None:
        return None
    if not isinstance(cast, list) or len(cast) not in PLACES:
        raise ValueError("同框人数请选择 2 至 4 人。")
    for i, member in enumerate(cast):
        if not isinstance(member, dict) or set(member) != {"source", "voice"}:
            raise ValueError("角色设置不完整。")
        if member["source"] not in ("lead", "upload", "red") or (not i and member["source"] != "lead"):
            raise ValueError("请为角色选择有效照片。")
        if not isinstance(member["voice"], str) or member["voice"] not in VOICES:
            raise ValueError("请为每个角色选择本机可用的音色。")
    return cast


def members(script):
    return script.get("cast") or DEFAULT


def keys(script):
    return KEYS[: len(members(script))]


def voice_map(script):
    return {k: m["voice"] for k, m in zip(keys(script), members(script), strict=True)}


def files(script, turn):
    """The first voice supplies both the camera guide and the final mix check.
    Keep the personal voice first so only one conversion pass is needed.
    """
    voices = voice_map(script)
    ordered = list(dict.fromkeys(voices[k] for k in turn["role"]))
    ordered.sort(key=lambda name: name != "me")
    return {name: turn["key"] + (f"-v{i}" if i else "") for i, name in enumerate(ordered)}


def primary(script, turn):
    return next(iter(files(script, turn)))


def names(script):
    letters = keys(script)
    return dict(zip(letters, PLACES[len(letters)], strict=True)) | {letters: "合"}


def photos(script, actor):
    """Generated basenames only. Never resolve user filenames as paths."""
    refs = []
    for k, person in zip(keys(script), members(script), strict=True):
        if person["source"] == "lead":
            refs.append(actor)
        else:
            ext = script.get("formats", {}).get(k)
            if ext not in ("png", "jpg", "webp"):
                raise ValueError(f"角色 {k} 照片格式无效。")
            refs.append(f"actor-{k}.{ext}")
    return refs


def ordered_boxes(hits, n):
    """The same left-to-right seats are used by the script, H3 prompt, voice pan and lip guides."""
    import numpy as np

    if n not in (1, 2, 3, 4):
        raise ValueError("无效的同框人数。")
    boxes = hits[(hits[:, 2] - hits[:, 0]) >= (50 if n > 2 else 60), :4]
    if len(boxes) != n or not np.isfinite(boxes).all():
        return None
    centers = boxes[:, [0, 2]].mean(1)
    boxes = boxes[np.argsort(centers)]
    widths = boxes[:, 2] - boxes[:, 0]
    separation = np.maximum(60 if n > 2 else 80, 0.82 * np.minimum(widths[1:], widths[:-1]))
    if np.any(np.diff(np.sort(centers)) < separation):
        return None
    return boxes
