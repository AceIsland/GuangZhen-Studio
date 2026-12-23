"""Optional text-only Meta Model API client. See https://dev.meta.ai/docs/muse-video."""
from collections.abc import Callable
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time

import requests


VIDEOS = "https://api.meta.ai/v1/videos"
MODEL = "muse-video-2.0"
RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")
PENDING = "?"  # A POST may have reached Meta, but no ID was safely recorded.
UNCERTAIN = "无法确认 Meta 是否已受理任务。为避免重复付费，已停止提交。请先在 Meta 项目中核对任务。"


def payload(prompt: str, seconds: int, ratio: str) -> dict:
    if type(seconds) is not int or not 4 <= seconds <= 30 or ratio not in RATIOS:
        raise ValueError("请使用支持的画幅和 4 至 30 秒的整数时长。")
    if not isinstance(prompt, str) or not prompt.strip() or "\0" in prompt:
        raise ValueError("每个镜头都需要有效的提示词。")
    if re.search(r"@(?:Image|Video|Audio)\d+", prompt):
        raise ValueError("当前使用纯文字生成，请移除提示词中的参考素材标签。")
    return dict(model=MODEL, prompt=prompt, duration=seconds, ratio=ratio, resolution="720p")


def _write(path, data):
    # An interrupted write must never look like a complete clip or a new job.
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def _exclusive(folder):
    # The OS releases this lock even if the app exits during a paid request.
    with (folder / ".meta.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError("此目录正在生成视频或无法锁定，请稍后重试。") from None
        yield


def _valid_id(value, key):
    return (isinstance(value, str) and key not in value
            and re.fullmatch(r"[A-Za-z0-9_-]{1,256}", value))


def _records(path, bodies, files, key):
    digest = sha256(json.dumps(bodies, sort_keys=True).encode()).hexdigest()
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            ids = data["ids"]
            if (data["request_sha256"] != digest or not isinstance(ids, list)
                    or len(ids) != len(bodies)):
                raise ValueError
        except (KeyError, ValueError, TypeError):
            raise RuntimeError("Meta 任务记录已损坏或与分镜不符。请核对原始分镜和任务记录。") from None
    else:
        data = {"request_sha256": digest, "ids": [None] * len(bodies)}
    for job, file in zip(data["ids"], files):
        if job == PENDING:
            raise RuntimeError(UNCERTAIN)
        if job is not None and not _valid_id(job, key):
            raise RuntimeError("本地保存的 Meta 任务编号无效，请核对任务记录。")
        if file.exists():
            if not job or not file.is_file():
                raise RuntimeError("输出目录中已有同名文件，请检查后再生成。")
            with file.open("rb") as clip:
                head = clip.read(12)
                if len(head) < 12 or head[4:8] != b"ftyp":
                    raise RuntimeError("已保存的视频无效。请移走该文件后重新下载。")
    return data


def _request(api, url, body=None, *, video=False):
    create = body is not None
    try:
        response = api.request("POST" if create else "GET", url, json=body,
                               timeout=(10, 120), allow_redirects=False)
        code = response.status_code
        if not 200 <= code < 300:
            # Never display API error bodies or raw exceptions, which may echo credentials.
            if create and code in (400, 401, 402, 403, 422, 429):
                return code
            raise RuntimeError(UNCERTAIN if create else f"Meta 请求失败，HTTP {code}。请稍后继续原任务。")
        if video:
            return response.content
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError
        return result
    except (requests.RequestException, ValueError):
        raise RuntimeError(UNCERTAIN if create else "读取 Meta 任务失败，请检查网络后继续原任务。") from None


def render(folder: Path, shots: list[dict], seconds: int, ratio: str,
           report: Callable[[str], None], key: str, confirmed_cents: int) -> list[Path]:
    """Submit each prompt once. Retrying in the same directory reuses recorded IDs."""
    if not isinstance(shots, list) or not shots or not all(isinstance(s, dict) for s in shots):
        raise ValueError("请先提供有效分镜。")
    bodies = [payload(shot.get("prompt"), seconds, ratio) for shot in shots]
    if type(confirmed_cents) is not int or confirmed_cents != len(bodies) * seconds * 8:
        raise ValueError("请重新确认本次生成的美元费用。")
    if not isinstance(key, str) or not re.fullmatch(r"[!-~]+", key):
        raise ValueError("请提供有效的 Meta API 密钥。")
    if any(key in body["prompt"] for body in bodies):
        raise ValueError("请从提示词中移除 API 密钥。")
    if not callable(report):
        raise ValueError("请提供有效的进度回调。")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"shot-{i + 1:02d}.mp4" for i in range(len(bodies))]
    path = folder / "meta-jobs.json"
    with _exclusive(folder), requests.Session() as api:
        state = _records(path, bodies, files, key)
        api.trust_env = False
        api.headers["Authorization"] = "Bearer " + key

        def save(index, value):
            state["ids"][index] = value
            _write(path, json.dumps(state, indent=2).encode())

        for i, (body, file) in enumerate(zip(bodies, files)):
            label = f"镜头 {i + 1}/{len(files)}"
            if file.exists():
                report(f"{label} 已下载，继续使用本地文件。")
                continue
            job = state["ids"][i]
            if job is None:
                report(f"{label} 正在向 Meta 提交提示词。")
                save(i, PENDING)
                result = _request(api, VIDEOS, body)
                if isinstance(result, int):
                    # A definite rejection is safe to retry on the user's next attempt.
                    save(i, None)
                    raise RuntimeError(f"Meta 拒绝了请求，HTTP {result}。请检查密钥、额度和提示词。")
                job = result.get("id")
                if not _valid_id(job, key):
                    raise RuntimeError(UNCERTAIN)
                try:
                    save(i, job)
                except OSError:
                    raise RuntimeError(UNCERTAIN) from None
            else:
                report(f"{label} 正在恢复已有的 Meta 任务。")
                result = _request(api, f"{VIDEOS}/{job}")
            deadline = time.monotonic() + 1800
            while result.get("status") in ("queued", "in_progress"):
                if time.monotonic() >= deadline:
                    raise RuntimeError("等待已超过 30 分钟。任务编号已保存，可稍后继续查询。")
                report(f"{label} 正在 Meta 云端生成。")
                time.sleep(12)
                result = _request(api, f"{VIDEOS}/{job}")
            if result.get("status") == "failed":
                raise RuntimeError(f"{label} 在 Meta 生成失败。已保留任务编号，未重复提交。")
            if result.get("status") != "completed":
                raise RuntimeError("无法识别 Meta 返回的任务状态，请稍后继续查询。")
            report(f"{label} 正在下载视频。")
            data = _request(api, f"{VIDEOS}/{job}/content", video=True)
            if len(data) < 12 or data[4:8] != b"ftyp" or key.encode() in data:
                raise RuntimeError("未收到有效的 MP4，请稍后继续下载原任务。")
            _write(file, data)
            report(f"{label} 已保存。")
    return files
