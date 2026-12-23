"""Local H3 shots with one ordered reference per on-screen performer."""

from pathlib import Path
import shutil
import sys
import tempfile

import av

from plan import ROOT

if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))
from NativeStudio import engine, h3_graph


from . import layout, roster


def prompt(script, shot):
    if "turns" in script:
        from .duet import stage

        return script.get("shot_directions", {}).get(shot.key) or stage(script, shot)
    scene = (
        "9:16竖屏，写实生活轻喜剧，自然摄影。主角是<Picture 1>中的人，"
        "保持五官、脸型、发型和衣着。" + script["scene"]
    )
    move = {
        "opening": "平视中景，主角面向镜头略侧脸。",
        "reaction": "承接场景，清楚拍出动作，主角仍在画面中，能看清嘴唇。",
        "ending": "自然衔接上一镜，最后缓慢推向主角的脸。",
    }.get(shot.key, "保持场景、人物和物品位置连贯，镜头轻微跟拍。")
    return (
        scene + move + script[shot.key] + "。主角本人自然开口说中文。"
        "从第一个音到最后一个音严格跟随人声，唇和下巴随语音自然开合。停顿和说完时闭嘴。"
        "保持嘴唇清晰可见。干净实拍素材，无文字、无字幕、无水印。"
    )


def graph(script, index, temp, actor, prefix):
    clock = layout.Schedule(script) if "turns" in script else layout
    takes = clock.shots(script["duration"])
    shot = takes[index]
    g = h3_graph.graph(prompt(script, shot), shot.seconds, "9:16", script["seed"] + index, prefix)
    g["16"] = dict(class_type="LoadImage", inputs={"image": temp + "/" + actor})
    g["5"]["class_type"] = "MiniMaxH3ReferenceToVideo"
    g["5"]["inputs"].update(
        width=576, height=1024, ref_image_size="match", **{"ref_images.ref_image_0": ["16", 0]}
    )
    guide = dict(positive=["5", 0], latent=["5", 1], frame_idx=0)
    g["17"] = dict(class_type="LoadAudio", inputs={"audio": temp + f"/guide-{shot.key}.wav"})
    guide.update(audio_vae=["4", 0], audio=["17", 0])
    g["13"]["inputs"]["audio"] = ["17", 0]
    del g["12"]
    if "turns" in script and shot.start >= script["reveal"]:
        loaders = {actor: "16"}
        for i, filename in enumerate(roster.photos(script, actor)):
            if filename not in loaders:
                node = str(30 + i)
                g[node] = dict(class_type="LoadImage", inputs={"image": temp + "/" + filename})
                loaders[filename] = node
            g["5"]["inputs"][f"ref_images.ref_image_{i}"] = [loaders[filename], 0]
    if index and shot.start != script.get("reveal"):
        previous = takes[index - 1]
        g["21"] = dict(class_type="LoadVideo", inputs={"file": temp + "/" + previous.key + ".mp4"})
        g["22"] = dict(class_type="GetVideoComponents", inputs={"video": ["21", 0]})
        frame = previous.seconds * h3_graph.FPS - 3
        g["23"] = dict(
            class_type="ImageFromBatch", inputs=dict(image=["22", 0], batch_index=frame, length=1)
        )
        guide.update(vae=["3", 0], image=["23", 0])
    g["19"] = dict(class_type="MiniMaxH3AddGuide", inputs=guide)
    g["7"]["inputs"]["conditioning"] = ["19", 0]
    return g


def valid(path, seconds):
    try:
        with av.open(str(path)) as f:
            v = f.streams.video[0]
            return (v.width, v.height, v.average_rate, v.frames) == (576, 1024, 24, seconds * 24)
    except (OSError, av.error.FFmpegError, IndexError):
        return False


def shoot(work, script, actor, report):
    clock = layout.Schedule(script) if "turns" in script else layout
    takes = clock.shots(script["duration"])
    pending = []
    for i, shot in enumerate(takes):
        raw = work / (shot.key + ".mp4")
        if not valid(raw, shot.seconds) or (
            script.get("template") == "cafe"
            and (work / "dialog.wav").stat().st_mtime_ns > raw.stat().st_mtime_ns
        ):
            pending.append(i)
    if not pending:
        return
    if "turns" not in script:
        # The continuous single-actor shots depend on all preceding frames.
        pending = range(pending[0], len(takes))
    incoming = engine.RUNTIME / "input"
    incoming.mkdir(parents=True, exist_ok=True)
    report("4/7 · 正在启动本机 MiniMax H3")
    with (
        tempfile.TemporaryDirectory(dir=incoming, prefix="sketch-") as directory,
        engine.worker() as (api, url),
    ):
        stage = Path(directory)
        portraits = roster.photos(script, actor.name) if "turns" in script else [actor.name]
        for filename in set(portraits):
            shutil.copyfile(actor if filename == actor.name else work / filename, stage / filename)
        for i, shot in enumerate(takes):
            key, seconds = shot.key, shot.seconds
            name = f"第 {i + 1}/{len(takes)} 镜"
            guide_file = f"guide-{key}.wav"
            shutil.copyfile(work / guide_file, stage / guide_file)
            dest = work / (key + ".mp4")
            if i in pending:
                report(
                    f"{4 + round((1 if 'turns' in script else 2) * i / max(1, len(takes) - 1))}/7 · H3 正在生成{name} · {seconds} 秒 · "
                    + (
                        f"{len(portraits)} 人同框"
                        if shot.start >= script.get("reveal", script["duration"])
                        else "人声引导口型"
                    )
                )
                prefix = "Guangzhen/" + work.name + "-" + key
                g = graph(script, i, stage.name, actor.name, prefix)
                if "turns" in script:
                    retries = len(list(work.glob(key + "-rejected-*.mp4")))
                    g["6"]["inputs"]["noise_seed"] += 1009 * retries
                    if retries and shot.start >= script["reveal"]:
                        # A near profile can hide the mouth. Make the repeat a direct address.
                        from .duet import group_prompt

                        g["5"]["inputs"]["prompt"] = script.get("retry_directions", {}).get(
                            key
                        ) or group_prompt(script, retry=True)
                engine.write(work / (key + "-graph.json"), g)
                try:
                    result = engine.render(api, url, g)
                except Exception as exc:
                    raise RuntimeError(
                        f"{name}生成失败，请检查显存并继续原任务。详见 NativeStudio/.runtime/comfy.log"
                    ) from exc
                src = next(
                    (
                        engine.OUT / item["subfolder"] / item["filename"]
                        for item in result["15"]["images"]
                        if item.get("type") == "output" and item["filename"].endswith(".mp4")
                    ),
                    None,
                )
                if (
                    not src
                    or src.resolve().parent != (engine.OUT / "Guangzhen").resolve()
                    or not src.name.startswith(work.name + "-" + key)
                    or not valid(src, seconds)
                ):
                    raise RuntimeError("H3 未输出预期尺寸和时长的镜头，请继续原任务。")
                shutil.copyfile(src, work / "take.tmp")
                (work / "take.tmp").replace(dest)
            if i < len(takes) - 1:
                shutil.copyfile(dest, stage / dest.name)
