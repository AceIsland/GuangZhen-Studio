"""One-click, local portrait comedy jobs. No external provider or public uploads."""

from datetime import datetime
import io
import json
import secrets

from PIL import Image

from plan import ROOT, OUTPUT
from . import cafe, dialect, story, layout, duet, roster

JOBS = ROOT / ".runtime/sketch-jobs"
SAMPLES = ROOT / ".runtime/voice-samples"
RED_PHOTO = ROOT / ".runtime/roles/red-dress.jpg"
MAX_PHOTO = 16 * 1024**2
FORMATS = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}


def identify(blob):
    if not blob or len(blob) > MAX_PHOTO:
        raise ValueError("请选择 16 MB 以内的单人照片。")
    try:
        with Image.open(io.BytesIO(blob), formats=list(FORMATS)) as img:
            if min(img.size) < 192 or img.width * img.height > 32_000_000:
                raise ValueError("请上传短边至少 192 像素、总像素不超过 3200 万的照片。")
            if getattr(img, "n_frames", 1) != 1:
                raise ValueError("请选择静态照片。")
            img.load()
            return FORMATS[img.format]
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("无法读取这张照片，请使用完整的 JPG、PNG 或 WebP。") from exc


def check_input(idea, choice):
    if not isinstance(idea, str) or not 1 <= len(idea.strip()) <= 800 or "\x00" in idea:
        raise ValueError("请用 1 到 800 字描述想拍的短剧。")
    if not isinstance(choice, str) or choice not in dialect.DIALECTS:
        raise ValueError("请选择支持的方言。")


def save(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), "utf8")
    tmp.replace(path)


def prepare_cast(cast, uploads):
    photos = {}
    roster.validate(cast)
    for k, m in zip(roster.KEYS, cast or ()):
        if m["source"] == "lead":
            continue
        if m["source"] == "red":
            if not RED_PHOTO.is_file():
                raise ValueError("未找到红裙搭档，请重新上传照片。")
            image = RED_PHOTO.read_bytes()
        else:
            image = uploads.pop(k, None)
        try:
            photos[k] = (identify(image), image)
        except ValueError as exc:
            raise ValueError(f"角色 {k} · {exc}") from exc
    if uploads:
        raise ValueError("上传的照片和已选角色不一致。")
    return photos


def create(photo, idea, choice, seconds=None, casting="solo", cast=None, uploads=None, template=""):
    check_input(idea, choice)
    if casting == "solo" and (cast is not None or uploads):
        raise ValueError("单人短剧只需要一张主角照片。")
    if casting == "solo" and template:
        raise ValueError("双人模板需要两位角色。")
    performance = duet.plan(idea, casting, seconds, cast, template) if casting != "solo" else None
    extras = prepare_cast(cast, dict(uploads or {}))
    total = performance["duration"] if performance else layout.duration(seconds, idea)
    clock = layout.Schedule(performance) if performance else layout
    seed = secrets.randbelow(2**30)
    ext = identify(photo)
    name = datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4)
    work = JOBS / name
    work.mkdir(parents=True)
    (work / ("actor." + ext)).write_bytes(photo)
    for k, (suffix, blob) in extras.items():
        (work / f"actor-{k}.{suffix}").write_bytes(blob)
    save(work / "brief.json", dict(idea=idea.strip(), ext=ext))
    folder = OUTPUT / name
    folder.mkdir(parents=True)
    label = dialect.DIALECTS[choice]["label"]
    save(
        folder / "settings.json",
        dict(
            mode="sketch",
            workflow=duet.WORKFLOW if performance else "portrait-v2",
            casting=casting,
            ratio="9:16",
            seconds=total,
            total_seconds=total,
            shot_seconds=[s.seconds for s in clock.shots(total)],
            synthetic=True,
            seed=seed,
            resolution=[1080, 1920],
            render_resolution=[576, 1024],
            fps=24,
            engine="MiniMax H3 · 双人独立校时"
            if template
            else "MiniMax H3 · Wav2Lip"
            if performance
            else "MiniMax H3",
            dialect=choice,
            voice=label
            + " · "
            + (" / ".join(roster.VOICES[m["voice"]] for m in cast) if cast else "个人合成音色"),
            dialect_label=label,
            people=len(cast or roster.DEFAULT) if performance else 1,
            **(
                {
                    "template": template,
                    "template_label": cafe.NAME,
                    "voices": roster.voice_map(performance),
                    "native_timing": roster.NATIVE_VERSION,
                    "voice_reference_roles": list(dialect.anchored_roles(performance)),
                }
                if template
                else {}
            ),
        ),
    )
    if performance:
        if extras:
            performance["formats"] = {k: suffix for k, (suffix, _) in extras.items()}
        performance.update(dialect=choice, dialect_label=label, seed=seed)
        for i, t in enumerate(performance["turns"]):
            t.setdefault("instruction", duet.direction(performance, i))
        save(work / "script.json", performance)
        save(folder / "storyboard.json", duet.board(performance))
    else:
        save(
            folder / "storyboard.json",
            [dict(title=idea.strip()[:16], prompt="等待本机编写分镜", caption="")],
        )
    return folder


def generate(folder, report):
    from . import voice, camera

    work = JOBS / folder.name
    settings = json.loads((folder / "settings.json").read_text("utf8"))
    if (
        settings.get("workflow") not in ("portrait-v1", "portrait-v2", duet.WORKFLOW)
        or work.resolve().parent != JOBS.resolve()
        or not (work / "brief.json").is_file()
    ):
        raise ValueError("该项目没有可恢复的短剧素材，请新建短剧。")
    brief = json.loads((work / "brief.json").read_text("utf8"))
    choice, seed = settings["dialect"], settings["seed"]
    total = layout.duration(settings["total_seconds"])
    check_input(brief["idea"], choice)
    if brief["ext"] not in FORMATS.values():
        raise ValueError("照片格式无效。")
    actor = work / ("actor." + brief["ext"])
    if not actor.is_file() or actor.resolve().parent != work.resolve():
        raise ValueError("原照片已移走，请重新选择照片生成。")
    if settings["workflow"] == duet.WORKFLOW:
        report(f"1/7 · 正在核对 {total} 秒的台词与角色")
        dialect.check(choice)
        script = json.loads((work / "script.json").read_text("utf8"))
        roster.validate(script.get("cast"))
        cafe.validate(script.get("template", ""), script["casting"], script.get("cast"))
        if script.get("template") != settings.get("template") or (
            script.get("template") == cafe.ID
            and (script["reveal"] != 0 or not all(t["duo"] for t in script["turns"]))
        ):
            raise ValueError("同框模板与当前任务不一致。")
        keys = roster.keys(script)
        portraits = {work / name for name in roster.photos(script, actor.name)}
        if any(not p.is_file() or p.resolve().parent != work.resolve() for p in portraits):
            raise ValueError("缺少搭档照片，请重新选图生成。")
        if (
            script["duration"] != total
            or script["dialect"] != choice
            or len(keys) != settings.get("people", 2)
            or any(
                t["key"] != f"line{i + 1:02d}"
                or not t["role"]
                or t["role"] not in keys
                or (not t["duo"] and t["role"] != "A")
                for i, t in enumerate(script["turns"])
            )
        ):
            raise ValueError("台词或角色记录无效。")
        duet.render(work, folder, script, actor, report)
        if (folder / "final.mp4").is_file():
            for portrait in portraits:
                try:
                    portrait.unlink()
                except OSError:
                    pass
        return
    if settings["workflow"] == "portrait-v1":
        # Old partial projects have no audio for their later shots. Isolate new
        # checkpoints, leaving the old draft and user input available on disk.
        work = work / "voiced"
        work.mkdir(exist_ok=True)
    report(f"1/7 · 正在编写 {total} 秒的全片台词和分镜")
    script_file = work / "script.json"
    if script_file.exists():
        script = dict(
            story.validate(json.loads(script_file.read_text("utf8")), total),
            dialect=choice,
            seed=seed,
            duration=total,
        )
    else:
        dialect.check(choice)
        voice.check()
        script = story.write_script(brief["idea"], choice, seed, total)
        save(script_file, script)
    save(folder / "storyboard.json", story.shots(script))
    voice.generate(work, dialect.DIALECTS[choice]["label"], total, report)
    camera.shoot(work, script, actor, report)
    report("7/7 · 正在混合配音和音效、排字幕并检查成片")
    from . import edit

    edit.finish(work, folder, script)
    # The original is never modified. Retry only needs this private copy until delivery.
    try:
        actor.unlink()
    except OSError:
        pass
