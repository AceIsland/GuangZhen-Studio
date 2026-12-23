"""Single-user local storyboard editor and render queue."""
import asyncio
from datetime import datetime
import json
import os
import re
import secrets
import socket
import threading
import webbrowser
import sys
import argparse
from urllib.request import build_opener, ProxyHandler
from aiohttp import web

import finish
import local_video
import meta_video
from plan import ROOT, OUTPUT, EXAMPLE, validate, storyboard
import singing
import sketch

HOST = "127.0.0.1"
PORT = 60746
ADDRESS = f"http://{HOST}:{PORT}/"


def checked(data):
    mode = data.get("mode")
    seconds = data.get("seconds")
    ratio = data.get("ratio")
    if mode not in ("local", "meta") or ratio not in local_video.SIZES:
        raise ValueError("渲染方式或画幅无效。")
    if type(seconds) is not int or not 4 <= seconds <= (10 if mode == "local" else 30):
        raise ValueError("单镜头时长超出范围。")
    return mode, seconds, ratio


def write(folder, name, data):
    (folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), "utf8")


def project(name):
    if not isinstance(name, str) or not re.fullmatch(r"\d{8}-\d{6}-(?:demo|[a-f\d]{8})", name):
        raise web.HTTPNotFound()
    folder = OUTPUT / name
    if folder.resolve().parent != OUTPUT.resolve() or not folder.is_dir():
        raise web.HTTPNotFound()
    return folder


def read_project(name):
    folder = project(name)
    settings = folder / "settings.json"
    info = json.loads(settings.read_text("utf8")) if settings.is_file() else dict(
        mode="local", ratio="16:9", seconds=4, seed=4090)
    info.update(id=name, done=(folder / "final.mp4").is_file(),
                shots=json.loads((folder / "storyboard.json").read_text("utf8")),
                captions=(folder / "captions.srt").is_file())
    return info


def render(data, report):
    retry = data.get("resume")
    if retry:
        saved = read_project(retry)
        if saved["done"]:
            return saved
        folder = project(retry)
        if saved["mode"] == "sketch":
            sketch.generate(folder, report)
            return read_project(retry)
        mode, seconds, ratio = checked(saved)
        shots, seed = validate(saved["shots"]), saved["seed"]
    else:
        mode, seconds, ratio = checked(data)
        shots = validate(data.get("shots"))
        seed = secrets.randbelow(2**31)
    if mode == "meta":
        charge = len(shots) * seconds * 8
        key = data.get("key") or os.getenv("MODEL_API_KEY", "")
        if not isinstance(key, str) or not key.strip():
            raise ValueError("云端生成需要 Meta Model API 密钥。")
        if any(key.strip() in value for shot in shots for value in shot.values()):
            raise ValueError("请从分镜文本中移除密钥。")
        if data.get("confirmed_cents") != charge:
            raise ValueError("请核对云端用量及预估费用。")
    if not retry:
        folder = OUTPUT / (datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(4))
        folder.mkdir(parents=True)
        write(folder, "settings.json", dict(mode=mode, seconds=seconds, ratio=ratio, seed=seed))
        write(folder, "storyboard.json", shots)
    if mode == "local":
        local_video.render(folder, shots, seconds, ratio, report, seed)
    else:
        meta_video.render(folder, shots, seconds, ratio, report, key.strip(), charge)
    report("正在本机合成音画与字幕")
    write(folder, "media.json", finish.assemble(folder, shots, seconds))
    return read_project(folder.name)


async def sketch_form(request):
    picture_fields = {"photo", "photoB", "photoC", "photoD"}
    limit = sketch.MAX_PHOTO * len(picture_fields) + 64 * 1024
    if not request.content_length or request.content_length > limit:
        raise ValueError("最多 4 张，每张照片限 16 MB。")
    fields = {}
    reader = await request.multipart()
    async for part in reader:
        key = getattr(part, "name", None)
        if (key not in picture_fields and key not in ("idea", "dialect", "portrait", "duration", "casting", "cast", "template")) or key in fields:
            raise ValueError("短剧参数无效。")
        buf = bytearray()
        while chunk := await part.read_chunk(64 * 1024):
            if len(buf) + len(chunk) > (sketch.MAX_PHOTO if key in picture_fields else 4096):
                raise ValueError("照片限 16 MB，想法限 800 字。")
            buf.extend(chunk)
        fields[key] = buf if key in picture_fields else buf.decode("utf8")
    uploads = {key[-1]: fields.pop(key) for key in ("photoB","photoC","photoD") if key in fields}
    cast = sketch.roster.validate(json.loads(fields.pop("cast", "null")))
    required = {k for k, member in zip(sketch.roster.KEYS,cast or ()) if member["source"]=="upload"}
    if set(uploads) != required or not all(uploads.values()):
        raise ValueError("请为每位选择了上传的搭档提供一张照片。")
    if fields.pop("portrait", "") == "saved":
        if "photo" in fields or not singing.PHOTO.is_file():
            raise ValueError("请重新选择照片。")
        fields["photo"] = singing.PHOTO.read_bytes()
    if not fields.get("photo"):
        raise ValueError("请先选择一张照片。")
    casting = fields.setdefault("casting", "solo")
    template = fields.setdefault("template", "")
    sketch.cafe.validate(template, casting, cast)
    fields.setdefault("dialect", "sichuan" if casting == "solo" else "beijing")
    sketch.check_input(fields.get("idea"), fields["dialect"])
    if casting == "solo":
        if cast is not None:
            raise ValueError("单人短剧不需要搭档。")
        fields["duration"] = sketch.layout.duration(fields.get("duration"), fields["idea"])
    else:
        fields["duration"] = sketch.duet.plan(fields["idea"], casting, fields.get("duration"), cast, template)["duration"]
    fields.update(cast=cast, uploads=uploads)
    return fields


def app_for(host, token):
    @web.middleware
    async def protect(request, handler):
        if request.host != host or request.headers.get("Origin", "http://" + host) != "http://" + host:
            raise web.HTTPForbidden()
        if request.headers.get("Sec-Fetch-Site", "") == "cross-site":
            raise web.HTTPForbidden()
        if request.method == "POST":
            expected = {"/sing": "application/octet-stream", "/sketch": "multipart/form-data"}.get(
                request.path, "application/json")
            if (request.content_type != expected or
                    not secrets.compare_digest(request.headers.get("X-Studio", ""), token)):
                raise web.HTTPForbidden()
        response = await handler(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = ("default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' blob:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        return response

    app = web.Application(middlewares=[protect], client_max_size=256*1024)
    state = dict(busy=False, message="待机")
    running = set()

    async def index(request):
        body = (ROOT / "studio.html").read_text("utf8").replace("__TOKEN__", token)
        return web.Response(text=body, content_type="text/html")

    async def history(request):
        projects = []
        for f in sorted(OUTPUT.glob("*/storyboard.json"), reverse=True):
            try:
                item = read_project(f.parent.name)
                projects.append(item)
            except (OSError, KeyError, ValueError, web.HTTPException):
                continue
        return web.json_response(dict(history=projects[:30], idea=EXAMPLE, example=json.loads(
            (ROOT / "example.json").read_text("utf8")), local_missing=local_video.missing(),
            saved_portrait=singing.PHOTO.is_file(),
            saved_guest=sketch.RED_PHOTO.is_file(), cast_voices=sketch.roster.VOICES,
            has_reference=sketch.dialect.REFERENCE.is_file(),
            samples=[d for d in sketch.dialect.DIALECTS if (sketch.SAMPLES / (d + ".wav")).is_file()],
            cafe_example=sketch.cafe.EXAMPLE,
            env_key=bool(os.environ.get("MODEL_API_KEY"))))

    async def status(request):
        return web.json_response(state)

    async def identity(request):
        return web.json_response({"app":"guangzhen-local-studio"})

    async def portrait(request):
        if not singing.PHOTO.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(singing.PHOTO)

    async def guest_portrait(request):
        if not sketch.RED_PHOTO.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(sketch.RED_PHOTO)

    async def sample(request):
        choice = request.match_info["choice"]
        if choice not in sketch.dialect.DIALECTS:
            raise web.HTTPNotFound()
        path = sketch.SAMPLES / (choice + ".wav")
        if not path.is_file() or path.resolve().parent != sketch.SAMPLES.resolve():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def action(request):
        kind = request.match_info["kind"]
        if kind == "duet-plan":
            try:
                data = await request.json()
                if not isinstance(data, dict):
                    raise ValueError("段子参数无效。")
                plan = sketch.duet.plan(data.get("idea"), data.get("casting"), data.get("duration"),
                                        data.get("cast"), data.get("template", ""))
                return web.json_response(plan)
            except ValueError as exc:
                return web.json_response({"error": str(exc)}, status=400)
        if kind == "sketch":
            if state["busy"]:
                return web.json_response({"error":"请等待当前任务完成。"}, status=409)
            try:
                data = await sketch_form(request)
            except (ValueError, AssertionError) as exc:
                return web.json_response({"error":str(exc) or "请重新选择照片。"}, status=400)
        elif kind == "sing":
            if not request.content_length or request.content_length > singing.MAX_SIZE:
                return web.json_response({"error":"请选择 64 MB 以内的清唱录音。"},status=400)
            if state["busy"]:
                return web.json_response({"error":"请等待当前任务完成。"}, status=409)
            buf = bytearray()
            async for chunk in request.content.iter_chunked(65536):
                if len(buf)+len(chunk)>singing.MAX_SIZE:
                    raise web.HTTPRequestEntityTooLarge(max_size=singing.MAX_SIZE, actual_size=len(buf)+len(chunk))
                buf.extend(chunk)
            data = {"audio":buf, "start":request.query.get("start","0")}
        else:
            data = await request.json()
        if state["busy"]:
            return web.json_response({"error":"请等待当前任务完成。"}, status=409)
        if kind == "quit":
            def quit_studio():
                raise web.GracefulExit()
            asyncio.get_running_loop().call_later(.4, quit_studio)
            return web.json_response({"ok":True})
        if kind not in ("plan", "render", "sing", "sketch") or not isinstance(data, dict):
            raise web.HTTPBadRequest()
        state.clear()
        state.update(busy=True, message={"plan":"正在用本机 Qwen 编写分镜",
                     "sketch":"正在检查人像照片"}.get(kind,"正在检查分镜"))
        loop = asyncio.get_running_loop()

        def report(message):
            loop.call_soon_threadsafe(state.__setitem__, "message", message)

        async def task():
            try:
                if kind == "plan":
                    _, seconds, ratio = checked(data)
                    count = data.get("count")
                    if type(count) is not int:
                        raise ValueError("镜头数无效。")
                    result = await asyncio.to_thread(storyboard, data.get("idea"), count, seconds, ratio)
                    state.update(plan=result, message="分镜已写好，可以逐镜修改")
                elif kind == "sketch":
                    folder = await asyncio.to_thread(
                        sketch.create, data.pop("photo"), data["idea"], data["dialect"], data["duration"],
                        data["casting"], data["cast"], data.pop("uploads"), data["template"]
                    )
                    state["project"] = folder.name
                    await asyncio.to_thread(sketch.generate, folder, report)
                    state.update(video=read_project(folder.name), message="短剧已完成，视频和字幕已保存在本机")
                elif kind == "sing":
                    name = await asyncio.to_thread(singing.generate, data.pop("audio"), data["start"], report)
                    state.update(video=read_project(name), message="对口型视频已保存在本机")
                else:
                    if data.get("resume"):
                        state["project"] = data["resume"]
                    result = await asyncio.to_thread(render, data, report)
                    state.update(video=result, message="成片已保存在本机")
            except Exception as exc:
                safe = str(exc) if isinstance(exc, (RuntimeError, ValueError, FileNotFoundError,
                                                    TimeoutError)) else "操作失败，请检查本机环境和输出目录。"
                if data.get("key"):
                    safe = safe.replace(str(data["key"]), "•••")
                state.update(error=True, message=safe[:800])
            finally:
                data.pop("key", None)
                state["busy"] = False

        job = asyncio.create_task(task())
        running.add(job)
        job.add_done_callback(running.discard)
        return web.json_response({"ok":True})

    async def media(request):
        folder, name = project(request.match_info["project"]), request.match_info["name"]
        if name not in ("final.mp4", "captions.srt", "storyboard.json") or not (folder / name).is_file():
            raise web.HTTPNotFound()
        if (folder / name).resolve().parent != folder.resolve():
            raise web.HTTPForbidden()
        return web.FileResponse(folder / name)

    app.router.add_get("/", index)
    app.router.add_get("/identity", identity)
    app.router.add_get("/portrait.png", portrait)
    app.router.add_get("/guest/red.jpg", guest_portrait)
    app.router.add_get("/sample/{choice}.wav", sample)
    app.router.add_get("/history", history)
    app.router.add_get("/status", status)
    app.router.add_get("/files/{project}/{name}", media)
    app.router.add_post("/{kind}", action)
    return app


def serve(open_browser=True):
    OUTPUT.mkdir(exist_ok=True)
    sock = socket.socket()
    try:
        sock.bind((HOST, PORT))
    except OSError:
        sock.close()
        opener = build_opener(ProxyHandler({}))
        try:
            with opener.open(ADDRESS+"identity",timeout=4) as response:
                if response.geturl()!=ADDRESS+"identity" or json.load(response).get("app")!="guangzhen-local-studio":
                    raise ValueError("工作台地址冲突")
        except Exception as exc:
            raise RuntimeError(f"端口 {PORT} 已由其他程序使用，未打开未知服务。") from exc
        if open_browser:
            webbrowser.open(ADDRESS)
        return
    host = f"{HOST}:{PORT}"
    server = app_for(host, secrets.token_hex(24))
    if sys.stdout is not None:
        print("光帧 · 本地视频工作台  " + ADDRESS, flush=True)
        print("保留此窗口以继续使用。用完可在网页底部关闭服务。")
    if open_browser:
        threading.Timer(1, webbrowser.open, [ADDRESS]).start()
    web.run_app(server, sock=sock, access_log=None, print=None)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-browser",action="store_true")
    serve(not parser.parse_args().no_browser)
