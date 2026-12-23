"""Local twin dialogue tests. No model or external service is invoked."""

import asyncio
import io
import json
import re
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
from PIL import Image
import soundfile as sf

import sketch
from sketch import camera, duet, edit, voice
import studio

JOKE = """《谁替我加班》
我请了个替身，专门替我加班儿！
左：您怎么还不去啊？
右：我又请了个替身。
合：嘿，层层转包！"""


class DuetTests(unittest.TestCase):
    def test_previous_example(self):
        html = Path(__file__).with_name("studio.html").read_text("utf8")
        script = duet.plan(json.loads(re.search(r"const sampleReveal=([^;]+);", html)[1]), "reveal")
        self.assertEqual((script["duration"], script["reveal"]), (30, 23))
        turns = script["turns"]
        self.assertEqual([t["role"] for t in turns if t["duo"]], ["A", "B", "AB"])
        self.assertEqual(turns[-2]["text"], "接什么班儿啊？往那边儿挪挪，咱俩说相声！")
        self.assertEqual([s["seconds"] for s in duet.board(script)], [6, 6, 5, 6, 7])
        self.assertEqual(turns[-1]["end"], 30)
        for a, b in zip(turns, turns[1:]):
            self.assertEqual(a["end"], b["start"])

    def test_automatic_and_manual(self):
        p = duet.plan("我今天可算发财了。您怎么发财的？梦里。嘿，还得睡！", "reveal")
        self.assertTrue(p["reveal"] > 0)
        self.assertEqual([t["role"] for t in p["turns"]], ["A", "A", "B", "AB"])
        p = duet.plan("甲：咱俩见过吗？ 乙：天天见面！ 合：嗐，照镜子呢！", "duo")
        self.assertEqual(p["reveal"], 0)
        self.assertTrue(all(t["duo"] for t in p["turns"]))
        self.assertEqual([t["role"] for t in p["turns"]], ["A", "B", "AB"])
        self.assertEqual([t["text"] for t in p["turns"]], ["咱俩见过吗？", "天天见面！", "嗐，照镜子呢！"])
        p = duet.plan("老板问我：怎么迟到了？\n我说：早上睡过了。\n您这叫反向加班啊！", "duo")
        self.assertEqual(p["turns"][0]["text"], "老板问我：怎么迟到了？")
        self.assertEqual(p["turns"][1]["role"], "B")

    def test_reject_invalid(self):
        for text, mode, seconds in [
            ("", "duo", 6),
            ("【镜头】", "duo", None),
            ("左：怎么了？\n左：您说呢？", "reveal", 8),
            (JOKE, "other", None),
            (JOKE, "duo", True),
            (JOKE, "duo", 31),
            ("左：你好呀。\n右：再见啦。", "duo", 30),
            ("很长的一个段子。" * 28, "reveal", None),
        ]:
            with self.subTest(mode=mode, text=text[:10], seconds=seconds), self.assertRaises(ValueError):
                duet.plan(text, mode, seconds)

    def test_same_photo_and_clean_reveal_cut(self):
        script = dict(duet.plan(JOKE, "reveal"), seed=3)
        opening, twins = [camera.graph(script, i, "job", "actor.jpg", "test") for i in (0, 1)]
        self.assertNotIn("ref_images.ref_image_1", opening["5"]["inputs"])
        self.assertNotIn("21", twins)
        refs = twins["5"]["inputs"]
        self.assertEqual(refs["ref_images.ref_image_0"], refs["ref_images.ref_image_1"])
        self.assertEqual(twins["16"]["inputs"]["image"], "job/actor.jpg")
        self.assertEqual(twins["17"]["inputs"]["audio"], "job/guide-take02.wav")

    def test_voice_stems_are_independent(self):
        script = duet.plan(JOKE, "reveal")
        sr = voice.SR
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            times = [[t["start"] + 0.08, t["end"] - 0.08] for t in script["turns"]]
            (w / "timing.json").write_text(json.dumps(times), "utf8")
            samples = np.arange(sr * script["duration"])
            sf.write(w / "dialog.wav", 0.15 * np.sin(2 * np.pi * 240 * samples / sr), sr)
            stems = duet.tracks(w, script)
            for (a, b), t in zip(times, script["turns"]):
                peak = np.max(np.abs(stems[round(a * sr) : round(b * sr)]), axis=0)
                self.assertEqual((peak > 0.05).tolist(), [k in t["role"] for k in "AB"])
            self.assertEqual(
                sf.info(w / "take02-A.wav").frames, sr * (script["duration"] - script["reveal"])
            )
            self.assertFalse(sf.read(w / "take01-B.wav")[0].any())

    def test_retry_obscured_faces_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            (w / "lips").mkdir()
            (w / "dialog.wav").touch()
            calls = []

            def shoot(work, *args):
                for key in ("take01", "take02"):
                    if not (work / (key + ".mp4")).exists():
                        (work / (key + ".mp4")).touch()

            def run(work, name, cmd, cwd, timeout):
                key = cmd[-2]
                calls.append(key)
                if key == "take02" and calls.count(key) == 1:
                    (work / (key + ".retry")).touch()
                    raise RuntimeError("face occluded")
                (work / "lips" / (key + ".mp4")).touch()

            with (
                patch.object(duet, "check_models"),
                patch.object(duet, "tracks"),
                patch.object(voice, "generate"),
                patch.object(camera, "shoot", side_effect=shoot),
                patch.object(camera, "valid", side_effect=lambda file, secs: file.exists()),
                patch.object(voice, "run", side_effect=run),
                patch.object(edit, "finish") as finish,
            ):
                duet.render(
                    w,
                    w,
                    dict(duet.plan(JOKE, "reveal"), dialect_label="北京话"),
                    w / "actor.png",
                    lambda msg: None,
                )
            self.assertEqual(calls, ["take01", "take02", "take02"])
            finish.assert_called_once()
            self.assertTrue((w / "take02-rejected-0.mp4").exists())


class UploadTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_and_upload(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        headers = {"X-Studio": "test"}
        app = studio.app_for(f"127.0.0.1:{port}", "test")
        image = io.BytesIO()
        Image.new("RGB", (288, 352), "#dec5a1").save(image, format="JPEG")
        args = {"idea": JOKE, "casting": "reveal"}
        got = []

        def fake_render(work, folder, script, actor, report):
            got.append((actor.name, actor.read_bytes(), script))
            (folder / "final.mp4").touch()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(sketch, "JOBS", Path(tmp) / "private"),
            patch.object(sketch, "OUTPUT", Path(tmp) / "out"),
            patch.object(studio, "OUTPUT", Path(tmp) / "out"),
            patch.object(sketch.dialect, "check"),
            patch.object(duet, "render", side_effect=fake_render),
        ):
            async with TestClient(TestServer(app, port=port)) as api:
                self.assertEqual((await api.post("/duet-plan", json=args)).status, 403)
                self.assertEqual(
                    (await api.post("/duet-plan", headers=headers, json=dict(args, casting="bad"))).status,
                    400,
                )
                plan = await (await api.post("/duet-plan", headers=headers, json=args)).json()
                self.assertEqual(plan["reveal"], 3)
                self.assertFalse(sketch.JOBS.exists())
                data = aiohttp.FormData()
                for k, v in args.items():
                    data.add_field(k, v)
                data.add_field(
                    "photo", image.getvalue(), filename="../../portrait.jpg", content_type="image/jpeg"
                )
                r = await api.post("/sketch", data=data, headers=headers)
                self.assertEqual(r.status, 200)
                for _ in range(60):
                    state = await (await api.get("/status")).json()
                    if not state["busy"]:
                        break
                    await asyncio.sleep(0.04)
                self.assertFalse(state["busy"])
                self.assertFalse(state.get("error"), state)
                self.assertEqual(len(got), 1)
                name, blob, script = got[0]
                self.assertEqual((name, blob), ("actor.jpg", image.getvalue()))
                self.assertEqual(script["duration"], plan["duration"])
                self.assertEqual(script["dialect"], "beijing")
                job = state["project"]
                self.assertFalse((sketch.JOBS / job / name).exists())
                self.assertFalse((Path(tmp) / "portrait.jpg").exists())
                self.assertEqual((await api.get(f"/files/{job}/actor.jpg")).status, 404)
                item = studio.read_project(job)
                self.assertEqual((item["workflow"], item["done"]), ("duet-v1", True))
                self.assertNotIn("actor.jpg", str(item))


if __name__ == "__main__":
    unittest.main()
