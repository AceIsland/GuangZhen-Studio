"""Local studio workflow tests. No model or paid API is invoked."""

import asyncio
import json
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch, Mock

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import soundfile as sf

import sketch
import studio
from sketch import story, camera, voice, edit, foley, layout
import imageio_ffmpeg
import subprocess

SCRIPT = dict(
    title="练臂力",
    intro="我寻思练练胳膊。",
    line="老铁们，瞅瞅咱这重量！",
    scene="主角坐在餐桌前。",
    opening="主角面朝镜头。",
    reaction="举起两只鸡腿。",
    more1="这俩可老沉了！",
    ending="主角咬下一口。",
    punch="练的是咬合力",
    effect="swish",
)


class StoryTests(unittest.TestCase):
    def test_validation(self):
        for idea, choice in [
            ("   ", "sichuan"),
            ("x" * 801, "dongbei"),
            ("创意", "remote"),
            ("创意", {}),
        ]:
            self.assertRaises(ValueError, sketch.check_input, idea, choice)
        for blob in [b"", b"not a photo", b"<svg></svg>"]:
            self.assertRaises(ValueError, sketch.identify, blob)
        self.assertRaises(ValueError, story.validate, dict(SCRIPT, effect="../voice"), 12)
        self.assertRaises(ValueError, story.validate, dict(SCRIPT, line="喂"), 12)
        self.assertEqual(story.validate(SCRIPT, 12), SCRIPT)
        self.assertEqual(set(story.EFFECTS) - set(foley.CUES), set())

    def test_declines_nonlocal_model(self):
        api = Mock()
        api.get.return_value.json.return_value = {
            "models": [{"name": story.MODEL, "remote_host": "remote"}]
        }
        self.assertRaises(RuntimeError, story.ready, api)
        api.post.assert_not_called()

    def test_local_brief_and_quoted_lines(self):
        api = Mock()
        api.get.return_value.json.return_value = {"models": [{"name": story.MODEL}]}
        raw = dict(SCRIPT, intro="这就是练胳膊。", line="这还不够沉的呢。", punch="太轻了")
        api.post.return_value.json.return_value = {"message": {"content": json.dumps(raw)}}
        with patch.object(story, "session") as factory:
            factory.return_value.__enter__.return_value = api
            result = story.write_script(
                "台词“我寻思练练胳膊。”“老铁们，瞅瞅咱这重量！”结尾字幕“练的是咬合力”", "dongbei", 440, 12
            )
        self.assertEqual(result, dict(SCRIPT, dialect="dongbei", seed=440, duration=12))
        self.assertEqual(api.post.call_args.args[0], "http://127.0.0.1:11434/api/chat")
        self.assertFalse(api.post.call_args.kwargs["allow_redirects"])
        body = api.post.call_args.kwargs["json"]
        self.assertEqual(body["keep_alive"], 0)
        self.assertIn("东北", body["messages"][0]["content"])
        self.assertNotIn("images", body["messages"][1])

    def test_guide_graph(self):
        script = dict(SCRIPT, seed=109, dialect="dongbei", duration=12)
        graphs = [camera.graph(script, i, "upload", "actor.jpg", "Guangzhen/test") for i in range(3)]
        self.assertEqual([g["14"]["inputs"]["duration"] for g in graphs], [6, 3, 3])
        for graph, shot in zip(graphs, layout.shots(12), strict=True):
            self.assertEqual(graph["17"]["inputs"]["audio"], "upload/guide-" + shot.key + ".wav")
            self.assertEqual(graph["19"]["inputs"]["audio"], ["17", 0])
            self.assertEqual(graph["13"]["inputs"]["audio"], ["17", 0])
            self.assertNotIn("12", graph)
            v = graph["5"]["inputs"]
            self.assertEqual((v["width"], v["height"]), (576, 1024))
            self.assertEqual(v["ref_images.ref_image_0"], ["16", 0])
            self.assertEqual(graph["16"]["inputs"]["image"], "upload/actor.jpg")
            self.assertNotIn(script["line"], v["prompt"])
        self.assertEqual(graphs[0]["19"]["inputs"]["audio"], ["17", 0])
        self.assertEqual(graphs[0]["13"]["inputs"]["audio"], ["17", 0])
        self.assertEqual(graphs[1]["21"]["inputs"]["file"], "upload/opening.mp4")
        self.assertEqual(graphs[2]["21"]["inputs"]["file"], "upload/reaction.mp4")

    def test_durations_and_dialogue_slots(self):
        self.assertEqual(layout.duration("", "我举鸡腿"), 10)
        self.assertEqual(layout.duration("auto", "拍一段15秒的短剧"), 15)
        self.assertEqual(layout.duration("27", "拍12秒的段子"), 27)
        for invalid in [5, 31, -1, "6.5", False, "xyz"]:
            self.assertRaises(ValueError, layout.duration, invalid)
        for total in range(6, 31):
            takes = layout.shots(total)
            cues = list(layout.slots(total))
            self.assertEqual(sum(s.seconds for s in takes), total)
            self.assertTrue(all(2 <= s.seconds <= 6 and s.lines for s in takes))
            self.assertEqual(cues[0][1], 0)
            self.assertEqual(cues[-1][2], total)
            self.assertEqual(cues[-1][0], "punch")
            self.assertTrue(all(x[2] == y[1] for x, y in zip(cues, cues[1:])))
            self.assertEqual(len({key for key, _, _ in cues}), len(cues))
            self.assertTrue(all(key in story.fields(total) for key, _, _ in cues))

    @staticmethod
    def performance(work, total):
        for i, (line, a, b) in enumerate(layout.slots(total)):
            duration = (b - a) * (0.72 if i % 2 == 0 else 1.05)
            samples = np.arange(round(duration * voice.SR)) / voice.SR
            sf.write(
                work / (line + ".wav"), 0.20 * np.sin(2 * np.pi * (216 + i * 63) * samples), voice.SR
            )
        voice.timeline(work, total)
        voice.finish(work, work / "delivery.wav", total)
        (work / "voice-v2.ready").touch()

    def test_missing_late_speech_even_with_music(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            self.performance(work, 10)
            edit.mix(work, dict(SCRIPT, seed=8, duration=10))

            def encode():
                subprocess.run(
                    [
                        imageio_ffmpeg.get_ffmpeg_exe(),
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(work / "master.wav"),
                        "-c:a",
                        "aac",
                        str(work / "mix.m4a"),
                    ],
                    check=True,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )

            encode()
            edit.verify_dialogue(work / "mix.m4a", work, 10)
            decoded, rate = sf.read(work / "master.wav")
            decoded[rate * 5 :] = np.random.default_rng(27).normal(0, 0.05, decoded[rate * 5 :].shape)
            sf.write(work / "master.wav", decoded, rate)
            encode()
            self.assertRaisesRegex(
                RuntimeError, "缺少对应人声", edit.verify_dialogue, work / "mix.m4a", work, 10
            )
            direct = voice.get(work / "dialog.wav")
            direct[rate * 5 :] = 0
            sf.write(work / "dialog.wav", direct, rate)
            self.assertRaisesRegex(ValueError, "配音缺失", voice.check_performance, work, 10)

    def test_timing_and_typesetting(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            self.performance(work, 12)
            for shot in layout.shots(12):
                guide, rate = sf.read(work / ("guide-" + shot.key + ".wav"))
                self.assertEqual((rate, len(guide)), (32000, shot.seconds * 32000))
                self.assertGreater(guide.std(), 0.01)
            spans = json.loads((work / "timing.json").read_text())
            self.assertEqual(len(spans), 4)
            self.assertTrue(9 <= spans[-1][0] < spans[-1][1] <= 12)
            self.assertGreater(spans[1][0] - spans[0][1], 0.16)
            edit.captions(work, dict(SCRIPT, duration=12, title=r"{\pos(3,6)}练臂"))
            ass = (work / "type.ass").read_text("utf-8-sig")
            self.assertNotIn(r"{\pos(3,6)}", ass)
            self.assertIn(SCRIPT["punch"], ass)
            srt = (work / "captions.srt").read_text("utf-8-sig")
            self.assertIn("00:00:12,000", srt)
            self.assertIn(SCRIPT["intro"], srt)
            self.assertNotIn(r"\p1", ass)
            with patch.object(edit, "baked_text", return_value=[None, (2.9, 6, 710), None, None]):
                edit.captions(work, dict(SCRIPT, duration=12))
            covered = (work / "type.ass").read_text("utf-8-sig")
            self.assertEqual(covered.count(r"\p1"), 1)
            self.assertIn(r"\pos(288,710)", covered)
            self.assertIn(r"\pos(22,674)", covered)
            self.assertIn(r"\pos(288,737)", covered)
            self.assertIn("0:00:06.00,Talk", covered)
            self.assertEqual(edit.stamp(1.99999, False), "00:00:02,000")
            for n in range(1, 19):
                bits = edit.split("文" * n)
                self.assertEqual("".join(bits), "文" * n)
                self.assertLessEqual(max(map(len, bits)), 10)

    def test_resume_skips_finished_stages(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(sketch, "JOBS", Path(directory) / "jobs"),
            patch.object(sketch, "OUTPUT", Path(directory) / "projects"),
            patch.object(studio, "OUTPUT", Path(directory) / "projects"),
            patch.object(sketch, "identify", return_value="jpg"),
            patch.object(story, "write_script", side_effect=AssertionError("already written")),
            patch.object(voice, "run", side_effect=AssertionError("already voiced")),
            patch.object(camera, "valid", return_value=True),
            patch.object(camera.engine, "worker", side_effect=AssertionError("already rendered")),
            patch.object(edit, "finish") as finish,
        ):
            folder = sketch.create(b"testing", "健身", "dongbei", 12)
            work = sketch.JOBS / folder.name
            sketch.save(work / "script.json", SCRIPT)
            self.performance(work, 12)
            finish.side_effect = RuntimeError("interrupted")
            self.assertRaises(RuntimeError, studio.render, {"resume": folder.name}, lambda _: None)
            self.assertTrue((work / "actor.jpg").exists())
            finish.side_effect = lambda work, out, script: (out / "final.mp4").touch()
            result = studio.render({"resume": folder.name}, lambda _: None)
            self.assertTrue(result["done"])
            self.assertEqual(result["shots"][1]["caption"], SCRIPT["more1"])
            self.assertFalse((work / "actor.jpg").exists())
            studio.render({"resume": folder.name}, lambda _: None)
            self.assertEqual(finish.call_count, 2)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.headers = {"X-Studio": "test-key"}
        self.api = TestClient(TestServer(studio.app_for(f"127.0.0.1:{port}", "test-key"), port=port))
        await self.api.start_server()
        self.addAsyncCleanup(self.api.close)

    def form(self, choice="sichuan", photo=b"image"):
        data = aiohttp.FormData()
        data.add_field("idea", "我来健身")
        data.add_field("duration", "15")
        data.add_field("dialect", choice)
        data.add_field("photo", photo, filename="../../sensitive.png", content_type="image/png")
        return data

    async def test_rejects_untrusted_requests(self):
        self.assertEqual((await self.api.post("/sketch", data=self.form())).status, 403)
        self.assertEqual((await self.api.post("/sketch", json={}, headers=self.headers)).status, 403)
        self.assertEqual(
            (await self.api.post("/sketch", data=self.form("remote"), headers=self.headers)).status, 400
        )
        self.assertEqual(
            (await self.api.post("/sketch", data=self.form(photo=b""), headers=self.headers)).status, 400
        )
        self.assertEqual((await self.api.get("/sample/voice-reference.wav")).status, 404)
        self.assertEqual(
            (await self.api.get("/sample/dongbei.wav", headers={"Origin": "https://example.org"})).status,
            403,
        )

    async def test_post_and_lock(self):
        started, release = threading.Event(), threading.Event()

        def pause(folder, report):
            started.set()
            release.wait(5)
            raise RuntimeError("test interruption")

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(sketch, "JOBS", Path(temp) / "private"),
            patch.object(sketch, "OUTPUT", Path(temp) / "out"),
            patch.object(studio, "OUTPUT", Path(temp) / "out"),
            patch.object(sketch, "generate", side_effect=pause),
        ):
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.new("RGB", (220, 280), "navy").save(buf, format="PNG")
            data = self.form("dongbei", buf.getvalue())
            r = await self.api.post("/sketch", data=data, headers=self.headers)
            self.assertEqual(r.status, 200)
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            try:
                job = (await (await self.api.get("/status")).json())["project"]
                self.assertTrue((sketch.JOBS / job / "actor.png").is_file())
                self.assertFalse((Path(temp) / "sensitive.png").is_file())
                item = studio.read_project(job)
                self.assertEqual(item["dialect"], "dongbei")
                self.assertEqual(item["total_seconds"], 15)
                self.assertNotIn("voice-reference", str(item))
                self.assertNotIn("actor.png", str(item))
                self.assertEqual((await self.api.get(f"/files/{job}/actor.png")).status, 404)
                self.assertEqual(
                    (await self.api.post("/sketch", headers=self.headers, data=self.form())).status, 409
                )
            finally:
                release.set()
            for _ in range(25):
                state = await (await self.api.get("/status")).json()
                if not state["busy"]:
                    break
                await asyncio.sleep(0.04)
            self.assertTrue(state.get("error"))
            self.assertEqual(state["project"], job)


if __name__ == "__main__":
    unittest.main()
