"""Casting, isolated audio routing and local multipart tests. No rendering or voice models."""

import asyncio
from contextlib import ExitStack
import io
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image
import numpy as np

import sketch
import studio
from sketch import cafe, camera, duet, duet_edit, dialect, layout, roster, voice

CAST = [
    dict(source="lead", voice="me"),
    dict(source="red", voice="serena"),
    dict(source="upload", voice="host"),
    dict(source="upload", voice="vivian"),
]
TEXT = "我来开场。\nA：今儿开会吗？\nB：开什么会？\nC：讨论个问题。\nD：谁提的问题？\n合：散会！"
PAIR = [dict(source="lead", voice="vivian"), dict(source="upload", voice="me")]
ROUTINE = "《买房》\n我终于存够了！\n买房的钱？\n打车去看房的钱。"


def poster(color, fmt="PNG"):
    b = io.BytesIO()
    Image.new("RGB", (200, 250), color).save(b, fmt)
    return b.getvalue()


class CafeTests(unittest.TestCase):
    def plan(self, text=ROUTINE, seconds=None):
        return duet.plan(text, "duo", seconds, PAIR, "cafe")

    def test_paired_turns_and_voice_routing(self):
        p = self.plan()
        self.assertEqual([t["role"] for t in p["turns"]], ["A", "B", "A"])
        self.assertEqual([row[4] for row in dialect.parts(p)], ["vivian", "me", "vivian"])
        self.assertEqual(voice.personal_keys(layout.Schedule(p)), {"line02"})
        self.assertEqual((p["duration"], p["freeze"], p["reveal"]), (6, 5.5, 0))
        self.assertNotIn("closing_card", p)
        self.assertNotIn("红裙", json.dumps(p, ensure_ascii=False))
        self.assertTrue(all(t["duo"] for t in p["turns"]))
        self.assertTrue(all(t["end"] <= p["freeze"] for t in p["turns"]))
        self.assertEqual(
            [t["role"] for t in self.plan("她：您哪位？\n我：我啊。\n合：老熟人！")["turns"]],
            ["B", "A", "AB"],
        )
        times = [[t["start"] + 0.1, t["end"] - 0.1] for t in p["turns"]]
        self.assertEqual([m[0] for m in cafe.effects(p, times)], ["boing"])
        self.assertNotIn("全是托儿", str(cafe.captions(p)))

    def test_cafe_constraints(self):
        for mode, members, template in (
            ("reveal", PAIR, "cafe"),
            ("duo", CAST, "cafe"),
            ("duo", None, "cafe"),
            ("duo", [PAIR[0], PAIR[0]], "cafe"),
            ("duo", PAIR, "unknown"),
        ):
            with self.assertRaises(ValueError):
                duet.plan(ROUTINE, mode, None, members, template)
        for text in (
            "只有我在单独讲一个故事",
            "A：上班。\nA：下班。",
            "C：我也来！\nA：下回吧。",
            "一二三四五六七八九十。\n" * 21,
        ):
            with self.assertRaises(ValueError):
                self.plan(text)
        self.assertRaises(ValueError, self.plan, cafe.EXAMPLE, 6)

    def test_camera_and_example_cues(self):
        p = self.plan(cafe.EXAMPLE.replace("\n", "\r\n"))
        p.update(seed=1, formats={"B": "webp"})
        self.assertEqual((p["duration"], p["closing_card"], len(p["turns"])), (30, "全是托儿！", 13))
        times = [[t["start"] + 0.08, t["end"] - 0.1] for t in p["turns"]]
        fx = dict(cafe.effects(p, times))
        self.assertEqual(set(fx), {"comm", "till", "boing"})
        self.assertLess(times[-2][1], fx["comm"])
        self.assertLess(fx["comm"], times[-1][0])
        self.assertTrue(times[-1][1] <= fx["till"] < p["duration"])
        self.assertEqual([s["seconds"] for s in duet.board(p)], [6] * 5)
        cues = cafe.captions(p)
        self.assertEqual(cues["line08"]["parts"], ["我瞧上您了，", "您没瞧上我。"])
        for t in p["turns"]:
            self.assertEqual("".join(cues[t["key"]]["parts"]), t["text"])
        for i in range(5):
            g = camera.graph(p, i, "test", "actor.png", "sample")
            self.assertEqual(g["16"]["inputs"]["image"], "test/actor.png")
            self.assertEqual(g["31"]["inputs"]["image"], "test/actor-B.webp")
            self.assertIn("cafe sitcom", g["5"]["inputs"]["prompt"])
            self.assertIn("<Picture 2>", p["retry_directions"][f"take{i + 1:02d}"])
            self.assertEqual("21" in g, i > 0)
        self.assertIn("earpiece", g["5"]["inputs"]["prompt"])
        changed = self.plan(cafe.EXAMPLE.replace("下一位", "您慢走"))
        self.assertNotIn("closing_card", changed)


class CastingTests(unittest.TestCase):
    def test_labels_and_timing(self):
        for n, roles in ((2, "左右"), (3, "左中右"), (4, "甲乙丙丁")):
            with self.subTest(n=n):
                rows = (
                    ["开场我先说一句。"]
                    + [f"{c}：第{i}句话。" for i, c in enumerate(roles, 1)]
                    + ["合：一块儿来！"]
                )
                plan = duet.plan("\n".join(rows), "reveal", cast=CAST[:n])
                self.assertGreater(plan["reveal"], 0)
                self.assertEqual(
                    [t["role"] for t in plan["turns"]], ["A", *roster.KEYS[:n], roster.KEYS[:n]]
                )
                self.assertEqual(plan["turns"][1]["start"], plan["reveal"])
                self.assertEqual(plan["turns"][-1]["end"], plan["duration"])
                self.assertIn("合 · 一块儿来", duet.board(plan)[-1]["caption"])
        p = duet.plan("左：一起去吗？\n左中：好呀！\n右中：吃什么？\n右：火锅！", "duo", cast=CAST)
        self.assertEqual([t["role"] for t in p["turns"]], list("ABCD"))
        self.assertEqual(p["reveal"], 0)

    def test_auto_and_quiet_partners(self):
        for mode in duet.MODES:
            p = duet.plan("今儿开会吗？\n开什么会？\n不知道啊！\n合：散会！", mode, cast=CAST[:3])
            self.assertEqual([t["role"] for t in p["turns"]], ["A", "B", "C", "ABC"])
        p = duet.plan("A：怎么回事？\nD：您猜呀！", "duo", cast=CAST)
        self.assertEqual([t["role"] for t in p["turns"]], ["A", "D"])
        self.assertEqual(len(roster.members(p)), 4)

    def test_invalid_settings_rejected(self):
        for bad in (
            [],
            {},
            CAST[:1],
            CAST * 2,
            [CAST[1], CAST[0]],
            [CAST[0], dict(source="red", voice="unknown")],
            [CAST[0], dict(source="../foo.png", voice="me")],
            [CAST[0], dict(CAST[1], path="x")],
        ):
            with self.assertRaises(ValueError):
                duet.plan(TEXT, "duo", cast=bad)
        with self.assertRaisesRegex(ValueError, "还没加入"):
            duet.plan(TEXT, "duo", cast=CAST[:3])
        with self.assertRaisesRegex(ValueError, "位置"):
            duet.plan("中：您说啥？\n右：没事儿！", "duo", cast=CAST)

    def test_reference_indices_survive_clones(self):
        for crew, expected in [
            (CAST, ["actor.png", "actor-B.jpg", "actor-C.webp", "actor-D.png"]),
            ([CAST[0], CAST[0], CAST[1]], ["actor.png", "actor.png", "actor-C.jpg"]),
        ]:
            p = duet.plan("我先说两句。\nA：您有什么想法？\nB：我没想法。\n合：散会！", "reveal", cast=crew)
            p.update(formats=dict(B="jpg", C="webp" if len(crew) == 4 else "jpg", D="png"), seed=2)
            shots = layout.Schedule(p).shots(p["duration"])
            for i, shot in enumerate(shots):
                graph = camera.graph(p, i, "session", "actor.png", "test")
                node = graph["5"]["inputs"]
                refs = [
                    graph[v[0]]["inputs"]["image"] for k, v in node.items() if k.startswith("ref_images.")
                ]
                if shot.start < p["reveal"]:
                    self.assertEqual(refs, ["session/actor.png"])
                else:
                    self.assertEqual(refs, ["session/" + f for f in expected])
                    self.assertIn(f"<Picture {len(crew)}>", node["prompt"])
                    self.assertNotIn("twins", node["prompt"])
                    self.assertIn(f"<Picture {len(crew)}>", duet.group_prompt(p, True))
                    if shot.start == p["reveal"]:
                        self.assertNotIn("21", graph)

    def test_camera_order_and_occlusions(self):
        hits = np.array([[x, 45, x + 90, 155, 0.97] for x in (165, 455, 20, 310)])
        boxes = roster.ordered_boxes(hits, 4)
        self.assertEqual(boxes[:, 0].tolist(), [20, 165, 310, 455])
        self.assertIsNone(roster.ordered_boxes(hits, 3))
        self.assertIsNone(roster.ordered_boxes(hits[:3], 4))
        hits[0, :4] = hits[2, :4]
        self.assertIsNone(roster.ordered_boxes(hits, 4))

    def test_speech_planning(self):
        p = duet.plan(TEXT, "reveal", cast=CAST)
        planned = list(dialect.parts(p))
        self.assertEqual(
            [part[4] for part in planned],
            ["me", "me", "serena", "host", "vivian", "me", "serena", "host", "vivian"],
        )
        self.assertEqual(len(set(part[1] for part in planned)), len(planned))
        self.assertEqual(voice.personal_keys(layout.Schedule(p)), {"line01", "line02", "line06"})
        p = duet.plan(
            "A：您说呢？\nB：不知道啊。\n合：得嘞！",
            "duo",
            cast=[dict(source="lead", voice="vivian"), dict(source="red", voice="me")],
        )
        self.assertEqual(roster.files(p, p["turns"][-1]), {"me": "line03", "vivian": "line03-v1"})
        p = duet.plan(TEXT, "duo", cast=[dict(member, voice="host") for member in CAST])
        self.assertFalse(voice.personal_keys(layout.Schedule(p)))
        self.assertEqual(len(list(dialect.parts(p))), len(p["turns"]))

    def test_role_buffers_do_not_bleed(self):
        p = duet.plan(TEXT, "duo", cast=CAST)
        sr = voice.SR
        samples = np.ones(sr * p["duration"]) * 0.1
        # Check only array routing. No TTS, model, sound file, or output movie.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(voice, "check_performance", return_value=samples),
            patch.object(voice, "pace", return_value=np.ones(sr // 2) * 0.2),
            patch.object(voice, "norm", side_effect=lambda v, db: v),
            patch("soundfile.write") as output,
        ):
            w = Path(tmp)
            times = [[t["start"], t["end"]] for t in p["turns"]]
            (w / "timing.json").write_text(json.dumps(times), "utf8")
            stems = duet.tracks(w, p)
            self.assertEqual(output.call_count, len(duet.board(p)) * 4)
            master = duet_edit.stereo(p, stems)
            self.assertEqual(master.shape, (len(samples), 2))
            for t in p["turns"]:
                a, b = round(sr * t["start"]), round(sr * t["end"])
                self.assertEqual(np.any(stems[a:b] != 0, axis=0).tolist(), [k in t["role"] for k in "ABCD"])
                if t["role"] == "D":
                    self.assertGreater(master[a, 1], master[a, 0])
                if t["role"] == "A":
                    self.assertGreater(master[a, 0], master[a, 1])


class GroupApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for owner, key, value in (
            (studio, "OUTPUT", tmp / "out"),
            (sketch, "OUTPUT", tmp / "out"),
            (sketch, "JOBS", tmp / "private"),
            (sketch, "RED_PHOTO", tmp / "red.jpg"),
        ):
            stack.enter_context(patch.object(owner, key, value))
        sketch.RED_PHOTO.write_bytes(poster("red", "JPEG"))
        self.mock = stack.enter_context(patch.object(sketch, "generate"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.headers = {"X-Studio": "test"}
        self.api = TestClient(TestServer(studio.app_for(f"127.0.0.1:{port}", "test"), port=port))
        await self.api.start_server()
        self.addAsyncCleanup(self.api.close)

    def form(self, omit=False):
        data = aiohttp.FormData()
        for k, v in {"idea": TEXT, "casting": "reveal", "cast": json.dumps(CAST)}.items():
            data.add_field(k, v)
        for k, color in [("photo", "black"), ("photoC", "blue"), ("photoD", "green")]:
            if omit and k == "photoC":
                continue
            data.add_field(k, poster(color), filename="../../fake.png", content_type="image/png")
        return data

    async def test_cafe_two_uploads_and_preview(self):
        args = dict(idea=ROUTINE, casting="duo", template="cafe", cast=PAIR)
        plan = await (await self.api.post("/duet-plan", headers=self.headers, json=args)).json()
        self.assertEqual(plan["reveal"], 0)
        self.assertFalse(sketch.JOBS.exists())
        a, b = poster("gold"), poster("blue", "JPEG")
        for complete in (False, True):
            form = aiohttp.FormData()
            for key, value in dict(args, cast=json.dumps(PAIR), duration="auto").items():
                form.add_field(key, value)
            form.add_field("photo", a, filename="portrait")
            if complete:
                form.add_field("photoB", b, filename="portrait")
            response = await self.api.post("/sketch", headers=self.headers, data=form)
            self.assertEqual(response.status, 200 if complete else 400)
        for _ in range(75):
            state = await (await self.api.get("/status")).json()
            if not state["busy"]:
                break
            await asyncio.sleep(0.05)
        self.assertFalse(state.get("error"), state)
        self.mock.assert_called_once()
        folder = sketch.JOBS / state["project"]
        script = json.loads((folder / "script.json").read_text("utf8"))
        self.assertEqual((folder / "actor.png").read_bytes(), a)
        self.assertEqual((folder / "actor-B.jpg").read_bytes(), b)
        self.assertEqual(script["turns"], plan["turns"])
        self.assertEqual(script["shot_directions"], plan["shot_directions"])
        item = studio.read_project(folder.name)
        self.assertEqual((item["template"], item["dialect"], item["people"]), ("cafe", "beijing", 2))
        self.assertEqual(item["voices"], {"A": "vivian", "B": "me"})

    async def test_plan_only_never_dispatches(self):
        response = await self.api.post(
            "/duet-plan", headers=self.headers, json=dict(idea=TEXT, casting="duo", cast=CAST)
        )
        self.assertEqual((await response.json())["turns"][-1]["role"], "ABCD")
        self.assertFalse(sketch.JOBS.exists())
        self.assertEqual(
            (await self.api.get("/guest/red.jpg", headers={"Origin": "https://example.org"})).status, 403
        )
        self.assertEqual(
            (await self.api.post("/sketch", headers=self.headers, data=self.form(True))).status, 400
        )
        self.mock.assert_not_called()

    async def test_private_upload_and_recovery(self):
        r = await self.api.post("/sketch", headers=self.headers, data=self.form())
        self.assertEqual(r.status, 200)
        for _ in range(75):
            state = await (await self.api.get("/status")).json()
            if not state["busy"]:
                break
            await asyncio.sleep(0.05)
        self.assertFalse(state.get("error"), state)
        self.mock.assert_called_once()
        name = state["project"]
        work = sketch.JOBS / name
        self.assertEqual((work / "actor-B.jpg").read_bytes(), sketch.RED_PHOTO.read_bytes())
        self.assertEqual((work / "actor-D.png").read_bytes(), poster("green"))
        self.assertEqual((work / "actor-C.png").read_bytes(), poster("blue"))
        self.assertEqual((await self.api.get(f"/files/{name}/actor-C.png")).status, 404)
        self.assertEqual(studio.read_project(name)["people"], 4)
        self.assertNotIn("actor-", str(studio.read_project(name)))
        self.assertFalse((work.parent.parent / "fake.png").exists())
        self.assertFalse((sketch.OUTPUT / name / "final.mp4").exists())
