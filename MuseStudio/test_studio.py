"""Local integration checks. Never submits a generation request to a remote host."""
import asyncio
from pathlib import Path
import shutil
import subprocess
import imageio_ffmpeg
import tempfile
import unittest
from unittest.mock import patch

import av
from aiohttp.test_utils import TestClient, TestServer
import finish
import local_video
from plan import OUTPUT, ROOT
import studio

DEMO = next(OUTPUT.glob("*-demo"), None)


class MediaTest(unittest.TestCase):
    def test_bounds_and_confirmation(self):
        self.assertRaises(ValueError, studio.checked, dict(mode="local", seconds=30, ratio="16:9"))
        self.assertRaises(ValueError, studio.render, dict(mode="meta", seconds=4, ratio="16:9",
            key="dummy-not-a-key", shots=[{"prompt":"paper boat"}]), print)
        nodes = local_video.graph("A paper boat", 5, "9:16", 123, "test")
        latent = next(v["inputs"] for v in nodes.values() if v["class_type"]=="EmptyLTXVLatentVideo")
        self.assertEqual((latent["width"], latent["height"], latent["length"]), (320,576,121))

    def test_two_shots(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            folder = Path(d)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                "-f", "lavfi", "-i", "color=c=navy:s=576x324:r=24:d=4",
                "-f", "lavfi", "-i", "sine=frequency=330:duration=4",
                "-c:v", "libx264", "-c:a", "aac", "shot-01.mp4"], cwd=folder, check=True, timeout=30)
            shutil.copyfile(folder/"shot-01.mp4", folder/"shot-02.mp4")
            result=finish.assemble(folder, [{"caption":"雨后"},{"caption":"清晨"}], 4)
            self.assertEqual(result, dict(width=576, height=324, seconds=8.0, fps=24.0, audio=True))
            self.assertIn("00:00:04,000 --> 00:00:08,000", (folder/"captions.srt").read_text("utf-8-sig"))
            with av.open(str(folder/"final.mp4")) as src:
                self.assertEqual(src.streams.video[0].frames, 192)
                self.assertEqual(len(src.streams.subtitles),1)


class WebTest(unittest.IsolatedAsyncioTestCase):
    async def test_app(self):
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port=sock.getsockname()[1]
        app=studio.app_for(f"127.0.0.1:{port}", "only-for-this-test")
        async with TestClient(TestServer(app,port=port)) as api:
            self.assertIn("only-for-this-test", await (await api.get("/")).text())
            self.assertEqual((await api.get("/history", headers={"Origin":"https://example.invalid"})).status,403)
            self.assertEqual((await api.post("/render",json={})).status,403)
            self.assertEqual((await api.get("/files/invalid/final.mp4")).status,404)
            response = await (await api.get("/history")).json()
            if DEMO:
                self.assertTrue(any(p["done"] and p["id"]==DEMO.name for p in response["history"]))
                partial=await api.get(f"/files/{DEMO.name}/final.mp4",headers={"Range":"bytes=0-11"})
                self.assertEqual(partial.status,206)
                self.assertEqual((await partial.read())[4:8],b"ftyp")
            settings=dict(mode="local",idea="测试",count=1,ratio="16:9",seconds=4)
            with patch.object(studio,"storyboard",return_value=response["example"]):
                r=await api.post("/plan",json=settings,headers={"X-Studio":"only-for-this-test"})
                self.assertEqual(r.status,200)
                for _ in range(20):
                    result=await (await api.get("/status")).json()
                    if not result["busy"]:
                        break
                    await asyncio.sleep(.05)
                self.assertEqual(result["plan"],response["example"])
