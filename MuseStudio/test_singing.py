"""Local tests. The generated test tone never goes to a video model."""
import asyncio
import io
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np
from aiohttp.test_utils import TestClient,TestServer
import singing
import studio


def tone():
    raw=io.BytesIO()
    with wave.open(raw,"wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes((np.sin(2*np.pi*440*np.arange(12*44100)/44100)*2048).astype("<i2").tobytes())
    return raw.getvalue()


class Singing(unittest.IsolatedAsyncioTestCase):
    def test_cut(self):
        with tempfile.TemporaryDirectory() as d:
            wav=Path(d)/"speech.wav"
            for start,seconds in [(0,10),(4.5,7.5)]:
                self.assertAlmostEqual(singing.prepare_audio(tone(),start,wav),seconds)
                with wave.open(str(wav),"rb") as f:
                    self.assertEqual((f.getnchannels(),f.getframerate(),f.getnframes()),(2,32000,seconds*32000))
            for start in [11,"",-1,"nan"]:
                with self.assertRaises(ValueError):
                    singing.prepare_audio(tone(),start,wav)
            with self.assertRaises(ValueError):
                singing.prepare_audio(b"not audio",0,wav)

    async def test_endpoint(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port=s.getsockname()[1]
        app=studio.app_for(f"127.0.0.1:{port}","local-test")
        async with TestClient(TestServer(app,port=port)) as api:
            self.assertEqual((await api.post("/sing",data=b"bad")).status,403)
            headers={"X-Studio":"local-test","Content-Type":"application/octet-stream"}
            with patch.object(singing,"generate",return_value="test") as start,patch.object(studio,"read_project",return_value={"done":True,"mode":"sing"}):
                self.assertEqual((await api.post("/sing?start=1.5",data=tone(),headers=headers)).status,200)
                for _ in range(50):
                    state=await (await api.get("/status")).json()
                    if not state["busy"]:
                        break
                    await asyncio.sleep(.01)
                self.assertEqual(state.get("video"),{"done":True,"mode":"sing"})
                self.assertEqual(start.call_args.args[1],"1.5")
