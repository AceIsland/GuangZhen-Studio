"""Offline regression checks for the two-person cafe template, without loading AI models."""

from pathlib import Path
import tempfile
import unittest
import json
from unittest.mock import patch

import numpy as np
import soundfile as sf

from sketch import cafe, cafe_voice, dialect, duet, layout, native_duet as native, roster, voice


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.n = 72
        self.planes = [np.full((168, 200), t, np.uint8) for t in range(self.n)]
        self.boxes = np.tile([[20, 20, 60, 90], [142, 22, 179, 92]], (self.n, 1, 1))
        self.active = np.zeros((self.n, 2), dtype=bool)
        self.active[26:55, 0] = True
        self.opening = np.full((self.n, 2), 0.035)
        self.opening[13:56, 0] = 0.18

    def paths(self, hold=None):
        return native.timing(self.planes, self.boxes, self.active, self.opening, hold)

    def test_separate_tracks_and_reaction(self):
        (a, b), band = self.paths()
        self.assertGreaterEqual(np.flatnonzero(a >= 13)[0], 19)
        self.assertTrue(np.all((np.diff(a) >= 0) & (np.diff(a) <= 2)))
        self.assertEqual((a[0], a[-1]), (0, 71))
        np.testing.assert_array_equal(b, np.arange(72))
        self.assertTrue(60 < band[0] < band[1] < 142)
        self.opening[:, 1] = 0.14  # an unchanging smile
        self.assertTrue(np.array_equal(self.paths()[0][1], b))
        (a, b), _ = self.paths(hold=45)
        for seq in (a, b):
            self.assertEqual(seq[55], 55)
            self.assertTrue((seq[55:] == 55).all())
            self.assertLessEqual(np.diff(seq).max(), 2)

    def test_no_face_blending_in_yuv(self):
        tracks, band = self.paths()
        self.assertNotEqual(tracks[0][20], tracks[1][20])
        first, second = [self.planes[t[20]] for t in tracks]
        mixed = native.combine(first, second, band)
        for lo, hi, width in ((0, 112, 200), (112, 140, 100), (140, 168, 100)):
            plane = mixed[lo:hi].reshape(-1, width)
            self.assertTrue((plane[:, : width * 60 // 200] == first[0, 0]).all())
            self.assertTrue((plane[:, width * 142 // 200 :] == second[0, 0]).all())
        self.boxes[0, 1, 0] = 80
        (a, b), band = self.paths()
        self.assertIsNone(band)
        np.testing.assert_array_equal(a, np.arange(72))
        np.testing.assert_array_equal(a, b)

    def test_isolated_speech_clock_and_cache(self):
        with tempfile.TemporaryDirectory() as d:
            wav = Path(d) / "A.wav"
            x = np.repeat(self.active[:, 0] * 0.12, native.RATE // native.FPS)
            x[30 * 2000 : 35 * 2000] = 0
            sf.write(wav, x, native.RATE)
            np.testing.assert_array_equal(native.speech_frames(wav, self.n), self.active[:, 0])
            self.assertRaises(ValueError, native.speech_frames, wav, self.n + 1)
            mapping = Path(d) / "take01.native.json"
            self.assertFalse(duet.native_ready(mapping, 3))
            tracks, band = self.paths()
            data = dict(
                version=roster.NATIVE_VERSION,
                frames=self.n,
                band=band,
                tracks={r: t.tolist() for r, t in zip("AB", tracks)},
            )
            mapping.write_text(json.dumps(data), "utf8")
            self.assertTrue(duet.native_ready(mapping, 3))
            self.assertFalse(duet.native_ready(mapping, 2))
            data["tracks"]["A"][5] = 0
            mapping.write_text(json.dumps(data), "utf8")
            self.assertFalse(duet.native_ready(mapping, 3))

    def test_measured_audio_cues_continue_across_shots(self):
        p = duet.plan(cafe.EXAMPLE, "duo", None, cast_for("me", "serena"), cafe.ID)
        times = [(t["start"] + 0.06, t["end"] - 0.08) for t in p["turns"]]
        cafe.direct(p, times)
        for field in ("shot_directions", "retry_directions"):
            self.assertIn("0.06-2.75s Only LEFT speaks.", p[field]["take01"])
            self.assertIn("2.89-5.28s Only LEFT speaks.", p[field]["take01"])
            self.assertIn("5.42-6.00s Only RIGHT speaks.", p[field]["take01"])
            self.assertIn("0.00-1.19s Only RIGHT speaks.", p[field]["take02"])


def cast_for(a, b):
    return [dict(voice=a, source="lead"), dict(voice=b, source="upload")]


def sample(level=0.1, length=1.45):
    time = np.arange(round(cafe_voice.RATE * length)) / cafe_voice.RATE
    return (np.sin(2 * np.pi * 220 * time) * level).astype("float32")


class TestVoiceModel:
    """Encode timbre as amplitude so the selected clip can be checked without a GPU."""

    def __init__(self):
        self.prompts = []

    def embed(self, wav):
        return np.eye(3)[round(float(np.max(wav)) * 10) - 1]

    def perform(self, key, audio, transcript, text, seed, attempt):
        self.prompts.append((key, transcript, text))
        return audio.copy()


class VoiceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.model = TestVoiceModel()

    def script(self, a, b):
        script = duet.plan(
            "A：您吃了吗？\nB：我吃过啦！\nA：还想吃吗？\nB：我再来点！\nB：买单吧您！\n合：谢谢您呐！",
            "duo",
            11,
            cast_for(a, b),
            cafe.ID,
        )
        script["seed"] = 13
        return script

    def write(self, key, level):
        sf.write(self.work / (key + ".wav"), sample(level), cafe_voice.RATE)

    def test_both_women_use_their_own_reference_and_joint_line(self):
        p = self.script("vivian", "serena")
        groups = dialect.anchored_roles(p)
        self.assertEqual(list(groups), ["A", "B"])
        for key, level in (
            ("line01", 0.1),
            ("line02", 0.2),
            ("line03", 0.1),
            ("line04", 0.2),
            ("line05", 0.3),
            ("line06", 0.3),
            ("line06-v1", 0.1),
        ):
            self.write(key, level)
        cafe_voice.stabilize(self.work, p, self.model)
        folder = self.work / "cafe-voices"
        choices = json.loads((folder / "choices.json").read_text("utf8"))
        self.assertEqual(choices["line05"]["selected"], "line04")
        self.assertEqual(choices["line03"]["selected"], "original")
        for role, items in groups.items():
            for i, key, _ in items:
                self.assertEqual(choices[key]["role"], role)
                chosen = voice.line_file(self.work, key, layout.Schedule(p))
                self.assertEqual(chosen, folder / (key + ".wav"))
                self.assertAlmostEqual(max(cafe_voice.read(chosen)), 0.1 if role == "A" else 0.2, places=4)
        self.assertAlmostEqual(max(cafe_voice.read(self.work / "line05.wav")), 0.3, places=4)
        self.assertEqual(dialect.anchored_roles({k: v for k, v in p.items() if k != "template"}), {})

    def test_left_female_and_my_voice_never_share_a_reference(self):
        p = self.script("serena", "me")
        groups = dialect.anchored_roles(p)
        self.assertEqual([k for _, k, _ in groups["A"]], ["line01", "line03", "line06-v1"])
        for i, k, _, _, timbre, _ in dialect.parts(p):
            if k != "line03":
                self.write(k, 0.1 if timbre == "serena" else 0.2)
        cafe_voice.stabilize(self.work, p, self.model)
        self.assertTrue(self.model.prompts)
        self.assertEqual({k for k, _, _ in self.model.prompts}, {"line01"})
        self.assertTrue((self.work / "cafe-voices" / "line03.wav").is_file())
        self.assertEqual(voice.line_file(self.work, "line06", layout.Schedule(p)), self.work / "line06.wav")
        self.assertEqual(dialect.anchored_roles(self.script("me", "host")), {})
        short = duet.plan("A：您吃了吗？\nB：还没呢！", "duo", None, cast_for("me", "vivian"), cafe.ID)
        self.assertEqual(dialect.anchored_roles(short), {})

    def test_legacy_ready_flags_do_not_skip_consistency_pass(self):
        p = self.script("host", "serena")
        clock = layout.Schedule(p)
        for kind in ("voice", "delivery"):
            (self.work / f"{kind}-v2.ready").touch()
        calls = []

        def synth(work, name, *args):
            calls.append(name)
            if name == "Qwen3-TTS":
                for _, key, _, _, _, _ in dialect.parts(p):
                    self.write(key, 0.1)
            elif name == "Qwen3-TTS-Base":
                cafe_voice.stabilize(work, p, self.model)

        with (
            patch.object(voice, "check"),
            patch.object(dialect, "reference_path"),
            patch.object(voice, "run", synth),
        ):
            for _ in range(2):
                voice.generate(self.work, "北京话", p["duration"], lambda s: None, clock)
        self.assertEqual(calls, ["Qwen3-TTS", "Qwen3-TTS-Base"])
        stems = duet.tracks(self.work, p)
        for turn in p["turns"]:
            a, b = [round(turn[key] * voice.SR) for key in ("start", "end")]
            for j, role in enumerate("AB"):
                self.assertEqual(bool(stems[a:b, j].any()), role in turn["role"])

    def test_avoid_unrelated_references_if_entire_role_missing(self):
        self.write("line01", 0.2)
        p = self.script("me", "vivian")
        with self.assertRaisesRegex(ValueError, "角色 B"):
            cafe_voice.stabilize(self.work, p, self.model)
        self.assertEqual(self.model.prompts, [])


if __name__ == "__main__":
    unittest.main()
