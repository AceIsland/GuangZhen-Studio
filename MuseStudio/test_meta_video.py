"""Offline contract tests. No request ever reaches a network transport."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import requests

if __package__:
    from . import meta_video as meta
else:
    import meta_video as meta


KEY = "fake-meta-credential"
MP4 = b"\x00\x00\x00\x14ftypisom\x00\x00\x00\x00isom"
BASE = "https://api.meta.ai/v1/videos"


def reply(data, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = data if isinstance(data, bytes) else json.dumps(data).encode()
    return response


class MetaVideoTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.manifest = self.folder / "meta-jobs.json"
        self.clip = self.folder / "shot-01.mp4"
        self.events = []
        self.options = dict(folder=self.folder, shots=[{"prompt": "雨后纸船", "caption": "本地"}],
                            seconds=4, ratio="9:16", report=self.events.append,
                            key=KEY, confirmed_cents=32)
        self.send = self.enterContext(patch.object(requests.Session, "send"))
        self.sleep = self.enterContext(patch.object(meta.time, "sleep"))

    def render(self, **overrides):
        return meta.render(**(self.options | overrides))

    def tearDown(self):
        self.assertNotIn(KEY, str(self.events))
        for path in self.folder.iterdir():
            self.assertNotIn(KEY.encode(), path.read_bytes())

    def test_preflight_entire_batch_and_exact_budget(self):
        for change in ({"shots": []}, {"shots": [None]}, {"shots": [{}]},
                       {"shots": [{"prompt": "first"}, {"prompt": " "}], "confirmed_cents": 64},
                       {"seconds": 3, "confirmed_cents": 24}, {"seconds": 31, "confirmed_cents": 248},
                       {"seconds": 4.0}, {"ratio": "2:1"}, {"key": ""}, {"key": " "},
                       {"key": KEY + "\r\nbad"}, {"shots": [{"prompt": "bad " + KEY}]},
                       {"shots": [{"prompt": "Animate @Image1"}]},
                       {"confirmed_cents": None}, {"confirmed_cents": 31},
                       {"confirmed_cents": 33}, {"confirmed_cents": 32.0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render(**change)
        self.send.assert_not_called()
        self.assertFalse(self.manifest.exists())

    def test_multiple_shots_only_send_prompts_and_skip_saved_files(self):
        shots = self.options["shots"] + [{"prompt": "起风了", "reference_videos": ["private"]}]
        self.send.side_effect = [
            reply({"id": "video_a", "status": "queued"}),
            reply({"id": "video_a", "status": "in_progress"}),
            reply({"id": "video_a", "status": "completed"}), reply(MP4),
            reply({"id": "video_b", "status": "completed"}), reply(MP4)]
        paths = self.render(shots=shots, confirmed_cents=64)
        self.assertEqual(paths, [self.clip, self.folder / "shot-02.mp4"])
        self.assertEqual([p.read_bytes() for p in paths], [MP4, MP4])
        sent = [call.args[0] for call in self.send.call_args_list]
        self.assertEqual([(r.method, r.url) for r in sent], [
            ("POST", BASE), ("GET", BASE + "/video_a"), ("GET", BASE + "/video_a"),
            ("GET", BASE + "/video_a/content"), ("POST", BASE), ("GET", BASE + "/video_b/content")])
        for req in sent:
            self.assertEqual(req.headers["Authorization"], "Bearer " + KEY)
            self.assertNotIn(KEY, req.url)
        for index, req in enumerate((sent[0], sent[4])):
            self.assertEqual(json.loads(req.body), dict(prompt=shots[index]["prompt"], duration=4,
                             ratio="9:16", resolution="720p", model="muse-video-2.0"))
        self.assertEqual([call.args for call in self.sleep.call_args_list], [(12,), (12,)])
        self.assertEqual(self.render(shots=shots, confirmed_cents=64), paths)
        self.assertEqual(self.send.call_count, 6)
        self.assertNotIn("雨后纸船", self.manifest.read_text())

    def test_id_saved_before_poll_and_reused_after_network_error(self):
        def interrupt(request, **kwargs):
            if request.method == "POST":
                return reply({"id": "video_1", "status": "queued"})
            self.assertEqual(json.loads(self.manifest.read_text())["ids"], ["video_1"])
            raise requests.Timeout(KEY)
        self.send.side_effect = interrupt
        with self.assertRaises(RuntimeError) as error:
            self.render()
        self.assertNotIn(KEY, str(error.exception))
        self.send.side_effect = [reply({"status": "completed"}), reply(MP4)]
        self.assertEqual(self.render(), [self.clip])
        self.assertEqual([c.args[0].method for c in self.send.call_args_list],
                         ["POST", "GET", "GET", "GET"])

    def test_ambiguous_post_cannot_double_charge(self):
        for result in (requests.Timeout(KEY), reply({"message": KEY}, 503),
                       reply(b"not json"), reply({"id": KEY}), reply({"id": "../bad"})):
            with self.subTest(result=result):
                self.manifest.unlink(missing_ok=True)
                self.send.reset_mock()
                self.send.side_effect = [result]
                for _ in range(2):
                    with self.assertRaises(RuntimeError) as error:
                        self.render()
                    self.assertNotIn(KEY, str(error.exception))
                self.send.assert_called_once()
                self.assertFalse(self.clip.exists())

    def test_known_auth_rejection_can_be_fixed(self):
        self.send.side_effect = [reply({"message": KEY}, 401),
                                 reply({"id": "video_1", "status": "completed"}), reply(MP4)]
        with self.assertRaisesRegex(RuntimeError, "401") as error:
            self.render()
        self.assertNotIn(KEY, str(error.exception))
        self.assertEqual(self.render(key="fake-new-key"), [self.clip])

    def test_server_failure_keeps_job_without_new_post(self):
        failure = reply({"id": "video_1", "status": "failed",
                         "error": {"message": KEY, "retryable": True}})
        self.send.side_effect = [failure, failure]
        for _ in range(2):
            with self.assertRaises(RuntimeError) as error:
                self.render()
            self.assertNotIn(KEY, str(error.exception))
        self.assertEqual([c.args[0].method for c in self.send.call_args_list], ["POST", "GET"])

    def test_non_video_download_and_mismatched_retry_fail_closed(self):
        self.send.side_effect = [reply({"id": "video_1", "status": "completed"}), reply(KEY.encode())]
        with self.assertRaises(RuntimeError):
            self.render()
        self.assertFalse(self.clip.exists())
        with self.assertRaises(RuntimeError):
            self.render(shots=[{"prompt": "different"}])
        self.manifest.write_text("{")
        with self.assertRaises(RuntimeError):
            self.render()
        self.assertEqual(self.send.call_count, 2)

    def test_simultaneous_run_cannot_submit_twice(self):
        with meta._exclusive(self.folder), self.assertRaises(RuntimeError):
            self.render()
        self.send.assert_not_called()

    def test_mid_batch_download_retry_only_fetches_remaining_clip(self):
        batch = dict(shots=[{"prompt": "first"}, {"prompt": "last"}], confirmed_cents=64)
        self.send.side_effect = [
            reply({"id": "one", "status": "completed"}), reply(MP4),
            reply({"id": "two", "status": "completed"}), requests.ConnectionError(KEY),
            reply({"id": "two", "status": "completed"}), reply(MP4)]
        with self.assertRaises(RuntimeError):
            self.render(**batch)
        self.assertTrue(self.clip.exists())
        self.assertFalse((self.folder / "shot-02.mp4").exists())
        self.render(**batch)
        self.assertEqual([(c.args[0].method, c.args[0].url) for c in self.send.call_args_list[4:]],
                         [("GET", BASE + "/two"), ("GET", BASE + "/two/content")])

    def test_redirect_cannot_forward_key_or_automatically_retry(self):
        redirect = reply({}, 307)
        redirect.headers["Location"] = "https://example.invalid/"
        self.send.return_value = redirect
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.render()
        self.send.assert_called_once()
        self.assertFalse(self.send.call_args.kwargs["allow_redirects"])


if __name__ == "__main__":
    unittest.main()
