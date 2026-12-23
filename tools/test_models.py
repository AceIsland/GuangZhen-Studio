"""CPU-only checks. No network, media, credentials or installed models needed."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import models


class TestModels(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.body = b"a public model fixture"
        self.item = {
            "repo": "example/test",
            "revision": "a" * 40,
            "base": "vc",
            "path": "models--example--test/snapshots/" + "a" * 40 + "/demo.bin",
            "remote": "demo.bin",
            "download": True,
            "bytes": len(self.body),
            "sha256": hashlib.sha256(self.body).hexdigest(),
        }
        self.dest = self.base / "output.bin"

    def session(self, offset=0, data=None):
        session = MagicMock()
        response = session.get.return_value.__enter__.return_value
        response.status_code = 206 if offset else 200
        response.headers = {"Content-Range": f"bytes {offset}-{len(self.body) - 1}/{len(self.body)}"}
        response.iter_content.return_value = [self.body[offset:] if data is None else data]
        return session

    def test_resume_and_no_overwrite(self):
        part = self.base / ("." + self.item["sha256"] + ".part")
        part.write_bytes(self.body[:6])
        session = self.session(6)
        models.fetch(self.item, self.dest, session)
        self.assertEqual(session.get.call_args.kwargs["headers"]["Range"], "bytes=6-")
        self.assertTrue(models.verified(self.dest, self.item))
        self.assertFalse(part.exists())
        self.assertRaises(FileExistsError, models.fetch, self.item, self.dest, session)

    def test_corrupt_or_manual_files_not_installed(self):
        broken = self.session(data=b"?" * len(self.body))
        self.assertRaises(ValueError, models.fetch, self.item, self.dest, broken)
        self.assertFalse(self.dest.exists())
        session = self.session()
        self.assertRaises(ValueError, models.fetch, dict(self.item, download=False), self.dest, session)
        session.get.assert_not_called()

    def test_cache_refs_never_changed(self):
        roots = {"vc": self.base}
        self.assertEqual(models.check_refs([self.item], roots, True), 0)
        ref = models.cache_ref(self.base, self.item)
        self.assertEqual(ref.read_text("ascii"), self.item["revision"])
        ref.write_text("other", encoding="ascii")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(models.check_refs([self.item], roots, True), 1)
        self.assertEqual(ref.read_text("ascii"), "other")

    def test_paths_and_pin(self):
        for bad in ("../p", "/tmp/xx", "a/../b", "a\\b", "C:/path", "."):
            self.assertRaises(ValueError, models.relative, bad)
        self.assertRaises(ValueError, models.upstream, dict(self.item, revision="main"))
        self.assertIn("a%20b", models.upstream(dict(self.item, remote="a b")))

    def test_workflows_use_manifest(self):
        files = models.read_lock()
        declared = {Path(row["path"]).name for row in files if row["base"] == "comfy"}
        found = set()
        workflows = sorted((models.ROOT / "NativeStudio/workflows").glob("*.json"))
        self.assertEqual(len(workflows), 3)
        for workflow in workflows:
            canvas = json.loads(workflow.read_text("utf8"))
            ids = {node["id"] for node in canvas["nodes"]}
            for node in canvas["nodes"]:
                if node["type"] in {"CLIPLoader", "UNETLoader", "VAELoader"}:
                    found.add(node["widgets_values"][0])
            for link in canvas["links"]:
                self.assertIn(link[1], ids)
                self.assertIn(link[3], ids)
        self.assertEqual(found, declared)
        for row in files:
            if row["group"] in ("face", "wav2lip", "ollama") or row.get("repo") == "Lightricks/LTX-2.5":
                self.assertFalse(row["download"])


if __name__ == "__main__":
    unittest.main()
