"""Wave 10 regression tests for VLM image keying, operator-safe normalization, [hidden] CSS, and CSP (v0.2.6)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]
UI = APP / "ui"

_spec = importlib.util.spec_from_file_location("rts_w10_main", APP / "src" / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)

service = importlib.import_module("rocko_train_studio_src.service")
audit = importlib.import_module("rocko_train_studio_src.audit")
MANIFEST = json.loads((APP / "rocko-app.json").read_text(encoding="utf-8"))


class Wave10TrainStudioFixesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = Path(os.path.realpath(self.tmp))
        env = mock.patch.dict(os.environ, {"ROCKO_TRAIN_ROOT": str(self.root)})
        env.start()
        self.addCleanup(env.stop)
        for target, value in (("packages", {}), ("gpu_info", ("", 0.0))):
            p = mock.patch.object(service, target, lambda value=value: value)
            p.start()
            self.addCleanup(p.stop)

    def _call(self, tool: str, args: dict) -> dict:
        res = main.invoke(tool, args, {"read_only": True})
        schema = next(t for t in MANIFEST["tools"] if t["name"] == tool)["output_schema"]
        service.check_schema(res, schema, tool)
        return res

    def _write_bytes(self, rel: str, data: bytes) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def _write_text(self, rel: str, text: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def test_vlm_image_keys_by_sha256_and_relative_path_never_bare_filename(self) -> None:
        # 1. Distinct images with identical bare filename train/0001.jpg vs val/0001.jpg -> ZERO false leaks
        self._write_bytes("models/hf_datasets/vlm/train/0001.jpg", b"\xff\xd8\xffTRAIN_CAT_IMAGE_BYTES")
        self._write_bytes("models/hf_datasets/vlm/val/0001.jpg", b"\xff\xd8\xffVAL_DOG_IMAGE_BYTES")
        chat = [{"role": "user", "content": "Describe this image."}, {"role": "assistant", "content": "A photo."}]
        tr_file = self._write_text(
            "models/hf_datasets/vlm/train.jsonl",
            json.dumps({"images": ["train/0001.jpg"], "messages": chat}) + "\n",
        )
        ev_file = self._write_text(
            "models/hf_datasets/vlm/val.jsonl",
            json.dumps({"images": ["val/0001.jpg"], "messages": chat}) + "\n",
        )
        clean = self._call("dataset_split_audit", {
            "train_path": str(tr_file), "eval_path": str(ev_file), "format": "vlm_jsonl",
        })
        self.assertTrue(clean["ok"], clean)
        self.assertEqual(clean["status"], "clean")
        self.assertEqual(clean["total_leaked_eval_rows"], 0)

        # 2. Identical image bytes under DIFFERENT filenames train/a.jpg vs val/z.jpg -> TRUE leak caught by SHA-256!
        dup_bytes = b"\xff\xd8\xffEXACT_DUPLICATE_IMAGE"
        self._write_bytes("models/hf_datasets/vlm_dup/train/a.jpg", dup_bytes)
        self._write_bytes("models/hf_datasets/vlm_dup/val/z.jpg", dup_bytes)
        tr_dup = self._write_text(
            "models/hf_datasets/vlm_dup/train.jsonl",
            json.dumps({"images": ["train/a.jpg"], "messages": chat}) + "\n",
        )
        ev_dup = self._write_text(
            "models/hf_datasets/vlm_dup/val.jsonl",
            json.dumps({"images": ["val/z.jpg"], "messages": chat}) + "\n",
        )
        leaked = self._call("dataset_split_audit", {
            "train_path": str(tr_dup), "eval_path": str(ev_dup), "format": "vlm_jsonl",
        })
        self.assertTrue(leaked["ok"], leaked)
        self.assertEqual(leaked["status"], "leaked")
        self.assertEqual(leaked["exact_sample_leaks"], 1)

        # 3. Missing/unreadable images fall back to normalized relative path (NOT bare filename!)
        tr_missing = self._write_text(
            "models/hf_datasets/vlm_miss/train.jsonl",
            json.dumps({"images": ["train/0001.jpg"], "messages": chat}) + "\n",
        )
        ev_missing = self._write_text(
            "models/hf_datasets/vlm_miss/val.jsonl",
            json.dumps({"images": ["val/0001.jpg"], "messages": chat}) + "\n",
        )
        clean_miss = self._call("dataset_split_audit", {
            "train_path": str(tr_missing), "eval_path": str(ev_missing), "format": "vlm_jsonl",
        })
        self.assertTrue(clean_miss["ok"], clean_miss)
        self.assertEqual(clean_miss["status"], "clean")
        self.assertEqual(clean_miss["total_leaked_eval_rows"], 0)

    def test_math_and_code_operators_preserved_during_normalization(self) -> None:
        self.assertNotEqual(audit._normalize_text("3 + 4"), audit._normalize_text("3 * 4"))
        self.assertNotEqual(audit._normalize_text("x = -1"), audit._normalize_text("x = 1"))
        self.assertNotEqual(audit._normalize_text("a > b"), audit._normalize_text("a < b"))
        self.assertEqual(
            audit._normalize_text("What is QLoRA?"),
            audit._normalize_text("  what is qlora!!! "),
        )

        tr_file = self._write_text(
            "models/hf_datasets/math/train.jsonl",
            "\n".join([
                json.dumps({"prompt": "Evaluate 3 + 4", "answer": "7"}),
                json.dumps({"prompt": "Solve x = -1", "answer": "-1"}),
                json.dumps({"prompt": "Check a > b", "answer": "true"}),
            ]) + "\n",
        )
        ev_file = self._write_text(
            "models/hf_datasets/math/val.jsonl",
            "\n".join([
                json.dumps({"prompt": "Evaluate 3 * 4", "answer": "12"}),
                json.dumps({"prompt": "Solve x = 1", "answer": "1"}),
                json.dumps({"prompt": "Check a < b", "answer": "false"}),
            ]) + "\n",
        )
        res = self._call("dataset_split_audit", {
            "train_path": str(tr_file), "eval_path": str(ev_file), "format": "grpo_jsonl",
        })
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "clean")
        self.assertEqual(res["total_leaked_eval_rows"], 0)
        self.assertEqual(res["normalized_prompt_leaks"], 0)

    def test_hidden_css_rule_and_strict_csp_meta_and_version_026(self) -> None:
        css = (UI / "styles.css").read_text(encoding="utf-8")
        self.assertRegex(css, r"\[hidden\]\s*\{\s*display:\s*none\s*!important;\s*\}")

        html = (UI / "index.html").read_text(encoding="utf-8")
        self.assertIn('http-equiv="Content-Security-Policy"', html)
        self.assertIn("default-src 'none'", html)
        self.assertIn("script-src 'self'", html)
        self.assertIn("style-src 'self'", html)
        self.assertNotIn("unsafe-inline", html)
        self.assertNotIn("<style", html.lower())
        self.assertNotRegex(html, r"\bstyle\s*=")
        self.assertNotRegex(html, r"\bon[a-z]+\s*=")
        self.assertIn(">v0.2.6<", html)
        self.assertEqual(MANIFEST["version"], "0.2.6")


if __name__ == "__main__":
    unittest.main()
