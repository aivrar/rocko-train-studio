"""Unit tests for Rocko Train Studio v0.2.5 dataset_split_audit, run_compare, path safety, and strict CSP UI."""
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
import time
import unittest
from unittest import mock

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]
UI = APP / "ui"

_spec = importlib.util.spec_from_file_location("rts_audit_main", APP / "src" / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)


def _mod(name: str):
    return importlib.import_module("rocko_train_studio_src." + name)


paths, service, db = (_mod(n) for n in ("paths", "service", "db"))
MANIFEST = json.loads((APP / "rocko-app.json").read_text(encoding="utf-8"))


class TrainAuditAndCompareTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = Path(os.path.realpath(self.tmp))
        env = mock.patch.dict(os.environ, {"ROCKO_TRAIN_ROOT": str(self.root), "ROCKO_TRAIN_DRY_DELAY": "0.02"})
        env.start()
        self.addCleanup(env.stop)
        for target, value in (("packages", {}), ("gpu_info", ("", 0.0))):
            patch = mock.patch.object(service, target, lambda value=value: value)
            patch.start()
            self.addCleanup(patch.stop)

    def _call(self, tool: str, args: dict, ctx: dict | None = None) -> dict:
        res = main.invoke(tool, args, ctx or {})
        schema = next(t for t in MANIFEST["tools"] if t["name"] == tool)["output_schema"]
        service.check_schema(res, schema, tool)
        self.assertLess(len(json.dumps(res).encode("utf-8")), 36_000)
        return res

    def _write(self, rel: str, text: str) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    # ---------------------------------------------------------------- dataset_split_audit
    def test_split_audit_exact_and_normalized_leakage_percentiles_and_gpu_tiers(self) -> None:
        train_rows = [
            json.dumps({"instruction": "Explain gradient checkpointing.", "output": "Recomputes activations during backward pass to save VRAM."}),
            json.dumps({"instruction": "Explain gradient checkpointing.", "output": "Recomputes activations during backward pass to save VRAM."}),  # internal dup
            json.dumps({"instruction": "What is LoRA rank?", "output": "Rank controls the low-rank adapter bottleneck dimension."}),
            json.dumps({"instruction": "Summarize QLoRA NF4 quantization.", "output": "NF4 stores frozen base weights in 4-bit NormalFloat with double quantization."}),
            json.dumps({"instruction": "Describe cosine learning rate decay " + ("detail " * 40), "output": "Smoothly decays learning rate along a half-cosine schedule."}),
        ]
        eval_rows = [
            # 1. Exact full sample leak
            json.dumps({"instruction": "Explain gradient checkpointing.", "output": "Recomputes activations during backward pass to save VRAM."}),
            # 2. Exact prompt leak (different output)
            json.dumps({"instruction": "What is LoRA rank?", "output": "A completely rewritten answer about matrix factorization."}),
            # 3. Normalized prompt leak (uppercase + extra whitespace + punctuation variance)
            json.dumps({"instruction": "  SUMMARIZE   QLoRA NF4 quantization!!! ", "output": "Different wording on 4-bit quantization."}),
            # 4. Clean unseen eval sample
            json.dumps({"instruction": "How does DPO differ from PPO?", "output": "DPO directly optimizes preference pairs without a separate reward model."}),
            # 5. Clean unseen eval sample
            json.dumps({"instruction": "Why pin HF_HOME off C: drive?", "output": "Keeps portable weights and caches isolated on the portable volume."}),
        ]

        tr_ds = self._call("dataset_register", {
            "name": "sft_train", "modality": "llm", "format": "alpaca_jsonl", "sample_rows": train_rows,
        })
        ev_ds = self._call("dataset_register", {
            "name": "sft_eval", "modality": "llm", "format": "alpaca_jsonl", "sample_rows": eval_rows,
        })
        self.assertTrue(tr_ds["ok"] and ev_ds["ok"])

        # Works in read-only mode
        res = self._call(
            "dataset_split_audit",
            {
                "train_dataset_id": tr_ds["dataset_id"],
                "eval_dataset_id": ev_ds["dataset_id"],
                "model_params_b": 8.0,
                "target_effective_batch": 16,
            },
            ctx={"read_only": True},
        )
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["status"], "leaked")
        self.assertEqual(res["train_count"], 5)
        self.assertEqual(res["eval_count"], 5)
        self.assertEqual(res["train_internal_duplicates"], 1)
        self.assertEqual(res["eval_internal_duplicates"], 0)
        self.assertEqual(res["exact_sample_leaks"], 1)
        self.assertEqual(res["exact_prompt_leaks"], 2)  # rows 1 & 2
        self.assertEqual(res["normalized_sample_leaks"], 1)
        self.assertEqual(res["normalized_prompt_leaks"], 3)  # rows 1, 2, & 3
        self.assertEqual(res["total_leaked_eval_rows"], 3)
        self.assertAlmostEqual(res["leakage_pct"], 60.0, delta=0.01)
        kinds = [ex["kind"] for ex in res["leak_examples"]]
        self.assertEqual(kinds, ["exact_sample", "exact_prompt", "normalized_prompt"])

        # Token-length percentiles: p50 <= p95 <= max
        ts = res["token_stats"]
        self.assertGreater(ts["p50"], 0)
        self.assertLessEqual(ts["p50"], ts["p95"])
        self.assertLessEqual(ts["p95"], ts["max"])
        self.assertGreaterEqual(ts["recommended_max_seq_len"], 256)

        # Safe micro-batch / grad-accum recommendations for 12GB / 24GB / 48GB GPUs
        recs = res["gpu_recommendations"]
        self.assertEqual([g["gpu_vram_gb"] for g in recs], [12, 24, 48])
        for g in recs:
            self.assertEqual(g["effective_batch_size"], g["micro_batch_size"] * g["grad_accum"])
            self.assertGreaterEqual(g["effective_batch_size"], 16)
            self.assertTrue(g["grad_checkpointing"])
        self.assertLessEqual(recs[0]["micro_batch_size"], recs[2]["micro_batch_size"])

    def test_split_audit_clean_chatml_raw_paths_and_path_security(self) -> None:
        tr_file = self._write(
            "models/hf_datasets/splits/train.jsonl",
            "\n".join([
                json.dumps({"messages": [{"role": "user", "content": "Hello world"}, {"role": "assistant", "content": "Hi there!"}]}),
                json.dumps({"messages": [{"role": "user", "content": "Explain Python dicts"}, {"role": "assistant", "content": "Hash tables."}]}),
            ]) + "\n",
        )
        ev_file = self._write(
            "models/hf_datasets/splits/val.jsonl",
            json.dumps({"messages": [{"role": "user", "content": "What is SQLite WAL?"}, {"role": "assistant", "content": "Write-ahead logging."}]}) + "\n",
        )
        clean = self._call("dataset_split_audit", {
            "train_path": str(tr_file),
            "eval_path": str(ev_file),
            "format": "chatml_jsonl",
        })
        self.assertTrue(clean["ok"], clean)
        self.assertEqual(clean["status"], "clean")
        self.assertEqual(clean["total_leaked_eval_rows"], 0)
        self.assertEqual(clean["leakage_pct"], 0.0)

        # Path guards: block C:, traversal, denied segments, and non-.txt plain_text
        for bad_path, expected_codes in (
            ("C:\\Windows\\system.ini", ("path.forbidden_drive",)),
            ("/mnt/c/Users/secret.jsonl", ("path.forbidden_drive",)),
            (f"{self.root}/models/../../etc/passwd", ("path.traversal",)),
            (str(self._write("models/secrets/leak.jsonl", "{}\n")), ("path.forbidden",)),
        ):
            r = self._call("dataset_split_audit", {
                "train_path": bad_path, "eval_path": str(ev_file), "format": "chatml_jsonl",
            })
            self.assertFalse(r["ok"], r)
            self.assertIn(r["error"]["code"], expected_codes)

        bad_txt = self._write("models/hf_datasets/splits/not_txt.json", "hello\n")
        r_ext = self._call("dataset_split_audit", {
            "train_path": str(bad_txt), "eval_path": str(ev_file), "format": "plain_text",
        })
        self.assertFalse(r_ext["ok"])
        self.assertEqual(r_ext["error"]["code"], "dataset.bad_format")

    # ---------------------------------------------------------------- run_compare
    def _seed_run(self, run_id: str, name: str, recipe_overrides: dict, telemetry_rows: list[dict], status: str = "completed") -> None:
        base_recipe = {
            "recipe_id": f"rcp_{run_id}",
            "name": name,
            "modality": "llm",
            "method": "qlora_4bit",
            "base_model": "Qwen/Qwen3-8B",
            "dataset_id": "sft_train",
            "output_slug": run_id,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 0.0002,
            "lr_scheduler": "cosine",
            "optimizer": "adamw_8bit",
            "precision": "bf16",
            "batch_size": 2,
            "grad_accum": 4,
            "max_seq_len": 2048,
            "epochs": 3,
            "max_steps": 100,
            "grad_checkpointing": True,
            **recipe_overrides,
        }
        run_dir = paths.runs_dir() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({"run_id": run_id, "recipe": base_recipe}), encoding="utf-8")
        with (run_dir / "telemetry.jsonl").open("w", encoding="utf-8") as fh:
            for row in telemetry_rows:
                fh.write(json.dumps({"type": "metric", **row}) + "\n")
        now = time.time()
        db.save("run", run_id, {
            "run_id": run_id,
            "recipe_id": base_recipe["recipe_id"],
            "dataset_id": base_recipe["dataset_id"],
            "name": name,
            "modality": base_recipe["modality"],
            "method": base_recipe["method"],
            "base_model": base_recipe["base_model"],
            "mode": "live",
            "status": status,
            "script_path": str(run_dir / "train_script.py"),
            "output_dir": str(paths.lora_root() / "llm" / run_id),
            "total_steps": 100,
            "created_at": now - 120.0,
            "finished_at": now,
            "spawned_at": now - 120.0,
        })

    def test_run_compare_diffs_deltas_winner_and_edge_cases(self) -> None:
        self._seed_run(
            "run_a", "Baseline LR 2e-4",
            {"learning_rate": 0.0002, "lora_rank": 16},
            [
                {"step": 50, "train_loss": 0.92, "eval_loss": 0.88, "vram_gb": 11.4, "ts": 10.0},
                {"step": 100, "train_loss": 0.61, "eval_loss": 0.64, "vram_gb": 11.8, "ts": 60.0},
            ],
        )
        self._seed_run(
            "run_b", "Tuned LR 5e-5 r32",
            {"learning_rate": 0.00005, "lora_rank": 32},
            [
                {"step": 50, "train_loss": 0.74, "eval_loss": 0.70, "vram_gb": 12.1, "ts": 10.0},
                {"step": 100, "train_loss": 0.45, "eval_loss": 0.48, "vram_gb": 12.3, "ts": 60.0},
            ],
        )
        self._seed_run(
            "run_c", "High LR 1e-3",
            {"learning_rate": 0.001, "lora_rank": 16},
            [
                {"step": 50, "train_loss": 1.20, "eval_loss": 1.15, "vram_gb": 11.5, "ts": 10.0},
                {"step": 100, "train_loss": 0.95, "eval_loss": 0.98, "vram_gb": 11.6, "ts": 60.0},
            ],
        )

        # Compare 3 runs in read-only mode
        cmp = self._call("run_compare", {"run_ids": ["run_a", "run_b", "run_c"]}, ctx={"read_only": True})
        self.assertTrue(cmp["ok"], cmp)
        self.assertEqual(cmp["run_order"], ["run_a", "run_b", "run_c"])
        self.assertEqual(cmp["metric_used"], "best_eval_loss")
        self.assertEqual(cmp["winner"]["run_id"], "run_b")
        self.assertAlmostEqual(cmp["winner"]["value"], 0.48, delta=1e-4)
        self.assertEqual(cmp["winner"]["runner_up_run_id"], "run_a")
        self.assertAlmostEqual(cmp["winner"]["margin"], 0.16, delta=1e-4)
        self.assertAlmostEqual(cmp["metric_deltas"]["spread"], 0.50, delta=1e-4)

        diff_params = {d["param"]: d["values"] for d in cmp["hyperparam_diffs"]}
        self.assertEqual(set(diff_params.keys()), {"learning_rate", "lora_rank"})
        self.assertEqual(diff_params["lora_rank"], ["16", "32", "16"])
        shared_params = {s["param"]: s["value"] for s in cmp["shared_hyperparams"]}
        self.assertEqual(shared_params["base_model"], "Qwen/Qwen3-8B")
        self.assertEqual(shared_params["effective_batch_size"], "8")

        by_id = {r["run_id"]: r for r in cmp["runs"]}
        self.assertTrue(by_id["run_b"]["is_winner"])
        self.assertFalse(by_id["run_a"]["is_winner"])
        self.assertEqual(by_id["run_b"]["delta_vs_best"], 0.0)
        self.assertAlmostEqual(by_id["run_a"]["delta_vs_best"], 0.16, delta=1e-4)

        # Explicit train_loss primary metric works too
        cmp_train = self._call("run_compare", {"run_ids": ["run_a", "run_b"], "primary_metric": "train_loss"})
        self.assertEqual(cmp_train["metric_used"], "best_train_loss")
        self.assertEqual(cmp_train["winner"]["run_id"], "run_b")

        # Validation errors: <2 runs, >6 runs, duplicate run_ids, unknown run_id
        self.assertEqual(self._call("run_compare", {"run_ids": ["run_a"]})["error"]["code"], "args.invalid")
        self.assertEqual(self._call("run_compare", {"run_ids": ["run_a", "run_a"]})["error"]["code"], "args.invalid")
        self.assertEqual(self._call("run_compare", {"run_ids": ["run_a", "missing_run"]})["error"]["code"], "run.not_found")
        self.assertEqual(
            self._call("run_compare", {"run_ids": [f"r{i}" for i in range(7)]})["error"]["code"],
            "args.invalid",
        )

    def test_all_formats_read_only_and_default_sizing(self):
        chat = [{"role": "user", "content": "why"}, {"role": "assistant", "content": "yes"}]
        rows = {
            "chatml_jsonl": {"messages": chat},
            "sharegpt_jsonl": {"conversations": [{"from": "human", "value": "why"}, {"from": "gpt", "value": "yes"}]},
            "alpaca_jsonl": {"instruction": "why", "output": "yes"},
            "preference_jsonl": {"prompt": "why", "chosen": "yes", "rejected": "no"},
            "grpo_jsonl": {"prompt": "why", "answer": "yes"},
            "vlm_jsonl": {"images": ["x.jpg"], "messages": chat},
            "audio_transcript_jsonl": {"audio": "x.wav", "text": "yes"},
            "pairs_jsonl": {"query": "why", "positive": "yes"},
            "classification_jsonl": {"text": "why", "label": 0},
        }
        inputs = {fmt: self._write(fmt + ".jsonl", json.dumps(row)) for fmt, row in rows.items()}
        inputs["plain_text"] = self._write("doc.txt", "one two three")
        inputs["ljspeech"] = self._write("speech/metadata.csv", "id|" + "a" * 140000 + "|yes").parent
        inputs["image_caption_folder"] = self._write("images/x.jpg", "image").parent
        self._write("images/x.txt", "caption")
        inputs["acestep_folder"] = self._write("music/x.wav", "sound").parent
        self._write("music/x.caption.txt", "song")
        self._write("music/x.lyrics.txt", "lyrics")
        self.assertEqual(set(inputs), set(_mod("catalog").FORMATS))
        for fmt, path in inputs.items():
            with self.subTest(fmt=fmt):
                result = self._call("dataset_split_audit", {
                    "train_path": str(path), "eval_path": str(path), "format": fmt,
                }, {"read_only": True})
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["exact_sample_leaks"], 1)
                self.assertEqual(result["normalized_prompt_leaks"], 1)
                method = _mod("catalog").method_info(result["modality"], result["method"])
                self.assertIn(fmt, method["formats"])
                if fmt == "plain_text":
                    self.assertEqual([result["token_stats"][k] for k in ("p50", "p95", "max")], [3]*3)
        self.assertFalse(paths.data_dir().exists())

    def test_incomplete_audit_never_reports_clean(self):
        bad = '{"images":42,"messages":[]}\n'
        def sample(text):
            return json.dumps({"images": ["x.jpg"], "messages": [{"role": "user", "content": text}]})
        train = self._write("train.jsonl", bad + sample("one"))
        val = self._write("val.jsonl", sample("two"))
        args = {"train_path": str(train), "eval_path": str(val), "format": "vlm_jsonl"}
        result = self._call("dataset_split_audit", args)
        self.assertEqual((result["status"], result["train_skipped"]), ("warning", 1))
        train.write_text(bad)
        self.assertEqual(self._call("dataset_split_audit", args)["error"]["code"], "dataset.no_data")
        train.write_text(sample("one") + "\n" + sample("two"))
        with mock.patch.object(_mod("audit"), "MAX_AUDIT_ROWS", 1):
            self.assertEqual(self._call("dataset_split_audit", args)["error"]["code"], "dataset.too_large")
        args["train_path"] = str(self._write("other.bin", sample("one")))
        self.assertEqual(self._call("dataset_split_audit", args)["error"]["code"], "dataset.bad_format")

    def test_protected_sidecar_and_link_guards(self):
        folder = self._write("pics/.env.jpg", "image").parent
        self._write("pics/.env.txt", "protected")
        args = {"train_path": str(folder), "eval_path": str(folder), "format": "image_caption_folder"}
        self.assertEqual(self._call("dataset_split_audit", args)["error"]["code"], "path.forbidden")
        self._seed_run("a", "A", {}, [])
        self._seed_run("b", "B", {}, [])
        for target in (folder, paths.runs_dir() / "a", paths.runs_dir() / "a" / "telemetry.jsonl"):
            with mock.patch.object(Path, "is_symlink", lambda p: p == target):
                result = (self._call("dataset_split_audit", args) if target == folder else
                          self._call("run_compare", {"run_ids": ["a", "b"]}))
                self.assertEqual(result["error"]["code"], "path.symlink_escape")
        with mock.patch.object(Path, "is_junction", lambda p: p == folder, create=True):
            self.assertTrue(paths.has_symlink_in_chain(str(folder)))

    def test_six_runs_full_history_and_precision(self):
        ids = list("abcdef")
        for i, rid in enumerate(ids):
            rows = [{"step": 1, "eval_loss": 0.1000001 if i == 1 else 0.1000002}]
            if i == 1:
                rows += [{"step": 2, "eval_loss": 1}] * 2000
                rows.append({"step": "bad", "eval_loss": 0})
            self._seed_run(rid, rid, {"learning_rate": 0.00020001 + i * 1e-9}, rows)
        result = self._call("run_compare", {"run_ids": ids}, {"read_only": True})
        self.assertEqual(result["winner"]["run_id"], "b")
        self.assertGreater(result["runs"][0]["delta_vs_best"], 0)
        self.assertEqual(result["runs"][1]["best_eval_step"], 1)
        self.assertEqual(len(set(result["hyperparam_diffs"][0]["values"])), 6)

    def test_strict_csp_ui_and_new_sections_present(self) -> None:
        html = (UI / "index.html").read_text(encoding="utf-8")
        js = (UI / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("<style", html.lower())
        self.assertNotRegex(html, r"\bstyle\s*=")
        self.assertNotRegex(html, r"\bon[a-z]+\s*=")
        self.assertNotIn("innerHTML", js)
        self.assertIn("split-audit-card", html)
        self.assertIn("run-compare-card", html)
        self.assertIn("dataset_split_audit", js)
        self.assertIn("run_compare", js)
        self.assertIn("disabled: !rec.fits", js)
        self.assertIn("resp.status === 'clean' ? 'success' : 'warning'", js)
        self.assertIn("r.is_winner ? 'Winner (0.0000)' : 'Tied (0.0000)'", js)
        self.assertLess(js.index("updateCompareControls();", js.index("function renderRunsTable()")),
                        js.index("if (rows.length === 0)", js.index("function renderRunsTable()")))


if __name__ == "__main__":
    unittest.main()
