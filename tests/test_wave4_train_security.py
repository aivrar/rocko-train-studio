"""Wave 4 security & reliability regression tests for Rocko Train Studio v0.2.4."""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location("rts_wave4_main", APP / "src" / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)


def _mod(name: str):
    return importlib.import_module("rocko_train_studio_src." + name)


paths, service, scripts, vram, export, db = (
    _mod(n) for n in ("paths", "service", "scripts", "vram", "export", "db")
)


class Wave4TrainSecurityTests(unittest.TestCase):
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

    def _write(self, rel: str, data: str | bytes) -> Path:
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return p

    # ------------------------------------------------------------------ 1. Path confinement & plain_text .txt
    def test_1_unbounded_e_drive_and_state_root_blocked(self) -> None:
        # Even without ROCKO_TRAIN_ROOT (production layout), bare E:\ and /var/lib/agent-rocko root are NOT allowed.
        with mock.patch.dict(os.environ, {
            "ROCKO_TRAIN_ROOT": "",
            "AR_STATE_ROOT": "",
            "ROCKO_APP_DIR": "",
            "ROCKO_APP_DB_PATH": "",
            "AR_MODEL_ROOT": "",
            "ROCKO_TRAIN_WORKSPACE_ROOTS": "",
            "ROCKO_TRAIN_ALLOWED_ROOTS": "",
            "AR_WORKSPACE_ROOT": "",
        }):
            roots = [paths._norm_cmp(r) for r in paths.allowed_roots()]
            self.assertNotIn("e:/", roots)
            self.assertNotIn("e:", roots)
            self.assertNotIn("/mnt/e", roots)
            self.assertNotIn("/var/lib/agent-rocko", roots)
            for forbidden in (
                "E:\\random_secret.txt",
                "/mnt/e/random_secret.txt",
                "/var/lib/agent-rocko/cli-sign-in.json",
                "/var/lib/agent-rocko/secrets/api.key",
                "/var/lib/agent-rocko/plain.txt",
                "E:\\AgentRocko\\guardian-state\\cli-sign-in.json",
                "E:\\AgentRocko_apps\\rocko-train-studio\\src\\main.py",
            ):
                with self.subTest(path=forbidden), self.assertRaises(paths.ToolError):
                    paths.safe_path(forbidden)

    def test_1_denied_sensitive_segments_blocked_even_inside_allowed_root(self) -> None:
        denied_rels = (
            "models/AgentRocko/notes.txt",
            "models/AgentRocko_apps/notes.txt",
            "models/cli-sign-in.json",
            "models/secrets/token.txt",
            "models/auth/creds.txt",
            "models/tokens/jwt.txt",
            "models/guardian-state/state.txt",
            "models/.ssh/id_rsa",
            "models/.git/config",
            "models/.env",
            "models/.env.local",
            "models/.env.production",
        )
        for rel in denied_rels:
            f = self._write(rel, "TOP_SECRET_CONTENT\n")
            with self.subTest(rel=rel):
                res = main.invoke("dataset_validate", {"path": str(f), "format": "plain_text"}, {})
                self.assertFalse(res["ok"], f"Expected denial for {rel}: {res}")
                self.assertEqual(res["error"]["code"], "path.forbidden")

    def test_1_plain_text_single_file_requires_txt_extension(self) -> None:
        json_file = self._write("models/hf_datasets/leak/config.json", '{"secret": "abc"}\n')
        db_file = self._write("models/hf_datasets/leak/data.db", "raw content\n")
        txt_file = self._write("models/hf_datasets/leak/valid.txt", "hello world\n")

        for non_txt in (json_file, db_file):
            res = main.invoke("dataset_validate", {"path": str(non_txt), "format": "plain_text"}, {})
            self.assertFalse(res["ok"], res)
            self.assertEqual(res["error"]["code"], "dataset.bad_format")

        ok_res = main.invoke("dataset_validate", {"path": str(txt_file), "format": "plain_text"}, {})
        self.assertTrue(ok_res["ok"], ok_res)
        self.assertEqual(ok_res["valid_count"], 1)

    # ------------------------------------------------------------------ 2. Cancel escalation & resume conflict
    def test_2_cancel_worker_escalates_on_posix_and_uses_taskkill_on_windows(self) -> None:
        run_dir = self.root / "apps" / "rocko-train-studio" / "data" / "runs" / "run_cancel_test"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "trainer.pid").write_text("54321", encoding="utf-8")

        if os.name == "nt":
            calls: list[list[str]] = []

            def fake_run(cmd, **_kw):
                calls.append(list(cmd))
                return mock.Mock(returncode=0)

            with (
                mock.patch.object(service, "_pid", return_value=12345),
                mock.patch.object(service.subprocess, "run", side_effect=fake_run),
            ):
                service._cancel_worker("run_cancel_test", run_dir, 12345, grace_seconds=0.05)

            self.assertTrue(any(c[:4] == ["taskkill", "/F", "/T", "/PID"] and c[4] == "54321" for c in calls), calls)
            self.assertTrue(any(c[:4] == ["taskkill", "/F", "/T", "/PID"] and c[4] == "12345" for c in calls), calls)
        else:
            sent: list[tuple[int, int]] = []

            def fake_signal(pid: int, *sigs: int):
                for s in sigs:
                    sent.append((pid, s))

            with (
                mock.patch.object(service, "_pid", return_value=12345),
                mock.patch.object(service, "_posix_pid_alive", return_value=True),
                mock.patch.object(service, "_signal", side_effect=fake_signal),
            ):
                service._cancel_worker("run_cancel_test", run_dir, 12345, grace_seconds=0.05)

            self.assertIn((12345, signal.SIGTERM), sent)
            self.assertIn((12345, signal.SIGKILL), sent)
            self.assertIn((54321, signal.SIGKILL), sent)

    def test_2_resume_conflict_does_not_null_deref_or_spawn_duplicate_worker(self) -> None:
        ds = main.invoke(
            "dataset_register",
            {
                "name": "chat",
                "modality": "llm",
                "format": "alpaca_jsonl",
                "sample_rows": ['{"instruction": "hi", "output": "hello"}'],
            },
            {},
        )
        self.assertTrue(ds["ok"], ds)
        rcp = main.invoke(
            "recipe_save",
            {"modality": "llm", "method": "qlora_4bit", "dataset_id": "chat", "output_slug": "rconf"},
            {},
        )
        self.assertTrue(rcp["ok"], rcp)

        run_id = "run_resume_race"
        run_dir = paths.runs_dir() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "run_id": run_id,
            "mode": "dry_run",
            "recipe": rcp["recipe"],
            "output_dir": str(paths.lora_root() / "llm" / "rconf"),
            "dataset_path": ds["path"],
            "dataset_format": "alpaca_jsonl",
            "telemetry_path": str(run_dir / "telemetry.jsonl"),
            "total_steps": 10,
            "python": sys.executable,
            "env": paths.env_vars(),
            "vram_total_gb": 8.0,
            "resume": False,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        saved_run = db.save("run", run_id, {
            "run_id": run_id, "recipe_id": rcp["recipe_id"], "dataset_id": "chat",
            "name": "race", "modality": "llm", "method": "qlora_4bit",
            "base_model": rcp["recipe"]["base_model"], "mode": "dry_run", "status": "paused",
            "script_path": str(run_dir / "train_script.py"), "output_dir": cfg["output_dir"],
            "total_steps": 10, "created_at": time.time(), "spawned_at": time.time(),
        })

        orig_transition = db.transition
        calls = {"n": 0}

        def racing_transition(kind, key, allowed_from, changes):
            calls["n"] += 1
            if calls["n"] == 2:
                # Simulate another caller cancelling the run before running->queued transition
                orig_transition(kind, key, ("running",), {"status": "cancelled"})
                return None
            return orig_transition(kind, key, allowed_from, changes)

        spawned = mock.Mock()
        with (
            mock.patch.object(service, "_pid", return_value=None),
            mock.patch.object(service, "_spawn", spawned),
            mock.patch.object(db, "transition", side_effect=racing_transition),
        ):
            res = main.invoke(
                "run_control",
                {"run_id": run_id, "action": "resume", "expected_revision": saved_run["revision"]},
                {},
            )
        self.assertFalse(res["ok"], res)
        self.assertEqual(res["error"]["code"], db.CONFLICT)
        spawned.assert_not_called()

    # ------------------------------------------------------------------ 3. worker_env() secret leak
    def test_3_worker_env_strips_host_secrets_and_keeps_safe_allowlist(self) -> None:
        secret_vars = {
            "OPENAI_API_KEY": "sk-secret-openai",
            "ANTHROPIC_API_KEY": "sk-ant-secret",
            "AWS_SECRET_ACCESS_KEY": "aws-secret",
            "GITHUB_TOKEN": "ghp_secret",
            "HF_TOKEN": "hf_secret",
            "ROCKO_AUTH_TOKEN": "rocko-secret",
            "MY_CUSTOM_PASSWORD": "hunter2",
            "PYTHONPATH": "/evil/pythonpath",
            "HTTPS_PROXY": "http://127.0.0.1:8888",
            "CUDA_VISIBLE_DEVICES": "0",
        }
        with mock.patch.dict(os.environ, secret_vars):
            env = paths.worker_env()
        for leaked_key in (
            "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY",
            "GITHUB_TOKEN", "HF_TOKEN", "ROCKO_AUTH_TOKEN", "MY_CUSTOM_PASSWORD", "PYTHONPATH",
        ):
            self.assertNotIn(leaked_key, env, f"Secret env var {leaked_key} leaked into worker_env()")
        self.assertEqual(env.get("HTTPS_PROXY"), "http://127.0.0.1:8888")
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), "0")
        self.assertTrue(paths._within(env["HF_HOME"], self.root))
        self.assertTrue(paths._within(env["HOME"], self.root))

    # ------------------------------------------------------------------ 4. trust_remote_code, symlinks, run_loop resume, GRPO NaN
    def test_4_whisper_and_diffusion_pass_trust_remote_code_false(self) -> None:
        whisper_src = scripts.build("asr_whisper", "whisper_lora_bf16")
        self.assertIn("WhisperProcessor.from_pretrained(BASE, language=language, task=task, trust_remote_code=TRUST)", whisper_src)
        self.assertIn('"trust_remote_code": TRUST', whisper_src)

        diff_src = scripts.build("diffusion", "diffusers_lora")
        self.assertIn("DiffusionPipeline.from_pretrained(BASE, torch_dtype=dtype(), trust_remote_code=TRUST)", diff_src)

    def test_4_parent_symlink_chain_blocked_mocked_cross_platform(self) -> None:
        real_dir = self.root / "models" / "real_dir_m"
        real_dir.mkdir(parents=True, exist_ok=True)
        txt = real_dir / "sample.txt"
        txt.write_text("hello\n", encoding="utf-8")
        gguf = real_dir / "model.gguf"
        gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))

        orig_is_symlink = Path.is_symlink

        def fake_is_symlink(p: Path) -> bool:
            if paths._norm_cmp(p) == paths._norm_cmp(real_dir):
                return True
            return orig_is_symlink(p)

        with mock.patch.object(Path, "is_symlink", autospec=True, side_effect=fake_is_symlink):
            self.assertTrue(paths.has_symlink_in_chain(str(txt)))
            ds_res = main.invoke("dataset_validate", {"path": str(txt), "format": "plain_text"}, {})
            self.assertFalse(ds_res["ok"], ds_res)
            self.assertEqual(ds_res["error"]["code"], "path.symlink_escape")

            gguf_res = main.invoke("gguf_safety_check", {"path": str(gguf)}, {})
            self.assertFalse(gguf_res["ok"], gguf_res)
            self.assertEqual(gguf_res["error"]["code"], "gguf.invalid_path")

    def test_4_parent_symlink_chain_blocked_in_dataset_validate_and_gguf_check(self) -> None:
        real_dir = self.root / "models" / "real_dir"
        real_dir.mkdir(parents=True, exist_ok=True)
        txt = real_dir / "sample.txt"
        txt.write_text("hello\n", encoding="utf-8")
        gguf = real_dir / "model.gguf"
        gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))

        link_dir = self.root / "models" / "link_dir"
        try:
            link_dir.symlink_to(real_dir, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege (WinError 1314) unavailable")
            raise

        ds_res = main.invoke("dataset_validate", {"path": str(link_dir / "sample.txt"), "format": "plain_text"}, {})
        self.assertFalse(ds_res["ok"], ds_res)
        self.assertEqual(ds_res["error"]["code"], "path.symlink_escape")

        gguf_res = main.invoke("gguf_safety_check", {"path": str(link_dir / "model.gguf")}, {})
        self.assertFalse(gguf_res["ok"], gguf_res)
        self.assertEqual(gguf_res["error"]["code"], "gguf.invalid_path")

        # Generated script data_file() / rows() must also block training-time symlink swaps.
        run_dir = self.root / "models" / "script_symlink_probe"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "run_id": "run_sym",
            "recipe": {"modality": "llm", "method": "lora", "base_model": "org/m", "precision": "bf16", "method_options": {}},
            "output_dir": str(self.root / "models" / "out"),
            "dataset_path": str(link_dir / "sample.txt"),
            "dataset_format": "plain_text",
            "telemetry_path": str(run_dir / "telemetry.jsonl"),
            "allowed_roots": [str(self.root / "models")],
            "portable_drives": ["e"],
        }
        (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (run_dir / "probe.py").write_text(scripts.PREAMBLE + "\nrows()\n", encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(run_dir / "probe.py"), str(run_dir / "config.json")],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("symlink", (proc.stdout + proc.stderr).lower())

    def test_4_run_loop_resume_and_grpo_nan_protection(self) -> None:
        llm_src = scripts.build("llm", "grpo")
        self.assertIn("rewards.std(unbiased=False)", llm_src)
        self.assertIn("if group < 2:", llm_src)
        self.assertIn("rocko_loop_state.pt", llm_src)
        self.assertIn("resume_unsupported", llm_src)

        # Live run_loop dead-worker resume without rocko_loop_state.pt must be cleanly rejected.
        ds = main.invoke(
            "dataset_register",
            {
                "name": "grpo_ds",
                "modality": "llm",
                "format": "grpo_jsonl",
                "sample_rows": ['{"prompt": "2+2?", "answer": "4", "verifier": "exact"}'],
            },
            {},
        )
        self.assertTrue(ds["ok"], ds)
        rcp = main.invoke(
            "recipe_save",
            {"modality": "llm", "method": "grpo", "dataset_id": "grpo_ds", "output_slug": "grpo_out"},
            {},
        )
        self.assertTrue(rcp["ok"], rcp)
        run_id = "run_grpo_paused"
        run_dir = paths.runs_dir() / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        out_dir = paths.lora_root() / "llm" / "grpo_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "run_id": run_id,
            "mode": "live",
            "recipe": rcp["recipe"],
            "output_dir": str(out_dir),
            "dataset_path": ds["path"],
            "dataset_format": "grpo_jsonl",
            "telemetry_path": str(run_dir / "telemetry.jsonl"),
            "total_steps": 10,
            "python": sys.executable,
            "env": paths.env_vars(),
            "vram_total_gb": 8.0,
            "resume": False,
        }
        (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        saved = db.save("run", run_id, {
            "run_id": run_id, "recipe_id": rcp["recipe_id"], "dataset_id": "grpo_ds",
            "name": "grpo", "modality": "llm", "method": "grpo",
            "base_model": rcp["recipe"]["base_model"], "mode": "live", "status": "paused",
            "script_path": str(run_dir / "train_script.py"), "output_dir": str(out_dir),
            "total_steps": 10, "created_at": time.time(), "spawned_at": time.time(),
        })
        with mock.patch.object(service, "_pid", return_value=None):
            res = main.invoke(
                "run_control",
                {"run_id": run_id, "action": "resume", "expected_revision": saved["revision"]},
                {},
            )
        self.assertFalse(res["ok"], res)
        self.assertEqual(res["error"]["code"], "run.resume_unsupported")

    # ------------------------------------------------------------------ 5. VRAM, diffusion resolution, export lock/eval_smoke
    def test_5_full_method_vram_accounts_for_fp32_grads_and_master_weights(self) -> None:
        est = vram.estimate(
            modality="llm", method="full_sft", model_params_b=7.0,
            seq_len=512, batch_size=1, precision="bf16", optimizer="adamw", gpu_vram_gb=128.0,
        )
        # 7B bf16 full_sft AdamW:
        # weights = 7e9 * 2 / GiB = 13.04 GB
        # optimizer = 7e9 * (8 moments + 4 FP32 master) / GiB = 78.23 GB
        # gradients = 7e9 * 4 / GiB = 26.08 GB
        self.assertAlmostEqual(est["weights_gb"], 13.04, delta=0.05)
        self.assertAlmostEqual(est["optimizer_gb"], 78.23, delta=0.05)
        self.assertAlmostEqual(est["gradients_gb"], 26.08, delta=0.05)

        est_fp32 = vram.estimate(
            modality="llm", method="full_sft", model_params_b=7.0,
            seq_len=512, batch_size=1, precision="fp32", optimizer="adamw", gpu_vram_gb=128.0,
        )
        # fp32 weights already store FP32 copy (no extra 4B master weights)
        self.assertAlmostEqual(est_fp32["weights_gb"], 26.08, delta=0.05)
        self.assertAlmostEqual(est_fp32["optimizer_gb"], 52.15, delta=0.05)
        self.assertAlmostEqual(est_fp32["gradients_gb"], 26.08, delta=0.05)

    def test_5_diffusion_preflight_passes_method_options_resolution_to_vram(self) -> None:
        self._write("models/hf_datasets/imgs/a.png", b"\x89PNG\r\n\x1a\n123456")
        self._write("models/hf_datasets/imgs/a.txt", "a red car")
        ds = main.invoke(
            "dataset_register",
            {
                "name": "imgs",
                "modality": "diffusion",
                "format": "image_caption_folder",
                "path": str(self.root / "models" / "hf_datasets" / "imgs"),
            },
            {},
        )
        self.assertTrue(ds["ok"], ds)
        pre_512 = main.invoke(
            "preflight",
            {
                "mode": "dry_run", "modality": "diffusion", "method": "diffusers_lora",
                "dataset_id": ds["dataset_id"], "max_seq_len": 1024,
                "method_options": {"resolution": 512},
            },
            {},
        )
        pre_2048 = main.invoke(
            "preflight",
            {
                "mode": "dry_run", "modality": "diffusion", "method": "diffusers_lora",
                "dataset_id": ds["dataset_id"], "max_seq_len": 1024,
                "method_options": {"resolution": 2048},
            },
            {},
        )
        self.assertTrue(pre_512["ok"] and pre_2048["ok"])
        self.assertLess(pre_512["vram"]["activations_gb"], pre_2048["vram"]["activations_gb"])
        self.assertAlmostEqual(
            pre_2048["vram"]["activations_gb"] / pre_512["vram"]["activations_gb"], 16.0, delta=0.1,
        )

    def test_5_export_eval_smoke_corrupt_json_and_cache_invalidation_and_spawn_lock(self) -> None:
        self.assertIn("os.replace(", export.EVAL_SCRIPT)
        header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        folder = paths.lora_root() / "llm" / "smoke_demo"
        folder.mkdir(parents=True, exist_ok=True)
        weights = folder / "adapter_model.safetensors"
        weights.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
        (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}), encoding="utf-8")

        out_dir = paths.exports_root() / "smoke_demo-eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        result_file = out_dir / "eval_result.json"

        # 1. Corrupt partial JSON must NOT crash eval_smoke
        result_file.write_text('{"base_output": "truncated', encoding="utf-8")
        res_corrupt = main.invoke(
            "artifact_export",
            {"action": "eval_smoke", "adapter_path": str(folder), "dry_run": True},
            {},
        )
        self.assertTrue(res_corrupt["ok"], res_corrupt)
        self.assertEqual(res_corrupt["eval_result"]["status"], "static_only")
        self.assertFalse(result_file.exists())

        # 2. Valid cache hit for prompt A, invalidated when prompt changes to B or weights change
        key_a = export._eval_cache_key(folder, weights, "org/base", "Prompt A")
        result_file.write_text(
            json.dumps({"base_output": "base-A", "adapter_output": "tuned-A", "cache_key": key_a}),
            encoding="utf-8",
        )
        hit = main.invoke(
            "artifact_export",
            {"action": "eval_smoke", "adapter_path": str(folder), "prompt": "Prompt A", "dry_run": True},
            {},
        )
        self.assertTrue(hit["ok"], hit)
        self.assertEqual(hit["eval_result"]["status"], "completed")
        self.assertEqual(hit["eval_result"]["adapter_output"], "tuned-A")
        self.assertNotIn("cache_key", hit["eval_result"])

        miss_prompt = main.invoke(
            "artifact_export",
            {"action": "eval_smoke", "adapter_path": str(folder), "prompt": "Prompt B", "dry_run": True},
            {},
        )
        self.assertTrue(miss_prompt["ok"], miss_prompt)
        self.assertEqual(miss_prompt["eval_result"]["status"], "static_only")

        # 3. Concurrent _spawn calls in the same directory must serialize and reject the second with export.busy
        lock_dir = paths.exports_root() / "spawn_race"
        lock_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-c", "import time; time.sleep(2)"]
        errors: list[str] = []
        ok_count = {"n": 0}
        barrier = threading.Barrier(2)

        def worker():
            barrier.wait()
            try:
                export._spawn(cmd, lock_dir / "job.log")
                ok_count["n"] += 1
            except paths.ToolError as exc:
                errors.append(exc.code)

        t1 = threading.Thread(target=worker)
        t2 = threading.Thread(target=worker)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        try:
            self.assertEqual(ok_count["n"], 1)
            self.assertEqual(errors, ["export.busy"])
            self.assertTrue((lock_dir / "export.json").is_file())
        finally:
            for p in list(export._CHILDREN):
                try:
                    p.kill()
                    p.wait(timeout=5)
                except Exception:
                    pass


if __name__ == "__main__":
    unittest.main()
