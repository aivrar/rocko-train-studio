"""Offline tests for Rocko Train Studio (stdlib unittest; no network or GPU)."""
import importlib
import importlib.util
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
APP = Path(__file__).resolve().parents[1]
UI = APP / "ui"

_spec = importlib.util.spec_from_file_location("rts_main_under_test", APP / "src" / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)


def module(name):
    return importlib.import_module("rocko_train_studio_src." + name)


paths, service, scripts, catalog, vram, export = (
    module(n) for n in ("paths", "service", "scripts", "catalog", "vram", "export"))

MANIFEST = json.loads((APP / "rocko-app.json").read_text(encoding="utf-8"))
TOOL_NAMES = [
    "runtime_status", "catalog_presets", "gguf_safety_check", "vram_estimate", "dataset_list", "dataset_register",
    "dataset_validate", "dataset_split_audit", "dataset_delete", "recipe_list", "recipe_save", "preflight",
    "run_start", "run_list", "run_control", "run_compare", "artifact_export"]
SCHEMA_KEYS = {"type", "properties", "required", "additionalProperties", "items", "enum",
               "minimum", "maximum", "maxLength", "maxItems", "description"}
ALPACA = ['{"instruction": "say hi", "output": "hi"}', '{"instruction": "2+2", "output": "4"}']


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.root = Path(os.path.realpath(self.tmp))
        env = mock.patch.dict(os.environ, {"ROCKO_TRAIN_ROOT": str(self.root), "ROCKO_TRAIN_DRY_DELAY": "0.02"})
        env.start()
        self.addCleanup(env.stop)
        # No GPU or ML libraries are assumed; keep the probes deterministic.
        for target, value in (("packages", {}), ("gpu_info", ("", 0.0))):
            patch = mock.patch.object(service, target, lambda value=value: value)
            patch.start()
            self.addCleanup(patch.stop)

    def call(self, tool, **args):
        """Invoke a tool and check the reply against its closed output schema."""
        result = main.invoke(tool, args, {})
        schema = next(t for t in MANIFEST["tools"] if t["name"] == tool)["output_schema"]
        service.check_schema(result, schema, tool)
        self.assertLess(len(json.dumps(result).encode()), 40 * 1024)
        return result

    def ok(self, tool, **args):
        result = self.call(tool, **args)
        self.assertTrue(result["ok"], result)
        return result

    def fail_code(self, code, tool, **args):
        result = self.call(tool, **args)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["error"]["code"], code, result)
        return result["error"]

    def write(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def dataset(self, name="chat", rows=ALPACA):
        return self.ok("dataset_register", name=name, modality="llm", format="alpaca_jsonl", sample_rows=rows)

    def recipe(self, **extra):
        self.dataset()
        args = {"modality": "llm", "method": "qlora_4bit", "dataset_id": "chat", "output_slug": "demo", **extra}
        return self.ok("recipe_save", **args)

    def wait_for(self, run_id, *statuses):
        deadline = time.time() + 30
        while time.time() < deadline:
            run = next(r for r in self.ok("run_list")["runs"] if r["run_id"] == run_id)
            if run["status"] in statuses:
                return run
            time.sleep(0.05)
        self.fail(f"run never reached {statuses}")


class ManifestTests(unittest.TestCase):
    def test_fixed_fields(self):
        expected = {
            "schema_version": 1, "app_id": "rocko-train-studio", "version": "0.2.6", "tier": 2,
            "isolate_from_shared": False, "uses_rocko_components": [], "source": {"kind": "local"},
            "python": {"version": "3.14.7", "entrypoint": "src/main.py", "requirements": ["PyYAML==6.0.3"],
                       "allow_source_builds": False},
            "resources": {"gpu": True, "min_vram_mb": 4096, "max_timeout_seconds": 86400},
            "permissions": ["data.read", "data.write", "workspace.read", "network", "gpu.use"],
            "ui": {"entrypoint": "ui/index.html"}}
        for key, value in expected.items():
            self.assertEqual(MANIFEST[key], value, key)
        self.assertEqual([t["name"] for t in MANIFEST["tools"]], TOOL_NAMES)
        self.assertEqual(sorted(service.TOOLS), sorted(TOOL_NAMES))
        run_ctrl = next(t for t in MANIFEST["tools"] if t["name"] == "run_control")
        self.assertIn("gpu.use", run_ctrl["permissions"])

    def test_schemas_are_closed_small_and_shallow(self):
        def walk(node, depth):
            self.assertLessEqual(depth, 6)
            self.assertLessEqual(set(node), SCHEMA_KEYS)
            self.assertIsInstance(node["type"], str)
            if node["type"] == "object":
                self.assertIs(node["additionalProperties"], False)
                for child in node["properties"].values():
                    walk(child, depth + 1)
            if node["type"] == "array":
                walk(node["items"], depth + 1)

        for tool in MANIFEST["tools"]:
            for key in ("input_schema", "output_schema"):
                with self.subTest(tool=tool["name"], schema=key):
                    walk(tool[key], 1)
                    self.assertLessEqual(len(json.dumps(tool[key]).encode()), 8192)

    def test_platform_loader_accepts_manifest(self):
        try:
            from agent_rocko.rocko_apps_contracts import load_manifest_file
        except ImportError:
            self.skipTest("agent_rocko is not importable")
        loaded = load_manifest_file(APP / "rocko-app.json")
        self.assertEqual(loaded.version, "0.2.6")

    def test_license(self):
        text = (APP / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertIn("Copyright (c) 2026 Agent Rocko contributors", text)


class PathTests(Base):
    def test_rejects_unsafe_paths(self):
        for bad in ("C:\\Windows", "c:/x", "D:/x", "/mnt/c/x", "/etc/passwd", "relative/x", "",
                    f"{self.root}/a/../b", f"{self.root}/a\n", f"{self.root}/a\x00", "\t/mnt/e/x",
                    "//server/share", "E:relative"):
            with self.subTest(bad=bad), self.assertRaises(paths.ToolError):
                paths.safe_path(bad)

    def test_allows_root_and_e_drive(self):
        self.assertEqual(paths.safe_path(f"{self.root}/models"), self.root / "models")
        self.assertEqual(paths.safe_path(f"{self.root}/models/hf_datasets/x"), self.root / "models" / "hf_datasets" / "x")
        with self.assertRaises(paths.ToolError):
            paths.safe_path("E:\\data\\x")
        ws = "E:\\data" if os.name == "nt" else "/mnt/e/data"
        with mock.patch.dict(os.environ, {"ROCKO_TRAIN_WORKSPACE_ROOTS": ws}):
            self.assertTrue(paths.safe_path("E:\\data\\x").as_posix().endswith("data/x"))

    def test_rejects_symlink_escape(self):
        outside = "/etc" if os.name != "nt" else "C:\\Windows"
        try:
            (self.root / "link").symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            if getattr(exc, "winerror", None) == 1314:
                self.skipTest("Windows symlink privilege (WinError 1314) unavailable")
            raise
        with self.assertRaises(paths.ToolError) as caught:
            paths.safe_path(f"{self.root}/link/passwd")
        self.assertEqual(caught.exception.code, "path.symlink_escape")

    def test_worker_env_stays_under_root(self):
        env = paths.worker_env()
        for key in ("HF_HOME", "HF_DATASETS_CACHE", "TORCH_HOME", "TMPDIR", "TEMP", "TMP",
                    "XDG_CACHE_HOME", "LOCALAPPDATA", "APPDATA"):
            self.assertTrue(paths._within(env[key], self.root), f"{key}={env[key]} not under {self.root}")

    def test_default_root(self):
        with mock.patch.dict(os.environ, {
            "ROCKO_TRAIN_ROOT": "", "AR_STATE_ROOT": "", "ROCKO_APP_DIR": "",
            "ROCKO_APP_DB_PATH": "", "AR_MODEL_ROOT": "",
        }):
            hf = paths.env_vars()["HF_HOME"]
            if os.name == "nt":
                self.assertFalse(paths.is_c_drive_raw(hf))
                self.assertTrue(hf.replace("\\", "/").endswith("/models/hub"))
            else:
                self.assertEqual(hf, "/var/lib/agent-rocko/models/hub")

    def test_shared_python_discovery(self):
        self.assertEqual(paths.shared_python(), sys.executable)
        base = "components/runtime/.python-env"
        interpreter = self.write(f"{base}/env-1/bin/python", "")
        for selected in ({"selected": "env-1"}, {"path": str(interpreter.parent.parent)}, "env-1"):
            self.write(f"{base}/selected.json", json.dumps(selected))
            self.assertEqual(paths.shared_python(), str(interpreter))
        self.write(f"{base}/selected.json", json.dumps({"path": "/usr"}))
        self.assertEqual(paths.shared_python(), sys.executable)


class CatalogAndVramTests(Base):
    def test_runtime_status_and_catalog(self):
        status = self.ok("runtime_status")
        self.assertFalse(status["cuda_available"])
        self.assertEqual(status["env_vars"], paths.env_vars())
        modalities = self.ok("catalog_presets")["modalities"]
        self.assertEqual([m["id"] for m in modalities], [
            "llm", "vlm", "audio_music", "tts_voice", "asr_whisper", "diffusion", "embedding_cls"])
        methods = self.call("vram_estimate")  # defaults alone are enough
        self.assertTrue(methods["ok"])

    def test_every_method_generates_a_compilable_script_and_estimate(self):
        for modality, spec in catalog.MODALITIES.items():
            for method in spec["methods"]:
                with self.subTest(method=f"{modality}/{method['id']}"):
                    compile(scripts.build(modality, method["id"]), "train_script.py", "exec")
                    result = self.ok("vram_estimate", modality=modality, method=method["id"], gpu_vram_gb=24)
                    parts = sum(result[k] for k in (
                        "weights_gb", "optimizer_gb", "gradients_gb", "activations_gb", "overhead_gb"))
                    self.assertAlmostEqual(parts, result["total_gb"], delta=0.05)

    def test_vram_fits_and_oom(self):
        small = self.ok("vram_estimate", modality="llm", method="qlora_4bit", model_params_b=7, gpu_vram_gb=24)
        big = self.ok("vram_estimate", modality="llm", method="full_sft", model_params_b=70, gpu_vram_gb=8)
        self.assertTrue(small["fits"])
        self.assertFalse(big["fits"])
        self.assertLess(big["headroom_gb"], 0)
        self.assertTrue(big["recommendations"])

    def test_invalid_arguments(self):
        self.fail_code("args.invalid", "vram_estimate", bogus=1)
        self.fail_code("args.invalid", "vram_estimate", batch_size=0)
        self.fail_code("args.invalid", "vram_estimate", modality="llm", method="whisper_lora_8bit")
        self.assertEqual(main.invoke("nope", {})["error"]["code"], "tool.unknown")

    def test_anyflow_preset_and_recipe_validation(self):
        catalog_result = self.ok("catalog_presets", modality="diffusion")
        preset = catalog_result["modalities"][0]["post_training_presets"][0]
        self.assertEqual((preset["id"], preset["license"], preset["steps"]), ("anyflow_fast_steps", "Apache-2.0", 4))
        recipe = self.recipe(modality="diffusion", method="diffusers_lora",
                             method_options={"distillation_preset": "anyflow_fast_steps"})
        self.assertEqual(recipe["recipe"]["method_options"]["distillation_preset"], "anyflow_fast_steps")
        self.fail_code("args.invalid", "recipe_save", modality="diffusion", method="diffusers_lora", dataset_id="chat", output_slug="bad", method_options={"distillation_preset": "bad"})

    def test_modern_catalog_models_and_hardware_agnostic_defaults(self):
        mods = {m["id"]: m for m in self.ok("catalog_presets")["modalities"]}
        llm_models = set(mods["llm"]["base_models"])
        self.assertTrue({
            "Qwen/Qwen3-8B", "Qwen/Qwen3-14B", "meta-llama/Llama-4-Scout",
            "google/gemma-3-12b-it", "Qwen/Qwen2.5-7B-Instruct",
        }.issubset(llm_models))
        llm_methods = {m["id"] for m in mods["llm"]["methods"]}
        self.assertTrue({"grpo", "orpo", "dpo", "dora", "lora_plus", "qlora_4bit", "full_sft"}.issubset(llm_methods))

        vlm_models = set(mods["vlm"]["base_models"])
        self.assertTrue({
            "Qwen/Qwen2.5-VL-7B-Instruct", "google/gemma-3-12b-it", "meta-llama/Llama-3.2-11B-Vision-Instruct",
        }.issubset(vlm_models))

        diff_models = set(mods["diffusion"]["base_models"])
        self.assertTrue({
            "black-forest-labs/FLUX.2-dev", "Qwen/Qwen-Image", "Wan-AI/Wan2.2-T2V-14B",
            "Lightricks/LTX-Video", "black-forest-labs/FLUX.1-dev", "stabilityai/stable-diffusion-3.5-medium",
        }.issubset(diff_models))
        diff_methods = {m["id"] for m in mods["diffusion"]["methods"]}
        self.assertTrue({"lycoris_lokr", "lycoris_loha"}.issubset(diff_methods))
        self.assertIn("anyflow_fast_steps", {p["id"] for p in mods["diffusion"]["post_training_presets"]})

        self.assertIn("acestep-v15-turbo", mods["audio_music"]["base_models"])
        self.assertTrue({
            "ResembleAI/chatterbox", "hexgrad/Kokoro-82M", "canopylabs/orpheus-3b-0.1-ft",
        }.issubset(set(mods["tts_voice"]["base_models"])))
        self.assertIn("openai/whisper-large-v3-turbo", mods["asr_whisper"]["base_models"])

        for rel in ("src/catalog.py", "ui/index.html", "ui/app.js"):
            self.assertNotIn("3090", (APP / rel).read_text(encoding="utf-8"))


    def test_gguf_safety_check_never_evaluates_metadata(self):
        path = self.root / "safe.gguf"
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(b"general.name")) +
                         b"general.name" + struct.pack("<I", 8) + struct.pack("<Q", 4) + b"safe")
        result = self.ok("gguf_safety_check", path=str(path))
        self.assertTrue(result["valid_gguf"])
        self.assertEqual(result["status"], "clean")
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(b"tokenizer.chat_template")) +
                         b"tokenizer.chat_template" + struct.pack("<I", 8) + struct.pack("<Q", 8) + b"{{7*7}}x")
        result = self.ok("gguf_safety_check", path=str(path))
        self.assertTrue(result["suspicious"])
        self.assertIn("chat_template_expression", result["findings"])
        path.write_bytes(b"NOPE")
        result = self.ok("gguf_safety_check", path=str(path))
        self.assertEqual(result["status"], "rejected")
        # Benign standard Jinja chat template + vocab array must pass clean
        tpl = b"{% for m in messages %}{{ m.content }}{% endfor %}"
        buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 2))
        buf += struct.pack("<Q", len(b"tokenizer.chat_template")) + b"tokenizer.chat_template"
        buf += struct.pack("<IQ", 8, len(tpl)) + tpl
        buf += struct.pack("<Q", len(b"tokenizer.ggml.tokens")) + b"tokenizer.ggml.tokens"
        buf += struct.pack("<IIQ", 9, 8, 1) + struct.pack("<Q", 6) + b"{{ok}}"
        path.write_bytes(bytes(buf))
        result = self.ok("gguf_safety_check", path=str(path))
        self.assertTrue(result["valid_gguf"])
        self.assertEqual(result["status"], "clean")


class DatasetTests(Base):
    def validate(self, path, fmt):
        return self.ok("dataset_validate", path=str(path), format=fmt)

    def test_inline_register_update_delete(self):
        first = self.dataset()
        self.assertEqual((first["valid_count"], first["invalid_count"]), (2, 0))
        self.fail_code("apps.revision_conflict", "dataset_register", name="chat", modality="llm",
                       format="alpaca_jsonl", sample_rows=ALPACA)
        second = self.ok("dataset_register", name="chat", modality="llm", format="alpaca_jsonl",
                         sample_rows=ALPACA[:1], expected_revision=first["revision"])
        self.assertEqual(second["item_count"], 1)
        self.assertEqual(self.ok("dataset_list")["total"], 1)
        gone = self.ok("dataset_delete", dataset_id="chat", expected_revision=second["revision"], delete_files=True)
        self.assertTrue(gone["files_deleted"])
        self.assertFalse(Path(second["path"]).exists())

    def test_delete_never_removes_user_folders(self):
        data = self.write("user/data.jsonl", ALPACA[0])
        saved = self.ok("dataset_register", name="mine", modality="llm", format="alpaca_jsonl", path=str(data))
        self.ok("dataset_delete", dataset_id="mine", expected_revision=saved["revision"], delete_files=True)
        self.assertTrue(data.exists())

    def test_malformed_jsonl_reports_lines(self):
        data = self.write("d/bad.jsonl", ALPACA[0] + "\nnot json\n[1]\n{}\n")
        report = self.validate(data, "alpaca_jsonl")
        self.assertEqual((report["valid_count"], report["invalid_count"]), (1, 3))
        self.assertEqual([e["line"] for e in report["errors"]], [2, 3, 4])

    def test_all_text_formats(self):
        samples = {
            "chatml_jsonl": {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
            "sharegpt_jsonl": {"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]},
            "preference_jsonl": {"prompt": "p", "chosen": "c", "rejected": "r"},
            "grpo_jsonl": {"prompt": "p", "answer": "4", "verifier": "numeric"},
            "pairs_jsonl": {"query": "q", "positive": "p", "negative": "n"},
            "classification_jsonl": {"text": "t", "label": "spam"},
        }
        for fmt, row in samples.items():
            with self.subTest(fmt=fmt):
                report = self.validate(self.write(f"f/{fmt}.jsonl", json.dumps(row)), fmt)
                self.assertEqual(report["valid_count"], 1, report)
        self.assertEqual(report["label_counts"], [{"label": "spam", "count": 1}])
        self.assertEqual(self.validate(self.write("f/t.txt", "one\ntwo\n"), "plain_text")["valid_count"], 2)

    def test_media_formats(self):
        wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32
        self.write("au/a.wav", wav)
        self.write("au/data.jsonl", '{"audio":"a.wav","text":"hi"}\n{"audio":"gone.wav","text":"x"}\n')
        report = self.validate(self.root / "au", "audio_transcript_jsonl")
        self.assertEqual((report["valid_count"], report["missing_files"]), (1, ["gone.wav"]))
        self.write("lj/wavs/a.wav", wav)
        self.write("lj/metadata.csv", "a|hello|hello\n")
        self.assertEqual(self.validate(self.root / "lj", "ljspeech")["valid_count"], 1)
        self.write("ace/s.wav", wav)
        self.write("ace/s.caption.txt", "lofi")
        self.assertEqual(self.validate(self.root / "ace", "acestep_folder")["invalid_count"], 1)
        self.write("ace/s.lyrics.txt", "[instrumental]")
        self.assertEqual(self.validate(self.root / "ace", "acestep_folder")["valid_count"], 1)
        self.write("img/a.png", b"\x89PNG....")
        self.write("img/b.png", b"\x89PNG....")
        self.write("img/a.txt", "a cat")
        report = self.validate(self.root / "img", "image_caption_folder")
        self.assertEqual((report["valid_count"], report["invalid_count"]), (1, 1))
        row = {"images": ["a.png"], "messages": [{"role": "assistant", "content": "cat"}]}
        unsafe = dict(row, images=["C:/secret.png"])
        data = self.write("img/v.jsonl", json.dumps(row) + "\n" + json.dumps(unsafe) + "\n")
        report = self.validate(data, "vlm_jsonl")
        self.assertEqual((report["valid_count"], report["invalid_count"]), (1, 1))


class RecipeAndPreflightTests(Base):
    def test_crud_and_conflict(self):
        saved = self.recipe(lora_rank=8)
        updated = self.ok("recipe_save", recipe_id=saved["recipe_id"], expected_revision=saved["revision"],
                          batch_size=4)
        self.assertEqual((updated["revision"], updated["recipe"]["lora_rank"], updated["recipe"]["batch_size"]),
                         (2, 8, 4))
        error = self.fail_code("apps.revision_conflict", "recipe_save", recipe_id=saved["recipe_id"],
                               expected_revision=1, batch_size=1)
        self.assertEqual(error["current_revision"], 2)
        self.assertEqual(self.ok("recipe_list")["total"], 1)

    def test_preflight(self):
        saved = self.recipe()
        dry = self.ok("preflight", recipe_id=saved["recipe_id"], mode="dry_run")
        self.assertTrue(dry["ready"], dry)
        live = self.ok("preflight", recipe_id=saved["recipe_id"])
        self.assertFalse(live["ready"])
        self.assertFalse(live["packages_ok"])
        missing = self.ok("preflight", modality="llm", method="lora", dataset_id="nope", mode="dry_run")
        self.assertFalse(missing["ready"])
        self.assertFalse(missing["dataset_ok"])
        wrong = self.ok("preflight", modality="llm", method="dpo", dataset_id="chat", mode="dry_run")
        self.assertIn("dataset.format", [i["code"] for i in wrong["issues"]])
        self.fail_code("path.forbidden_drive", "preflight", modality="llm", method="lora", base_model="C:/model")
        self.fail_code("preflight.failed", "run_start", recipe_id=saved["recipe_id"], mode="live")


class RunTests(Base):
    def test_dry_run_lifecycle(self):
        saved = self.recipe()
        started = self.ok("run_start", recipe_id=saved["recipe_id"], mode="dry_run")
        script = Path(started["script_path"])
        self.assertTrue(script.is_file())
        self.assertTrue((script.parent / "config.json").is_file())
        done = self.wait_for(started["run_id"], "completed", "failed")
        logs = self.ok("run_control", run_id=started["run_id"], action="read_logs")
        self.assertEqual(done["status"], "completed", logs)
        self.assertEqual(done["progress_pct"], 100)
        self.assertEqual(done["current_step"], done["total_steps"])
        self.assertTrue(done["loss_history"])
        self.assertIn("train_loss", done)
        self.assertTrue(logs["telemetry"])
        self.assertTrue(any("SYNTHETIC" in line for line in logs["logs"]))
        # Verify telemetry.jsonl type=="log" lines surface even if worker.log is empty
        (script.parent / "worker.log").write_text("", encoding="utf-8")
        with (script.parent / "telemetry.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "log", "message": "starting live training", "ts": 1.0}) + "\n")
        logs_from_telem = self.ok("run_control", run_id=started["run_id"], action="read_logs")
        self.assertIn("starting live training", logs_from_telem["logs"])
        self.assertFalse(Path(done["output_dir"]).exists(), "a dry run must not create an adapter")
        self.fail_code("apps.revision_conflict", "run_control", run_id=started["run_id"], action="delete",
                       expected_revision=1)
        gone = self.ok("run_control", run_id=started["run_id"], action="delete",
                       expected_revision=done["revision"], delete_files=True)
        self.assertTrue(gone["deleted"])
        self.assertFalse(script.parent.exists())
        self.assertEqual(self.ok("run_list")["total"], 0)

    def test_pause_resume_cancel(self):
        os.environ["ROCKO_TRAIN_DRY_DELAY"] = "1"
        saved = self.recipe(max_steps=100)
        run_id = self.ok("run_start", recipe_id=saved["recipe_id"], mode="dry_run")["run_id"]

        def control(action, revision):
            return self.ok("run_control", run_id=run_id, action=action, expected_revision=revision)

        try:
            running = self.wait_for(run_id, "running")
            paused = control("pause", running["revision"])
            self.assertEqual(paused["status"], "paused")
            resumed = control("resume", paused["revision"])
            self.assertEqual(resumed["status"], "running")
            self.fail_code("run.bad_state", "run_control", run_id=run_id, action="delete",
                           expected_revision=resumed["revision"])
            self.assertEqual(control("cancel", resumed["revision"])["status"], "cancelled")
            time.sleep(0.5)
            self.assertIsNone(service._pid(run_id))
            self.assertEqual(self.wait_for(run_id, "cancelled")["status"], "cancelled")
        finally:
            pid = service._pid(run_id)
            if pid:
                service._signal(pid, 9)


class ExportTests(Base):
    def adapter(self, modality, slug):
        header = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        folder = (paths.acestep_lora_root() if modality == "audio_music" else paths.lora_root() / modality) / slug
        folder.mkdir(parents=True)
        (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 8)
        (folder / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
        return folder

    def export(self, action, **args):
        return self.ok("artifact_export", action=action, **args)

    def test_five_actions(self):
        llm = self.adapter("llm", "demo")
        listed = self.export("list")["artifacts"]
        self.assertEqual([(a["name"], a["modality"]) for a in listed], [("demo", "llm")])
        merged = self.export("merge_safetensors", adapter_path=str(llm), dry_run=True)
        compile(Path(merged["script_path"]).read_text(), "merge", "exec")
        gguf = self.export("export_gguf_lora", adapter_path=str(llm), dry_run=True)
        self.assertIn("--lora", gguf["snippet"])
        self.assertIn("/lora-adapters", gguf["snippet"])
        self.assertIn(str(self.root), Path(gguf["script_path"]).read_text())
        receipt = self.export("eval_smoke", adapter_path=str(llm), dry_run=True)["eval_result"]
        self.assertTrue(receipt["passed"])
        self.assertEqual(receipt["status"], "static_only")
        music = self.write("trained/song/lokr_weights.safetensors", b"x").parent
        self.fail_code("export.unsupported", "artifact_export", action="register_acestep", adapter_path=str(llm))
        (music / "rocko_training.json").write_text('{"modality":"audio_music"}')
        registered = self.export("register_acestep", adapter_path=str(music))
        self.assertEqual(Path(registered["output_path"]), paths.acestep_lora_root() / "song")
        self.assertTrue((paths.acestep_lora_root() / "song" / "lokr_weights.safetensors").is_file())
        self.fail_code("export.exists", "artifact_export", action="register_acestep", adapter_path=str(music))

    def test_corrupt_weights_fail_eval(self):
        folder = self.adapter("llm", "broken")
        (folder / "adapter_model.safetensors").write_bytes(b"garbage-bytes")
        self.assertFalse(self.export("eval_smoke", adapter_path=str(folder))["eval_result"]["passed"])

    def test_source_is_guarded(self):
        self.fail_code("export.no_source", "artifact_export", action="eval_smoke")
        self.fail_code("path.outside_root", "artifact_export", action="eval_smoke", adapter_path="/etc")


def _ui_source(pattern):
    """UI text with comments removed."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in sorted(UI.glob(pattern)))
    text = re.sub(r"/\*.*?\*/|<!--.*?-->", "", text, flags=re.S)
    return re.sub(r"(?m)^\s*//.*$|\s//\s.*$", "", text)


@unittest.skipUnless((UI / "bridge.js").is_file() and (UI / "app.js").is_file(), "ui/ is not built yet")
class UiContractTests(unittest.TestCase):
    def test_bridge_sends_arguments(self):
        bridge = _ui_source("bridge.js")
        self.assertIn("rocko-app-bridge", bridge)
        self.assertRegex(bridge, r"\barguments\s*:")
        self.assertNotRegex(bridge, r"type:\s*['\"]app\.invoke['\"][^}]*\bargs\s*[,:\n]\s*[},]")

    def test_replace_children_filters_nulls(self):
        app = _ui_source("app.js")
        for match in re.finditer(r"replaceChildren\(", app):
            depth, end = 1, match.end()
            while depth and end < len(app):
                depth += {"(": 1, ")": -1}.get(app[end], 0)
                end += 1
            call = app[match.end():end - 1].strip()
            if call:
                self.assertIn(".filter(Boolean)", call)

    def test_no_forbidden_apis_or_external_urls(self):
        scripts_text = _ui_source("*.js")
        for banned in ("innerHTML", "localStorage", "sessionStorage", "document.cookie", "XMLHttpRequest"):
            self.assertNotIn(banned, scripts_text)
        self.assertNotRegex(scripts_text, r"\bfetch\s*\(")
        everything = scripts_text + _ui_source("*.html") + _ui_source("*.css")
        self.assertNotRegex(everything, r"(?:src|href)\s*=\s*['\"]https?:|url\(\s*['\"]?https?:|@import\s+['\"]https?:")

    def test_invoked_tools_exist(self):
        called = set(re.findall(r"\b(?:invoke|callTool|call)\(\s*['\"]([a-z]+_[a-z_]+)['\"]", _ui_source("*.js")))
        self.assertLessEqual(called, set(TOOL_NAMES))

    def test_gguf_safety_card_is_inside_exports_tab_and_version_is_026(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        self.assertIn(">v0.2.6<", html)
        exports_idx = html.index('id="panel-exports"')
        gguf_idx = html.index('id="gguf-safety-title"')
        main_end_idx = html.index("</main>")
        self.assertGreater(gguf_idx, exports_idx, "GGUF Safety Gate must live inside #panel-exports")
        self.assertLess(gguf_idx, main_end_idx)


class SecurityAndPortabilityRegressionTests(Base):
    def test_rts01_acestep_options_and_trust_remote_code_guarded(self):
        self.dataset()
        self.fail_code(
            "recipe.unsafe_remote_code", "recipe_save",
            modality="llm", method="qlora_4bit", dataset_id="chat", output_slug="rc",
            method_options={"trust_remote_code": True},
        )
        self.fail_code(
            "path.forbidden_drive", "recipe_save",
            modality="audio_music", method="acestep_peft_lora", dataset_id="chat", output_slug="ace1",
            method_options={"acestep_checkpoint": "C:/evil/ckpt"},
        )
        self.fail_code(
            "path.outside_root", "recipe_save",
            modality="audio_music", method="acestep_peft_lora", dataset_id="chat", output_slug="ace2",
            method_options={"acestep_project_root": "/etc/evil"},
        )
        self.fail_code(
            "path.traversal", "preflight",
            modality="audio_music", method="acestep_peft_lora", dataset_id="chat", output_slug="ace3",
            method_options={"acestep_checkpoint": f"{self.root}/../escape"},
        )
        music_src = scripts.build("audio_music", "acestep_peft_lora")
        self.assertNotIn("trust_remote_code=True", music_src)
        self.assertIn("trust_remote_code=TRUST", music_src)

    def test_rts02_vlm_validates_beyond_16_images_and_generated_resolve_blocks_escapes(self):
        for idx in range(18):
            self.write(f"vlm_imgs/img_{idx}.png", b"\x89PNG\r\n\x1a\n123456")
        valid_16 = [f"img_{idx}.png" for idx in range(16)]
        sneaky_row = {
            "images": valid_16 + ["/mnt/c/Users/secret.png"],
            "messages": [{"role": "user", "content": "describe"}, {"role": "assistant", "content": "cat"}],
        }
        vlm_file = self.write("vlm_imgs/data.jsonl", json.dumps(sneaky_row) + "\n")
        rep = self.ok("dataset_validate", path=str(vlm_file), format="vlm_jsonl")
        self.assertEqual((rep["valid_count"], rep["invalid_count"]), (0, 1))

        # Execute generated script's resolve() directly in an isolated subprocess
        run_dir = self.root / "resolve_probe"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = {
            "run_id": "run_probe",
            "recipe": {"modality": "vlm", "method": "lora", "base_model": "Qwen/Qwen2.5-VL-7B-Instruct",
                       "precision": "bf16", "method_options": {}},
            "output_dir": str(self.root / "out"),
            "dataset_path": str(vlm_file),
            "dataset_format": "vlm_jsonl",
            "telemetry_path": str(run_dir / "telemetry.jsonl"),
            "allowed_roots": [str(self.root)],
            "portable_drives": ["e"],
        }
        (run_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        probe_code = scripts.PREAMBLE + "\nprint(resolve(sys.argv[2]))\n"
        (run_dir / "probe.py").write_text(probe_code, encoding="utf-8")
        import subprocess
        good_run = subprocess.run(
            [sys.executable, str(run_dir / "probe.py"), str(run_dir / "config.json"), "img_0.png"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(good_run.returncode, 0, good_run.stderr)
        for bad_ref in ("/mnt/c/secret.png", "C:/secret.png", "../outside.png", "/etc/passwd"):
            bad_run = subprocess.run(
                [sys.executable, str(run_dir / "probe.py"), str(run_dir / "config.json"), bad_ref],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(bad_run.returncode, 0, f"resolve() failed to block {bad_ref}")

    def test_rts02_resume_revalidates_dataset(self):
        os.environ["ROCKO_TRAIN_DRY_DELAY"] = "1"
        ds_file = self.write("resume_ds/data.jsonl", ALPACA[0] + "\n" + ALPACA[1] + "\n")
        self.ok("dataset_register", dataset_id="resds", name="resds", modality="llm",
                format="alpaca_jsonl", path=str(ds_file))
        rcp = self.ok("recipe_save", modality="llm", method="qlora_4bit", dataset_id="resds",
                      output_slug="resdemo", max_steps=100)
        run_id = self.ok("run_start", recipe_id=rcp["recipe_id"], mode="dry_run")["run_id"]
        try:
            running = self.wait_for(run_id, "running")
            paused = self.ok("run_control", run_id=run_id, action="pause", expected_revision=running["revision"])
            # Tamper dataset on disk while paused
            ds_file.write_text("NOT_VALID_JSON\n", encoding="utf-8")
            self.fail_code("dataset.invalid", "run_control", run_id=run_id, action="resume",
                           expected_revision=paused["revision"])
        finally:
            cur = next(r for r in self.ok("run_list")["runs"] if r["run_id"] == run_id)
            if cur["status"] in ("queued", "preparing", "running", "paused"):
                self.ok("run_control", run_id=run_id, action="cancel", expected_revision=cur["revision"])

    def test_rts03_host_context_db_path_read_only_wal_and_gpu_device(self):
        import sqlite3
        host_app_dir = self.root / "relocated_host" / "apps" / "rocko-train-studio"
        host_data = host_app_dir / "data"
        host_data.mkdir(parents=True, exist_ok=True)
        host_db = host_data / "app.sqlite3"
        con = sqlite3.connect(str(host_db))
        con.execute("CREATE TABLE app_state (id INTEGER PRIMARY KEY, state_revision INTEGER, updated_at_ns INTEGER)")
        con.execute("INSERT INTO app_state VALUES (1, 1, 0)")
        con.commit()
        con.close()

        with mock.patch.dict(os.environ, {"ROCKO_TRAIN_ROOT": ""}):
            ro_ctx = {"db_path": str(host_db), "read_only": True}
            res_list = main.invoke("dataset_list", {}, ro_ctx)
            self.assertTrue(res_list["ok"], res_list)
            self.assertFalse((host_data / "studio.db").exists(), "read_only=True must not create studio.db")

            res_ro_write = main.invoke(
                "dataset_register",
                {"name": "blocked", "modality": "llm", "format": "alpaca_jsonl", "sample_rows": ALPACA},
                ro_ctx,
            )
            self.assertFalse(res_ro_write["ok"])
            self.assertEqual(res_ro_write["error"]["code"], "app.read_only")

            rw_ctx = {"db_path": str(host_db), "read_only": False, "gpu_device": "cuda:1"}
            res_write = main.invoke(
                "dataset_register",
                {"name": "okds", "modality": "llm", "format": "alpaca_jsonl", "sample_rows": ALPACA},
                rw_ctx,
            )
            self.assertTrue(res_write["ok"], res_write)
            self.assertTrue((host_data / "studio.db").is_file())

            # Verify WAL enabled on studio.db and state_revision bumped on host app.sqlite3
            scon = sqlite3.connect(str(host_data / "studio.db"))
            jmode = scon.execute("PRAGMA journal_mode").fetchone()[0]
            scon.close()
            self.assertEqual(jmode.lower(), "wal")

            hcon = sqlite3.connect(str(host_db))
            rev = hcon.execute("SELECT state_revision FROM app_state WHERE id=1").fetchone()[0]
            hcon.close()
            self.assertGreater(rev, 1)

            with paths.use_context(rw_ctx):
                self.assertEqual(paths.worker_env().get("CUDA_VISIBLE_DEVICES"), "1")

    def test_rts06_rts09_rts10_converter_gguf_ssti_and_dataset_in_use(self):
        # RTS-10: dataset_delete refuses while recipe depends on dataset
        saved_rcp = self.recipe()
        ds_rec = next(d for d in self.ok("dataset_list")["datasets"] if d["dataset_id"] == "chat")
        self.fail_code("dataset.in_use", "dataset_delete", dataset_id="chat", expected_revision=ds_rec["revision"])
        self.assertIsNotNone(saved_rcp["recipe_id"])

        # RTS-06: ROCKO_LLAMA_CPP_DIR on C: rejected
        llm_dir = (paths.lora_root() / "llm" / "convtest")
        llm_dir.mkdir(parents=True, exist_ok=True)
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
        (llm_dir / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8)
        (llm_dir / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "org/base"}))
        with mock.patch.dict(os.environ, {"ROCKO_LLAMA_CPP_DIR": "C:/evil_llama"}):
            self.fail_code("path.forbidden_drive", "artifact_export",
                           action="export_gguf_lora", adapter_path=str(llm_dir), dry_run=True)

        # RTS-09: Jinja2 |attr() SSTI vector flagged as suspicious
        gguf_path = self.root / "ssti_attr.gguf"
        payload = b"{{ ()|attr('\\x5f\\x5fclass\\x5f\\x5f') }}"
        gguf_path.write_bytes(
            b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
            + struct.pack("<Q", len(b"tokenizer.chat_template")) + b"tokenizer.chat_template"
            + struct.pack("<IQ", 8, len(payload)) + payload
        )
        scan_res = self.ok("gguf_safety_check", path=str(gguf_path))
        self.assertTrue(scan_res["suspicious"])
        self.assertEqual(scan_res["status"], "suspicious")


if __name__ == "__main__":
    unittest.main()
