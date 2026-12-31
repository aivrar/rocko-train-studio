"""The 17 tools, validated against the manifest's input schemas."""
from __future__ import annotations

from collections import deque
import ctypes
import functools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

from . import audit, catalog, datasets, db, export, gguf_safety, paths, scripts, vram
from .paths import ToolError

PACKAGES = {  # reported key -> distribution name
    "torch": "torch", "transformers": "transformers", "peft": "peft", "bitsandbytes": "bitsandbytes",
    "accelerate": "accelerate", "diffusers": "diffusers", "lycoris": "lycoris-lora",
    "lion_pytorch": "lion-pytorch", "coqui_tts_trainer": "coqui-tts-trainer", "coqui_tts": "coqui-tts",
    "whisper": "openai-whisper", "tensorboard": "tensorboard", "trl": "trl", "datasets": "datasets",
    "gguf": "gguf", "safetensors": "safetensors", "librosa": "librosa", "soundfile": "soundfile",
    "torchaudio": "torchaudio", "snac": "snac", "pillow": "pillow",
    "chatterbox": "chatterbox-tts", "acestep": "ace-step",
}
OPTIONAL = ("trl", "gguf", "chatterbox", "acestep", "coqui_tts", "lion_pytorch", "lycoris", "snac")
ACTIVE = ("queued", "preparing", "running", "paused")
RUN_LOOP_METHODS = frozenset({
    "grpo", "acestep_peft_lora", "acestep_lycoris_lokr", "chatterbox_lora",
    "diffusers_lora", "lycoris_loha", "lycoris_lokr", "dreambooth_lora",
    "embedding_contrastive_lora", "reranker_lora", "sequence_cls_lora",
})
_LORA_STUDIO_ONLY_DIFFUSION = ("wan2.2", "wan2.1", "wan-ai/", "qwen-image", "qwen/qwen-image", "ltx-video")
MAX_OUTPUT = 34_000
_workers: list = []

PROBE = """
import json, sys
from importlib import metadata, util
names = json.loads(sys.argv[1])
out = {}
for key, dist in names.items():
    try:
        out[key] = metadata.version(dist)
    except metadata.PackageNotFoundError:
        out[key] = "present" if util.find_spec(key) else ""
print(json.dumps(out))
"""


def _run(command: list, timeout: int) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=paths.worker_env())
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


@functools.lru_cache(maxsize=4)
def _probe(python: str) -> tuple:
    try:
        found = json.loads(_run([python, "-c", PROBE, json.dumps(PACKAGES)], 60) or "{}")
    except ValueError:
        found = {}
    return tuple((k, str(found.get(k, ""))) for k in PACKAGES)


def packages() -> dict:
    return dict(_probe(paths.shared_python()))


def gpu_info() -> tuple[str, float]:
    exe = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    text = _run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"], 15)
    best_name, best_gb = "", 0.0
    for line in text.splitlines():
        name, _, memory = line.rpartition(",")
        try:
            gb = round(float(memory) / 1024, 1)
        except ValueError:
            continue
        if gb > best_gb:
            best_name, best_gb = name.strip(), gb
    return best_name, best_gb


# ---------------------------------------------------------------- status

def runtime_status(args: dict) -> dict:
    python = paths.shared_python()
    found = packages()
    name, total = gpu_info()
    cuda = bool(name and total > 0 and found.get("torch"))
    if not cuda and found.get("torch"):
        cuda = _run([python, "-c", "import torch;print(int(torch.cuda.is_available()))"], 8) == "1"
    hub = paths.models_dir() / "hub" / "hub"
    models = sorted(p.name[8:].replace("--", "/") for p in hub.glob("models--*"))[:100]
    local = sorted(p.name for p in paths.datasets_root().glob("*") if p.is_dir())[:100]
    return {
        "host_python": sys.version.split()[0], "shared_python": python,
        "shared_python_source": "shared" if python != sys.executable else "fallback",
        "packages": {k: {"installed": bool(v), "version": v} for k, v in found.items()},
        "missing_optional": [k for k in OPTIONAL if not found.get(k)],
        "cuda_available": cuda, "gpu_name": name, "gpu_vram_gb": total, "env_vars": paths.env_vars(),
        "local_models": models, "local_datasets": local, "data_dir": str(paths.data_dir()),
    }


def catalog_presets(args: dict) -> dict:
    return {"modalities": catalog.presets(args.get("modality"))}


def gguf_safety_check(args: dict) -> dict:
    path = paths.safe_path(args["path"], must_exist=True)
    if paths.has_symlink_in_chain(args["path"]):
        raise ToolError("gguf.invalid_path", "path must name a regular .gguf file (symlinks are not allowed).")
    if not path.is_file() or path.is_symlink() or path.suffix.lower() != ".gguf":
        raise ToolError("gguf.invalid_path", "path must name a regular .gguf file.")
    return {"path": str(path), **gguf_safety.scan(path)}


def vram_estimate(args: dict) -> dict:
    modality, method = args.get("modality", "llm"), args.get("method", "qlora_4bit")
    if not catalog.method_info(modality, method):
        raise ToolError("args.invalid", f"Unknown method {method} for {modality}.")
    d = catalog.MODALITIES[modality]["defaults"]
    gpu = args.get("gpu_vram_gb") or gpu_info()[1] or 24.0
    return vram.estimate(
        modality, method, args.get("model_params_b") or d["model_params_b"],
        args.get("seq_len") or d["max_seq_len"], args.get("batch_size") or d["batch_size"],
        args.get("grad_accum") or d["grad_accum"], args.get("lora_rank") or d["lora_rank"],
        args.get("precision") or d["precision"], args.get("grad_checkpointing", True), gpu,
        args.get("optimizer", "adamw"))


# ---------------------------------------------------------------- datasets

def _dataset_view(record: dict) -> dict:
    keys = ("dataset_id", "name", "modality", "format", "path", "item_count", "valid_count",
            "invalid_count", "size_bytes", "validated", "app_created", "revision")
    return {k: record[k] for k in keys if k in record}


def dataset_list(args: dict) -> dict:
    items = db.list_all("dataset")
    if args.get("modality"):
        items = [d for d in items if d["modality"] == args["modality"]]
    return {"datasets": [_dataset_view(d) for d in items[:80]], "total": len(items)}


def _report(dataset_id: str, record: dict, report: dict) -> dict:
    keys = ("item_count", "valid_count", "invalid_count", "missing_files", "label_counts", "errors", "samples")
    out = {"dataset_id": dataset_id, "format": record["format"], **{k: report[k] for k in keys}}
    texts = [len(s) for s in report["samples"]]
    out["avg_sample_chars"] = round(sum(texts) / len(texts)) if texts else 0
    return out


def _is_owned(folder: Path) -> bool:
    return paths._norm_cmp(folder.parent) == paths._norm_cmp(paths.datasets_root()) and not folder.is_symlink()


def dataset_register(args: dict) -> dict:
    paths.require_writable()
    name, modality, fmt = args["name"].strip(), args["modality"], args["format"]
    allowed = {f for m in catalog.MODALITIES[modality]["methods"] for f in m["formats"]}
    if fmt not in allowed:
        raise ToolError("dataset.bad_format", f"{modality} accepts: {', '.join(sorted(allowed))}")
    dataset_id = paths.slugify(args.get("dataset_id") or name, "dataset")
    existing = db.get("dataset", dataset_id)
    if existing:
        db.check_revision(existing, args.get("expected_revision"))
    app_created = bool(existing and existing.get("app_created"))
    rows = args.get("sample_rows")
    if rows:
        if args.get("path"):
            raise ToolError("args.invalid", "Give path or sample_rows, not both.")
        folder = paths.datasets_root() / dataset_id
        if folder.exists() and not (app_created and _is_owned(folder)):
            raise ToolError("dataset.exists", f"{folder} already exists and was not created by this record.")
        location = paths.safe_path(str(folder))
        location.mkdir(parents=True, exist_ok=True)
        target = location / ("data.txt" if fmt == "plain_text" else "data.jsonl")
        if fmt in ("acestep_folder", "image_caption_folder", "ljspeech"):
            raise ToolError("dataset.bad_format", f"sample_rows cannot create {fmt}; register a folder.")
        target.write_text("".join(r.replace("\n", " ").replace("\r", " ") + "\n" for r in rows), encoding="utf-8")
        app_created = True
    else:
        raw = args.get("path") or (existing or {}).get("path")
        if not raw:
            raise ToolError("args.invalid", "path or sample_rows is required.")
        location = paths.safe_path(raw, must_exist=True)
        app_created = app_created and str(location) == existing["path"]
    report = datasets.validate(str(location), fmt)
    record = {
        "dataset_id": dataset_id, "name": name, "modality": modality, "format": fmt, "path": str(location),
        "item_count": report["item_count"], "valid_count": report["valid_count"],
        "invalid_count": report["invalid_count"], "size_bytes": report["size_bytes"],
        "validated": bool(report["valid_count"]) and not report["invalid_count"], "app_created": app_created,
    }
    saved = db.save("dataset", dataset_id, record, args.get("expected_revision") if existing else None)
    return {**_report(dataset_id, record, report), "revision": saved["revision"], "path": str(location)}


def dataset_validate(args: dict) -> dict:
    if args.get("dataset_id"):
        record = db.require("dataset", args["dataset_id"])
    elif args.get("path") and args.get("format"):
        record = {"path": args["path"], "format": args["format"]}
    else:
        raise ToolError("args.invalid", "Give dataset_id, or path and format.")
    report = datasets.validate(record["path"], record["format"])
    return _report(args.get("dataset_id", ""), record, report)


def dataset_split_audit(args: dict) -> dict:
    return audit.dataset_split_audit(args)


def run_compare(args: dict) -> dict:
    return audit.run_compare(args, _iter_metrics)


def dataset_delete(args: dict) -> dict:
    paths.require_writable()
    dataset_id = args["dataset_id"]
    record = db.require("dataset", dataset_id)
    db.check_revision(record, args.get("expected_revision"))
    dependent_recipes = [r["recipe_id"] for r in db.list_all("recipe") if r.get("dataset_id") == dataset_id]
    active_runs = [
        r["run_id"]
        for r in db.list_all("run")
        if r.get("status") in ACTIVE and (r.get("dataset_id") == dataset_id or r.get("recipe_id") in dependent_recipes)
    ]
    if active_runs:
        raise ToolError("dataset.in_use", f"Dataset {dataset_id} is used by active run(s): {', '.join(active_runs[:5])}")
    if dependent_recipes:
        raise ToolError("dataset.in_use", f"Dataset {dataset_id} is referenced by recipe(s): {', '.join(dependent_recipes[:5])}")
    removed = False
    if args.get("delete_files") and record.get("app_created"):
        folder = Path(record["path"])
        if _is_owned(folder) and folder.name == record["dataset_id"] and folder.is_dir():
            shutil.rmtree(folder)
            removed = True
    db.delete("dataset", dataset_id)
    return {"dataset_id": dataset_id, "deleted": True, "files_deleted": removed}


# ---------------------------------------------------------------- recipes

RECIPE_KEYS = (
    "name", "modality", "method", "base_model", "dataset_id", "output_slug", "lora_rank", "lora_alpha",
    "lora_dropout", "target_modules", "learning_rate", "lr_scheduler", "epochs", "max_steps", "batch_size",
    "grad_accum", "max_seq_len", "precision", "optimizer", "grad_checkpointing", "save_steps", "eval_steps",
    "trigger_word", "model_params_b", "gpu_vram_gb", "method_options",
)


def _validate_model_or_path(raw_value: object, field_name: str) -> str:
    text = paths.check_text(raw_value)
    if not text or text.startswith(("-", ".")) or ".." in text.replace("\\", "/").split("/"):
        raise ToolError("recipe.invalid", f"{field_name} is not a valid model id or path.")
    if text.startswith(("/", "\\", "~")) or text[1:2] == ":" or "\\" in text or text.count("/") > 1:
        return str(paths.safe_path(text))
    return text


def _complete(data: dict) -> dict:
    """Fill defaults and check the cross-field rules."""
    modality, method = data.get("modality"), data.get("method")
    if not catalog.method_info(modality, method):
        raise ToolError("recipe.invalid", f"Unknown modality/method: {modality}/{method}")
    spec = catalog.MODALITIES[modality]
    recipe = {
        "lora_dropout": 0.05, "lr_scheduler": "cosine", "max_steps": 0, "optimizer": "adamw",
        "grad_checkpointing": True, "save_steps": 200, "eval_steps": 100, "trigger_word": "",
        "target_modules": [], "method_options": {}, "base_model": spec["base_models"][0], **spec["defaults"],
    }
    recipe.update({k: data[k] for k in RECIPE_KEYS if k in data})
    recipe.setdefault("name", f"{modality} {method}")
    recipe["output_slug"] = paths.slugify(recipe.get("output_slug") or recipe["name"], "run")
    opts = dict(recipe.get("method_options") or {})
    preset = opts.get("distillation_preset")
    if preset is not None and (modality != "diffusion" or preset != "anyflow_fast_steps"):
        raise ToolError("recipe.invalid", "distillation_preset must be anyflow_fast_steps on a diffusion recipe.")
    if opts.get("trust_remote_code") is True and os.environ.get("ROCKO_TRAIN_ALLOW_REMOTE_CODE") != "1":
        raise ToolError(
            "recipe.unsafe_remote_code",
            "trust_remote_code=True is rejected; arbitrary remote model code execution is disabled.",
        )
    if "trust_remote_code" in opts:
        opts["trust_remote_code"] = bool(opts["trust_remote_code"])
    if method == "grpo" and int(opts.get("group_size", 4)) < 2:
        raise ToolError("recipe.invalid", "GRPO requires group_size >= 2.")
    for opt_path_key in ("acestep_checkpoint", "acestep_project_root"):
        if opt_path_key in opts:
            raw_opt = paths.check_text(opts[opt_path_key])
            if raw_opt:
                opts[opt_path_key] = str(paths.safe_path(raw_opt))
            else:
                opts.pop(opt_path_key, None)
    recipe["method_options"] = opts
    recipe["base_model"] = _validate_model_or_path(recipe["base_model"], "base_model")
    return recipe


def recipe_list(args: dict) -> dict:
    items = db.list_all("recipe")
    return {"recipes": [_recipe_view(r) for r in items[:30]], "total": len(items)}


def _recipe_view(record: dict) -> dict:
    return {k: record[k] for k in ("recipe_id", "revision") + RECIPE_KEYS if k in record}


def recipe_save(args: dict) -> dict:
    paths.require_writable()
    recipe_id = args.get("recipe_id")
    existing = db.require("recipe", recipe_id) if recipe_id else None
    if existing:
        db.check_revision(existing, args.get("expected_revision"))
    recipe = _complete({**(existing or {}), **args})
    recipe["recipe_id"] = recipe_id or f"rcp_{uuid.uuid4().hex[:12]}"
    saved = db.save("recipe", recipe["recipe_id"], recipe, args.get("expected_revision") if existing else None)
    return {"recipe_id": recipe["recipe_id"], "revision": saved["revision"], "recipe": _recipe_view(saved)}


# ---------------------------------------------------------------- preflight and runs

def _output_dir(recipe: dict) -> Path:
    if recipe["modality"] == "audio_music":
        return paths.acestep_lora_root() / recipe["output_slug"]
    return paths.lora_root() / recipe["modality"] / recipe["output_slug"]


def _recipe_from(args: dict) -> dict:
    if args.get("recipe_id"):
        stored = db.require("recipe", args["recipe_id"])
        return _recipe_view({**stored, **_complete(stored)})
    return _complete(args)


def _check(recipe: dict, live: bool) -> dict:
    issues: list[dict] = []

    def add(level: str, code: str, message: str) -> None:
        issues.append({"level": level, "code": code, "message": message[:400]})

    info = catalog.method_info(recipe["modality"], recipe["method"])
    out = _output_dir(recipe)
    dataset, report = None, None
    try:
        out = paths.safe_path(str(out))
    except ToolError as exc:
        add("error", exc.code, exc.message)

    if live and recipe["modality"] == "diffusion":
        base_low = recipe["base_model"].lower()
        if any(tag in base_low for tag in _LORA_STUDIO_ONLY_DIFFUSION):
            add(
                "error",
                "model.use_lora_studio",
                f"Live training for {recipe['base_model']} runs in Rocko LoRA Studio (ostris/ai-toolkit); "
                "use FLUX.1, FLUX.2, SD3.5, or SDXL here, or run dry_run planning.",
            )

    if not recipe.get("dataset_id"):
        add("error", "dataset.missing", "No dataset_id set.")
    else:
        dataset = db.get("dataset", recipe["dataset_id"])
        if not dataset:
            add("error", "dataset.missing", f"Dataset {recipe['dataset_id']} is not registered.")
        elif dataset["format"] not in info["formats"]:
            add("error", "dataset.format", f"{recipe['method']} needs: {', '.join(info['formats'])}")
        else:
            try:
                report = datasets.validate(dataset["path"], dataset["format"])
                if not report["valid_count"] or report["invalid_count"]:
                    add("error", "dataset.invalid", f"{report['invalid_count']} invalid rows, "
                        f"{report['valid_count']} valid.")
            except ToolError as exc:
                add("error", exc.code, exc.message)
    dataset_ok = bool(report and report["valid_count"] and not report["invalid_count"])

    probe = out
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        free = 0
    if free < 2 * 1024 ** 3:
        add("error" if live else "warning", "disk.low", "Less than 2 GiB free for outputs.")

    found = packages()
    needed = list(info["packages"])
    needed += {"adamw_8bit": ["bitsandbytes"], "lion": ["lion_pytorch"]}.get(recipe["optimizer"], [])
    if recipe["method"] == "tts_lora_generic" and "orpheus" in recipe["base_model"].lower():
        needed.append("snac")
    missing = sorted({p for p in needed if not found.get(p)})
    if missing:
        add("error" if live else "warning", "packages.missing", "Not installed: " + ", ".join(missing))

    seq_len = recipe["max_seq_len"]
    if recipe["modality"] == "diffusion":
        res = (recipe.get("method_options") or {}).get("resolution")
        if isinstance(res, int) and not isinstance(res, bool) and res >= 16:
            seq_len = res
    estimate = vram_estimate({
        **{k: recipe[k] for k in ("modality", "method", "model_params_b", "batch_size", "grad_accum",
                                  "lora_rank", "precision", "grad_checkpointing", "optimizer")},
        "seq_len": seq_len, "gpu_vram_gb": recipe.get("gpu_vram_gb")})
    if not estimate["fits"]:
        add("error" if live else "warning", "vram.insufficient",
            f"Estimated {estimate['total_gb']} GB exceeds available VRAM.")
    if out.is_dir() and any(out.iterdir()):
        add("error" if live else "warning", "output.exists", f"{out} is not empty; change output_slug.")

    count = report["valid_count"] if report else 0
    steps = recipe["max_steps"] or math.ceil(max(1, count) / (recipe["batch_size"] * recipe["grad_accum"])) * recipe["epochs"]
    return {
        "ready": not any(i["level"] == "error" for i in issues), "output_dir": str(out), "free_bytes": free,
        "vram": estimate, "packages_ok": not missing, "dataset_ok": dataset_ok, "issues": issues,
        "_dataset": dataset, "_steps": max(1, int(steps)),
    }


def preflight(args: dict) -> dict:
    result = _check(_recipe_from(args), args.get("mode", "live") == "live")
    return {k: v for k, v in result.items() if not k.startswith("_")}


def _iter_metrics(run_dir: Path):
    try:
        with (run_dir / "telemetry.jsonl").open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if isinstance(row, dict) and row.get("type") == "metric":
                    yield row
    except OSError:
        pass


def _telemetry(run_dir: Path, limit: int = 2000) -> list[dict]:
    return list(deque(_iter_metrics(run_dir), maxlen=limit))


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _point(row: dict) -> dict:
    out = {"step": int(row.get("step", 0))}
    for src, dst in (("train_loss", "train_loss"), ("eval_loss", "eval_loss"),
                     ("learning_rate", "learning_rate"), ("vram_gb", "vram_gb"), ("ts", "ts")):
        if _number(row.get(src)):
            out[dst] = row[src]
    return out


def _run_view(record: dict, history: int = 60) -> dict:
    run_dir = paths.runs_dir() / record["run_id"]
    points = _telemetry(run_dir)
    view = {k: record[k] for k in ("run_id", "recipe_id", "name", "modality", "method", "mode", "status",
                                   "script_path", "output_dir", "revision", "created_at", "finished_at",
                                   "total_steps", "error") if k in record}
    view["current_step"] = 0
    for row in points:
        view.update({k: v for k, v in _point(row).items() if k not in ("step", "ts")})
        view["current_step"] = int(row.get("step", view["current_step"]))
        if _number(row.get("total_steps")) and row["total_steps"] > 0:
            view["total_steps"] = int(row["total_steps"])
    pct = 100.0 * view["current_step"] / max(1, view.get("total_steps", 1))
    view["progress_pct"] = 100.0 if record["status"] == "completed" else round(min(100.0, pct), 1)
    if history:
        # Evaluation logs share a step with training logs: merge them into one point.
        merged: dict = {}
        for row in points:
            point = _point(row)
            point.pop("ts", None)
            point.pop("vram_gb", None)
            merged.setdefault(point["step"], {}).update(point)
        series = list(merged.values())
        stride = max(1, math.ceil(len(series) / history))
        view["loss_history"] = series[::-1][::stride][::-1]
    return view


def _win_pid_alive(pid: int, spawned_at: float = 0.0) -> bool:
    if pid <= 0:
        return False
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    EPOCH_AS_FILETIME = 116444736000000000

    class _FILETIME(ctypes.Structure):
        _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)) or int(code.value) != STILL_ACTIVE:
                return False
            if spawned_at > 0:
                c_ft, e_ft, k_ft, u_ft = _FILETIME(), _FILETIME(), _FILETIME(), _FILETIME()
                if kernel32.GetProcessTimes(
                    handle, ctypes.byref(c_ft), ctypes.byref(e_ft), ctypes.byref(k_ft), ctypes.byref(u_ft)
                ):
                    quad = (int(c_ft.dwHighDateTime) << 32) | int(c_ft.dwLowDateTime)
                    created_unix = (quad - EPOCH_AS_FILETIME) / 10_000_000.0
                    if created_unix > spawned_at + 15.0:
                        return False
            return True
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return False


def _win_terminate_pid(pid: int) -> None:
    if pid <= 0:
        return
    PROCESS_TERMINATE = 0x0001
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, int(pid))
        if handle:
            try:
                kernel32.TerminateProcess(handle, 143)
            finally:
                kernel32.CloseHandle(handle)
    except Exception:
        pass


def _pid(run_id: str) -> int | None:
    """PID of the live worker for this run, or None (guards against PID reuse)."""
    _workers[:] = [proc for proc in _workers if proc.poll() is None]
    run_dir = paths.runs_dir() / run_id
    try:
        pid = int((run_dir / "worker.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if os.name == "nt":
        spawned_at = 0.0
        try:
            meta = json.loads((run_dir / "worker.json").read_text(encoding="utf-8"))
            spawned_at = float(meta.get("spawned_at") or 0.0)
        except (OSError, ValueError, TypeError):
            pass
        return pid if _win_pid_alive(pid, spawned_at) else None
    try:
        if Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()[0] in ("Z", "X"):
            return None
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (OSError, IndexError):
        return None
    return pid if run_id.encode() in command else None


def _reconcile(record: dict) -> dict:
    # A paused run with a dead worker stays paused: resume restarts it.
    if record["status"] not in ("queued", "preparing", "running") or time.time() - record.get("spawned_at", 0) < 3:
        return record
    if _pid(record["run_id"]) is None:
        if paths.is_read_only():
            return {**record, "status": "failed", "error": "worker process exited unexpectedly"}
        changed = db.transition("run", record["run_id"], (record["status"],),
                                {"status": "failed", "error": "worker process exited unexpectedly"})
        return changed or db.require("run", record["run_id"])
    return record


def _spawn(run_id: str) -> None:
    run_dir = paths.runs_dir() / run_id
    for flag_name in ("pause.flag", "cancel.flag"):
        try:
            (run_dir / flag_name).unlink(missing_ok=True)
        except OSError:
            pass
    popen_kw: dict = {
        "stdin": subprocess.DEVNULL,
        "cwd": run_dir,
        "env": paths.worker_env(),
    }
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kw["start_new_session"] = True
    with (run_dir / "worker.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "worker.py"), str(run_dir)],
            stdout=log, stderr=subprocess.STDOUT, **popen_kw)
    now = time.time()
    (run_dir / "worker.pid").write_text(str(proc.pid), encoding="utf-8")
    (run_dir / "worker.json").write_text(
        json.dumps({"pid": proc.pid, "run_id": run_id, "spawned_at": now}), encoding="utf-8"
    )
    _workers.append(proc)


def run_start(args: dict) -> dict:
    paths.require_writable()
    mode = args.get("mode", "dry_run")
    recipe = _recipe_from({"recipe_id": args["recipe_id"]})
    check = _check(recipe, mode == "live")
    if not check["ready"]:
        errors = [i["message"] for i in check["issues"] if i["level"] == "error"]
        raise ToolError("preflight.failed", "; ".join(errors)[:900])
    out = check["output_dir"]
    existing_runs = db.list_all("run")
    if mode == "live" and any(
        r.get("output_dir") == out and (
            (r["mode"] == "live" and r["status"] in ACTIVE) or _pid(r["run_id"]) is not None
        )
        for r in existing_runs
    ):
        raise ToolError("run.output_busy", "Another live run is writing to this output_slug.")
    run_id = f"run_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_dir = paths.runs_dir() / run_id
    run_dir.mkdir(parents=True)
    config = {
        "run_id": run_id, "mode": mode, "recipe": recipe, "output_dir": out,
        "dataset_path": check["_dataset"]["path"], "dataset_format": check["_dataset"]["format"],
        "telemetry_path": str(run_dir / "telemetry.jsonl"), "total_steps": check["_steps"],
        "python": paths.shared_python(), "env": paths.env_vars(), "vram_total_gb": check["vram"]["total_gb"],
        "allowed_roots": [str(p) for p in paths.allowed_roots()],
        "portable_drives": sorted(paths.portable_drives()),
        "resume": False,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    script = run_dir / "train_script.py"
    script.write_text(scripts.build(recipe["modality"], recipe["method"]), encoding="utf-8")
    db.save("run", run_id, {
        "run_id": run_id, "recipe_id": recipe["recipe_id"], "dataset_id": recipe.get("dataset_id", ""),
        "name": recipe["name"], "modality": recipe["modality"], "method": recipe["method"],
        "base_model": recipe["base_model"], "mode": mode, "status": "queued",
        "script_path": str(script), "output_dir": out,
        "total_steps": check["_steps"], "created_at": time.time(), "spawned_at": time.time(),
    })
    try:
        _spawn(run_id)
    except OSError as exc:
        db.transition("run", run_id, ("queued",), {"status": "failed", "error": str(exc)[:500]})
    return _run_view(db.require("run", run_id), history=0)


def run_list(args: dict) -> dict:
    records = db.list_all("run")
    records.sort(key=lambda r: -r.get("created_at", 0))
    if args.get("status"):
        records = [r for r in records if r["status"] == args["status"]]
    limit = args.get("limit", 20)
    return {"runs": [_run_view(_reconcile(r)) for r in records[:limit]], "total": len(records)}


def _win_kill_tree(pid: int) -> None:
    """Force-kill a Windows process and all of its child processes (fallback to TerminateProcess)."""
    if pid <= 0:
        return
    try:
        done = subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(int(pid))],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        if done.returncode == 0:
            return
    except Exception:
        pass
    _win_terminate_pid(pid)


def _signal(pid: int, *signals: int) -> None:
    if os.name == "nt":
        if 9 in signals or getattr(signal, "SIGTERM", 15) in signals:
            _win_kill_tree(pid)
        return
    for sig in signals:
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass


def _posix_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if Path(f"/proc/{pid}/stat").is_file():
            state = Path(f"/proc/{pid}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()[0]
            if state in ("Z", "X"):
                return False
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, IndexError, OSError):
        return False
    except PermissionError:
        return True


def _cancel_worker(run_id: str, run_dir: Path, pid: int | None, *, grace_seconds: float = 1.5) -> None:
    try:
        (run_dir / "cancel.flag").write_text("1", encoding="utf-8")
        (run_dir / "pause.flag").unlink(missing_ok=True)
    except OSError:
        pass
    try:
        trainer_pid = int((run_dir / "trainer.pid").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        trainer_pid = 0
    if os.name == "nt":
        deadline = time.monotonic() + min(0.35, max(0.05, grace_seconds))
        while time.monotonic() < deadline and _pid(run_id) is not None:
            time.sleep(0.03)
        if trainer_pid:
            _win_kill_tree(trainer_pid)
        if pid:
            _win_kill_tree(pid)
    else:
        sigs = [signal.SIGTERM]
        if hasattr(signal, "SIGCONT"):
            sigs.append(signal.SIGCONT)
        if pid:
            _signal(pid, *sigs)
        if trainer_pid and trainer_pid != pid:
            _signal(trainer_pid, *sigs)
        deadline = time.monotonic() + max(0.05, grace_seconds)
        while time.monotonic() < deadline:
            worker_alive = _pid(run_id) is not None
            trainer_alive = bool(trainer_pid and trainer_pid != pid and _posix_pid_alive(trainer_pid))
            if not worker_alive and not trainer_alive:
                break
            time.sleep(0.03)
        # Escalate to SIGKILL on process group + trainer child if still alive after grace timeout.
        if pid and _pid(run_id) is not None:
            _signal(pid, signal.SIGKILL)
        if trainer_pid and trainer_pid != pid and _posix_pid_alive(trainer_pid):
            _signal(trainer_pid, signal.SIGKILL)
    reap_deadline = time.monotonic() + 0.5
    while time.monotonic() < reap_deadline and _pid(run_id) is not None:
        time.sleep(0.03)
    _workers[:] = [proc for proc in _workers if proc.poll() is None]


def _has_resumable_loop_checkpoint(out_dir: Path) -> bool:
    if not out_dir.is_dir():
        return False
    for entry in out_dir.iterdir():
        if entry.is_dir() and not entry.is_symlink() and re.fullmatch(r"checkpoint-\d+", entry.name):
            state_file = entry / "rocko_loop_state.pt"
            if state_file.is_file() and not state_file.is_symlink():
                return True
    return False


def _revalidate_before_resume(run_dir: Path, *, require_checkpoint: bool = False) -> dict:
    config_path = run_dir / "config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ToolError("run.corrupt_config", f"Unable to read run config.json: {exc}") from exc
    recipe = _complete(config.get("recipe") or {})
    out_path = paths.safe_path(config["output_dir"])
    report = datasets.validate(config["dataset_path"], config["dataset_format"])
    if not report["valid_count"] or report["invalid_count"]:
        raise ToolError(
            "dataset.invalid",
            f"Dataset failed re-validation before resume ({report['invalid_count']} invalid, "
            f"{report['valid_count']} valid).",
        )
    if require_checkpoint and config.get("mode") == "live":
        method = recipe.get("method", "")
        if method == "coqui_tts_finetune":
            raise ToolError(
                "run.resume_unsupported",
                "Restarting a stopped coqui_tts_finetune run from checkpoint is not supported; start a new run.",
            )
        if method in RUN_LOOP_METHODS and not _has_resumable_loop_checkpoint(out_path):
            raise ToolError(
                "run.resume_unsupported",
                f"Cannot resume stopped {method} run: no saved checkpoint with rocko_loop_state.pt found in {out_path}.",
            )
    return config


def run_control(args: dict) -> dict:
    run_id, action = args["run_id"], args["action"]
    record = _reconcile(db.require("run", run_id))
    run_dir = paths.runs_dir() / record["run_id"]
    if action == "read_logs":
        tail = args.get("tail", 100)
        logs: deque = deque(maxlen=tail)
        try:
            with (run_dir / "worker.log").open(encoding="utf-8", errors="replace") as handle:
                logs.extend(line.rstrip("\n")[:400] for line in handle)
        except OSError:
            pass
        seen = set(logs)
        try:
            with (run_dir / "telemetry.jsonl").open(encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and row.get("type") == "log" and row.get("message"):
                        msg = str(row["message"]).rstrip("\n")[:400]
                        if msg and msg not in seen:
                            logs.append(msg)
                            seen.add(msg)
        except OSError:
            pass
        return {"run_id": run_id, "status": record["status"], "revision": record["revision"],
                "logs": list(logs), "telemetry": [_point(p) for p in _telemetry(run_dir, 100)]}

    paths.require_writable()
    db.check_revision(record, args.get("expected_revision"))
    status = record["status"]
    allowed = {"pause": ("running",), "resume": ("paused",), "cancel": ACTIVE,
               "delete": ("completed", "failed", "cancelled")}[action]
    if status not in allowed:
        raise ToolError("run.bad_state", f"Cannot {action} a run that is {status}.")
    if action == "delete":
        if args.get("delete_files") and paths._norm_cmp(run_dir.parent) == paths._norm_cmp(paths.runs_dir()) and run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)
        db.delete("run", run_id)
        return {"run_id": run_id, "status": status, "deleted": True}

    resumed_config = None
    pre_pid = _pid(run_id) if action == "resume" else None
    if action == "resume":
        resumed_config = _revalidate_before_resume(run_dir, require_checkpoint=(pre_pid is None))

    target = {"pause": "paused", "resume": "running", "cancel": "cancelled"}[action]
    changes = {"status": target, "spawned_at": time.time()}
    if action == "cancel":
        changes["finished_at"] = time.time()
    updated = db.transition("run", run_id, (status,), changes)
    if not updated:
        current = db.require("run", run_id)
        raise ToolError(db.CONFLICT, "Run changed while processing the request.", current["revision"])
    pid = _pid(run_id)
    if action == "pause":
        try:
            (run_dir / "pause.flag").write_text("1", encoding="utf-8")
        except OSError:
            pass
        if pid and hasattr(signal, "SIGSTOP"):
            _signal(pid, signal.SIGSTOP)
    elif action == "cancel":
        _cancel_worker(run_id, run_dir, pid)
    elif action == "resume":
        try:
            (run_dir / "pause.flag").unlink(missing_ok=True)
        except OSError:
            pass
        if pid:
            if hasattr(signal, "SIGCONT"):
                _signal(pid, signal.SIGCONT)
        else:  # worker is gone: restart from the newest checkpoint
            if pre_pid is not None:
                # Worker exited between pre-check and transition; enforce checkpoint requirement now.
                _revalidate_before_resume(run_dir, require_checkpoint=True)
            config_path = run_dir / "config.json"
            config = dict(resumed_config or {})
            config["resume"] = True
            config["allowed_roots"] = [str(p) for p in paths.allowed_roots()]
            config["portable_drives"] = sorted(paths.portable_drives())
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            updated = db.transition("run", run_id, ("running",), {"status": "queued"})
            if not updated:
                current = db.require("run", run_id)
                raise ToolError(db.CONFLICT, "Run changed while resuming.", current["revision"])
            _spawn(run_id)
    return {"run_id": run_id, "status": updated["status"], "revision": updated["revision"], "deleted": False}


def artifact_export(args: dict) -> dict:
    action = args["action"]
    if action == "list":
        items = export.list_artifacts()
        return {"action": action, "artifacts": items[:60], "total": len(items)}
    paths.require_writable()
    if action == "register_acestep":
        result = export.register_acestep(args)
    else:
        handler = {"merge_safetensors": export.merge, "export_gguf_lora": export.gguf,
                   "eval_smoke": export.eval_smoke}[action]
        result = handler(args, packages())
    return {"action": action, **result}


# ---------------------------------------------------------------- dispatch

TOOLS = {f.__name__: f for f in (
    runtime_status, catalog_presets, gguf_safety_check, vram_estimate, dataset_list, dataset_register, dataset_validate,
    dataset_split_audit, dataset_delete, recipe_list, recipe_save, preflight, run_start, run_list, run_control,
    run_compare, artifact_export)}


@functools.lru_cache(maxsize=1)
def _schemas() -> dict:
    manifest = json.loads((Path(__file__).resolve().parents[1] / "rocko-app.json").read_text(encoding="utf-8"))
    return {t["name"]: t["input_schema"] for t in manifest["tools"]}


def check_schema(value: object, schema: dict, where: str = "arguments") -> None:
    kind = schema["type"]
    types = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float)}
    if not isinstance(value, types[kind]) or (isinstance(value, bool) and kind != "boolean"):
        raise ToolError("args.invalid", f"{where} must be of type {kind}.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ToolError("args.invalid", f"{where} must be finite.")
    if "enum" in schema and value not in schema["enum"]:
        raise ToolError("args.invalid", f"{where} must be one of {schema['enum']}.")
    if "maxLength" in schema and len(value) > schema["maxLength"]:
        raise ToolError("args.invalid", f"{where} is too long.")
    if "maxItems" in schema and len(value) > schema["maxItems"]:
        raise ToolError("args.invalid", f"{where} has too many items.")
    if ("minimum" in schema and value < schema["minimum"]) or ("maximum" in schema and value > schema["maximum"]):
        raise ToolError("args.invalid", f"{where} is out of range.")
    if kind == "object":
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ToolError("args.invalid", f"{where}.{key} is required.")
        for key, item in value.items():
            if key not in props:
                raise ToolError("args.invalid", f"Unknown field {where}.{key}.")
            check_schema(item, props[key], f"{where}.{key}")
    elif kind == "array":
        for index, item in enumerate(value):
            check_schema(item, schema["items"], f"{where}[{index}]")


def _shrink(result: dict) -> dict:
    """Halve the largest list until the reply fits the output limit."""
    def lists(node):
        if isinstance(node, list):
            if len(node) > 1:
                yield node
            for item in node:
                yield from lists(item)
        elif isinstance(node, dict):
            for item in node.values():
                yield from lists(item)

    while len(json.dumps(result).encode()) > MAX_OUTPUT:
        found = list(lists(result))
        if not found:
            return {"ok": False, "error": {"code": "output.too_large", "message": "Result exceeds 40 KiB."}}
        biggest = max(found, key=lambda x: len(json.dumps(x)))
        keep = len(biggest) // 2
        if biggest and isinstance(biggest[0], str):
            del biggest[:-keep]  # keep the newest log lines
        else:
            del biggest[keep:]
    return result


def invoke(tool: str, arguments: dict, context: dict | None = None) -> dict:
    try:
        with paths.use_context(context):
            if tool not in TOOLS:
                raise ToolError("tool.unknown", f"Unknown tool: {tool}")
            check_schema(arguments, _schemas()[tool])
            return _shrink({"ok": True, **TOOLS[tool](arguments)})
    except ToolError as exc:
        error = {"code": exc.code, "message": exc.message[:1000]}
        if exc.current_revision is not None:
            error["current_revision"] = exc.current_revision
        return {"ok": False, "error": error}
    except Exception as exc:  # tool boundary: always return the error envelope
        return {"ok": False, "error": {"code": "internal", "message": f"{type(exc).__name__}: {exc}"[:1000]}}
