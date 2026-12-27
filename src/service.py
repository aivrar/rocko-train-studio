"""The 14 tools, validated against the manifest's input schemas."""
from __future__ import annotations

import functools
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections import deque
from pathlib import Path

from . import catalog, datasets, db, export, gguf_safety, paths, scripts, vram
from .paths import ToolError

PACKAGES = {  # reported key -> distribution name
    "torch": "torch", "transformers": "transformers", "peft": "peft", "bitsandbytes": "bitsandbytes",
    "accelerate": "accelerate", "diffusers": "diffusers", "lycoris": "lycoris-lora",
    "lion_pytorch": "lion-pytorch", "coqui_tts_trainer": "coqui-tts-trainer", "coqui_tts": "coqui-tts",
    "whisper": "openai-whisper", "tensorboard": "tensorboard", "trl": "trl", "datasets": "datasets",
    "gguf": "gguf", "safetensors": "safetensors", "librosa": "librosa", "pillow": "pillow",
    "chatterbox": "chatterbox-tts", "acestep": "ace-step",
}
OPTIONAL = ("trl", "gguf", "chatterbox", "acestep", "coqui_tts", "lion_pytorch", "lycoris")
ACTIVE = ("queued", "preparing", "running", "paused")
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
    return folder.parent == paths.datasets_root() and not folder.is_symlink()


def dataset_register(args: dict) -> dict:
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
        paths.safe_path(str(folder))
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / ("data.txt" if fmt == "plain_text" else "data.jsonl")
        if fmt in ("acestep_folder", "image_caption_folder", "ljspeech"):
            raise ToolError("dataset.bad_format", f"sample_rows cannot create {fmt}; register a folder.")
        target.write_text("".join(r.replace("\n", " ").replace("\r", " ") + "\n" for r in rows), encoding="utf-8")
        location, app_created = folder, True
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


def dataset_delete(args: dict) -> dict:
    record = db.require("dataset", args["dataset_id"])
    db.check_revision(record, args.get("expected_revision"))
    removed = False
    if args.get("delete_files") and record.get("app_created"):
        folder = Path(record["path"])
        if _is_owned(folder) and folder.name == record["dataset_id"] and folder.is_dir():
            shutil.rmtree(folder)
            removed = True
    db.delete("dataset", record["dataset_id"])
    return {"dataset_id": record["dataset_id"], "deleted": True, "files_deleted": removed}


# ---------------------------------------------------------------- recipes

RECIPE_KEYS = (
    "name", "modality", "method", "base_model", "dataset_id", "output_slug", "lora_rank", "lora_alpha",
    "lora_dropout", "target_modules", "learning_rate", "lr_scheduler", "epochs", "max_steps", "batch_size",
    "grad_accum", "max_seq_len", "precision", "optimizer", "grad_checkpointing", "save_steps", "eval_steps",
    "trigger_word", "model_params_b", "gpu_vram_gb", "method_options",
)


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
    preset = recipe.get("method_options", {}).get("distillation_preset")
    if preset is not None and (modality != "diffusion" or preset != "anyflow_fast_steps"):
        raise ToolError("recipe.invalid", "distillation_preset must be anyflow_fast_steps on a diffusion recipe.")
    base = paths.check_text(recipe["base_model"])
    if not base or base.startswith(("-", ".")) or ".." in base.split("/"):
        raise ToolError("recipe.invalid", "base_model is not a valid model id or path.")
    if base.startswith(("/", "\\")) or base[1:2] == ":":
        base = str(paths.safe_path(base))
    recipe["base_model"] = base
    return recipe


def recipe_list(args: dict) -> dict:
    items = db.list_all("recipe")
    return {"recipes": [_recipe_view(r) for r in items[:30]], "total": len(items)}


def _recipe_view(record: dict) -> dict:
    return {k: record[k] for k in ("recipe_id", "revision") + RECIPE_KEYS if k in record}


def recipe_save(args: dict) -> dict:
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
        return _recipe_view(db.require("recipe", args["recipe_id"]))
    return _complete(args)


def _check(recipe: dict, live: bool) -> dict:
    issues: list[dict] = []

    def add(level: str, code: str, message: str) -> None:
        issues.append({"level": level, "code": code, "message": message[:400]})

    info = catalog.method_info(recipe["modality"], recipe["method"])
    out = _output_dir(recipe)
    dataset, report = None, None
    try:
        paths.safe_path(str(out))
    except ToolError as exc:
        add("error", exc.code, exc.message)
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
    free = shutil.disk_usage(probe).free
    if free < 2 * 1024 ** 3:
        add("error" if live else "warning", "disk.low", "Less than 2 GiB free for outputs.")

    found = packages()
    needed = list(info["packages"])
    needed += {"adamw_8bit": ["bitsandbytes"], "lion": ["lion_pytorch"]}.get(recipe["optimizer"], [])
    missing = sorted({p for p in needed if not found.get(p)})
    if missing:
        add("error" if live else "warning", "packages.missing", "Not installed: " + ", ".join(missing))

    estimate = vram_estimate({
        **{k: recipe[k] for k in ("modality", "method", "model_params_b", "batch_size", "grad_accum",
                                  "lora_rank", "precision", "grad_checkpointing", "optimizer")},
        "seq_len": recipe["max_seq_len"], "gpu_vram_gb": recipe.get("gpu_vram_gb")})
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


def _telemetry(run_dir: Path, limit: int = 2000) -> list[dict]:
    points: deque = deque(maxlen=limit)
    try:
        with (run_dir / "telemetry.jsonl").open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("type") == "metric":
                    points.append(row)
    except OSError:
        pass
    return list(points)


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


def _pid(run_id: str) -> int | None:
    """PID of the live worker for this run, or None (guards against PID reuse)."""
    for proc in _workers:
        proc.poll()
    try:
        pid = int((paths.runs_dir() / run_id / "worker.pid").read_text())
    except (OSError, ValueError):
        return None
    try:
        if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] in ("Z", "X"):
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
        changed = db.transition("run", record["run_id"], (record["status"],),
                                {"status": "failed", "error": "worker process exited unexpectedly"})
        return changed or db.require("run", record["run_id"])
    return record


def _spawn(run_id: str) -> None:
    run_dir = paths.runs_dir() / run_id
    with (run_dir / "worker.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve().parent / "worker.py"), str(run_dir)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=run_dir,
            env=paths.worker_env(), start_new_session=True)
    (run_dir / "worker.pid").write_text(str(proc.pid))
    _workers.append(proc)


def run_start(args: dict) -> dict:
    mode = args.get("mode", "dry_run")
    recipe = _recipe_from({"recipe_id": args["recipe_id"]})
    check = _check(recipe, mode == "live")
    if not check["ready"]:
        errors = [i["message"] for i in check["issues"] if i["level"] == "error"]
        raise ToolError("preflight.failed", "; ".join(errors)[:900])
    out = check["output_dir"]
    if mode == "live" and any(r["mode"] == "live" and r["status"] in ACTIVE and r["output_dir"] == out
                              for r in db.list_all("run")):
        raise ToolError("run.output_busy", "Another live run is writing to this output_slug.")
    run_id = f"run_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}"
    run_dir = paths.runs_dir() / run_id
    run_dir.mkdir(parents=True)
    config = {
        "run_id": run_id, "mode": mode, "recipe": recipe, "output_dir": out,
        "dataset_path": check["_dataset"]["path"], "dataset_format": check["_dataset"]["format"],
        "telemetry_path": str(run_dir / "telemetry.jsonl"), "total_steps": check["_steps"],
        "python": paths.shared_python(), "env": paths.env_vars(), "vram_total_gb": check["vram"]["total_gb"],
        "resume": False,
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    script = run_dir / "train_script.py"
    script.write_text(scripts.build(recipe["modality"], recipe["method"]), encoding="utf-8")
    db.save("run", run_id, {
        "run_id": run_id, "recipe_id": recipe["recipe_id"], "name": recipe["name"],
        "modality": recipe["modality"], "method": recipe["method"], "base_model": recipe["base_model"],
        "mode": mode, "status": "queued", "script_path": str(script), "output_dir": out,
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


def _signal(pid: int, *signals: int) -> None:
    for sig in signals:
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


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
    db.check_revision(record, args.get("expected_revision"))
    status = record["status"]
    allowed = {"pause": ("running",), "resume": ("paused",), "cancel": ACTIVE,
               "delete": ("completed", "failed", "cancelled")}[action]
    if status not in allowed:
        raise ToolError("run.bad_state", f"Cannot {action} a run that is {status}.")
    if action == "delete":
        if args.get("delete_files") and run_dir.parent == paths.runs_dir() and run_dir.is_dir():
            shutil.rmtree(run_dir, ignore_errors=True)
        db.delete("run", run_id)
        return {"run_id": run_id, "status": status, "deleted": True}
    target = {"pause": "paused", "resume": "running", "cancel": "cancelled"}[action]
    changes = {"status": target, "spawned_at": time.time()}
    if action == "cancel":
        changes["finished_at"] = time.time()
    updated = db.transition("run", run_id, (status,), changes)
    if not updated:
        current = db.require("run", run_id)
        raise ToolError(db.CONFLICT, "Run changed while processing the request.", current["revision"])
    pid = _pid(run_id)
    if action == "pause" and pid:
        _signal(pid, signal.SIGSTOP)
    elif action == "cancel" and pid:
        _signal(pid, signal.SIGTERM, signal.SIGCONT)
    elif action == "resume":
        if pid:
            _signal(pid, signal.SIGCONT)
        else:  # worker is gone: restart from the newest checkpoint
            config_path = run_dir / "config.json"
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["resume"] = True
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
            updated = db.transition("run", run_id, ("running",), {"status": "queued"})
            _spawn(run_id)
    return {"run_id": run_id, "status": updated["status"], "revision": updated["revision"], "deleted": False}


def artifact_export(args: dict) -> dict:
    action = args["action"]
    if action == "list":
        items = export.list_artifacts()
        return {"action": action, "artifacts": items[:60], "total": len(items)}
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
    dataset_delete, recipe_list, recipe_save, preflight, run_start, run_list, run_control, artifact_export)}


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


def invoke(tool: str, arguments: dict) -> dict:
    try:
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
