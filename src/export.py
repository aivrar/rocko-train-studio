"""Adapter listing and export: merge, GGUF, ACE-Step registration, smoke eval."""
from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path

from . import db, paths
from .paths import ToolError

WEIGHTS = ("adapter_model.safetensors", "adapter_model.bin", "pytorch_lora_weights.safetensors",
           "lokr_weights.safetensors")
MERGEABLE = ("llm", "vlm", "asr_whisper", "embedding_cls", "tts_voice")

MERGE_SCRIPT = '''"""Merge a PEFT adapter into its base model (merge_and_unload)."""
import json, sys
from pathlib import Path
import transformers as tf
from peft import PeftModel

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cls = {"vlm": "AutoModelForImageTextToText", "asr_whisper": "WhisperForConditionalGeneration"}.get(
    cfg["modality"], "AutoModelForCausalLM")
extra = {}
if cfg["modality"] == "embedding_cls":
    meta = json.loads((Path(cfg["adapter"]) / "adapter_config.json").read_text(encoding="utf-8"))
    cls = "AutoModelForSequenceClassification" if meta.get("task_type") == "SEQ_CLS" else "AutoModel"
    weights = Path(cfg["adapter"]) / "rocko_training.json"
    if cls.endswith("Classification") and weights.is_file():
        method = json.loads(weights.read_text(encoding="utf-8")).get("method")
        if method == "reranker_lora":
            extra = {"num_labels": 1, "ignore_mismatched_sizes": True}
        else:
            raise SystemExit("merging classifier adapters needs the label count; attach the adapter instead")
model = getattr(tf, cls).from_pretrained(cfg["base_model"], torch_dtype="auto", trust_remote_code=False, **extra)
merged = PeftModel.from_pretrained(model, cfg["adapter"]).merge_and_unload()
merged.save_pretrained(cfg["output"], safe_serialization=True)
for loader in ("AutoProcessor", "AutoTokenizer"):
    try:
        getattr(tf, loader).from_pretrained(cfg["base_model"], trust_remote_code=False).save_pretrained(cfg["output"])
        break
    except (OSError, ValueError):
        pass
print("merge complete", flush=True)
'''

EVAL_SCRIPT = '''"""Generate with the base model and with the adapter for one prompt."""
import json, sys
from pathlib import Path
import torch
import transformers as tf
from peft import PeftModel

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
tok = tf.AutoTokenizer.from_pretrained(cfg["base_model"], trust_remote_code=False)
model = tf.AutoModelForCausalLM.from_pretrained(cfg["base_model"], torch_dtype="auto", trust_remote_code=False)
model.to("cuda" if torch.cuda.is_available() else "cpu")

def answer(m):
    ids = tok(cfg["prompt"], return_tensors="pt").to(m.device)
    out = m.generate(**ids, max_new_tokens=64, do_sample=False)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)[:2000]

base = answer(model)
tuned = answer(PeftModel.from_pretrained(model, cfg["adapter"]))
Path(cfg["result"]).write_text(json.dumps({"base_output": base, "adapter_output": tuned}), encoding="utf-8")
'''


def _meta(folder: Path) -> dict:
    out = {}
    for name in ("adapter_config.json", "rocko_training.json"):
        try:
            data = json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            out.update(data)
    return out


def _size(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.glob("*") if f.is_file() and not f.is_symlink())


def list_artifacts() -> list[dict]:
    found = []
    spots = [(p, p.parent.name) for p in sorted(paths.lora_root().glob("*/*")) if p.parent.name != "exports"]
    spots += [(p, "audio_music") for p in sorted(paths.acestep_lora_root().glob("*"))]
    spots += [(p, "export") for p in sorted(paths.exports_root().glob("*"))]
    for folder, modality in spots:
        if not folder.is_dir() or folder.is_symlink():
            continue
        files = [f for f in folder.glob("*") if f.suffix in (".safetensors", ".gguf", ".bin", ".pth")]
        checkpoints = len(list(folder.glob("checkpoint-*")))
        if not files and not checkpoints and modality != "export":
            continue
        meta = _meta(folder)
        kind = "export" if modality == "export" else "adapter" if files else "checkpoints"
        found.append({
            "name": folder.name, "modality": str(meta.get("modality") or modality), "path": str(folder),
            "kind": kind, "size_bytes": _size(folder), "checkpoints": checkpoints,
            "base_model": str(meta.get("base_model") or meta.get("base_model_name_or_path") or ""),
            "run_id": str(meta.get("run_id") or ""),
            "registered_acestep": paths._within(str(folder), str(paths.acestep_lora_root())),
        })
    return found


def _source(args: dict) -> tuple[Path, str, str]:
    """Return (adapter dir, modality, base model) from run_id or adapter_path."""
    run = db.require("run", args["run_id"]) if args.get("run_id") else None
    raw = args.get("adapter_path") or (run or {}).get("output_dir")
    if not raw:
        raise ToolError("export.no_source", "Give run_id or adapter_path.")
    folder = paths.safe_path(raw, must_exist=True)
    if not folder.is_dir() or not any((folder / w).is_file() for w in WEIGHTS):
        raise ToolError("export.no_adapter", f"No adapter weights found in {folder}")
    meta = _meta(folder)
    modality = (run or {}).get("modality") or meta.get("modality")
    if not modality:
        modality = "audio_music" if paths._within(str(folder), str(paths.acestep_lora_root())) else folder.parent.name
    base = args.get("base_model") or (run or {}).get("base_model") or meta.get("base_model") \
        or meta.get("base_model_name_or_path") or ""
    return folder, str(modality), str(base)


def _base(base: str) -> str:
    base = paths.check_text(base)
    if not base or base.startswith("-") or ".." in base.replace("\\", "/").split("/"):
        raise ToolError("export.no_base", "base_model is required.")
    if base.startswith(("/", "\\", ".", "~")) or base[1:2] == ":" or "\\" in base or base.count("/") > 1:
        return str(paths.safe_path(base, must_exist=True))
    return base


def _export_dir(args: dict, default: str) -> Path:
    target = paths.exports_root() / paths.slugify(args.get("output_slug") or default)
    paths.safe_path(str(target))
    target.mkdir(parents=True, exist_ok=True)
    return target


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            handle = kernel32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and int(code.value) == 259
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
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


def _spawn(command: list, log: Path) -> None:
    _CHILDREN[:] = [p for p in _CHILDREN if p.poll() is None]
    pid_file = log.parent / "export.pid"
    try:
        existing = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        existing = 0
    if existing and _pid_alive(existing):
        raise ToolError("export.busy", f"An export job (PID {existing}) is already running in {log.parent}.")
    popen_kw: dict = {
        " stdin": subprocess.DEVNULL,
        "env": paths.worker_env(),
        "cwd": log.parent,
    }
    popen_kw = {"stdin": subprocess.DEVNULL, "env": paths.worker_env(), "cwd": log.parent}
    if os.name == "nt":
        popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kw["start_new_session"] = True
    with log.open("ab") as handle:
        proc = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, **popen_kw)
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    _CHILDREN.append(proc)


_CHILDREN: list = []


def _quote(parts: list) -> str:
    import shlex
    return " ".join(shlex.quote(str(p)) for p in parts)


def merge(args: dict, packages: dict) -> dict:
    folder, modality, base = _source(args)
    if modality not in MERGEABLE:
        raise ToolError("export.unsupported", f"merge_safetensors does not support {modality} adapters.")
    base = _base(base)
    out = _export_dir(args, f"{folder.name}-merged")
    script, config = out / "merge_script.py", out / "merge_config.json"
    script.write_text(MERGE_SCRIPT, encoding="utf-8")
    config.write_text(json.dumps({"adapter": str(folder), "base_model": base, "modality": modality,
                                  "output": str(out)}), encoding="utf-8")
    command = [paths.shared_python(), str(script), str(config)]
    ready = all(packages.get(p) for p in ("torch", "transformers", "peft"))
    if ready and not args.get("dry_run"):
        _spawn(command, out / "merge.log")
        message = f"Merge job started; follow {out / 'merge.log'}."
    else:
        message = "Script generated, not run." + ("" if ready else " torch/transformers/peft are not all installed.")
    return {"output_path": str(out), "script_path": str(script), "command": _quote(command), "message": message}


def _converter() -> str | None:
    env_dir = os.environ.get("ROCKO_LLAMA_CPP_DIR", "").strip()
    if env_dir:
        safe_dir = paths.safe_path(env_dir, must_exist=True)
        script = safe_dir / "convert_lora_to_gguf.py"
        if script.is_file() and not script.is_symlink():
            return str(paths.safe_path(str(script), must_exist=True))
    for folder in (paths.root() / "components" / "llama.cpp", paths.root() / "components" / "runtime" / "llama.cpp"):
        script = folder / "convert_lora_to_gguf.py"
        if script.is_file() and not script.is_symlink():
            try:
                return str(paths.safe_path(str(script), must_exist=True))
            except ToolError:
                continue
    which_hit = shutil.which("convert_lora_to_gguf.py")
    if which_hit and not paths.is_c_drive_raw(which_hit):
        try:
            return str(paths.safe_path(which_hit, must_exist=True))
        except ToolError:
            real = os.path.realpath(which_hit)
            if os.name != "nt" and not paths.is_c_drive_raw(real) and (
                paths._within(real, "/usr/bin") or paths._within(real, "/usr/local/bin")
            ):
                return real
    return None


def gguf(args: dict, packages: dict) -> dict:
    folder, modality, base = _source(args)
    if modality not in ("llm", "vlm"):
        raise ToolError("export.unsupported", "GGUF LoRA export applies to LLM/VLM PEFT adapters only.")
    if not (folder / "adapter_config.json").is_file():
        raise ToolError("export.no_adapter", "adapter_config.json is required (PEFT adapter).")
    base = _base(base)
    out = _export_dir(args, f"{folder.name}-gguf")
    target = out / f"{paths.slugify(folder.name)}-lora.gguf"
    converter = _converter()
    command = [paths.shared_python(), converter or "convert_lora_to_gguf.py", str(folder), "--outfile", str(target),
               "--outtype", "f16"]
    command += ["--base" if os.path.isdir(base) else "--base-model-id", base]
    script = out / "export_gguf.sh"
    env = "".join(f"export {k}={_quote([v])}\n" for k, v in paths.env_vars().items())
    script.write_text("#!/bin/sh\nset -eu\n" + env + _quote(command) + "\n", encoding="utf-8")
    snippet = (f"llama-server -m <base-model.gguf> --lora {_quote([target])}\n"
               "# change the scale at runtime:\n"
               "curl -X POST http://127.0.0.1:8080/lora-adapters -H 'Content-Type: application/json' "
               "-d '[{\"id\":0,\"scale\":1.0}]'")
    if converter and packages.get("torch") and not args.get("dry_run"):
        _spawn(command, out / "gguf.log")
        message = f"Conversion started; follow {out / 'gguf.log'}."
    else:
        message = "Script generated, not run. " + (
            "" if converter else "convert_lora_to_gguf.py (llama.cpp) was not found; set ROCKO_LLAMA_CPP_DIR or run "
            "the script from a llama.cpp checkout.")
    return {"output_path": str(target), "script_path": str(script), "command": _quote(command),
            "snippet": snippet, "message": message.strip()}


def register_acestep(args: dict) -> dict:
    folder, modality, _ = _source(args)
    if modality != "audio_music":
        raise ToolError("export.unsupported", "Only ACE-Step (audio_music) adapters can be registered.")
    target = paths.acestep_lora_root() / paths.slugify(args.get("output_slug") or folder.name)
    paths.safe_path(str(target))
    if os.path.realpath(target) != os.path.realpath(folder):
        if target.exists():
            raise ToolError("export.exists", f"{target} already exists; choose another output_slug.")
        files = [f for f in folder.iterdir() if f.is_file() and not f.is_symlink()]
        target.mkdir(parents=True)
        for file in files:
            shutil.copy2(file, target / file.name)
    return {"output_path": str(target), "message": "Registered for ace_step_lora_attach."}


def _inspect(file: Path) -> tuple[int, int]:
    """Read a safetensors header; return (tensor count, parameter count)."""
    with file.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if not 0 < length <= 50_000_000:
            raise ValueError("bad header length")
        header = json.loads(handle.read(length))
    tensors = [v for k, v in header.items() if k != "__metadata__"]
    end = max((t["data_offsets"][1] for t in tensors), default=0)
    if file.stat().st_size < 8 + length + end:
        raise ValueError("file is truncated")
    return len(tensors), sum(math.prod(t["shape"]) for t in tensors)


def eval_smoke(args: dict, packages: dict) -> dict:
    """Static integrity checks, plus a base-vs-adapter generation job when possible."""
    folder, modality, base = _source(args)
    checks = []
    weights = next(folder / w for w in WEIGHTS if (folder / w).is_file())
    checks.append({"name": "weights_present", "ok": weights.stat().st_size > 0, "detail": weights.name})
    if weights.suffix == ".safetensors":
        try:
            tensors, count = _inspect(weights)
            checks.append({"name": "safetensors_header", "ok": tensors > 0,
                           "detail": f"{tensors} tensors, {count} parameters"})
        except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
            checks.append({"name": "safetensors_header", "ok": False, "detail": str(exc)[:200]})
    passed = all(c["ok"] for c in checks)
    result = {"passed": passed, "status": "static_only", "checks": checks}
    out = _export_dir(args, f"{folder.name}-eval")
    stored = out / "eval_result.json"
    ready = all(packages.get(p) for p in ("torch", "transformers", "peft"))
    if stored.is_file():
        result.update(json.loads(stored.read_text(encoding="utf-8")), status="completed")
        message = "Stored base-vs-adapter outputs returned."
    elif passed and modality == "llm" and base and ready and not args.get("dry_run"):
        script, config = out / "eval_script.py", out / "eval_config.json"
        script.write_text(EVAL_SCRIPT, encoding="utf-8")
        config.write_text(json.dumps({"base_model": _base(base), "adapter": str(folder), "result": str(stored),
                                      "prompt": args.get("prompt") or "Introduce yourself in one sentence."}),
                          encoding="utf-8")
        _spawn([paths.shared_python(), str(script), str(config)], out / "eval.log")
        result["status"] = "running"
        message = "Generation job started; call eval_smoke again for outputs."
    else:
        message = "Static adapter checks only; no model was loaded."
    return {"output_path": str(out), "eval_result": result, "message": message}
