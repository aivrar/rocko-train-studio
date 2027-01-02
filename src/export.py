"""Adapter listing and export: merge, GGUF, ACE-Step registration, smoke eval."""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import hashlib
import json
import math
import os
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

from . import db, paths
from .paths import ToolError

_EXPORT_THREAD_LOCKS: dict[str, threading.Lock] = {}
_EXPORT_LOCKS_GUARD = threading.Lock()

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
import os as _os
_fadvise = getattr(_os, "posix_fadvise", None)
_dontneed = getattr(_os, "POSIX_FADV_DONTNEED", None)
if _fadvise is not None and _dontneed is not None:
    for _p in Path(cfg["output"]).glob("*"):
        if _p.is_file() and not _p.is_symlink():
            try:
                with _p.open("rb") as _fh:
                    if _os.fstat(_fh.fileno()).st_size >= (4 << 20):
                        _fadvise(_fh.fileno(), 0, 0, _dontneed)
            except (OSError, ValueError):
                pass
for loader in ("AutoProcessor", "AutoTokenizer"):
    try:
        getattr(tf, loader).from_pretrained(cfg["base_model"], trust_remote_code=False).save_pretrained(cfg["output"])
        break
    except (OSError, ValueError):
        pass
print("merge complete", flush=True)
'''

EVAL_SCRIPT = '''"""Generate with the base model and with the adapter for one prompt."""
import json, os, sys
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
res_path = Path(cfg["result"])
payload = {"base_output": base, "adapter_output": tuned, "cache_key": cfg.get("cache_key", "")}
tmp_path = res_path.with_name(f".{res_path.name}.{os.getpid()}.tmp")
tmp_path.write_text(json.dumps(payload), encoding="utf-8")
os.replace(tmp_path, res_path)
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


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


@contextmanager
def _export_lock(lock_dir: Path):
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".export.lock"
    key = paths._norm_cmp(lock_path)
    with _EXPORT_LOCKS_GUARD:
        tlock = _EXPORT_THREAD_LOCKS.setdefault(key, threading.Lock())
    with tlock:
        if fcntl is not None:
            with lock_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return
        if msvcrt is not None:
            with lock_path.open("a+b") as fh:
                fh.seek(0)
                if fh.tell() == 0:
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                try:
                    yield
                finally:
                    fh.seek(0)
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    except OSError:
                        pass
            return
        yield


def _pid_alive(pid: int, *, expected_marker: str = "", spawned_at: float = 0.0) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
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
    try:
        stat_path = Path(f"/proc/{pid}/stat")
        if stat_path.is_file():
            state = stat_path.read_text(errors="replace").rsplit(")", 1)[1].split()[0]
            if state in ("Z", "X"):
                return False
        if expected_marker:
            cmdline_path = Path(f"/proc/{pid}/cmdline")
            matched = False
            if cmdline_path.is_file():
                cmdline = cmdline_path.read_bytes()
                if cmdline and expected_marker.encode("utf-8", errors="ignore") in cmdline:
                    matched = True
            if not matched:
                try:
                    cwd_target = os.readlink(f"/proc/{pid}/cwd")
                    if paths._norm_cmp(cwd_target) == paths._norm_cmp(expected_marker):
                        matched = True
                except OSError:
                    pass
            if not matched:
                return False
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, IndexError, OSError):
        return False
    except PermissionError:
        return True


def _export_job_alive(out_dir: Path) -> int | None:
    meta_file = out_dir / "export.json"
    pid_file = out_dir / "export.pid"
    existing = 0
    marker = str(out_dir)
    spawned_at = 0.0
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                existing = int(meta.get("pid") or 0)
                marker = str(meta.get("marker") or marker)
                spawned_at = float(meta.get("spawned_at") or 0.0)
        except (OSError, ValueError, TypeError):
            existing = 0
    if not existing:
        try:
            existing = int(pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            existing = 0
    if existing and _pid_alive(existing, expected_marker=marker, spawned_at=spawned_at):
        return existing
    return None


def _spawn(command: list, log: Path) -> None:
    with _export_lock(log.parent):
        _CHILDREN[:] = [p for p in _CHILDREN if p.poll() is None]
        existing = _export_job_alive(log.parent)
        if existing:
            raise ToolError("export.busy", f"An export job (PID {existing}) is already running in {log.parent}.")
        popen_kw: dict = {"stdin": subprocess.DEVNULL, "env": paths.worker_env(), "cwd": log.parent}
        if os.name == "nt":
            popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kw["start_new_session"] = True
        with log.open("ab") as handle:
            proc = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, **popen_kw)
        now = time.time()
        _atomic_write_text(log.parent / "export.pid", str(proc.pid))
        _atomic_write_text(
            log.parent / "export.json",
            json.dumps({"pid": proc.pid, "marker": str(log.parent), "spawned_at": now}),
        )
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
    comp_root = os.path.realpath(str(paths.root() / "components"))
    for folder in (paths.root() / "components" / "llama.cpp", paths.root() / "components" / "runtime" / "llama.cpp"):
        script = folder / "convert_lora_to_gguf.py"
        if script.is_file() and not script.is_symlink():
            real = os.path.realpath(str(script))
            if not paths.is_c_drive_raw(real) and paths._within(real, comp_root):
                return real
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
            dest = target / file.name
            shutil.copy2(file, dest)
            fadvise = getattr(os, "posix_fadvise", None)
            dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
            if fadvise is not None and dontneed is not None:
                try:
                    with dest.open("rb") as fh:
                        if os.fstat(fh.fileno()).st_size >= (4 << 20):
                            fadvise(fh.fileno(), 0, 0, dontneed)
                except (OSError, ValueError):
                    pass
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


def _eval_cache_key(folder: Path, weights: Path, base: str, prompt: str) -> str:
    try:
        st = weights.stat()
        mtime_ns, size = st.st_mtime_ns, st.st_size
    except OSError:
        mtime_ns, size = 0, 0
    payload = json.dumps({
        "adapter": str(folder),
        "weights": weights.name,
        "mtime_ns": mtime_ns,
        "size": size,
        "base_model": base,
        "prompt": prompt,
    }, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    prompt = args.get("prompt") or "Introduce yourself in one sentence."
    cache_key = _eval_cache_key(folder, weights, base, prompt)
    ready = all(packages.get(p) for p in ("torch", "transformers", "peft"))

    cached_hit = None
    if stored.is_file() and not stored.is_symlink():
        try:
            parsed = json.loads(stored.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            parsed = None
        if (
            isinstance(parsed, dict)
            and parsed.get("cache_key") == cache_key
            and isinstance(parsed.get("base_output"), str)
            and isinstance(parsed.get("adapter_output"), str)
        ):
            cached_hit = {"base_output": parsed["base_output"], "adapter_output": parsed["adapter_output"]}
        elif not _export_job_alive(out):
            # Corrupt or stale cache (prompt/adapter/base changed); remove so it can be regenerated cleanly.
            try:
                stored.unlink(missing_ok=True)
            except OSError:
                pass

    if cached_hit is not None:
        result.update(cached_hit, status="completed")
        message = "Stored base-vs-adapter outputs returned."
    elif _export_job_alive(out):
        result["status"] = "running"
        message = "Generation job is still running; call eval_smoke again for outputs."
    elif passed and modality == "llm" and base and ready and not args.get("dry_run"):
        script, config = out / "eval_script.py", out / "eval_config.json"
        _atomic_write_text(script, EVAL_SCRIPT)
        _atomic_write_text(
            config,
            json.dumps({
                "base_model": _base(base),
                "adapter": str(folder),
                "result": str(stored),
                "prompt": prompt,
                "cache_key": cache_key,
            }),
        )
        _spawn([paths.shared_python(), str(script), str(config)], out / "eval.log")
        result["status"] = "running"
        message = "Generation job started; call eval_smoke again for outputs."
    else:
        message = "Static adapter checks only; no model was loaded."
    return {"output_path": str(out), "eval_result": result, "message": message}
