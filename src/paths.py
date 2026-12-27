"""Portable storage layout, path guard and shared ML Python discovery."""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

DEFAULT_ROOT = "/var/lib/agent-rocko"
E_MOUNT = "/mnt/e"
APP_ID = "rocko-train-studio"


class ToolError(Exception):
    def __init__(self, code: str, message: str, current_revision: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.current_revision = current_revision


def root() -> Path:
    # ROCKO_TRAIN_ROOT relocates the whole tree (used by the offline tests).
    return Path(os.environ.get("ROCKO_TRAIN_ROOT") or DEFAULT_ROOT)


def data_dir() -> Path:
    return root() / "apps" / APP_ID / "data"


def runs_dir() -> Path:
    return data_dir() / "runs"


def tmp_dir() -> Path:
    return data_dir() / "tmp"


def models_dir() -> Path:
    return root() / "models"


def datasets_root() -> Path:
    return models_dir() / "hf_datasets"


def lora_root() -> Path:
    return models_dir() / "lora"


def exports_root() -> Path:
    return lora_root() / "exports"


def acestep_lora_root() -> Path:
    return models_dir() / "ace_step" / "custom" / "lora"


def slugify(value: str, fallback: str = "item") -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "-", str(value).lower()).strip("-_")
    return slug[:64] or fallback


def check_text(value: object) -> str:
    """Reject control characters BEFORE any stripping."""
    if not isinstance(value, str):
        raise ToolError("path.invalid", "Path must be a string.")
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value):
        raise ToolError("path.control_chars", "Path contains control characters or NUL.")
    return value.strip()


def _within(path: str, base: str) -> bool:
    return path == base or path.startswith(base.rstrip("/") + "/")


def safe_path(value: object, must_exist: bool = False) -> Path:
    """Resolve a user path; only the Agent Rocko root and E: (/mnt/e) are allowed."""
    text = check_text(value)
    if not text:
        raise ToolError("path.invalid", "Path is empty.")
    text = text.replace("\\", "/")
    if text.startswith("//"):
        raise ToolError("path.forbidden", "UNC and double-slash paths are not allowed.")
    drive = re.match(r"^([A-Za-z]):(.*)$", text)
    if drive:
        if drive.group(1).lower() != "e":
            raise ToolError("path.forbidden_drive", f"Drive {drive.group(1).upper()}: is not allowed; use E:.")
        if not drive.group(2).startswith("/"):
            raise ToolError("path.invalid", "Drive-relative paths are not allowed.")
        text = E_MOUNT + drive.group(2)
    if ".." in text.split("/"):
        raise ToolError("path.traversal", "'..' is not allowed in paths.")
    if not text.startswith("/"):
        raise ToolError("path.invalid", "Path must be absolute.")
    if re.match(r"^/mnt/[a-df-z](/|$)", text, re.IGNORECASE):
        raise ToolError("path.forbidden_drive", "Only the E: drive mount is allowed.")
    text = os.path.normpath(text)
    bases = [str(root()), E_MOUNT]
    if not any(_within(text, b) for b in bases):
        raise ToolError("path.outside_root", f"Path must be under {root()} or E:.")
    real = os.path.realpath(text)
    if not any(_within(real, os.path.realpath(b)) for b in bases):
        raise ToolError("path.symlink_escape", "Path resolves outside the allowed storage roots.")
    if must_exist and not os.path.exists(real):
        raise ToolError("path.not_found", f"Path does not exist: {text}")
    return Path(real)


def env_vars() -> dict[str, str]:
    tmp = str(tmp_dir())
    return {
        "HF_HOME": str(models_dir() / "hub"),
        "HF_DATASETS_CACHE": str(datasets_root()),
        "TORCH_HOME": str(models_dir() / "torch"),
        "TMPDIR": tmp,
        "TEMP": tmp,
        "TMP": tmp,
    }


def worker_env() -> dict[str, str]:
    """Environment for every subprocess: all caches stay under the root."""
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(key, None)
    env.update(env_vars())
    cache = data_dir() / "cache"
    env.update({
        "XDG_CACHE_HOME": str(cache),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    for key in ("HF_HOME", "HF_DATASETS_CACHE", "TORCH_HOME", "TMPDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    return env


def shared_python() -> str:
    """Agent Rocko's shared ML interpreter, falling back to this one."""
    env_root = root() / "components" / "runtime" / ".python-env"
    try:
        data = json.loads((env_root / "selected.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return sys.executable
    if isinstance(data, str):
        candidates = [data]
    elif isinstance(data, dict):
        keys = ("python", "path", "dir", "directory", "selected", "environment", "env", "current", "release", "name", "id")
        candidates = [data[k] for k in keys if isinstance(data.get(k), str)]
    else:
        candidates = []
    for item in candidates:
        if not item or any(ord(c) < 32 for c in item) or ".." in item.split("/"):
            continue
        path = Path(item) if os.path.isabs(item) else env_root / item
        if path.name not in ("python", "python3"):
            path = path / "bin" / "python"
        # The env directory must live under the root; bin/python itself may
        # legitimately be a venv symlink to an interpreter elsewhere.
        if path.is_file() and _within(os.path.realpath(path.parent.parent), os.path.realpath(root())):
            return str(path)
    return sys.executable
