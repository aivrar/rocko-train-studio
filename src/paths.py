"""Portable storage layout, host context, path guard and shared ML Python discovery."""
from __future__ import annotations

from contextlib import contextmanager
import contextvars
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_ROOT = "/var/lib/agent-rocko"
E_MOUNT = "/mnt/e"
APP_ID = "rocko-train-studio"
_APP_CHECKOUT = Path(__file__).resolve().parents[1]
_ACTIVE_CTX: contextvars.ContextVar[dict] = contextvars.ContextVar("rocko_train_studio_ctx", default={})
_C_DRIVE_RE = re.compile(r"^(?:(?://[?.]/)?c:(?:/|$)|/mnt/c(?:/|$)|/cygdrive/c(?:/|$))", re.IGNORECASE)


class ToolError(Exception):
    def __init__(self, code: str, message: str, current_revision: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.current_revision = current_revision


@contextmanager
def use_context(context: dict | None):
    token = _ACTIVE_CTX.set(dict(context) if isinstance(context, dict) else {})
    try:
        yield
    finally:
        _ACTIVE_CTX.reset(token)


def active_context() -> dict:
    return _ACTIVE_CTX.get()


def is_read_only() -> bool:
    ctx = active_context()
    if "read_only" in ctx:
        return bool(ctx["read_only"])
    return os.environ.get("ROCKO_APP_READ_ONLY", "0") == "1"


def require_writable() -> None:
    if is_read_only():
        raise ToolError("app.read_only", "Tool is unavailable in read-only mode.")


def host_db_path() -> Path | None:
    raw = str(active_context().get("db_path") or os.environ.get("ROCKO_APP_DB_PATH") or "").strip()
    if not raw:
        return None
    if is_c_drive_raw(raw) or ".." in raw.replace("\\", "/").split("/"):
        raise ToolError("path.forbidden_drive", "Host db_path on C: or with '..' traversal is prohibited.")
    p = Path(raw)
    if p.is_symlink():
        raise ToolError("path.symlink_escape", "Host db_path must not be a symlink.")
    resolved = p.resolve(strict=False)
    if is_c_drive_raw(str(resolved)):
        raise ToolError("path.forbidden_drive", "Host db_path resolves to prohibited C: drive.")
    return resolved


def host_gpu_device() -> str | None:
    raw = str(active_context().get("gpu_device") or os.environ.get("ROCKO_APP_GPU_DEVICE") or "").strip()
    return raw or None


def is_c_drive_raw(raw: str) -> bool:
    s = str(raw or "").strip().replace("\\", "/")
    if not s:
        return False
    if _C_DRIVE_RE.match(s):
        return True
    drive = re.match(r"^([A-Za-z]):", s)
    if drive and drive.group(1).lower() == "c":
        return True
    return False


def app_dir() -> Path:
    train_root = os.environ.get("ROCKO_TRAIN_ROOT", "").strip()
    db_file = host_db_path()
    if db_file is not None:
        return db_file.parent.parent
    env_app = os.environ.get("ROCKO_APP_DIR", "").strip()
    if env_app and not train_root:
        return Path(env_app).resolve(strict=False)
    if train_root:
        return Path(train_root) / "apps" / APP_ID
    state_root = os.environ.get("AR_STATE_ROOT", "").strip()
    if state_root:
        return Path(state_root) / "apps" / APP_ID
    if os.name == "nt":
        return _APP_CHECKOUT
    return Path(DEFAULT_ROOT) / "apps" / APP_ID


def root() -> Path:
    # ROCKO_TRAIN_ROOT relocates the whole tree (used by the offline tests).
    train_root = os.environ.get("ROCKO_TRAIN_ROOT", "").strip()
    if train_root:
        return Path(train_root)
    state_root = os.environ.get("AR_STATE_ROOT", "").strip()
    if state_root:
        return Path(state_root)
    db_file = host_db_path()
    if db_file is not None:
        ad = db_file.parent.parent
        return ad.parent.parent if ad.parent.name.lower() == "apps" else ad
    env_app = os.environ.get("ROCKO_APP_DIR", "").strip()
    if env_app:
        ad = Path(env_app).resolve(strict=False)
        return ad.parent.parent if ad.parent.name.lower() == "apps" else ad
    if os.name == "nt":
        return _APP_CHECKOUT.parent.parent if _APP_CHECKOUT.parent.name.lower() == "apps" else _APP_CHECKOUT
    return Path(DEFAULT_ROOT)


def data_dir() -> Path:
    db_file = host_db_path()
    if db_file is not None:
        return db_file.parent
    env_data = os.environ.get("ROCKO_TRAIN_DATA_DIR", "").strip()
    if env_data and not os.environ.get("ROCKO_TRAIN_ROOT", "").strip():
        return Path(env_data)
    env_app = os.environ.get("ROCKO_APP_DIR", "").strip()
    if env_app and not os.environ.get("ROCKO_TRAIN_ROOT", "").strip():
        return Path(env_app).resolve(strict=False) / "data"
    return root() / "apps" / APP_ID / "data"


def runs_dir() -> Path:
    return data_dir() / "runs"


def tmp_dir() -> Path:
    return data_dir() / "tmp"


def models_dir() -> Path:
    if not os.environ.get("ROCKO_TRAIN_ROOT", "").strip():
        model_root = os.environ.get("AR_MODEL_ROOT", "").strip()
        if model_root and not is_c_drive_raw(model_root):
            return Path(model_root)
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


def _norm_cmp(path: str | Path) -> str:
    s = str(path).replace("\\", "/")
    if len(s) > 1 and not re.match(r"^[A-Za-z]:/$", s):
        s = s.rstrip("/")
    return s.lower() if os.name == "nt" else s


def _within(path: str | Path, base: str | Path) -> bool:
    p = _norm_cmp(path)
    b = _norm_cmp(base)
    if p == b:
        return True
    prefix = b if b.endswith("/") else b + "/"
    return p.startswith(prefix)


def _extract_drive_letter(p: str | Path) -> str | None:
    s = str(p).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):(?:/|$)", s)
    if m:
        return m.group(1).lower()
    m2 = re.match(r"^/mnt/([A-Za-z])(?:/|$)", s)
    if m2:
        return m2.group(1).lower()
    return None


def portable_drives() -> set[str]:
    """Allowed portable drive letters (always includes 'e', plus any non-C: installation drive)."""
    drives = {"e"}
    for candidate in (root(), app_dir(), data_dir(), models_dir()):
        letter = _extract_drive_letter(candidate)
        if letter and letter != "c":
            drives.add(letter)
    sys_drive = (os.environ.get("SystemDrive", "C:")[:1] or "c").lower()
    drives.discard("c")
    if sys_drive == "c":
        drives.discard("c")
    return drives


def allowed_roots() -> list[Path]:
    """All permitted storage base directories for the current installation."""
    roots: list[Path] = []
    for candidate in (root(), app_dir(), data_dir(), models_dir()):
        if not is_c_drive_raw(str(candidate)):
            roots.append(candidate)
    for letter in sorted(portable_drives()):
        mount = Path(f"{letter.upper()}:\\") if os.name == "nt" else Path(f"/mnt/{letter}")
        roots.append(mount)
    unique: list[Path] = []
    seen: set[str] = set()
    for r in roots:
        key = _norm_cmp(r)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def safe_path(value: object, must_exist: bool = False) -> Path:
    """Resolve a user path; only the installation roots and portable drive (never C:) are allowed."""
    text = check_text(value)
    if not text:
        raise ToolError("path.invalid", "Path is empty.")
    slash = text.replace("\\", "/")
    if slash.startswith("//"):
        raise ToolError("path.forbidden", "UNC and double-slash paths are not allowed.")
    if re.match(r"^/cygdrive/[A-Za-z](/|$)", slash, re.IGNORECASE):
        raise ToolError("path.forbidden_drive", "Cygdrive mounts are not allowed.")

    drives = portable_drives()
    drive = re.match(r"^([A-Za-z]):(.*)$", slash)
    if drive:
        letter = drive.group(1).lower()
        rest = drive.group(2)
        if letter == "c" or letter not in drives:
            raise ToolError("path.forbidden_drive", f"Drive {letter.upper()}: is not allowed.")
        if not rest.startswith("/"):
            raise ToolError("path.invalid", "Drive-relative paths are not allowed.")
        slash = f"{letter.upper()}:{rest}" if os.name == "nt" else f"/mnt/{letter}{rest}"
    else:
        mnt = re.match(r"^/mnt/([A-Za-z])(/.*|$)$", slash)
        if mnt:
            letter = mnt.group(1).lower()
            rest = mnt.group(2) or "/"
            if letter == "c" or letter not in drives:
                raise ToolError("path.forbidden_drive", f"Drive mount /mnt/{letter} is not allowed.")
            slash = f"{letter.upper()}:{rest}" if os.name == "nt" else f"/mnt/{letter}{mnt.group(2)}"

    if ".." in slash.split("/"):
        raise ToolError("path.traversal", "'..' is not allowed in paths.")
    if not (slash.startswith("/") or re.match(r"^[A-Za-z]:/", slash)):
        raise ToolError("path.invalid", "Path must be absolute.")
    if is_c_drive_raw(slash):
        raise ToolError("path.forbidden_drive", "C: drive is not allowed.")

    norm = os.path.normpath(slash)
    bases = allowed_roots()
    if not any(_within(norm, b) for b in bases):
        raise ToolError("path.outside_root", f"Path must be under {root()} or portable drive.")
    real = os.path.realpath(norm)
    if is_c_drive_raw(real) or not any(_within(real, os.path.realpath(str(b))) for b in bases):
        raise ToolError("path.symlink_escape", "Path resolves outside the allowed storage roots.")
    if must_exist and not os.path.exists(real):
        raise ToolError("path.not_found", f"Path does not exist: {norm}")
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
    """Environment for every subprocess: all caches stay under the portable root (never C:)."""
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        env.pop(key, None)
    env.update(env_vars())
    cache = data_dir() / "cache"
    appdata = cache / "appdata"
    localappdata = cache / "localappdata"
    env.update({
        "XDG_CACHE_HOME": str(cache),
        "LOCALAPPDATA": str(localappdata),
        "APPDATA": str(appdata),
        "MPLCONFIGDIR": str(cache / "matplotlib"),
        "NUMBA_CACHE_DIR": str(cache / "numba"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "CUDA_CACHE_PATH": str(cache / "cuda"),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "ROCKO_TRAIN_DATA_DIR": str(data_dir()),
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    db_file = host_db_path()
    if db_file is not None:
        env["ROCKO_APP_DB_PATH"] = str(db_file)
    gpu_dev = host_gpu_device()
    if gpu_dev:
        idx = gpu_dev[5:].strip() if gpu_dev.lower().startswith("cuda:") else gpu_dev
        if idx:
            env["CUDA_VISIBLE_DEVICES"] = idx
    for key in ("HF_HOME", "HF_DATASETS_CACHE", "TORCH_HOME", "TMPDIR", "XDG_CACHE_HOME", "LOCALAPPDATA", "APPDATA"):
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
    real_root = os.path.realpath(str(root()))
    for item in candidates:
        if not item or any(ord(c) < 32 for c in item) or ".." in item.replace("\\", "/").split("/"):
            continue
        base_path = Path(item) if os.path.isabs(item) else env_root / item
        if base_path.name.lower() in ("python", "python3", "python.exe"):
            probes = [(base_path, base_path.parent.parent if base_path.parent.name.lower() in ("bin", "scripts") else base_path.parent)]
        else:
            probes = [
                (base_path / "Scripts" / "python.exe", base_path),
                (base_path / "python.exe", base_path),
                (base_path / "bin" / "python", base_path),
                (base_path / "bin" / "python3", base_path),
            ]
        for py_candidate, env_dir in probes:
            # The env directory must live under the root; bin/python itself may
            # legitimately be a venv symlink to an interpreter elsewhere.
            if py_candidate.is_file() and _within(os.path.realpath(str(env_dir)), real_root):
                return str(py_candidate)
    return sys.executable
