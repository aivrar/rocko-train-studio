"""Tool entrypoint: invoke(tool, arguments, context) -> dict."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("rocko_train_studio_worker", _SRC / "worker.py")
_worker = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_worker)
_service = importlib.import_module(_worker.load_package() + ".service")


def invoke(tool: str, arguments: dict | None = None, context: object = None) -> dict:
    ctx = context if isinstance(context, dict) else {}
    return _service.invoke(tool, {} if arguments is None else arguments, ctx)
