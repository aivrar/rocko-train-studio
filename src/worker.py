"""Detached supervisor: `python worker.py <run_dir>`.

live: runs train_script.py with the shared ML Python.
dry_run: validates the pipeline and writes clearly marked synthetic telemetry.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PACKAGE = "rocko_train_studio_src"
ACTIVE = ("queued", "preparing", "running", "paused")


def load_package():
    """Import src/ under a unique name so datasets.py never shadows libraries."""
    src = Path(__file__).resolve().parent
    if PACKAGE not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            PACKAGE, src / "__init__.py", submodule_search_locations=[str(src)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = module
        spec.loader.exec_module(module)
    return PACKAGE


def emit(config: dict, kind: str = "metric", **fields) -> None:
    fields.update(type=kind, ts=time.time())
    with open(config["telemetry_path"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(fields) + "\n")


def dry_run(run_dir: Path, config: dict, package: str) -> None:
    datasets = importlib.import_module(package + ".datasets")
    script = (run_dir / "train_script.py").read_text(encoding="utf-8")
    compile(script, "train_script.py", "exec")
    print("dry_run: train_script.py compiles", flush=True)
    report = datasets.validate(config["dataset_path"], config["dataset_format"])
    if not report["valid_count"] or report["invalid_count"]:
        raise RuntimeError("dataset failed validation")
    print(f"dry_run: dataset ok ({report['valid_count']} items). Telemetry below is SYNTHETIC.", flush=True)
    total = config["total_steps"]
    steps = min(total, 20)
    delay = float(os.environ.get("ROCKO_TRAIN_DRY_DELAY", "0.1"))
    lr = config["recipe"]["learning_rate"]
    for index in range(1, steps + 1):
        step = max(1, round(total * index / steps))
        loss = 0.4 + 2.0 * math.exp(-4 * index / steps)
        emit(config, step=step, total_steps=total, train_loss=round(loss, 4), eval_loss=round(loss * 1.08, 4),
             learning_rate=lr * (1 - (index - 1) / steps), vram_gb=config["vram_total_gb"], synthetic=True)
        print(f"step {step}/{total} loss {loss:.4f} (synthetic)", flush=True)
        time.sleep(delay)


def main(run_dir: Path) -> int:
    package = load_package()
    db = importlib.import_module(package + ".db")
    paths = importlib.import_module(package + ".paths")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    run_id = config["run_id"]
    if not db.transition("run", run_id, ("queued",), {"status": "preparing"}):
        return 0
    child = None

    def stop(*_):
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(30)
            except subprocess.TimeoutExpired:
                child.kill()
        sys.exit(143)

    signal.signal(signal.SIGTERM, stop)
    error = ""
    try:
        db.transition("run", run_id, ("preparing",), {"status": "running"})
        if config["mode"] == "dry_run":
            dry_run(run_dir, config, package)
        else:
            child = subprocess.Popen(
                [config["python"], str(run_dir / "train_script.py"), str(run_dir / "config.json")],
                cwd=run_dir, env=paths.worker_env(), stdin=subprocess.DEVNULL)
            code = child.wait()
            if code:
                error = f"trainer exited with code {code}; see the run log"
    except Exception as exc:  # recorded on the run, not swallowed
        error = f"{type(exc).__name__}: {exc}"
        print(error, flush=True)
    if error:
        emit(config, "log", message=error)
        db.transition("run", run_id, ACTIVE, {"status": "failed", "error": error[:500]})
        return 1
    db.transition("run", run_id, ACTIVE, {"status": "completed", "finished_at": time.time()})
    return 0


if __name__ == "__main__":
    sys.path = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
    sys.exit(main(Path(sys.argv[1])))
