"""Read-only dataset validation for every supported format."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import paths
from .catalog import FORMATS
from .paths import ToolError

AUDIO_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_ITEMS = 200_000
MAX_LINE = 2_000_000
VERIFIERS = {"exact", "contains", "numeric"}


class Report:
    def __init__(self):
        self.items = self.valid = self.size = 0
        self.missing: list[str] = []
        self.errors: list[dict] = []
        self.samples: list[str] = []
        self.labels: dict[str, int] = {}

    def add(self, line: int, problem: str | None, preview: object) -> None:
        self.items += 1
        if problem:
            if len(self.errors) < 25:
                self.errors.append({"line": line, "message": problem[:300]})
            return
        self.valid += 1
        if len(self.samples) < 5:
            text = preview if isinstance(preview, str) else json.dumps(preview, ensure_ascii=False)
            self.samples.append(text[:400])

    def result(self) -> dict:
        top = sorted(self.labels.items(), key=lambda kv: -kv[1])[:100]
        return {
            "item_count": self.items, "valid_count": self.valid, "invalid_count": self.items - self.valid,
            "missing_files": self.missing[:25], "label_counts": [{"label": k, "count": v} for k, v in top],
            "errors": self.errors, "samples": self.samples, "size_bytes": self.size,
        }


def _has_symlink(raw_target: Path, stop_at: Path | None = None) -> bool:
    cur = raw_target
    stop_key = paths._norm_cmp(stop_at) if stop_at is not None else ""
    visited: set[str] = set()
    while True:
        key = paths._norm_cmp(cur)
        if key in visited:
            break
        visited.add(key)
        try:
            if cur.is_symlink():
                return True
        except OSError:
            return True
        if stop_key and key == stop_key:
            break
        if cur.parent == cur:
            break
        cur = cur.parent
    return False


def _media(report: Report, base: Path, ref: object, exts: set) -> str | None:
    """Check one referenced file; return a problem string or None."""
    if not isinstance(ref, str) or not ref.strip():
        return "file reference must be a non-empty string"
    try:
        cleaned = paths.check_text(ref)
        norm = cleaned.replace("\\", "/")
        absolute = norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":")
        raw_candidate = Path(norm) if absolute else (base / norm)
        if ".." not in norm.split("/") and _has_symlink(raw_candidate, None if absolute else base):
            return "unsafe file reference: symbolic links are not allowed"
        path = paths.safe_path(norm if absolute else str(base / norm))
    except ToolError as exc:
        return f"unsafe file reference: {exc.message}"
    if path.is_symlink():
        return "unsafe file reference: symbolic links are not allowed"
    if path.suffix.lower() not in exts:
        return f"unsupported file type: {path.name}"
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(12)
    except OSError:
        report.missing.append(ref[:300])
        return f"missing file: {ref}"
    if size == 0:
        return f"empty file: {ref}"
    if path.suffix.lower() == ".wav" and not (head[:4] == b"RIFF" and head[8:12] == b"WAVE"):
        return f"not a WAV file: {ref}"
    report.size += size
    return None


def _text(row: dict, key: str) -> bool:
    return isinstance(row.get(key), str) and bool(row[key].strip())


def _messages(msgs: object, role_key: str, text_key: str, answers: tuple) -> str | None:
    if not isinstance(msgs, list) or not msgs:
        return "conversation must be a non-empty list"
    for msg in msgs:
        if not isinstance(msg, dict) or not _text(msg, role_key) or not isinstance(msg.get(text_key), str):
            return f"each message needs '{role_key}' and '{text_key}'"
    if msgs[-1][role_key] not in answers:
        return f"last message must come from {answers[0]}"
    return None


def _check_row(report: Report, base: Path, fmt: str, row: dict) -> str | None:
    if fmt == "chatml_jsonl":
        return _messages(row.get("messages"), "role", "content", ("assistant",))
    if fmt == "sharegpt_jsonl":
        return _messages(row.get("conversations"), "from", "value", ("gpt", "assistant"))
    if fmt == "alpaca_jsonl":
        return None if _text(row, "instruction") and _text(row, "output") else "needs 'instruction' and 'output'"
    if fmt == "preference_jsonl":
        ok = all(_text(row, k) for k in ("prompt", "chosen", "rejected"))
        return None if ok else "needs 'prompt', 'chosen' and 'rejected'"
    if fmt == "grpo_jsonl":
        if not (_text(row, "prompt") and _text(row, "answer")):
            return "needs 'prompt' and 'answer'"
        return None if row.get("verifier", "exact") in VERIFIERS else "verifier must be exact, contains or numeric"
    if fmt == "vlm_jsonl":
        images = row.get("images")
        if not isinstance(images, list) or not images:
            return "needs a non-empty 'images' list"
        for ref in images:
            problem = _media(report, base, ref, IMAGE_EXT)
            if problem:
                return problem
        return _messages(row.get("messages"), "role", "content", ("assistant",))
    if fmt == "audio_transcript_jsonl":
        if not _text(row, "text"):
            return "needs non-empty 'text'"
        return _media(report, base, row.get("audio"), AUDIO_EXT)
    if fmt == "pairs_jsonl":
        ok = _text(row, "query") and _text(row, "positive")
        return None if ok else "needs 'query' and 'positive'"
    if fmt == "classification_jsonl":
        label = row.get("label")
        if not _text(row, "text") or not isinstance(label, (str, int)) or str(label) == "":
            return "needs 'text' and 'label'"
        report.labels[str(label)[:100]] = report.labels.get(str(label)[:100], 0) + 1
        return None
    return "unsupported format"


def _lines(report: Report, path: Path):
    report.size += path.stat().st_size
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        number = 0
        while True:
            line = handle.readline(MAX_LINE + 1)
            if not line:
                return
            number += 1
            if len(line) > MAX_LINE and not line.endswith("\n"):
                report.add(number, f"line exceeds {MAX_LINE} character limit", None)
                return
            if not line.strip():
                continue
            if report.items >= MAX_ITEMS:
                report.add(number, f"dataset exceeds {MAX_ITEMS} items limit", None)
                return
            yield number, line.strip()


def _find_file(path: Path, pattern: str) -> Path:
    if path.is_file():
        if path.is_symlink() or paths.has_symlink_in_chain(str(path)):
            raise ToolError("path.symlink_escape", "Dataset file must not be a symlink.")
        return path
    found = sorted(path.glob(pattern))
    if not found:
        raise ToolError("dataset.no_data", f"No {pattern} file found in {path}")
    if found[0].is_symlink() or _has_symlink(found[0], path):
        raise ToolError("path.symlink_escape", "Dataset file must not be a symlink.")
    return paths.safe_path(str(found[0]), must_exist=True)


def validate(path_value: str, fmt: str) -> dict:
    if fmt not in FORMATS:
        raise ToolError("dataset.bad_format", f"Unknown dataset format: {fmt}")
    path = paths.safe_path(path_value, must_exist=True)
    if paths.has_symlink_in_chain(path_value):
        raise ToolError("path.symlink_escape", "Dataset path or parent directory must not be a symlink.")
    report = Report()
    if fmt in ("acestep_folder", "image_caption_folder", "ljspeech") and not path.is_dir():
        raise ToolError("dataset.not_folder", f"{fmt} needs a folder.")

    if fmt == "acestep_folder" or fmt == "image_caption_folder":
        exts = AUDIO_EXT if fmt == "acestep_folder" else IMAGE_EXT
        all_files = sorted(p for p in path.iterdir() if p.suffix.lower() in exts)
        files = all_files[:MAX_ITEMS]
        for index, item in enumerate(files, 1):
            problem = _media(report, path, item.name, exts)
            if fmt == "image_caption_folder":
                sidecars, needed = [item.with_suffix(".txt")], f"missing caption {item.stem}.txt"
            else:
                sidecars = [path / f"{item.stem}.caption.txt", path / f"{item.stem}.json"]
                needed = f"missing {item.stem}.caption.txt or .json"
                lyrics = path / f"{item.stem}.lyrics.txt"
                if lyrics.is_symlink() or not lyrics.is_file():
                    problem = problem or f"missing {item.stem}.lyrics.txt"
            if any(s.is_symlink() for s in sidecars):
                problem = problem or "unsafe file reference: sidecar symlink not allowed"
            elif not any(s.is_file() and s.stat().st_size for s in sidecars):
                problem = problem or needed
            report.add(index, problem, item.name)
        if len(all_files) > MAX_ITEMS:
            report.add(MAX_ITEMS + 1, f"dataset exceeds {MAX_ITEMS} items limit", None)
    elif fmt == "ljspeech":
        meta = _find_file(path, "metadata.csv")
        for number, line in _lines(report, meta):
            fields = next(csv.reader([line], delimiter="|", quoting=csv.QUOTE_NONE))
            if len(fields) < 2 or not fields[1].strip():
                report.add(number, "needs id|text", None)
                continue
            name = fields[0] if fields[0].lower().endswith(".wav") else fields[0] + ".wav"
            report.add(number, _media(report, path, f"wavs/{name}", AUDIO_EXT), line)
    elif fmt == "plain_text":
        if path.is_file():
            if path.suffix.lower() != ".txt":
                raise ToolError("dataset.bad_format", "plain_text single-file dataset must have a .txt extension.")
            files = [path]
        else:
            files = sorted(path.glob("*.txt"))
        for file in files:
            if file.is_symlink() or _has_symlink(file, path):
                report.add(0, "unsafe file reference: symbolic links are not allowed", None)
                continue
            for number, line in _lines(report, paths.safe_path(str(file), must_exist=True)):
                report.add(number, None, line)
    else:
        data = _find_file(path, "*.jsonl")
        for number, line in _lines(report, data):
            try:
                row = json.loads(line)
            except ValueError as exc:
                report.add(number, f"invalid JSON: {exc}", None)
                continue
            if not isinstance(row, dict):
                report.add(number, "row must be a JSON object", None)
                continue
            report.add(number, _check_row(report, data.parent, fmt, row), row)

    result = report.result()
    if not result["item_count"]:
        result["errors"] = [{"line": 0, "message": "dataset is empty"}]
    return result
