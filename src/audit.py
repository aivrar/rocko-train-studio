"""Pure-stdlib dataset split leakage audit, token percentiles, GPU batch planner, and multi-run comparator."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import unicodedata

from . import catalog, datasets, db, paths, vram
from .paths import ToolError

MAX_AUDIT_ROWS = 50_000
MAX_LEAK_EXAMPLES = 12
GPU_TIERS_GB = (12, 24, 48)
SEQ_LEN_BUCKETS = (256, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 16384)

_NORM_PUNCT_RE = re.compile(r"[.,;:!?\"'`…]+(?=\s|$)")
_NORM_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z0-9]")

COMPARE_HYPERPARAMS = (
    "modality",
    "method",
    "base_model",
    "dataset_id",
    "lora_rank",
    "lora_alpha",
    "lora_dropout",
    "learning_rate",
    "lr_scheduler",
    "optimizer",
    "precision",
    "batch_size",
    "grad_accum",
    "effective_batch_size",
    "max_seq_len",
    "epochs",
    "max_steps",
    "grad_checkpointing",
)


def _normalize_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _NORM_PUNCT_RE.sub(" ", norm)
    return _NORM_WS_RE.sub(" ", norm).strip()


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Pure-stdlib BPE-approximate token count."""
    stripped = text.strip()
    if not stripped:
        return 0
    total = 0
    for tok in _TOKEN_RE.findall(stripped):
        n = len(tok)
        if n <= 6:
            total += 1
        else:
            total += (n + 3) // 4
    return max(1, total)


def _percentile(sorted_vals: list[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    if len(sorted_vals) == 1:
        return int(sorted_vals[0])
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return int(sorted_vals[lo])
    return int(round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (rank - lo)))


def _bucket_seq_len(p95_tokens: int, fallback: int = 1024) -> int:
    if p95_tokens <= 0:
        return fallback
    target = int(math.ceil(p95_tokens * 1.1))
    for bucket in SEQ_LEN_BUCKETS:
        if target <= bucket:
            return bucket
    return SEQ_LEN_BUCKETS[-1]


def _normalize_image_ref(ref: str) -> str:
    cleaned = ref.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return re.sub(r"/+", "/", cleaned)


def _normalized_rel_image_path(ref: str, base_dir: Path | None) -> str:
    norm_ref = _normalize_image_ref(ref)
    if base_dir is None or ".." in norm_ref.split("/"):
        return norm_ref
    is_abs = norm_ref.startswith("/") or (len(norm_ref) >= 2 and norm_ref[1] == ":")
    candidate = Path(os.path.normpath(norm_ref if is_abs else str(base_dir / norm_ref)))
    try:
        return candidate.relative_to(paths.root()).as_posix()
    except ValueError:
        return candidate.as_posix() if is_abs else norm_ref


def _hash_file_sha256(file_path: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with file_path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _image_identity(ref: str, base_dir: Path | None, hash_cache: dict[str, str] | None = None) -> str:
    """Key a VLM image by SHA-256 content hash when safely readable, falling back to normalized relative path."""
    if base_dir is not None:
        try:
            cleaned = paths.check_text(ref)
            slash = cleaned.replace("\\", "/")
            if ".." not in slash.split("/"):
                is_abs = slash.startswith("/") or (len(slash) >= 2 and slash[1] == ":")
                raw_candidate = Path(slash) if is_abs else (base_dir / slash)
                if not datasets._has_symlink(raw_candidate, None if is_abs else base_dir):
                    resolved = paths.safe_path(slash if is_abs else str(base_dir / slash), must_exist=True)
                    if resolved.is_file() and not resolved.is_symlink():
                        cache_key = str(resolved)
                        digest = hash_cache.get(cache_key) if hash_cache is not None else None
                        if digest is None:
                            digest = _hash_file_sha256(resolved)
                            if digest is not None and hash_cache is not None:
                                hash_cache[cache_key] = digest
                        if digest is not None:
                            return f"sha256:{digest}"
        except (ToolError, OSError):
            pass
    return f"path:{_normalized_rel_image_path(ref, base_dir)}"


def _extract_row_texts(
    fmt: str,
    row: dict,
    *,
    base_dir: Path | None = None,
    image_hash_cache: dict[str, str] | None = None,
) -> tuple[str, str] | None:
    if fmt == "chatml_jsonl":
        msgs = row.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return None
        prompts = []
        full = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip()
            content = str(m.get("content") or "").strip()
            if not role:
                continue
            full.append(f"{role}: {content}")
            if role.lower() != "assistant":
                prompts.append(f"{role}: {content}")
        if not full:
            return None
        return ("\n".join(prompts) or full[0], "\n".join(full))

    if fmt == "sharegpt_jsonl":
        conv = row.get("conversations")
        if not isinstance(conv, list) or not conv:
            return None
        prompts = []
        full = []
        for m in conv:
            if not isinstance(m, dict):
                continue
            role = str(m.get("from") or "").strip()
            val = str(m.get("value") or "").strip()
            if not role:
                continue
            full.append(f"{role}: {val}")
            if role.lower() not in ("gpt", "assistant"):
                prompts.append(f"{role}: {val}")
        if not full:
            return None
        return ("\n".join(prompts) or full[0], "\n".join(full))

    if fmt == "alpaca_jsonl":
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inst:
            return None
        prompt = f"{inst}\n{inp}" if inp else inst
        full = f"{prompt}\n{out}" if out else prompt
        return (prompt, full)

    if fmt == "preference_jsonl":
        prompt = str(row.get("prompt") or "").strip()
        chosen = str(row.get("chosen") or "").strip()
        rejected = str(row.get("rejected") or "").strip()
        if not prompt:
            return None
        return (prompt, f"{prompt}\n{chosen}\n{rejected}")

    if fmt == "grpo_jsonl":
        prompt = str(row.get("prompt") or "").strip()
        ans = str(row.get("answer") or "").strip()
        if not prompt:
            return None
        return (prompt, f"{prompt}\n{ans}")

    if fmt == "vlm_jsonl":
        images = row.get("images")
        if not isinstance(images, list) or not images or not all(isinstance(x, str) and x.strip() for x in images):
            return None
        imgs = [_image_identity(x, base_dir, image_hash_cache) for x in images]
        base = _extract_row_texts("chatml_jsonl", row)
        if base is None:
            return None
        img_tag = " ".join(imgs)
        return (f"{img_tag} {base[0]}".strip(), f"{img_tag} {base[1]}".strip())

    if fmt == "audio_transcript_jsonl":
        txt = str(row.get("text") or "").strip()
        if not txt:
            return None
        return (txt, txt)

    if fmt == "pairs_jsonl":
        q = str(row.get("query") or "").strip()
        pos = str(row.get("positive") or "").strip()
        neg = str(row.get("negative") or "").strip()
        if not q:
            return None
        full = "\n".join(part for part in (q, pos, neg) if part)
        return (q, full)

    if fmt == "classification_jsonl":
        txt = str(row.get("text") or "").strip()
        lbl = str(row.get("label") if row.get("label") is not None else "").strip()
        if not txt:
            return None
        return (txt, f"{txt}\n{lbl}")

    return None


def _read_sidecar(path: Path) -> str:
    return paths.safe_path(str(path), must_exist=True).read_text(encoding="utf-8", errors="replace").strip()


def _load_split_samples(path_value: str, fmt: str) -> tuple[list[tuple[str, str]], int]:
    """Read (prompt_text, full_text) pairs safely from any supported dataset format."""
    if fmt not in catalog.FORMATS:
        raise ToolError("dataset.bad_format", f"Unknown dataset format: {fmt}")
    path = paths.safe_path(path_value, must_exist=True)
    if paths.has_symlink_in_chain(path_value):
        raise ToolError("path.symlink_escape", "Dataset path or parent directory must not be a symlink.")

    samples: list[tuple[str, str]] = []
    skipped = 0

    def add_sample(pair: tuple[str, str]) -> None:
        if len(samples) >= MAX_AUDIT_ROWS:
            raise ToolError("dataset.too_large", f"Split exceeds the audit limit of {MAX_AUDIT_ROWS} rows.")
        samples.append(pair)

    if fmt in ("acestep_folder", "image_caption_folder", "ljspeech"):
        if not path.is_dir():
            raise ToolError("dataset.not_folder", f"{fmt} needs a folder.")
        if fmt == "ljspeech":
            meta = datasets._find_file(path, "metadata.csv")
            with meta.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    line = raw.strip()
                    if not line:
                        continue
                    fields = line.split("|", 2)
                    if len(fields) < 2 or not fields[1].strip():
                        skipped += 1
                        continue
                    txt = fields[1].strip()
                    add_sample((txt, txt))
            return samples, skipped

        exts = datasets.AUDIO_EXT if fmt == "acestep_folder" else datasets.IMAGE_EXT
        for item in sorted(p for p in path.iterdir() if p.suffix.lower() in exts):
            if item.is_symlink():
                raise ToolError("path.symlink_escape", f"Symlink not allowed: {item.name}")
            if not item.is_file():
                skipped += 1
                continue
            if fmt == "image_caption_folder":
                cap_file = item.with_suffix(".txt")
                if cap_file.is_symlink():
                    raise ToolError("path.symlink_escape", f"Sidecar symlink not allowed: {cap_file.name}")
                if not cap_file.is_file():
                    skipped += 1
                    continue
                txt = _read_sidecar(cap_file)
                if not txt:
                    skipped += 1
                    continue
                add_sample((txt, txt))
            else:
                cap_candidates = [path / f"{item.stem}.caption.txt", path / f"{item.stem}.json"]
                lyrics = path / f"{item.stem}.lyrics.txt"
                for cand in cap_candidates + [lyrics]:
                    if cand.is_symlink():
                        raise ToolError("path.symlink_escape", f"Sidecar symlink not allowed: {cand.name}")
                parts = []
                for cand in cap_candidates:
                    if cand.is_file():
                        parts.append(_read_sidecar(cand))
                        break
                if lyrics.is_file():
                    parts.append(_read_sidecar(lyrics))
                combined = "\n".join(p for p in parts if p).strip()
                if not combined:
                    skipped += 1
                    continue
                add_sample((combined, combined))
        return samples, skipped

    if fmt == "plain_text":
        if path.is_file():
            if path.suffix.lower() != ".txt":
                raise ToolError("dataset.bad_format", "plain_text single-file dataset must have a .txt extension.")
            files = [path]
        else:
            files = sorted(path.glob("*.txt"))
        for fp in files:
            if fp.is_symlink() or datasets._has_symlink(fp, path):
                raise ToolError("path.symlink_escape", f"Symlink not allowed: {fp.name}")
            safe_fp = paths.safe_path(str(fp), must_exist=True)
            with safe_fp.open("r", encoding="utf-8", errors="replace") as fh:
                for raw in fh:
                    line = raw.strip()
                    if line:
                        add_sample((line, line))
        return samples, skipped

    # JSONL formats
    if path.is_file() and path.suffix.lower() != ".jsonl":
        raise ToolError("dataset.bad_format", "JSONL datasets require a .jsonl file.")
    data_file = datasets._find_file(path, "*.jsonl")
    image_hash_cache: dict[str, str] = {}
    with data_file.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                skipped += 1
                continue
            if not isinstance(row, dict):
                skipped += 1
                continue
            extracted = _extract_row_texts(
                fmt, row, base_dir=data_file.parent, image_hash_cache=image_hash_cache
            )
            if extracted is None:
                skipped += 1
                continue
            add_sample(extracted)
    return samples, skipped


def _resolve_split_spec(
    dataset_id: str | None,
    raw_path: str | None,
    fmt_override: str | None,
    label: str,
) -> tuple[str, str, str, str]:
    """Return (resolved_label, path, format, modality)."""
    if dataset_id:
        rec = db.require("dataset", dataset_id)
        return (rec["dataset_id"], rec["path"], rec["format"], rec.get("modality") or "llm")
    if raw_path:
        if not fmt_override:
            raise ToolError("args.invalid", f"format is required when specifying {label}_path directly.")
        return (Path(raw_path).name or label, raw_path, fmt_override, "")
    raise ToolError("args.invalid", f"Provide {label}_dataset_id or {label}_path.")


def _recommend_gpu_batches(
    *,
    modality: str,
    method: str,
    model_params_b: float,
    seq_len: int,
    target_effective_batch: int,
) -> list[dict]:
    defaults = catalog.MODALITIES[modality]["defaults"]
    lora_rank = int(defaults.get("lora_rank", 16))
    precision = "4bit" if method == "qlora_4bit" else str(defaults.get("precision", "bf16"))
    optimizer = "adamw_8bit" if method == "qlora_4bit" else "adamw"

    recs: list[dict] = []
    candidate_batches = [b for b in (16, 8, 4, 2, 1) if b <= max(1, target_effective_batch)]
    if 1 not in candidate_batches:
        candidate_batches.append(1)

    for gpu_gb in GPU_TIERS_GB:
        chosen = None
        chosen_est = None
        # Prefer comfortable fit (>= 10% headroom), then tight fit (>= 0 headroom).
        for min_headroom_ratio in (0.10, 0.0):
            for bs in candidate_batches:
                ga = max(1, math.ceil(target_effective_batch / bs))
                est = vram.estimate(
                    modality,
                    method,
                    model_params_b,
                    seq_len,
                    bs,
                    ga,
                    lora_rank,
                    precision,
                    True,
                    float(gpu_gb),
                    optimizer,
                )
                if est["fits"] and est["headroom_gb"] >= gpu_gb * min_headroom_ratio:
                    chosen = (bs, ga)
                    chosen_est = est
                    break
            if chosen is not None:
                break

        if chosen is not None and chosen_est is not None:
            bs, ga = chosen
            eff = bs * ga
            tight = chosen_est["headroom_gb"] < gpu_gb * 0.10
            status = "tight" if tight else "fit"
            note = (
                f"Fits {gpu_gb}GB: micro-batch {bs} x grad_accum {ga} (eff {eff}), "
                f"~{chosen_est['total_gb']:.2f} GB ({chosen_est['headroom_gb']:.2f} GB headroom)."
                if not tight
                else f"Tight fit on {gpu_gb}GB: micro-batch {bs} x grad_accum {ga} (eff {eff}), "
                f"~{chosen_est['total_gb']:.2f} GB; close background GPU apps."
            )
            recs.append({
                "gpu_vram_gb": gpu_gb,
                "fits": True,
                "status": status,
                "micro_batch_size": bs,
                "grad_accum": ga,
                "effective_batch_size": eff,
                "seq_len": int(seq_len),
                "grad_checkpointing": True,
                "estimated_vram_gb": float(chosen_est["total_gb"]),
                "headroom_gb": float(chosen_est["headroom_gb"]),
                "note": note,
            })
        else:
            bs = 1
            ga = max(1, target_effective_batch)
            est = vram.estimate(
                modality,
                method,
                model_params_b,
                seq_len,
                bs,
                ga,
                lora_rank,
                precision,
                True,
                float(gpu_gb),
                optimizer,
            )
            hint = "Lower max_seq_len or use qlora_4bit / smaller base model."
            if modality in ("llm", "vlm") and method != "qlora_4bit":
                qlora_est = vram.estimate(
                    modality,
                    "qlora_4bit",
                    model_params_b,
                    seq_len,
                    1,
                    ga,
                    lora_rank,
                    "4bit",
                    True,
                    float(gpu_gb),
                    "adamw_8bit",
                )
                if qlora_est["fits"]:
                    hint = f"Switch to qlora_4bit + adamw_8bit (~{qlora_est['total_gb']:.2f} GB fits {gpu_gb}GB)."
            recs.append({
                "gpu_vram_gb": gpu_gb,
                "fits": False,
                "status": "oom",
                "micro_batch_size": bs,
                "grad_accum": ga,
                "effective_batch_size": bs * ga,
                "seq_len": int(seq_len),
                "grad_checkpointing": True,
                "estimated_vram_gb": float(est["total_gb"]),
                "headroom_gb": float(est["headroom_gb"]),
                "note": f"OOM on {gpu_gb}GB (~{est['total_gb']:.2f} GB at seq {seq_len}). {hint}",
            })
    return recs


def dataset_split_audit(args: dict) -> dict:
    """Audit train vs val/test splits for exact/normalized leakage, token percentiles, and 12/24/48GB batch sizing."""
    train_label, train_path, train_fmt, train_mod = _resolve_split_spec(
        args.get("train_dataset_id"), args.get("train_path"), args.get("format"), "train"
    )
    eval_label, eval_path, eval_fmt, eval_mod = _resolve_split_spec(
        args.get("eval_dataset_id"), args.get("eval_path"), args.get("format") or train_fmt, "eval"
    )

    modality = args.get("modality") or train_mod or eval_mod
    if not modality:
        modality = next((mid for mid, spec in catalog.MODALITIES.items()
                         for m in spec["methods"] if train_fmt in m["formats"]
                         and (not args.get("method") or m["id"] == args["method"])), "llm")
    spec = catalog.MODALITIES[modality]
    method = args.get("method") or next(
        (m["id"] for m in spec["methods"] if train_fmt in m["formats"]), spec["methods"][0]["id"]
    )
    if not catalog.method_info(modality, method):
        raise ToolError("args.invalid", f"Unknown method {method} for modality {modality}.")

    model_params_b = float(args.get("model_params_b") or spec["defaults"]["model_params_b"])
    target_eff_batch = int(args.get("target_effective_batch") or 16)

    try:
        train_samples, train_skipped = _load_split_samples(train_path, train_fmt)
        eval_samples, eval_skipped = _load_split_samples(eval_path, eval_fmt)
    except OSError as exc:
        raise ToolError("dataset.read_error", f"Cannot read split: {exc}") from exc

    if not train_samples or not eval_samples:
        raise ToolError("dataset.no_data", "Both splits must contain at least one usable sample.")

    # Index training split exact & normalized hashes
    train_exact_full: set[str] = set()
    train_exact_prompt: set[str] = set()
    train_norm_full: set[str] = set()
    train_norm_prompt: set[str] = set()
    train_internal_dups = 0
    train_tokens: list[int] = []

    for prompt, full in train_samples:
        ef = _hash_text(full.strip())
        if ef in train_exact_full:
            train_internal_dups += 1
        train_exact_full.add(ef)
        train_exact_prompt.add(_hash_text(prompt.strip()))
        nf = _normalize_text(full)
        np_txt = _normalize_text(prompt)
        if nf:
            train_norm_full.add(_hash_text(nf))
        if np_txt:
            train_norm_prompt.add(_hash_text(np_txt))
        train_tokens.append(estimate_tokens(full))

    # Inspect eval split against train index
    eval_seen_full: set[str] = set()
    eval_internal_dups = 0
    eval_tokens: list[int] = []

    exact_sample_leaks = 0
    exact_prompt_leaks = 0
    normalized_sample_leaks = 0
    normalized_prompt_leaks = 0
    total_leaked_eval_rows = 0
    leak_examples: list[dict] = []

    for idx, (prompt, full) in enumerate(eval_samples, 1):
        ef = _hash_text(full.strip())
        if ef in eval_seen_full:
            eval_internal_dups += 1
        eval_seen_full.add(ef)
        ep = _hash_text(prompt.strip())
        nf = _normalize_text(full)
        np_txt = _normalize_text(prompt)
        nf_h = _hash_text(nf) if nf else ""
        np_h = _hash_text(np_txt) if np_txt else ""

        hit_ef = ef in train_exact_full
        hit_ep = ep in train_exact_prompt
        hit_nf = bool(nf_h and nf_h in train_norm_full)
        hit_np = bool(np_h and np_h in train_norm_prompt)

        if hit_ef:
            exact_sample_leaks += 1
        if hit_ep:
            exact_prompt_leaks += 1
        if hit_nf:
            normalized_sample_leaks += 1
        if hit_np:
            normalized_prompt_leaks += 1

        if hit_ef or hit_ep or hit_nf or hit_np:
            total_leaked_eval_rows += 1
            if len(leak_examples) < MAX_LEAK_EXAMPLES:
                if hit_ef:
                    kind = "exact_sample"
                elif hit_ep:
                    kind = "exact_prompt"
                elif hit_nf:
                    kind = "normalized_sample"
                else:
                    kind = "normalized_prompt"
                leak_examples.append({
                    "eval_index": idx,
                    "kind": kind,
                    "preview": prompt.replace("\n", " ")[:160],
                })

        eval_tokens.append(estimate_tokens(full))

    train_count = len(train_samples)
    eval_count = len(eval_samples)
    leakage_pct = round(100.0 * total_leaked_eval_rows / eval_count, 2) if eval_count else 0.0

    if total_leaked_eval_rows == 0:
        status = "warning" if train_skipped or eval_skipped else "clean"
    elif leakage_pct < 5.0:
        status = "warning"
    else:
        status = "leaked"

    train_sorted = sorted(train_tokens)
    eval_sorted = sorted(eval_tokens)
    all_sorted = sorted(train_tokens + eval_tokens)
    p50 = _percentile(all_sorted, 50.0)
    p95 = _percentile(all_sorted, 95.0)
    max_tok = all_sorted[-1] if all_sorted else 0
    mean_tok = round(sum(all_sorted) / len(all_sorted), 1) if all_sorted else 0.0

    rec_seq_len = (
        int(spec["defaults"]["max_seq_len"])
        if modality in ("diffusion", "audio_music")
        else _bucket_seq_len(p95, int(spec["defaults"]["max_seq_len"]))
    )

    gpu_recs = _recommend_gpu_batches(
        modality=modality,
        method=method,
        model_params_b=model_params_b,
        seq_len=rec_seq_len,
        target_effective_batch=target_eff_batch,
    )

    recommendations: list[str] = []
    if train_skipped or eval_skipped:
        recommendations.append(f"Skipped {train_skipped} train and {eval_skipped} eval rows. Validate both splits.")
    if total_leaked_eval_rows > 0:
        recommendations.append(
            f"Remove {total_leaked_eval_rows} leaked eval row(s) ({leakage_pct}%) before trusting validation loss."
        )
    if normalized_prompt_leaks > exact_prompt_leaks:
        diff = normalized_prompt_leaks - exact_prompt_leaks
        recommendations.append(
            f"{diff} additional prompt leak(s) matched only after case/punctuation normalization; deduplicate normalized keys."
        )
    if train_internal_dups > 0:
        recommendations.append(f"Deduplicate {train_internal_dups} exact duplicate row(s) inside the training split.")
    if eval_internal_dups > 0:
        recommendations.append(f"Deduplicate {eval_internal_dups} exact duplicate row(s) inside the eval split.")
    if max_tok > rec_seq_len and modality not in ("diffusion", "audio_music"):
        recommendations.append(
            f"Longest sample is ~{max_tok} tokens vs recommended max_seq_len {rec_seq_len} (covers p95={p95}); long outliers will truncate."
        )
    if not recommendations:
        recommendations.append(
            f"Zero train/eval leakage detected across {train_count} train and {eval_count} eval samples."
        )

    return {
        "train_split": train_label,
        "eval_split": eval_label,
        "train_format": train_fmt,
        "eval_format": eval_fmt,
        "modality": modality,
        "method": method,
        "model_params_b": round(model_params_b, 3),
        "status": status,
        "train_count": train_count,
        "eval_count": eval_count,
        "train_skipped": train_skipped,
        "eval_skipped": eval_skipped,
        "train_internal_duplicates": train_internal_dups,
        "eval_internal_duplicates": eval_internal_dups,
        "exact_sample_leaks": exact_sample_leaks,
        "exact_prompt_leaks": exact_prompt_leaks,
        "normalized_sample_leaks": normalized_sample_leaks,
        "normalized_prompt_leaks": normalized_prompt_leaks,
        "total_leaked_eval_rows": total_leaked_eval_rows,
        "leakage_pct": leakage_pct,
        "leak_examples": leak_examples,
        "token_stats": {
            "p50": p50,
            "p95": p95,
            "max": max_tok,
            "mean": mean_tok,
            "train_p50": _percentile(train_sorted, 50.0),
            "train_p95": _percentile(train_sorted, 95.0),
            "train_max": train_sorted[-1] if train_sorted else 0,
            "eval_p50": _percentile(eval_sorted, 50.0),
            "eval_p95": _percentile(eval_sorted, 95.0),
            "eval_max": eval_sorted[-1] if eval_sorted else 0,
            "recommended_max_seq_len": rec_seq_len,
        },
        "gpu_recommendations": gpu_recs,
        "recommendations": recommendations[:10],
    }


def _finite_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            return float(val) if math.isfinite(val) else None
        except OverflowError:
            return None
    return None


def _load_run_recipe(record: dict, run_dir: Path) -> dict:
    cfg_path = run_dir / "config.json"
    if cfg_path.is_file() and not cfg_path.is_symlink():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("recipe"), dict):
                return cfg["recipe"]
        except (OSError, ValueError, RecursionError):
            pass
    if record.get("recipe_id"):
        saved = db.get("recipe", record["recipe_id"])
        if isinstance(saved, dict):
            return saved
    return {
        "modality": record.get("modality", ""),
        "method": record.get("method", ""),
        "base_model": record.get("base_model", ""),
        "dataset_id": record.get("dataset_id", ""),
    }


def _format_hp_value(val: object) -> str:
    if val is None or val == "":
        return "—"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float):
        if val == 0.0:
            return "0"
        return str(int(val)) if val.is_integer() else str(val)
    return str(val)


def run_compare(args: dict, telemetry_fn) -> dict:
    """Side-by-side comparison of 2..6 saved training runs: hyperparam diffs, best loss deltas, and winner summary."""
    raw_ids = args.get("run_ids") or []
    if len(raw_ids) < 2 or len(raw_ids) > 6:
        raise ToolError("args.invalid", "run_ids must contain between 2 and 6 saved run IDs.")
    seen: set[str] = set()
    run_ids: list[str] = []
    for rid in raw_ids:
        cleaned = str(rid or "").strip()
        if not cleaned:
            raise ToolError("args.invalid", "run_ids must not contain empty strings.")
        if cleaned in seen:
            raise ToolError("args.invalid", f"Duplicate run_id in comparison: {cleaned}")
        seen.add(cleaned)
        run_ids.append(cleaned)

    primary_req = str(args.get("primary_metric") or "auto")
    run_entries: list[dict] = []
    hyperparams_per_run: list[dict[str, str]] = []

    for rid in run_ids:
        record = db.require("run", rid)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", rid):
            raise ToolError("args.invalid", "Invalid run ID.")
        run_dir = paths.runs_dir() / rid
        if any(paths.has_symlink_in_chain(str(run_dir / name)) for name in ("config.json", "telemetry.jsonl")):
            raise ToolError("path.symlink_escape", "Run files and directories must not be links.")
        recipe = _load_run_recipe(record, run_dir)
        points = telemetry_fn(run_dir)

        best_train = None
        best_train_step = 0
        final_train = None
        best_eval = None
        best_eval_step = 0
        final_eval = None
        peak_vram = None
        current_step = 0
        total_steps = int(record.get("total_steps") or 0)
        first_ts = None
        last_ts = None

        for row in points:
            step_value = _finite_float(row.get("step", 0))
            if step_value is None or not step_value.is_integer() or step_value < 0:
                continue
            step = int(step_value)
            if step > current_step:
                current_step = step
            ts = _finite_float(row.get("ts"))
            if ts is not None:
                first_ts = ts if first_ts is None else min(first_ts, ts)
                last_ts = ts if last_ts is None else max(last_ts, ts)
            tot = _finite_float(row.get("total_steps"))
            if tot is not None and tot > 0:
                total_steps = int(tot)
            tl = _finite_float(row.get("train_loss"))
            if tl is not None:
                final_train = tl
                if best_train is None or tl < best_train:
                    best_train = tl
                    best_train_step = step
            el = _finite_float(row.get("eval_loss"))
            if el is not None:
                final_eval = el
                if best_eval is None or el < best_eval:
                    best_eval = el
                    best_eval_step = step
            vg = _finite_float(row.get("vram_gb"))
            if vg is not None:
                peak_vram = vg if peak_vram is None else max(peak_vram, vg)

        pct = (
            100.0
            if record.get("status") == "completed"
            else round(min(100.0, 100.0 * current_step / max(1, total_steps)), 1)
        )
        created = _finite_float(record.get("created_at"))
        finished = _finite_float(record.get("finished_at"))
        if created is not None and finished is not None and finished >= created:
            duration_s = round(finished - created, 2)
        elif first_ts is not None and last_ts is not None and last_ts >= first_ts:
            duration_s = round(last_ts - first_ts, 2)
        else:
            duration_s = 0.0

        entry: dict = {
            "run_id": rid,
            "name": str(record.get("name") or rid),
            "status": str(record.get("status") or "unknown"),
            "mode": str(record.get("mode") or "dry_run"),
            "modality": str(record.get("modality") or recipe.get("modality") or ""),
            "method": str(record.get("method") or recipe.get("method") or ""),
            "base_model": str(record.get("base_model") or recipe.get("base_model") or ""),
            "current_step": current_step,
            "total_steps": total_steps,
            "progress_pct": pct,
            "duration_seconds": duration_s,
            "is_winner": False,
        }
        if best_train is not None:
            entry["best_train_loss"] = best_train
            entry["best_train_step"] = best_train_step
        if final_train is not None:
            entry["final_train_loss"] = final_train
        if best_eval is not None:
            entry["best_eval_loss"] = best_eval
            entry["best_eval_step"] = best_eval_step
        if final_eval is not None:
            entry["final_eval_loss"] = final_eval
        if best_eval is not None and best_train is not None:
            entry["eval_gap"] = round(best_eval - best_train, 6)
        if peak_vram is not None:
            entry["peak_vram_gb"] = round(peak_vram, 2)

        run_entries.append(entry)

        bs = recipe.get("batch_size")
        ga = recipe.get("grad_accum")
        eff_bs = int(bs) * int(ga) if isinstance(bs, int) and isinstance(ga, int) else None
        hp_map = {
            "modality": _format_hp_value(recipe.get("modality") or record.get("modality")),
            "method": _format_hp_value(recipe.get("method") or record.get("method")),
            "base_model": _format_hp_value(recipe.get("base_model") or record.get("base_model")),
            "dataset_id": _format_hp_value(recipe.get("dataset_id") or record.get("dataset_id")),
            "lora_rank": _format_hp_value(recipe.get("lora_rank")),
            "lora_alpha": _format_hp_value(recipe.get("lora_alpha")),
            "lora_dropout": _format_hp_value(recipe.get("lora_dropout")),
            "learning_rate": _format_hp_value(recipe.get("learning_rate")),
            "lr_scheduler": _format_hp_value(recipe.get("lr_scheduler")),
            "optimizer": _format_hp_value(recipe.get("optimizer")),
            "precision": _format_hp_value(recipe.get("precision")),
            "batch_size": _format_hp_value(bs),
            "grad_accum": _format_hp_value(ga),
            "effective_batch_size": _format_hp_value(eff_bs),
            "max_seq_len": _format_hp_value(recipe.get("max_seq_len")),
            "epochs": _format_hp_value(recipe.get("epochs")),
            "max_steps": _format_hp_value(recipe.get("max_steps")),
            "grad_checkpointing": _format_hp_value(recipe.get("grad_checkpointing")),
        }
        hyperparams_per_run.append(hp_map)

    # Hyperparameter diffs & shared settings
    hyperparam_diffs: list[dict] = []
    shared_hyperparams: list[dict] = []
    for key in COMPARE_HYPERPARAMS:
        vals = [hp[key] for hp in hyperparams_per_run]
        if len(set(vals)) > 1:
            hyperparam_diffs.append({"param": key, "values": vals})
        elif vals[0] != "—":
            shared_hyperparams.append({"param": key, "value": vals[0]})

    # Determine ranking metric
    eval_present = sum(1 for e in run_entries if "best_eval_loss" in e)
    train_present = sum(1 for e in run_entries if "best_train_loss" in e)
    if primary_req == "eval_loss":
        metric_used = "best_eval_loss"
    elif primary_req == "train_loss":
        metric_used = "best_train_loss"
    else:
        metric_used = "best_eval_loss" if eval_present >= 2 or (eval_present > 0 and train_present == 0) else "best_train_loss"

    ranked = [
        (e[metric_used], 0 if e["status"] == "completed" else 1, idx, e)
        for idx, e in enumerate(run_entries)
        if metric_used in e
    ]
    ranked.sort(key=lambda item: (item[0], item[1], item[2]))

    metric_deltas: dict = {"metric_used": metric_used}
    winner: dict = {"run_id": "", "name": "", "metric": metric_used, "summary": ""}

    if ranked:
        best_val = ranked[0][0]
        worst_val = ranked[-1][0]
        win_entry = ranked[0][3]
        win_entry["is_winner"] = True

        for e in run_entries:
            if metric_used in e:
                delta = e[metric_used] - best_val
                e["delta_vs_best"] = delta
                if best_val > 0:
                    e["delta_vs_best_pct"] = round(100.0 * delta / best_val, 2)
                else:
                    e["delta_vs_best_pct"] = 0.0

        spread = worst_val - best_val
        metric_deltas["best_value"] = best_val
        metric_deltas["worst_value"] = worst_val
        metric_deltas["spread"] = spread
        if best_val > 0:
            metric_deltas["spread_pct"] = round(100.0 * spread / best_val, 2)

        winner["run_id"] = win_entry["run_id"]
        winner["name"] = win_entry["name"]
        winner["value"] = best_val
        diff_names = [d["param"] for d in hyperparam_diffs[:5]]
        diff_clause = f" Differs on: {', '.join(diff_names)}." if diff_names else " Identical hyperparameters across compared runs."

        if len(ranked) >= 2:
            second_val, _, _, second_entry = ranked[1]
            margin = second_val - best_val
            margin_pct = round(100.0 * margin / second_val, 2) if second_val > 0 else 0.0
            winner["runner_up_run_id"] = second_entry["run_id"]
            winner["margin"] = margin
            winner["margin_pct"] = margin_pct
            if margin == 0:
                winner["summary"] = (
                    f"{win_entry['name']} ({win_entry['run_id']}) tied for lowest {metric_used} "
                    f"at {best_val:.4f} with {second_entry['run_id']}.{diff_clause}"
                )
            else:
                winner["summary"] = (
                    f"{win_entry['name']} ({win_entry['run_id']}) leads on {metric_used} "
                    f"({best_val} vs {second_val}, {margin_pct:.1f}% lower than {second_entry['run_id']})."
                    f"{diff_clause}"
                )
        else:
            winner["summary"] = (
                f"{win_entry['name']} ({win_entry['run_id']}) is the only compared run with {metric_used} "
                f"({best_val:.4f}).{diff_clause}"
            )
    else:
        winner["summary"] = f"No {metric_used} telemetry recorded yet for the selected runs."

    return {
        "run_order": run_ids,
        "metric_used": metric_used,
        "runs": run_entries,
        "hyperparam_diffs": hyperparam_diffs,
        "shared_hyperparams": shared_hyperparams,
        "metric_deltas": metric_deltas,
        "winner": winner,
    }
