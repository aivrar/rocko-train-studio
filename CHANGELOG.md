# Changelog

All notable releases of **Rocko Train Studio** are documented here.

## `v0.2.6`

- **Split Audit Accuracy, UI & CI:** Fixed VLM image and operator false-positive leakage reports in `dataset_split_audit`, fixed `[hidden]` CSS precedence, added strict Content-Security-Policy enforcement, and enabled automated Linux Python 3.13 & 3.14 `pytest` CI.

## `v0.2.5`

- **Train / Val Split Leakage Audit (`dataset_split_audit`):** Pure-stdlib exact & normalized prompt/sample leakage detector across all 13 dataset formats, token-length p50/p95/max percentiles, and safe `12GB / 24GB / 48GB` micro-batch & gradient-accumulation recommendations with 1-click Builder apply.
- **Side-by-Side Run Comparison (`run_compare`):** Compare 2–6 saved training runs in Canvas or chat with hyperparameter diffs, shared settings, best eval/train loss deltas, and winner summary (`17` tools total).

## `v0.2.3`

- **Hardened Path, Symlink & Remote-Code Guardrails:** Strict `safe_path()` validation across `acestep_checkpoint`, `acestep_project_root`, `ROCKO_LLAMA_CPP_DIR`, full `vlm_jsonl` image lists, generated trainer `resolve()`, and `resume` re-validation; `trust_remote_code=True` disabled by default.
- **Cross-Platform Host Context & SQLite WAL:** Full Windows + Linux/WSL worker supervision, `ROCKO_APP_DIR`/`AR_STATE_ROOT`/`context` portable root derivation, `gpu.use` gate on `run_control`, cancel-safe checkpoint protection, and SQLite WAL (`busy_timeout=30000`).
- **Zero-Execution Static GGUF Safety Scanner (`gguf_safety_check`) & AnyFlow 4-Step Distillation:** Bounded GGUF v2/v3 Jinja2 SSTI scanner (`15` tools total) inside the Exports & Deploy panel and AnyFlow 4-step diffusion distillation schedule.
