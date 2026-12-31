---
name: rocko-train-studio
description: "Validate and audit multimodal training splits (leakage detection, token percentiles, 12/24/48 GB batch sizing), estimate VRAM, dry-run and launch local recipes, compare 2-6 runs side by side, scan GGUF safety, and evaluate or export adapters."
---

# Rocko Train Studio (`v0.2.5`)

## Tool Side-Effect Matrix

| Tool | Permissions | Read-Only? | Side Effects & Concurrency |
| --- | --- | --- | --- |
| `runtime_status` | `data.read` | Yes | Probes shared ML Python, installed packages, GPU/VRAM, and portable cache folders. Installs nothing. |
| `catalog_presets` | `data.read` | Yes | Returns 7 modalities, 23 methods, 13 dataset formats, and hardware-agnostic defaults. |
| `gguf_safety_check` | `data.read` | Yes | Static GGUF v2/v3 header and metadata scanner for unsafe Jinja/SSTI/code payloads without executing templates. |
| `vram_estimate` | `data.read` | Yes | Pure-Python analytical VRAM breakdown (weights, optimizer, gradients, activations, headroom). |
| `dataset_list` | `data.read` | Yes | Lists registered datasets and optimistic `revision` numbers from SQLite. |
| `dataset_validate` | `data.read` | Yes | Validates a registered dataset or path+format for schema errors, missing media, and sample previews without writing. |
| `dataset_split_audit` | `data.read`, `workspace.read` | Yes | Audits train vs val/test splits for exact & normalized prompt/sample leakage, internal duplicates, token-length p50/p95/max percentiles, and safe `12/24/48 GB` micro-batch / grad-accum settings. Never modifies files. |
| `dataset_register` | `data.read`, `data.write` | **No** | Registers a local dataset or writes starter `sample_rows` under `models/hf_datasets/<slug>/`; requires `expected_revision` on updates (`apps.revision_conflict`). |
| `dataset_delete` | `data.read`, `data.write` | **No** | Deletes registration (`expected_revision` required); refuses if referenced by recipes or active runs; `delete_files: true` only removes app-created folders. |
| `recipe_list` | `data.read` | Yes | Lists saved training recipes and current revisions. |
| `recipe_save` | `data.read`, `data.write` | **No** | Creates/updates a recipe in SQLite (`expected_revision` required on update); rejects `trust_remote_code: true` and unsafe paths. |
| `preflight` | `data.read` | Yes | Checks recipe paths, disk free space, dataset validity, shared ML packages, and VRAM fit without launching a job. |
| `run_list` | `data.read`, `data.write` | Reconciles dead PIDs when writable | Lists training runs with status, progress, loss history, and revisions. |
| `run_compare` | `data.read` | Yes | Side-by-side comparison of 2–6 saved runs: hyperparameter diffs, shared settings, best eval/train loss deltas, and winner summary. |
| `run_start` | `data.read`, `data.write`, `network`, `gpu.use` | **No (GPU/Worker)** | Generates reproducible `train_script.py` + `config.json` and launches a detached worker (`dry_run` synthetic verification or `live` GPU training). |
| `run_control` | `data.read`, `data.write`, `network`, `gpu.use` | Read-only for `read_logs`; **mutating** for `pause\|resume\|cancel\|delete` | `read_logs` streams worker logs & telemetry; mutating actions require `expected_revision` and re-validate datasets before `resume`. |
| `artifact_export` | `data.read`, `data.write`, `network`, `gpu.use` | Read-only for `list`; **mutating** otherwise | Lists adapters, merges SafeTensors, exports GGUF LoRA, registers ACE-Step LoRAs, or runs base-vs-adapter `eval_smoke`. |

## Co-Drive Workflow (Pilot, Audit, Train & Compare)

1. **Probe runtime & safety first:** Call `runtime_status` for shared Python packages and free GPU memory, and `catalog_presets` for the target modality. For any local GGUF file run `gguf_safety_check` and stop on suspicious metadata. Keep `trust_remote_code` false.
2. **Validate & audit splits before training:** Inspect `dataset_list`, validate candidates via `dataset_validate`, register with `dataset_register`, and run `dataset_split_audit` across your train and val/test splits:
   - Fix any `exact_sample_leaks`, `exact_prompt_leaks`, `normalized_sample_leaks`, or `normalized_prompt_leaks` (`status == "clean"` target before trusting validation loss).
   - Use `token_stats.recommended_max_seq_len` (derived from token p95) and the `12 / 24 / 48 GB` `gpu_recommendations` (`micro_batch_size`, `grad_accum`) to avoid silent OOMs or excessive truncation.
3. **Estimate VRAM & dry-run first:** Confirm memory headroom with `vram_estimate`, save the recipe via `recipe_save` (passing `expected_revision` on updates), run `preflight` in `dry_run` mode, then launch `run_start` (`mode: "dry_run"`) to verify script compilation and telemetry flow. Remember: dry-run loss is synthetic.
4. **Launch live trials & compare (`run_compare`):** With user authorization for GPU time and model downloads, repeat `preflight` and `run_start` in `live` mode. Change one hyperparameter per trial (e.g., `learning_rate` or `lora_rank`), then invoke `run_compare` on 2–6 `run_ids` to inspect `hyperparam_diffs`, `best_eval_loss` / `best_train_loss` deltas, and the `winner.summary`.
5. **Handle concurrency & read-only contexts:** Refresh revisions after `apps.revision_conflict` instead of replaying stale payloads. In read-only contexts, use only read-only tools (`runtime_status`, `catalog_presets`, `gguf_safety_check`, `vram_estimate`, `dataset_list`, `dataset_validate`, `dataset_split_audit`, `recipe_list`, `preflight`, `run_compare`, `run_control(read_logs)`, `artifact_export(list)`).
6. **Verify & export:** On completion run `artifact_export` (`action: "list"` then `"eval_smoke"` on a held-out prompt). Preview merge/GGUF conversion with `dry_run: true` before executing live exports. Keep `delete_files: false` unless explicitly authorized.

## Role Guidance & Engineering Lessons

- **Data Engineer:** Runs `dataset_validate` and `dataset_split_audit`. Eliminates normalized prompt leakage (case/whitespace/punctuation variants) and internal duplicates so eval metrics reflect real generalization.
- **ML Training Engineer:** Runs `vram_estimate`, `recipe_save`, `preflight`, `run_start`, `run_control`, and `run_compare`. Uses controlled single-variable sweeps and inspects `eval_gap` (`best_eval_loss - best_train_loss`) to spot overfitting early.
- **Strict Portable Confinement:** All paths are confined to datasets/models/data/explicit workspace roots off `C:` (`C:`, `/mnt/c`, `..`, bare `E:`, denied segments such as `secrets`/`.env*`/`.git`/`guardian-state`, and symlinks are rejected). Subprocess environments strip host secrets via an explicit allow-list.

## Input Reference

Send one closed JSON object per call (`additionalProperties: false`). A question mark marks an optional key; omit question marks on the wire. Empty braces mean no inputs.

### runtime_status

Probe the shared ML Python, packages, GPU/VRAM and cache folders. Installs nothing.

`{}`

### catalog_presets

Modalities, methods, dataset formats and hardware-agnostic defaults.

`{modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls}`

### gguf_safety_check

Validate GGUF header and scan metadata strings for unsafe template or code payloads without executing them.

`{path:text≤1000}`

### vram_estimate

Analytical VRAM estimate. `seq_len` is tokens, frames, or pixels for diffusion.

`{modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, method?:qlora_4bit|lora|dora|lora_plus|full_sft|cpt|dpo|orpo|grpo|acestep_peft_lora|acestep_lycoris_lokr|chatterbox_lora|coqui_tts_finetune|tts_lora_generic|whisper_lora_8bit|whisper_lora_bf16|diffusers_lora|lycoris_loha|lycoris_lokr|dreambooth_lora|embedding_contrastive_lora|reranker_lora|sequence_cls_lora, model_params_b?:number 0.01..1000, seq_len?:integer 16..1000000, batch_size?:integer 1..512, grad_accum?:integer 1..512, lora_rank?:integer 1..512, precision?:4bit|8bit|bf16|fp16|fp32, grad_checkpointing?:boolean, gpu_vram_gb?:number 1..1024, optimizer?:adamw|adamw_8bit|lion}`

### dataset_list

List registered datasets.

`{modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls}`

### dataset_register

Register a dataset file/folder, or create a starter dataset from `sample_rows` (one JSON row per string).

`{dataset_id?:text≤64, name:text≤120, modality:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, format:chatml_jsonl|sharegpt_jsonl|alpaca_jsonl|plain_text|preference_jsonl|grpo_jsonl|vlm_jsonl|acestep_folder|audio_transcript_jsonl|ljspeech|image_caption_folder|pairs_jsonl|classification_jsonl, path?:text≤1000, sample_rows?:[text≤8000]≤500, expected_revision?:integer 0..9007199254740991}`

### dataset_validate

Validate a registered dataset, or a path with a format, without changing it.

`{dataset_id?:text≤64, path?:text≤1000, format?:chatml_jsonl|sharegpt_jsonl|alpaca_jsonl|plain_text|preference_jsonl|grpo_jsonl|vlm_jsonl|acestep_folder|audio_transcript_jsonl|ljspeech|image_caption_folder|pairs_jsonl|classification_jsonl}`

### dataset_split_audit

Audit train vs val/test splits for exact & normalized leakage, token-length p50/p95/max percentiles, and `12/24/48 GB` GPU micro-batch and grad-accum recommendations.

`{train_dataset_id?:text≤64, eval_dataset_id?:text≤64, train_path?:text≤1000, eval_path?:text≤1000, format?:chatml_jsonl|sharegpt_jsonl|alpaca_jsonl|plain_text|preference_jsonl|grpo_jsonl|vlm_jsonl|acestep_folder|audio_transcript_jsonl|ljspeech|image_caption_folder|pairs_jsonl|classification_jsonl, modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, method?:..., model_params_b?:number 0.01..1000, target_effective_batch?:integer 1..512}`

### dataset_delete

Delete a registration; `delete_files` only removes app-created folders.

`{dataset_id:text≤64, expected_revision:integer 0..9007199254740991, delete_files?:boolean}`

### recipe_list

List saved training recipes.

`{}`

### recipe_save

Create a recipe, or update one with `recipe_id` and `expected_revision`.

`{recipe_id?:text≤64, expected_revision?:integer 0..9007199254740991, name?:text≤120, modality?:..., method?:..., base_model?:text≤500, dataset_id?:text≤64, output_slug?:text≤64, lora_rank?:integer 1..512, lora_alpha?:integer 1..1024, lora_dropout?:number 0..0.9, target_modules?:[text≤120]≤64, learning_rate?:number 0..1, lr_scheduler?:linear|cosine|constant|constant_with_warmup, epochs?:integer 1..10000, max_steps?:integer 0..10000000, batch_size?:integer 1..512, grad_accum?:integer 1..512, max_seq_len?:integer 16..1000000, precision?:bf16|fp16|fp32, optimizer?:adamw|adamw_8bit|lion, grad_checkpointing?:boolean, save_steps?:integer 1..1000000, eval_steps?:integer 1..1000000, trigger_word?:text≤120, model_params_b?:number 0.01..1000, gpu_vram_gb?:number 1..1024, method_options?:{...}}`

### preflight

Check a `recipe_id` or inline recipe: paths, disk, dataset, packages, VRAM.

`{recipe_id?:text≤64, mode?:live|dry_run, …}` where … includes every optional key from `name` through `method_options` in `recipe_save`.

### run_start

Start a detached run. `dry_run` (default) checks the pipeline with synthetic telemetry; `live` trains and may download the base model.

`{recipe_id:text≤64, mode?:live|dry_run}`

### run_list

List runs with status, progress and loss history.

`{status?:queued|preparing|running|paused|completed|failed|cancelled, limit?:integer 1..40}`

### run_control

`pause`, `resume`, `cancel`, `read_logs` or `delete` a run. All but `read_logs` need `expected_revision`.

`{run_id:text≤64, action:pause|resume|cancel|read_logs|delete, expected_revision?:integer 0..9007199254740991, delete_files?:boolean, tail?:integer 1..200}`

### run_compare

Side-by-side comparison of 2 to 6 saved training runs showing hyperparameter diffs, best loss/metric deltas, and winner summary.

`{run_ids:[text≤64]≤6, primary_metric?:auto|eval_loss|train_loss}`

### artifact_export

List adapters, merge, export GGUF LoRA, register for ACE-Step, or smoke-check an adapter.

`{action:list|merge_safetensors|export_gguf_lora|register_acestep|eval_smoke, run_id?:text≤64, adapter_path?:text≤1000, base_model?:text≤500, output_slug?:text≤64, prompt?:text≤2000, dry_run?:boolean}`
