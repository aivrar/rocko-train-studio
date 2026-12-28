---
name: rocko-train-studio
description: "Validate multimodal training data, estimate VRAM, dry-run and launch local recipes, and evaluate or export adapters."
---

# Rocko Train Studio

## Pilot a language adapter

1. Check runtime_status for shared Python packages and free GPU memory. Read catalog_presets for llm. Match qlora_4bit with compatible chat data or dpo with preference pairs. Validate rights and remove private examples. For any GGUF input run gguf_safety_check and stop on suspicious metadata. Keep trust_remote_code false.
2. Inspect dataset_list for duplicates. Use dataset_validate with path and format before dataset_register, or supply sample_rows as individually serialized JSON strings for a starter set. Revalidate by saved dataset_id. Repair malformed rows and inspect role order, empty responses and train versus evaluation overlap. Use the dataset revision for updates.
3. Estimate with vram_estimate using the actual model size and context. For a single GPU, batch_size 2 and grad_accum 8 yield 16 examples per update. If tight, try 1 and 16, then reduce sequence length or enable checkpointing. Reserve headroom for evaluation. Quantized loading and recipe compute precision are separate choices.
4. Check recipe_list. A sample recipe_save payload after replacing placeholders is
```json
{"name":"Chat pilot","modality":"llm","method":"qlora_4bit","base_model":"<approved model>","dataset_id":"<validated ID>","output_slug":"chat-pilot","batch_size":1,"grad_accum":16,"max_seq_len":1024,"precision":"bf16","max_steps":50}
```
Use supported precision. Preflight the saved ID in dry_run mode, then use run_start in the same mode. Check run_list and read_logs. Synthetic loss cannot measure learning.
5. With approval for compute and any downloads, repeat preflight and launch in live mode. Reconcile lost responses against run_list. Pause on nonfinite loss and inspect a short log tail. Refresh revisions after conflicts. For changed settings save a new trial and repeat checks.
6. On completion use artifact_export with list, then eval_smoke with a held-out prompt. Preview export with dry_run true before an authorized merge or conversion. Verify the output against its intended base. For music adapters check ACE-Step compatibility before registration. Keep delete_files false for cleanup unless separately authorized and check recipe dependencies before dataset_delete.

## Input reference

Send one closed JSON object per call. In the signatures below, a question mark marks an optional key. All other keys are required. Omit the question marks on the wire. Brackets denote arrays, ≤ limits item or character counts, two dots give inclusive bounds and vertical bars separate choices. Send enum labels as strings and numeric resolutions as integers. Empty braces mean no inputs.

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

Analytical VRAM estimate. seq_len is tokens, frames, or pixels for diffusion.

`{modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, method?:qlora_4bit|lora|dora|lora_plus|full_sft|cpt|dpo|orpo|grpo|acestep_peft_lora|acestep_lycoris_lokr|chatterbox_lora|coqui_tts_finetune|tts_lora_generic|whisper_lora_8bit|whisper_lora_bf16|diffusers_lora|lycoris_loha|lycoris_lokr|dreambooth_lora|embedding_contrastive_lora|reranker_lora|sequence_cls_lora, model_params_b?:number 0.01..1000, seq_len?:integer 16..1000000, batch_size?:integer 1..512, grad_accum?:integer 1..512, lora_rank?:integer 1..512, precision?:4bit|8bit|bf16|fp16|fp32, grad_checkpointing?:boolean, gpu_vram_gb?:number 1..1024, optimizer?:adamw|adamw_8bit|lion}`

### dataset_list

List registered datasets.

`{modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls}`

### dataset_register

Register a dataset file/folder, or create a starter dataset from sample_rows (one JSON row per string).

`{dataset_id?:text≤64, name:text≤120, modality:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, format:chatml_jsonl|sharegpt_jsonl|alpaca_jsonl|plain_text|preference_jsonl|grpo_jsonl|vlm_jsonl|acestep_folder|audio_transcript_jsonl|ljspeech|image_caption_folder|pairs_jsonl|classification_jsonl, path?:text≤1000, sample_rows?:[text≤8000]≤500, expected_revision?:integer 0..9007199254740991}`

### dataset_validate

Validate a registered dataset, or a path with a format, without changing it.

`{dataset_id?:text≤64, path?:text≤1000, format?:chatml_jsonl|sharegpt_jsonl|alpaca_jsonl|plain_text|preference_jsonl|grpo_jsonl|vlm_jsonl|acestep_folder|audio_transcript_jsonl|ljspeech|image_caption_folder|pairs_jsonl|classification_jsonl}`

### dataset_delete

Delete a registration; delete_files only removes app-created folders.

`{dataset_id:text≤64, expected_revision:integer 0..9007199254740991, delete_files?:boolean}`

### recipe_list

List saved training recipes.

`{}`

### recipe_save

Create a recipe, or update one with recipe_id and expected_revision.

`{recipe_id?:text≤64, expected_revision?:integer 0..9007199254740991, name?:text≤120, modality?:llm|vlm|audio_music|tts_voice|asr_whisper|diffusion|embedding_cls, method?:qlora_4bit|lora|dora|lora_plus|full_sft|cpt|dpo|orpo|grpo|acestep_peft_lora|acestep_lycoris_lokr|chatterbox_lora|coqui_tts_finetune|tts_lora_generic|whisper_lora_8bit|whisper_lora_bf16|diffusers_lora|lycoris_loha|lycoris_lokr|dreambooth_lora|embedding_contrastive_lora|reranker_lora|sequence_cls_lora, base_model?:text≤500, dataset_id?:text≤64, output_slug?:text≤64, lora_rank?:integer 1..512, lora_alpha?:integer 1..1024, lora_dropout?:number 0..0.9, target_modules?:[text≤120]≤64, learning_rate?:number 0..1, lr_scheduler?:linear|cosine|constant|constant_with_warmup, epochs?:integer 1..10000, max_steps?:integer 0..10000000, batch_size?:integer 1..512, grad_accum?:integer 1..512, max_seq_len?:integer 16..1000000, precision?:bf16|fp16|fp32, optimizer?:adamw|adamw_8bit|lion, grad_checkpointing?:boolean, save_steps?:integer 1..1000000, eval_steps?:integer 1..1000000, trigger_word?:text≤120, model_params_b?:number 0.01..1000, gpu_vram_gb?:number 1..1024, method_options?:{train_vision_projector?:boolean, trust_remote_code?:boolean, weight_decompose?:boolean, lora_plus_ratio?:number 1..128, dpo_beta?:number 0..10, orpo_lambda?:number 0..10, group_size?:integer 2..16, max_new_tokens?:integer 1..4096, lokr_linear_dim?:integer 1..100000, lokr_linear_alpha?:number 0..100000, lokr_factor?:integer -1..1024, training_shift?:number 0.1..20, acestep_checkpoint?:text≤500, acestep_project_root?:text≤500, language?:text≤20, task?:transcribe|translate, eval_split?:number 0..0.5, resolution?:integer 256..2048, loss_type?:infonce|triplet|cosine, temperature?:number 0.001..10, audio_token_offset?:integer 0..10000000, distillation_preset?:anyflow_fast_steps}}`

### preflight

Check a recipe_id or inline recipe: paths, disk, dataset, packages, VRAM.

`{recipe_id?:text≤64, mode?:live|dry_run, …}` where … includes every optional key from `name` through `method_options` in `recipe_save`

### run_start

Start a detached run. dry_run (default) checks the pipeline with synthetic telemetry; live trains and may download the base model.

`{recipe_id:text≤64, mode?:live|dry_run}`

### run_list

List runs with status, progress and loss history.

`{status?:queued|preparing|running|paused|completed|failed|cancelled, limit?:integer 1..40}`

### run_control

pause, resume, cancel, read_logs or delete a run. All but read_logs need expected_revision.

`{run_id:text≤64, action:pause|resume|cancel|read_logs|delete, expected_revision?:integer 0..9007199254740991, delete_files?:boolean, tail?:integer 1..200}`

### artifact_export

List adapters, merge, export GGUF LoRA, register for ACE-Step, or smoke-check an adapter.

`{action:list|merge_safetensors|export_gguf_lora|register_acestep|eval_smoke, run_id?:text≤64, adapter_path?:text≤1000, base_model?:text≤500, output_slug?:text≤64, prompt?:text≤2000, dry_run?:boolean}`
