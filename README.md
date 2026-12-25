# Rocko Train Studio

Tier 2 Agent Rocko app for local model and adapter training. It reuses Agent Rocko's shared
PyTorch/CUDA environment and installs nothing.

## Modalities and methods

| Modality | Methods | Dataset formats |
|---|---|---|
| `llm` | qlora_4bit, lora, dora, lora_plus, full_sft, cpt, dpo, orpo, grpo | chatml / sharegpt / alpaca / plain_text / preference / grpo JSONL |
| `vlm` | qlora_4bit, lora, dora | vlm_jsonl |
| `audio_music` | acestep_peft_lora, acestep_lycoris_lokr | acestep_folder |
| `tts_voice` | chatterbox_lora, coqui_tts_finetune, tts_lora_generic | audio_transcript_jsonl, ljspeech |
| `asr_whisper` | whisper_lora_8bit, whisper_lora_bf16 | audio_transcript_jsonl |
| `diffusion` | diffusers_lora, lycoris_loha, lycoris_lokr, dreambooth_lora | image_caption_folder |
| `embedding_cls` | embedding_contrastive_lora, reranker_lora, sequence_cls_lora | pairs / classification JSONL |

`catalog_presets` returns the format of each dataset type and the RTX 3090 24 GB defaults.

## Storage

Everything is written under `/var/lib/agent-rocko`. Input paths may also be on `E:` (`/mnt/e`).
`C:`, other drives, `..`, control characters and symlink escapes are refused.

- App data, runs, logs, telemetry: `apps/rocko-train-studio/data/`
- Starter datasets: `models/hf_datasets/<dataset_id>/`
- Adapters: `models/lora/<modality>/<output_slug>/`; ACE-Step: `models/ace_step/custom/lora/<output_slug>/`
- Exports: `models/lora/exports/<slug>/`

Workers get `HF_HOME`, `HF_DATASETS_CACHE`, `TORCH_HOME` and `TMPDIR`/`TEMP`/`TMP` under that root.
The shared interpreter comes from `components/runtime/.python-env/selected.json`
(`<dir>/bin/python`), falling back to the app's own Python.
`ROCKO_TRAIN_ROOT` relocates the tree and exists for tests.

## Runs

`run_start` writes `train_script.py` and `config.json` into the run folder and starts a detached worker.

- `dry_run` (default) checks the script and dataset and writes **synthetic** telemetry. It loads no
  model, produces no adapter and is not evidence that live training will work.
- `live` trains with the shared Python. It may download the base model from Hugging Face.

To repeat a run by hand: `python train_script.py config.json` inside the run folder.
`pause`/`resume` use `SIGSTOP`/`SIGCONT`; a paused GPU process keeps its VRAM. If the worker is gone,
`resume` restarts it: Trainer-based methods continue from the newest checkpoint, the custom loops
(GRPO, embedding, diffusion, ACE-Step, Chatterbox) start again from step 0. `delete` removes the run
record and, with `delete_files`, its run folder. Trained adapters are kept.

## Tool arguments

`rocko-app.json` holds the exact closed schemas. Failures return
`{ok:false, error:{code, message, current_revision?}}`; stale revisions use `apps.revision_conflict`.

- `dataset_register {name, modality, format, path | sample_rows[], dataset_id?, expected_revision?}`
  (`sample_rows`: one JSON object per string)
- `dataset_validate {dataset_id} | {path, format}`; `dataset_delete {dataset_id, expected_revision, delete_files?}`
- `recipe_save {recipe fields, recipe_id?, expected_revision?}`; `preflight {recipe_id | recipe fields, mode?}`
- `run_start {recipe_id, mode}`; `run_list {status?, limit?}`
- `run_control {run_id, action, expected_revision, delete_files?, tail?}` (`read_logs` needs no revision)
- `artifact_export {action, run_id | adapter_path, base_model?, output_slug?, prompt?, dry_run?}`

Result shapes worth knowing: `packages` is `{name:{installed,version}}`; `label_counts` is
`[{label,count}]`; each catalog method's `dataset_formats` is a comma-separated string; `errors` is `[{line,message}]`; `samples` and `logs` are string lists;
`loss_history` is `[{step,train_loss,eval_loss?,learning_rate}]`. Absent values are omitted, never null.

## Exports

- `merge_safetensors`, `export_gguf_lora`: write a script and command, and start the job when the
  libraries (and llama.cpp's `convert_lora_to_gguf.py`, via `ROCKO_LLAMA_CPP_DIR`) are present.
- `register_acestep`: copies an ACE-Step adapter into the folder `ace_step_lora_attach` reads.
- `eval_smoke`: checks adapter files and safetensors header. For LLM adapters with the libraries
  present it also generates base and adapter outputs; call it again to read them.

## Limits

- VRAM figures are analytical estimates, not measurements.
- Live trainers have not been run against real models in the offline tests. The ACE-Step, Chatterbox,
  Coqui and Orpheus paths depend on those projects' Python APIs and may need adjusting to the installed
  versions. A missing library stops the run with `missing_dependency`.
- Diffusion training covers SDXL, SD3.5 and Flux.1; Wan and Qwen-Image are refused.
- F5-TTS is not supported; other LM-backbone TTS models need `audio_codes` in each row.

## Tests

Standard library only, no network or GPU:

```sh
python -m unittest discover -s rocko-train-studio/tests -v
pytest rocko-train-studio/tests
```

UI contract tests are skipped while `ui/` is absent.

## License

MIT, see `LICENSE`.
