<div align="center">
  <a href="https://agentrocko.com/">
    <img src="docs/assets/hero.png" alt="Rocko Train Studio — Official Agent Rocko App" width="100%" />
  </a>

  <h1>Rocko Train Studio</h1>

  <p><strong>Full-spectrum local model & adapter trainer for Agent Rocko: LLM QLoRA/DoRA/DPO/GRPO, VLM, ACE-Step 1.5 music LoRA/LoKr, Chatterbox/Coqui TTS, Whisper ASR, diffusion, embeddings, and GGUF export.</strong></p>

  <p>
    <a href="https://github.com/aivrar/rocko-train-studio/releases/latest"><img src="https://img.shields.io/github/v/release/aivrar/rocko-train-studio?style=flat-square&color=3159ff" alt="Latest Release" /></a>
    <a href="https://github.com/aivrar/AgentRocko"><img src="https://img.shields.io/badge/Agent%20Rocko-App%20v1.5-3159ff?style=flat-square" alt="Agent Rocko App" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-22c55e?style=flat-square" alt="MIT License" /></a>
    <a href="https://github.com/aivrar/rocko-train-studio/wiki"><img src="https://img.shields.io/badge/docs-Wiki-0ea5e9?style=flat-square" alt="App Wiki" /></a>
  </p>

  <p>
    <a href="https://github.com/aivrar/AgentRocko"><strong>Agent Rocko Hub</strong></a> ·
    <a href="https://agentrocko.com/"><strong>Website</strong></a> ·
    <a href="https://agentrocko.com/manual/"><strong>User Manual</strong></a> ·
    <a href="https://github.com/aivrar/rocko-train-studio/wiki"><strong>App Wiki</strong></a> ·
    <a href="CHANGELOG.md"><strong>Changelog</strong></a> ·
    <a href="https://github.com/aivrar/rocko-train-studio/releases"><strong>Releases (<code>v0.2.6</code>)</strong></a> ·
    <a href="https://agentrocko.com/projects/#rocko-apps"><strong>All 22 Rocko Apps</strong></a>
  </p>
</div>

---

## What It Does

**Rocko Train Studio** (`v0.2.6`) is a Tier 2 Overlay [**Agent Rocko**](https://github.com/aivrar/AgentRocko) app for full-spectrum local model and adapter training, split-leakage auditing, side-by-side run comparison, and static GGUF safety checks. It **reuses Agent Rocko's already-installed shared PyTorch/CUDA stack** with zero duplicate wheel bloat:

| Modality | Supported Methods | Dataset Formats |
| --- | --- | --- |
| **LLM** (`llm`) | `qlora_4bit`, `lora`, `dora`, `lora_plus`, `full_sft`, `cpt`, `dpo`, `orpo`, `grpo` | `chatml`, `sharegpt`, `alpaca`, `plain_text`, `preference`, `grpo` JSONL |
| **VLM** (`vlm`) | `qlora_4bit`, `lora`, `dora` | `vlm_jsonl` |
| **Music** (`audio_music`) | `acestep_peft_lora`, `acestep_lycoris_lokr` | `acestep_folder` |
| **Voice / TTS** (`tts_voice`) | `chatterbox_lora`, `coqui_tts_finetune`, `tts_lora_generic` | `audio_transcript_jsonl`, `ljspeech` |
| **ASR** (`asr_whisper`) | `whisper_lora_8bit`, `whisper_lora_bf16` | `audio_transcript_jsonl` |
| **Diffusion** (`diffusion`) | `diffusers_lora`, `lycoris_loha`, `lycoris_lokr`, `dreambooth_lora` | `image_caption_folder` |
| **Embeddings & Classifiers** (`embedding_cls`) | `embedding_contrastive_lora`, `reranker_lora`, `sequence_cls_lora` | pairs / classification JSONL |

- **VRAM Estimator & Live Telemetry:** Analytical VRAM planner (`vram_estimate`), dry-run script validation, detached live GPU runs with `pause`/`resume`/`stop`, and live SVG loss curves in Canvas.
- **Export & Registration:** `merge_safetensors`, `export_gguf_lora` (for `llama-server --lora`), 1-click `register_acestep` (directly into Agent Rocko's ACE-Step custom LoRA folder), and `eval_smoke` verification.
- **Portable Storage Guardrails:** All runs, caches (`HF_HOME`, `TORCH_HOME`, `TMPDIR`), datasets, adapters, and exports stay strictly under `/var/lib/agent-rocko` (inputs may also be read from `E:`; `C:`, `..`, and symlink escapes are refused).

## Install in Agent Rocko

1. Download or launch [**Agent Rocko**](https://github.com/aivrar/AgentRocko/releases/latest) ([agentrocko.com](https://agentrocko.com/)).
2. Open **Apps → Discover**, search `rocko-train-studio` (or `topic:agent-rocko-app`), and click **Install**.
3. Click **Open in Canvas** to inspect hardware/packages (`runtime_status`), estimate VRAM, register a dataset, and start a dry-run or live training run.

## Agent Tools Exposed

`runtime_status`, `catalog_presets`, `gguf_safety_check`, `vram_estimate`, `dataset_list`, `dataset_register`, `dataset_validate`, `dataset_split_audit`, `dataset_delete`, `recipe_list`, `recipe_save`, `preflight`, `run_start`, `run_list`, `run_control`, `run_compare`, `artifact_export`.

## Offline Tests

```bash
python -m unittest discover -s tests -v
```

---

## Part of the Agent Rocko Ecosystem

This app is built for [**Agent Rocko**](https://github.com/aivrar/AgentRocko) — an open-source, MIT-licensed local-first multi-agent AI desktop workspace for Windows and Linux. Browse all 22 official apps in [**Rocko App Manager**](https://github.com/aivrar/rocko-app-manager) or install directly from **Apps → Discover** (`topic:agent-rocko-app`) and **Work → Role Packs** (`topic:agent-rocko-skill`).

> **Explore more:** [agentrocko.com](https://agentrocko.com/) · [User Manual](https://agentrocko.com/manual/) · [All Projects](https://agentrocko.com/projects/) · [Rocko Apps Guide](https://github.com/aivrar/AgentRocko/wiki/Rocko-Apps) · [Role & Skill Packs Guide](https://github.com/aivrar/AgentRocko/wiki/Role-and-Skill-Packs)

## License

MIT — see [LICENSE](LICENSE).
