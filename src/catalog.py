"""Modality, method and dataset-format matrix with hardware-agnostic defaults."""
from __future__ import annotations

JSONL_CHAT = ["chatml_jsonl", "sharegpt_jsonl", "alpaca_jsonl", "plain_text"]

FORMATS = {
    "chatml_jsonl": 'JSONL: {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}',
    "sharegpt_jsonl": 'JSONL: {"conversations":[{"from":"human","value":"..."},{"from":"gpt","value":"..."}]}',
    "alpaca_jsonl": 'JSONL: {"instruction":"...","input":"","output":"..."}',
    "plain_text": "UTF-8 .txt file (or folder of .txt files); one document per line",
    "preference_jsonl": 'JSONL: {"prompt":"...","chosen":"...","rejected":"..."}',
    "grpo_jsonl": 'JSONL: {"prompt":"...","answer":"...","verifier":"exact|contains|numeric"}',
    "vlm_jsonl": 'JSONL: {"images":["img.png"],"messages":[...]} (image paths relative to the file, or E:)',
    "acestep_folder": "Folder of .wav/.flac/.mp3/.ogg, each with <name>.caption.txt (or .json) and <name>.lyrics.txt",
    "audio_transcript_jsonl": 'JSONL: {"audio":"clip.wav","text":"..."}',
    "ljspeech": "Folder with metadata.csv (id|text|normalized) and wavs/<id>.wav",
    "image_caption_folder": "Folder of images, each with a same-named .txt caption",
    "pairs_jsonl": 'JSONL: {"query":"...","positive":"...","negative":"..."}',
    "classification_jsonl": 'JSONL: {"text":"...","label":"..."}',
}

LM_PACKAGES = ["torch", "transformers", "peft", "accelerate"]
LM_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTN_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _m(mid, label, description, formats, packages):
    return {"id": mid, "label": label, "description": description, "formats": formats, "packages": packages}


MODALITIES = {
    "llm": {
        "label": "Large Language Models",
        "methods": [
            _m("qlora_4bit", "QLoRA 4-bit", "NF4 + double quant + bf16 compute.", JSONL_CHAT, LM_PACKAGES + ["bitsandbytes"]),
            _m("lora", "LoRA", "bf16/fp16 LoRA.", JSONL_CHAT, LM_PACKAGES),
            _m("dora", "DoRA", "Weight-decomposed LoRA.", JSONL_CHAT, LM_PACKAGES),
            _m("lora_plus", "LoRA+", "Higher learning rate for B matrices.", JSONL_CHAT, LM_PACKAGES),
            _m("full_sft", "Full SFT", "All weights trainable.", JSONL_CHAT, ["torch", "transformers", "accelerate"]),
            _m("cpt", "Continued pretraining", "All weights, raw text.", ["plain_text"], ["torch", "transformers", "accelerate"]),
            _m("dpo", "DPO", "Direct Preference Optimization (adapter-off reference).", ["preference_jsonl"], LM_PACKAGES),
            _m("orpo", "ORPO", "Odds Ratio Preference Optimization.", ["preference_jsonl"], LM_PACKAGES),
            _m("grpo", "GRPO", "Group relative policy optimization with built-in verifiers.", ["grpo_jsonl"], LM_PACKAGES),
        ],
        "base_models": [
            "Qwen/Qwen3-8B",
            "Qwen/Qwen3-14B",
            "meta-llama/Llama-4-Scout",
            "google/gemma-3-12b-it",
            "Qwen/Qwen2.5-7B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "mistralai/Mistral-7B-Instruct-v0.3",
        ],
        "target_modules": LM_TARGETS,
        "defaults": {"model_params_b": 8.0, "lora_rank": 16, "lora_alpha": 32, "learning_rate": 2e-4,
                     "batch_size": 2, "grad_accum": 4, "max_seq_len": 2048, "epochs": 3, "precision": "bf16"},
    },
    "vlm": {
        "label": "Vision-Language Models",
        "methods": [
            _m("qlora_4bit", "QLoRA 4-bit", "4-bit vision-language LoRA.", ["vlm_jsonl"], LM_PACKAGES + ["bitsandbytes", "pillow"]),
            _m("lora", "LoRA", "bf16 LoRA.", ["vlm_jsonl"], LM_PACKAGES + ["pillow"]),
            _m("dora", "DoRA", "Weight-decomposed LoRA.", ["vlm_jsonl"], LM_PACKAGES + ["pillow"]),
        ],
        "base_models": [
            "Qwen/Qwen2.5-VL-7B-Instruct",
            "google/gemma-3-12b-it",
            "meta-llama/Llama-3.2-11B-Vision-Instruct",
            "mistral-community/pixtral-12b",
        ],
        "target_modules": ATTN_TARGETS,
        "defaults": {"model_params_b": 7.0, "lora_rank": 16, "lora_alpha": 32, "learning_rate": 1e-4,
                     "batch_size": 1, "grad_accum": 4, "max_seq_len": 2048, "epochs": 3, "precision": "bf16"},
    },
    "audio_music": {
        "label": "Music & Audio (ACE-Step 1.5)",
        "methods": [
            _m("acestep_peft_lora", "ACE-Step PEFT LoRA", "Native PEFT adapter for ace_step_lora_attach.",
               ["acestep_folder"], ["torch", "transformers", "peft", "acestep"]),
            _m("acestep_lycoris_lokr", "ACE-Step LoKr", "LyCORIS Kronecker, optional DoRA decompose.",
               ["acestep_folder"], ["torch", "transformers", "lycoris", "acestep"]),
        ],
        "base_models": ["acestep-v15-turbo", "acestep-v15-base"],
        "target_modules": ATTN_TARGETS,
        "defaults": {"model_params_b": 2.4, "lora_rank": 64, "lora_alpha": 64, "learning_rate": 1e-4,
                     "batch_size": 1, "grad_accum": 1, "max_seq_len": 1500, "epochs": 100, "precision": "bf16"},
    },
    "tts_voice": {
        "label": "Voice & TTS",
        "methods": [
            _m("chatterbox_lora", "Chatterbox T3 LoRA", "LoRA on the T3 backbone.",
               ["audio_transcript_jsonl", "ljspeech"], ["torch", "peft", "chatterbox", "soundfile", "torchaudio"]),
            _m("coqui_tts_finetune", "Coqui VITS finetune", "coqui-tts-trainer fine-tune.",
               ["audio_transcript_jsonl", "ljspeech"], ["torch", "coqui_tts_trainer", "coqui_tts"]),
            _m("tts_lora_generic", "LM-backbone TTS LoRA", "Orpheus (SNAC) or rows with precomputed audio_codes.",
               ["audio_transcript_jsonl", "ljspeech"], LM_PACKAGES),
        ],
        "base_models": [
            "ResembleAI/chatterbox",
            "hexgrad/Kokoro-82M",
            "canopylabs/orpheus-3b-0.1-ft",
        ],
        "target_modules": ATTN_TARGETS,
        "defaults": {"model_params_b": 0.6, "lora_rank": 32, "lora_alpha": 64, "learning_rate": 5e-5,
                     "batch_size": 2, "grad_accum": 4, "max_seq_len": 1024, "epochs": 10, "precision": "bf16"},
    },
    "asr_whisper": {
        "label": "Speech-to-Text (Whisper)",
        "methods": [
            _m("whisper_lora_8bit", "Whisper LoRA 8-bit", "8-bit base with LoRA.", ["audio_transcript_jsonl"],
               LM_PACKAGES + ["bitsandbytes", "soundfile", "torchaudio"]),
            _m("whisper_lora_bf16", "Whisper LoRA bf16", "Full precision base with LoRA.", ["audio_transcript_jsonl"],
               LM_PACKAGES + ["soundfile", "torchaudio"]),
        ],
        "base_models": [
            "openai/whisper-large-v3-turbo",
            "openai/whisper-large-v3",
            "openai/whisper-medium",
            "openai/whisper-small",
        ],
        "target_modules": ["q_proj", "v_proj"],
        "defaults": {"model_params_b": 1.55, "lora_rank": 32, "lora_alpha": 64, "learning_rate": 1e-3,
                     "batch_size": 8, "grad_accum": 1, "max_seq_len": 448, "epochs": 5, "precision": "bf16"},
    },
    "diffusion": {
        "label": "Image & Video Diffusion LoRA",
        "methods": [
            _m(mid, label, desc, ["image_caption_folder"], ["torch", "diffusers", "transformers", "peft", "pillow"] + extra)
            for mid, label, desc, extra in (
                ("diffusers_lora", "Diffusers LoRA", "FLUX.2, Qwen-Image, Wan 2.2, LTX-Video, FLUX.1, SD3.5 and SDXL.", []),
                ("lycoris_loha", "LyCORIS LoHa", "Hadamard product adapter.", ["lycoris"]),
                ("lycoris_lokr", "LyCORIS LoKr", "Kronecker adapter.", ["lycoris"]),
                ("dreambooth_lora", "DreamBooth LoRA", "Subject training with a trigger word.", []),
            )
        ],
        "base_models": [
            "black-forest-labs/FLUX.1-dev",
            "black-forest-labs/FLUX.2-dev",
            "stabilityai/stable-diffusion-3.5-medium",
            "stabilityai/stable-diffusion-xl-base-1.0",
            "Qwen/Qwen-Image",
            "Wan-AI/Wan2.2-T2V-14B",
            "Lightricks/LTX-Video",
        ],
        "post_training_presets": [{"id": "anyflow_fast_steps", "label": "AnyFlow fast-step distillation",
                                   "license": "Apache-2.0", "stage": "diffusion post-training", "steps": 4,
                                   "description": "Bounded four-step diffusion distillation plan; no install or model fetch."}],
        "target_modules": ["to_q", "to_k", "to_v", "to_out.0"],
        "defaults": {"model_params_b": 3.5, "lora_rank": 16, "lora_alpha": 16, "learning_rate": 1e-4,
                     "batch_size": 1, "grad_accum": 1, "max_seq_len": 1024, "epochs": 10, "precision": "bf16"},
    },
    "embedding_cls": {
        "label": "Embeddings, Rerankers & Classifiers",
        "methods": [
            _m("embedding_contrastive_lora", "Contrastive embedding LoRA", "InfoNCE, triplet or cosine loss.",
               ["pairs_jsonl"], LM_PACKAGES),
            _m("reranker_lora", "Reranker LoRA", "Cross-encoder.", ["pairs_jsonl"], LM_PACKAGES),
            _m("sequence_cls_lora", "Classifier LoRA", "Intent routing, moderation, tagging.",
               ["classification_jsonl"], LM_PACKAGES),
        ],
        "base_models": [
            "Qwen/Qwen3-Embedding-0.6B",
            "BAAI/bge-base-en-v1.5",
            "BAAI/bge-reranker-base",
            "answerdotai/ModernBERT-base",
        ],
        "target_modules": [],
        "defaults": {"model_params_b": 0.3, "lora_rank": 16, "lora_alpha": 32, "learning_rate": 1e-4,
                     "batch_size": 16, "grad_accum": 1, "max_seq_len": 512, "epochs": 3, "precision": "bf16"},
    },
}


def method_info(modality: str, method: str) -> dict | None:
    for item in MODALITIES.get(modality, {}).get("methods", []):
        if item["id"] == method:
            return item
    return None


def presets(modality: str | None = None) -> list[dict]:
    out = []
    for mid, spec in MODALITIES.items():
        if modality and mid != modality:
            continue
        formats = sorted({f for m in spec["methods"] for f in m["formats"]})
        out.append({
            "id": mid,
            "label": spec["label"],
            "methods": [{"id": m["id"], "label": m["label"], "description": m["description"],
                         "dataset_formats": ",".join(m["formats"])} for m in spec["methods"]],
            "dataset_formats": [{"id": f, "description": FORMATS[f]} for f in formats],
            "base_models": spec["base_models"],
            "target_modules": spec["target_modules"],
            "defaults": spec["defaults"],
            **({"post_training_presets": spec["post_training_presets"]} if "post_training_presets" in spec else {}),
        })
    return out
