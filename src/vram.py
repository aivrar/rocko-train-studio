"""Analytical VRAM estimate. A planning heuristic, not a measurement."""
from __future__ import annotations

GIB = 1024 ** 3
BYTES = {"4bit": 0.60, "8bit": 1.05, "bf16": 2.0, "fp16": 2.0, "fp32": 4.0}
FULL_METHODS = {"full_sft", "cpt", "coqui_tts_finetune"}


def estimate(modality: str, method: str, model_params_b: float, seq_len: int, batch_size: int,
             grad_accum: int = 1, lora_rank: int = 16, precision: str = "bf16",
             grad_checkpointing: bool = True, gpu_vram_gb: float = 24.0, optimizer: str = "adamw") -> dict:
    if method == "qlora_4bit":
        precision = "4bit"
    elif method == "whisper_lora_8bit":
        precision = "8bit"
    params = model_params_b * 1e9
    weights = params * BYTES.get(precision, 2.0) / GIB
    if method in FULL_METHODS:
        trainable = params
    else:
        trainable = params * min(1.0, lora_rank * 0.0006)
    moment_bytes = {"adamw_8bit": 2, "lion": 4}.get(optimizer, 8)
    # Full fine-tuning in lower precision keeps 4-byte FP32 master weights in optimizer state
    # plus 4-byte FP32 gradients alongside the model weights.
    master_bytes = 4 if (method in FULL_METHODS and precision != "fp32") else 0
    optim = trainable * (moment_bytes + master_bytes) / GIB
    grads = trainable * 4 / GIB

    size = max(0.05, model_params_b / 7.0) ** 0.5
    if modality == "diffusion":
        # seq_len is the training resolution in pixels.
        act = 4.0 * (seq_len / 1024) ** 2 * batch_size * max(0.5, model_params_b / 3.5) ** 0.5
    elif modality == "audio_music":
        act = 3.0 * (seq_len / 1500) * batch_size
    elif modality == "asr_whisper":
        act = 0.45 * batch_size * max(0.2, model_params_b / 1.55) ** 0.5
    else:
        act = 1.8e-4 * size * seq_len * batch_size
        if modality == "vlm":
            act += 1.0 * batch_size
    act *= {"dpo": 2.0, "orpo": 2.0, "grpo": 3.0}.get(method, 1.0)
    if not grad_checkpointing:
        act *= 3.0
    overhead = 1.2

    total = weights + optim + grads + act + overhead
    headroom = gpu_vram_gb - total
    fits = headroom >= 0
    tips = []
    if not fits:
        if not grad_checkpointing:
            tips.append("Enable gradient checkpointing.")
        if precision != "4bit" and modality in ("llm", "vlm"):
            tips.append("Use qlora_4bit to shrink the base weights.")
        if batch_size > 1:
            tips.append("Lower batch_size and raise grad_accum.")
        if method in FULL_METHODS:
            tips.append("Use a LoRA method instead of full-weight training.")
        tips.append("Lower max_seq_len / resolution or pick a smaller base model.")
    elif headroom < gpu_vram_gb * 0.1:
        tips.append("Tight fit: close other GPU workloads before launching.")
    else:
        tips.append("Configuration fits with comfortable headroom.")
    if grad_accum > 1:
        tips.append(f"Effective batch size is {batch_size * grad_accum}.")
    return {
        "weights_gb": round(weights, 2), "optimizer_gb": round(optim, 2), "gradients_gb": round(grads, 2),
        "activations_gb": round(act, 2), "overhead_gb": overhead, "total_gb": round(total, 2),
        "fits": fits, "headroom_gb": round(headroom, 2),
        "utilization_pct": round(100 * total / gpu_vram_gb, 1), "recommendations": tips,
    }
