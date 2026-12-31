/**
 * Rocko Train Studio — 5-Tab Dark-Mode Canvas UI Controller.
 * Strict DOM construction via createElement, createElementNS, textContent, and filtered children.
 */

import { APP_ID, BridgeError, connect } from './bridge.js';

function getSvgNamespace() {
  return document.querySelector('svg')?.namespaceURI || null;
}

const FOLDER_ONLY_FORMATS = new Set(['acestep_folder', 'image_caption_folder', 'ljspeech']);
const ALLOWED_PRECISIONS = new Set(['bf16', 'fp16', 'fp32']);
const ALLOWED_OPTIMIZERS = new Set(['adamw', 'adamw_8bit', 'lion']);
const ALLOWED_LR_SCHEDULERS = new Set(['linear', 'cosine', 'constant', 'constant_with_warmup']);
const ALLOWED_METHOD_OPTION_KEYS = new Set([
  'distillation_preset',
  'train_vision_projector',
  'trust_remote_code',
  'weight_decompose',
  'lora_plus_ratio',
  'dpo_beta',
  'orpo_lambda',
  'group_size',
  'max_new_tokens',
  'lokr_linear_dim',
  'lokr_linear_alpha',
  'lokr_factor',
  'training_shift',
  'acestep_checkpoint',
  'acestep_project_root',
  'language',
  'task',
  'eval_split',
  'resolution',
  'loss_type',
  'temperature',
  'audio_token_offset',
]);
const MAX_SAMPLE_ROWS = 500;
const MAX_SAMPLE_ROW_LENGTH = 8000;

const FALLBACK_CATALOG = [
  {
    modality: 'llm',
    label: 'LLM — Large Language Models',
    category: 'text_vision',
    badge: 'Text / Reasoning',
    description: 'Qwen3, Llama 4, Gemma 3 & Qwen2.5 — QLoRA 4-bit, DoRA, LoRA+, Full SFT, CPT, DPO, ORPO & GRPO.',
    methods: ['qlora_4bit', 'lora', 'dora', 'lora_plus', 'full_sft', 'cpt', 'dpo', 'orpo', 'grpo'],
    dataset_formats: ['chatml_jsonl', 'sharegpt_jsonl', 'alpaca_jsonl', 'plain_text', 'preference_jsonl', 'grpo_jsonl'],
    base_models: [
      'Qwen/Qwen3-8B',
      'Qwen/Qwen3-14B',
      'meta-llama/Llama-4-Scout',
      'google/gemma-3-12b-it',
      'Qwen/Qwen2.5-7B-Instruct',
      'meta-llama/Llama-3.1-8B-Instruct',
      'mistralai/Mistral-7B-Instruct-v0.3',
    ],
    default_preset: {
      modality: 'llm',
      method: 'qlora_4bit',
      base_model: 'Qwen/Qwen3-8B',
      output_slug: 'qwen3-8b-qlora',
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
      learning_rate: 0.0002,
      lr_scheduler: 'cosine',
      epochs: 3,
      max_steps: 0,
      batch_size: 2,
      grad_accum: 4,
      max_seq_len: 2048,
      precision: 'bf16',
      optimizer: 'adamw_8bit',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: '',
      method_options: {},
      model_params_b: 8.0,
    },
  },
  {
    modality: 'vlm',
    label: 'VLM — Vision-Language Models',
    category: 'text_vision',
    badge: 'Multimodal',
    description: 'Fine-tune Qwen2.5-VL, Gemma-3 Vision, Llama-3.2-Vision, and Pixtral with vision projector control.',
    methods: ['qlora_4bit', 'lora', 'dora'],
    dataset_formats: ['vlm_jsonl'],
    base_models: [
      'Qwen/Qwen2.5-VL-7B-Instruct',
      'google/gemma-3-12b-it',
      'meta-llama/Llama-3.2-11B-Vision-Instruct',
      'mistral-community/pixtral-12b',
    ],
    default_preset: {
      modality: 'vlm',
      method: 'qlora_4bit',
      base_model: 'Qwen/Qwen2.5-VL-7B-Instruct',
      output_slug: 'qwen25-vl-7b-qlora',
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
      learning_rate: 0.0001,
      lr_scheduler: 'cosine',
      epochs: 3,
      max_steps: 0,
      batch_size: 1,
      grad_accum: 4,
      max_seq_len: 2048,
      precision: 'bf16',
      optimizer: 'adamw_8bit',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: '',
      method_options: { train_vision_projector: true },
      model_params_b: 7.0,
    },
  },
  {
    modality: 'audio_music',
    label: 'Music & Audio — ACE-Step 1.5',
    category: 'audio_voice',
    badge: 'ACE-Step Native',
    description: 'Native ACE-Step 1.5 PEFT LoRA & LyCORIS LoKr adapters auto-registerable for ace_step_lora_attach.',
    methods: ['acestep_peft_lora', 'acestep_lycoris_lokr'],
    dataset_formats: ['acestep_folder'],
    base_models: ['acestep-v15-turbo', 'acestep-v15-base'],
    default_preset: {
      modality: 'audio_music',
      method: 'acestep_peft_lora',
      base_model: 'acestep-v15-turbo',
      output_slug: 'acestep-style-lora',
      lora_rank: 64,
      lora_alpha: 64,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
      learning_rate: 0.0001,
      lr_scheduler: 'cosine',
      epochs: 100,
      max_steps: 0,
      batch_size: 1,
      grad_accum: 1,
      max_seq_len: 1500,
      precision: 'bf16',
      optimizer: 'adamw',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: 'synthwave_groove',
      method_options: { lokr_linear_dim: 16, lokr_linear_alpha: 32, lokr_factor: -1, training_shift: 3.0 },
      model_params_b: 2.4,
    },
  },
  {
    modality: 'tts_voice',
    label: 'Voice & TTS Fine-Tuning',
    category: 'audio_voice',
    badge: 'Speech Synth',
    description: 'Chatterbox T3 LoRA, Kokoro-82M, Coqui TTS Trainer, and Orpheus / LM-backbone voice adapters.',
    methods: ['chatterbox_lora', 'coqui_tts_finetune', 'tts_lora_generic'],
    dataset_formats: ['audio_transcript_jsonl', 'ljspeech'],
    base_models: ['ResembleAI/chatterbox', 'hexgrad/Kokoro-82M', 'canopylabs/orpheus-3b-0.1-ft'],
    default_preset: {
      modality: 'tts_voice',
      method: 'chatterbox_lora',
      base_model: 'ResembleAI/chatterbox',
      output_slug: 'chatterbox-voice-lora',
      lora_rank: 32,
      lora_alpha: 64,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
      learning_rate: 0.00005,
      lr_scheduler: 'cosine',
      epochs: 10,
      max_steps: 0,
      batch_size: 2,
      grad_accum: 4,
      max_seq_len: 1024,
      precision: 'bf16',
      optimizer: 'adamw',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: '',
      method_options: {},
      model_params_b: 0.6,
    },
  },
  {
    modality: 'asr_whisper',
    label: 'Speech-to-Text — Whisper ASR',
    category: 'audio_voice',
    badge: 'ASR / WER',
    description: 'WhisperForConditionalGeneration + PEFT Seq2SeqTrainer with 8-bit/bf16 modes and WER eval.',
    methods: ['whisper_lora_8bit', 'whisper_lora_bf16'],
    dataset_formats: ['audio_transcript_jsonl'],
    base_models: [
      'openai/whisper-large-v3-turbo',
      'openai/whisper-large-v3',
      'openai/whisper-medium',
      'openai/whisper-small',
    ],
    default_preset: {
      modality: 'asr_whisper',
      method: 'whisper_lora_8bit',
      base_model: 'openai/whisper-large-v3-turbo',
      output_slug: 'whisper-v3-turbo-lora',
      lora_rank: 32,
      lora_alpha: 64,
      lora_dropout: 0.05,
      target_modules: ['q_proj', 'v_proj'],
      learning_rate: 0.001,
      lr_scheduler: 'linear',
      epochs: 5,
      max_steps: 0,
      batch_size: 8,
      grad_accum: 1,
      max_seq_len: 448,
      precision: 'bf16',
      optimizer: 'adamw_8bit',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: '',
      method_options: { language: 'en', task: 'transcribe' },
      model_params_b: 1.55,
    },
  },
  {
    modality: 'diffusion',
    label: 'Image & Video Diffusion LoRA',
    category: 'media_rag',
    badge: 'Diffusers / LyCORIS',
    description: 'FLUX.2, Qwen-Image, Wan 2.2, LTX-Video, FLUX.1, SD3.5 & SDXL — LoRA, LyCORIS LoHa/LoKr & AnyFlow fast-step distillation.',
    methods: ['diffusers_lora', 'lycoris_loha', 'lycoris_lokr', 'dreambooth_lora'],
    dataset_formats: ['image_caption_folder'],
    base_models: [
      'black-forest-labs/FLUX.1-dev',
      'black-forest-labs/FLUX.2-dev',
      'stabilityai/stable-diffusion-3.5-medium',
      'stabilityai/stable-diffusion-xl-base-1.0',
      'Qwen/Qwen-Image',
      'Wan-AI/Wan2.2-T2V-14B',
      'Lightricks/LTX-Video',
    ],
    default_preset: {
      modality: 'diffusion',
      method: 'diffusers_lora',
      base_model: 'black-forest-labs/FLUX.1-dev',
      output_slug: 'flux1-dev-lora',
      lora_rank: 16,
      lora_alpha: 16,
      lora_dropout: 0.0,
      target_modules: ['to_q', 'to_k', 'to_v', 'to_out.0'],
      learning_rate: 0.0001,
      lr_scheduler: 'constant_with_warmup',
      epochs: 10,
      max_steps: 0,
      batch_size: 1,
      grad_accum: 1,
      max_seq_len: 1024,
      precision: 'bf16',
      optimizer: 'adamw',
      grad_checkpointing: true,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: 'sks_style',
      method_options: { resolution: 1024 },
      model_params_b: 3.5,
    },
  },
  {
    modality: 'embedding_cls',
    label: 'Embeddings, Rerankers & Classifiers',
    category: 'media_rag',
    badge: 'RAG / Routing',
    description: 'Contrastive InfoNCE embedding LoRA, cross-encoder rerankers, and sequence classification.',
    methods: ['embedding_contrastive_lora', 'reranker_lora', 'sequence_cls_lora'],
    dataset_formats: ['pairs_jsonl', 'classification_jsonl'],
    base_models: [
      'Qwen/Qwen3-Embedding-0.6B',
      'BAAI/bge-base-en-v1.5',
      'BAAI/bge-reranker-base',
      'answerdotai/ModernBERT-base',
    ],
    default_preset: {
      modality: 'embedding_cls',
      method: 'embedding_contrastive_lora',
      base_model: 'Qwen/Qwen3-Embedding-0.6B',
      output_slug: 'qwen3-embed-contrastive-lora',
      lora_rank: 16,
      lora_alpha: 32,
      lora_dropout: 0.05,
      target_modules: [],
      learning_rate: 0.0001,
      lr_scheduler: 'cosine',
      epochs: 3,
      max_steps: 0,
      batch_size: 16,
      grad_accum: 1,
      max_seq_len: 512,
      precision: 'bf16',
      optimizer: 'adamw',
      grad_checkpointing: false,
      save_steps: 200,
      eval_steps: 100,
      trigger_word: '',
      method_options: { loss_type: 'infonce', temperature: 0.05 },
      model_params_b: 0.3,
    },
  },
];

const INLINE_FORMAT_EXAMPLES = {
  chatml_jsonl: [
    {
      messages: [
        { role: 'system', content: 'You are a concise engineering assistant.' },
        { role: 'user', content: 'Explain LoRA rank vs alpha briefly.' },
        { role: 'assistant', content: 'Rank controls adapter capacity; alpha scales the LoRA update magnitude by alpha/rank.' },
      ],
    },
    {
      messages: [
        { role: 'user', content: 'What does gradient checkpointing trade off?' },
        { role: 'assistant', content: 'It saves activation VRAM by recomputing forward activations during backprop.' },
      ],
    },
  ],
  sharegpt_jsonl: [
    {
      conversations: [
        { from: 'human', value: 'Summarize QLoRA in one line.' },
        { from: 'gpt', value: 'QLoRA trains bf16 LoRA adapters on top of a frozen 4-bit NF4 quantized base model.' },
      ],
    },
  ],
  alpaca_jsonl: [
    {
      instruction: 'Convert bytes to GiB.',
      input: '25769803776',
      output: '24.00 GiB',
    },
  ],
  plain_text: [
    'Rocko Train Studio stores all caches and adapters strictly under /var/lib/agent-rocko.',
    'Continued pretraining adapts base model domain vocabulary on raw text corpora.',
  ],
  preference_jsonl: [
    {
      prompt: 'How should I store training artifacts in Agent Rocko?',
      chosen: 'Write outputs strictly under /var/lib/agent-rocko/models/lora/<modality>/<slug>/.',
      rejected: 'Write outputs to C:\\Temp.',
    },
  ],
  grpo_jsonl: [
    {
      prompt: 'What is 17 * 14?',
      answer: '238',
      verifier: 'exact',
    },
  ],
  vlm_jsonl: [
    {
      images: ['/var/lib/agent-rocko/models/hf_datasets/sample_vlm/img_01.png'],
      messages: [
        { role: 'user', content: 'Describe the circuit board layout.' },
        { role: 'assistant', content: 'A dark green PCB with four corner mounting holes and a central MCU.' },
      ],
    },
  ],
  audio_transcript_jsonl: [
    {
      audio: '/var/lib/agent-rocko/models/hf_datasets/sample_audio/clip_01.wav',
      text: 'Testing local speech fine-tuning pipeline on portable storage.',
    },
  ],
  pairs_jsonl: [
    {
      query: 'Where are ACE-Step custom LoRAs stored?',
      positive: '/var/lib/agent-rocko/models/ace_step/custom/lora/<slug>/',
      negative: 'C:\\Windows\\System32',
    },
  ],
  classification_jsonl: [
    { text: 'Launch a QLoRA training run on Qwen2.5-7B', label: 'train_llm' },
    { text: 'Export adapter to GGUF format for llama-server', label: 'export_gguf' },
  ],
};

const CORE_PACKAGES = [
  'torch',
  'transformers',
  'peft',
  'bitsandbytes',
  'accelerate',
  'diffusers',
  'lycoris',
  'coqui_tts_trainer',
  'whisper',
  'tensorboard',
  'trl',
  'datasets',
  'safetensors',
  'gguf',
];

const ACTIVE_RUN_STATUSES = new Set(['queued', 'preparing', 'running', 'paused']);

const state = {
  activeTab: 'studio',
  bridgeReady: false,
  runtime: null,
  catalog: FALLBACK_CATALOG.slice(),
  modalityFilter: 'all',
  datasets: [],
  selectedDatasetId: null,
  datasetValidation: null,
  splitAuditResult: null,
  dsRegisterMode: 'path',
  pendingDeleteDatasetId: null,
  recipes: [],
  activeRecipeId: null,
  activeRecipeRevision: null,
  vramEstimate: null,
  vramTimer: null,
  preflightResult: null,
  pendingLiveLaunch: false,
  runs: [],
  runsFilter: 'all',
  selectedRunId: null,
  compareRunIds: new Set(),
  runCompareResult: null,
  runLogsText: '',
  runTelemetry: [],
  pendingRunConfirm: null, // { runId, action }
  pollTimer: null,
  artifacts: [],
  selectedArtifactPath: null,
  exportReceipt: null,
  banner: null,
};

// ---------------- DOM HELPERS ----------------

function setChildren(parent, ...children) {
  if (!parent) return;
  const flat = [];
  for (const item of children) {
    if (Array.isArray(item)) {
      for (const nested of item) {
        if (nested !== null && nested !== undefined && nested !== false) {
          flat.push(nested);
        }
      }
    } else if (item !== null && item !== undefined && item !== false) {
      flat.push(item);
    }
  }
  parent.replaceChildren(...flat.filter(Boolean));
}

function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  if (options && typeof options === 'object') {
    if (options.className) node.className = options.className;
    if (options.id) node.id = options.id;
    if (options.text !== undefined && options.text !== null) {
      node.textContent = String(options.text);
    }
    if (options.title) node.title = String(options.title);
    if (options.type && tag === 'button') node.type = options.type;
    if (options.type && tag === 'input') node.type = options.type;
    if (options.disabled !== undefined) node.disabled = Boolean(options.disabled);
    if (options.checked !== undefined) node.checked = Boolean(options.checked);
    if (options.value !== undefined) node.value = String(options.value);
    if (options.attrs) {
      for (const [k, v] of Object.entries(options.attrs)) {
        if (v !== undefined && v !== null) {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (options.dataset) {
      for (const [k, v] of Object.entries(options.dataset)) {
        if (v !== undefined && v !== null) {
          node.dataset[k] = String(v);
        }
      }
    }
    if (options.style) {
      for (const [k, v] of Object.entries(options.style)) {
        node.style[k] = String(v);
      }
    }
    if (options.onClick) {
      node.addEventListener('click', options.onClick);
    }
    if (options.onChange) {
      node.addEventListener('change', options.onChange);
    }
  }
  if (children.length > 0) {
    setChildren(node, ...children);
  }
  return node;
}

function svgEl(tag, attrs = {}, ...children) {
  const ns = getSvgNamespace();
  const node = ns ? document.createElementNS(ns, tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== undefined && v !== null) {
      node.setAttribute(k, String(v));
    }
  }
  if (children.length > 0) {
    setChildren(node, ...children);
  }
  return node;
}

function $(id) {
  return document.getElementById(id);
}

// ---------------- FORMATTING HELPERS ----------------

function numOrNull(val) {
  if (val === null || val === undefined || val === '') return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}

function fmtGb(val) {
  const n = numOrNull(val);
  return n === null ? '—' : `${n.toFixed(2)} GB`;
}

function fmtBytes(bytes) {
  const n = numOrNull(bytes);
  if (n === null) return '—';
  if (n < 1024) return `${n} B`;
  const units = ['KB', 'MB', 'GB', 'TB'];
  let v = n / 1024;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v.toFixed(v >= 10 ? 1 : 2)} ${units[i]}`;
}

function fmtLoss(val) {
  const n = numOrNull(val);
  return n === null ? '—' : n.toFixed(4);
}

function fmtLr(val) {
  const n = numOrNull(val);
  if (n === null) return '—';
  if (n === 0) return '0';
  return n < 0.001 ? n.toExponential(2) : n.toFixed(5);
}

function fmtEta(seconds) {
  const s = numOrNull(seconds);
  if (s === null || s < 0) return '—';
  if (s < 60) return `${Math.round(s)}s`;
  const m = Math.floor(s / 60);
  const remS = Math.round(s % 60);
  if (m < 60) return `${m}m ${remS}s`;
  const h = Math.floor(m / 60);
  const remM = m % 60;
  return `${h}h ${remM}m`;
}

function inferModelParamsB(modelName, fallback = 7.0) {
  const text = String(modelName || '');
  const m = text.match(/(\d+(?:\.\d+)?)\s*[bB]\b/);
  if (m) {
    const parsed = Number(m[1]);
    if (Number.isFinite(parsed) && parsed > 0) return parsed;
  }
  const mM = text.match(/(\d+(?:\.\d+)?)\s*[mM]\b/);
  if (mM) {
    const parsedM = Number(mM[1]) / 1000;
    if (Number.isFinite(parsedM) && parsedM > 0) return parsedM;
  }
  if (/whisper-large.*turbo/i.test(text)) return 0.81;
  if (/whisper-large/i.test(text)) return 1.55;
  if (/bge-large/i.test(text)) return 0.34;
  if (/qwen-image/i.test(text)) return 20.0;
  if (/ltx-video/i.test(text)) return 2.0;
  if (/llama-4-scout/i.test(text)) return 17.0;
  if (/flux/i.test(text)) return 12.0;
  if (/sdxl/i.test(text)) return 3.5;
  return fallback;
}

function statusPillClass(status) {
  const s = String(status || '').toLowerCase();
  if (['completed', 'ready', 'valid', 'fit', 'ok', 'passed'].includes(s)) return 'pill pill-emerald';
  if (['running', 'preparing', 'queued', 'active', 'dry_run'].includes(s)) return 'pill pill-blue';
  if (['paused', 'warning', 'tight', 'pending'].includes(s)) return 'pill pill-amber';
  if (['failed', 'error', 'cancelled', 'oom', 'invalid'].includes(s)) return 'pill pill-red';
  return 'pill pill-muted';
}

function copyTextSafe(text, btn) {
  const value = String(text || '');
  if (!value) return;
  const markCopied = (label) => {
    if (!btn) return;
    const prev = btn.textContent;
    btn.textContent = label;
    setTimeout(() => {
      if (btn.textContent === label) btn.textContent = prev;
    }, 1800);
  };

  if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
    navigator.clipboard
      .writeText(value)
      .then(() => {
        markCopied('Copied');
        showBanner('Copied to clipboard.', 'success');
      })
      .catch(() => fallbackCopy(value, markCopied));
    return;
  }
  fallbackCopy(value, markCopied);
}

function fallbackCopy(value, markCopied) {
  try {
    const ta = el('textarea', {
      value,
      attrs: { readonly: 'true', 'aria-hidden': 'true' },
      style: { position: 'fixed', top: '-9999px', left: '-9999px', opacity: '0' },
    });
    document.body.appendChild(ta);
    ta.select();
    const ok = typeof document.execCommand === 'function' ? document.execCommand('copy') : false;
    document.body.removeChild(ta);
    if (ok) {
      markCopied('Copied');
      showBanner('Copied to clipboard.', 'success');
    } else {
      markCopied('Select & Copy');
      showBanner('Clipboard restricted in sandbox; text is visible above for manual copy.', 'info');
    }
  } catch (_err) {
    markCopied('Copy Failed');
    showBanner('Clipboard restricted in sandbox; copy directly from the code box.', 'warning');
  }
}

// ---------------- BANNERS & ERROR HANDLING ----------------

function showBanner(message, tone = 'info', actions = []) {
  state.banner = { message: String(message || ''), tone, actions };
  renderBanner();
}

function clearBanner() {
  state.banner = null;
  renderBanner();
}

function renderBanner() {
  const host = $('status-banner-host');
  if (!host) return;
  if (!state.banner) {
    setChildren(host);
    return;
  }
  const { message, tone, actions } = state.banner;
  const actionButtons = (actions || []).map((act) =>
    el('button', {
      type: 'button',
      className: act.className || 'btn btn-secondary btn-xs',
      text: act.label,
      onClick: act.onClick,
    })
  );
  actionButtons.push(
    el('button', {
      type: 'button',
      className: 'btn btn-ghost btn-xs',
      text: 'Dismiss',
      onClick: clearBanner,
    })
  );

  const bannerNode = el(
    'div',
    { className: `banner banner-${tone}` },
    el('span', { text: message }),
    el('div', { className: 'banner-actions' }, actionButtons)
  );
  setChildren(host, bannerNode);
}

function handleToolError(err, contextLabel = 'Action') {
  if (err instanceof BridgeError && err.isRevisionConflict) {
    const revText =
      err.currentRevision !== null && err.currentRevision !== undefined
        ? ` (server revision: ${err.currentRevision})`
        : '';
    showBanner(
      `${contextLabel} hit an optimistic revision conflict${revText}. Reload the latest state before retrying.`,
      'warning',
      [
        {
          label: 'Reload Latest State',
          className: 'btn btn-primary btn-xs',
          onClick: () => {
            clearBanner();
            refreshAllData();
          },
        },
      ]
    );
    return;
  }
  const code = err instanceof BridgeError && err.code ? `[${err.code}] ` : '';
  const msg = err?.message || 'Unexpected error';
  showBanner(`${contextLabel} failed: ${code}${msg}`, 'error');
}

// ---------------- BRIDGE CONNECTION ----------------

const bridge = connect(APP_ID, {
  onInit() {
    state.bridgeReady = true;
    updateHeaderPills();
    if (!state.bootstrapped) {
      state.bootstrapped = true;
      bootstrapApp();
    }
  },
  onState() {
    refreshAllData({ silent: true });
  },
  onTheme() {
    // Theme attribute already applied in bridge.js.
  },
  onViewport() {
    // Mode attribute already applied in bridge.js.
  },
});

async function callTool(toolName, toolArgs = {}, options = {}) {
  return bridge.invoke(toolName, toolArgs, options);
}

// ---------------- TAB NAVIGATION ----------------

function switchTab(tabKey) {
  state.activeTab = tabKey;
  const buttons = document.querySelectorAll('.tab-btn[data-tab]');
  for (const btn of buttons) {
    const active = btn.dataset.tab === tabKey;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  }
  const panels = ['studio', 'datasets', 'builder', 'runs', 'exports'];
  for (const key of panels) {
    const panel = $(`panel-${key}`);
    if (!panel) continue;
    const isActive = key === tabKey;
    panel.hidden = !isActive;
    panel.classList.toggle('is-active', isActive);
  }
  if (tabKey === 'builder') {
    scheduleVramEstimate(50);
  } else if (tabKey === 'runs') {
    if (state.bridgeReady) {
      loadRuns({ silent: true });
    }
  } else if (tabKey === 'exports') {
    if (state.bridgeReady) {
      loadArtifacts({ silent: true });
    }
  }
}

function updateHeaderPills() {
  const bridgePill = $('bridge-status-pill');
  if (bridgePill) {
    bridgePill.textContent = state.bridgeReady ? 'Bridge Connected' : 'Standalone Preview';
    bridgePill.className = state.bridgeReady ? 'pill pill-emerald' : 'pill pill-amber';
  }

  const gpuPill = $('gpu-status-pill');
  if (gpuPill) {
    const rt = state.runtime;
    if (!rt) {
      gpuPill.textContent = 'GPU: Probing...';
      gpuPill.className = 'pill pill-muted tabular';
    } else if (rt.cuda_available) {
      const name = rt.gpu_name || 'CUDA GPU';
      const vram = numOrNull(rt.gpu_vram_gb);
      gpuPill.textContent = vram !== null ? `${name} · ${vram.toFixed(1)} GB` : name;
      gpuPill.className = 'pill pill-emerald tabular';
    } else {
      gpuPill.textContent = rt.gpu_name ? `${rt.gpu_name} (No CUDA)` : 'CPU / Dry-Run Mode';
      gpuPill.className = 'pill pill-amber tabular';
    }
  }

  const activeCount = state.runs.filter((r) => ACTIVE_RUN_STATUSES.has(String(r.status || '').toLowerCase())).length;
  const activePill = $('active-runs-pill');
  if (activePill) {
    activePill.textContent = `${activeCount} Active Run${activeCount === 1 ? '' : 's'}`;
    activePill.className = activeCount > 0 ? 'pill pill-blue pill-btn tabular' : 'pill pill-muted pill-btn tabular';
  }

  const cStudio = $('tab-count-studio');
  if (cStudio) cStudio.textContent = String(state.catalog.length);
  const cDatasets = $('tab-count-datasets');
  if (cDatasets) cDatasets.textContent = String(state.datasets.length);
  const cRuns = $('tab-count-runs');
  if (cRuns) cRuns.textContent = String(state.runs.length);
  const cExports = $('tab-count-exports');
  if (cExports) cExports.textContent = String(state.artifacts.length);
}

// ---------------- TAB 1: RUNTIME & PRESETS ----------------

function normalizeCatalogResponse(resp) {
  if (!resp || typeof resp !== 'object') return FALLBACK_CATALOG.slice();
  const rawList = Array.isArray(resp.modalities)
    ? resp.modalities
    : Array.isArray(resp.presets)
      ? resp.presets
      : Array.isArray(resp.catalog)
        ? resp.catalog
        : resp.modalities && typeof resp.modalities === 'object'
          ? Object.entries(resp.modalities).map(([key, val]) => ({ modality: key, ...(val || {}) }))
          : null;

  if (!rawList || rawList.length === 0) return FALLBACK_CATALOG.slice();

  const fallbackMap = new Map(FALLBACK_CATALOG.map((item) => [item.modality, item]));
  const merged = [];

  for (const item of rawList) {
    if (!item || typeof item !== 'object') continue;
    const modKey = item.modality || item.id || item.key;
    if (!modKey) continue;
    const base = fallbackMap.get(modKey) || {
      modality: modKey,
      label: item.name || item.label || modKey,
      category: 'text_vision',
      badge: modKey.toUpperCase(),
      description: item.description || '',
      methods: [],
      dataset_formats: [],
      default_preset: {},
    };
    const backendMethods = Array.isArray(item.methods)
      ? item.methods.map((m) => (typeof m === 'string' ? m : m?.id || m?.name)).filter(Boolean)
      : base.methods;
    const backendFormats = Array.isArray(item.dataset_formats)
      ? item.dataset_formats.map((f) => (typeof f === 'string' ? f : f?.id || f?.name)).filter(Boolean)
      : Array.isArray(item.formats)
        ? item.formats
        : base.dataset_formats;
    const backendPreset =
      item.default_preset || item.recommended || item.defaults || item.preset || {};
    const mergedTargetModules = Array.isArray(backendPreset.target_modules)
      ? backendPreset.target_modules
      : Array.isArray(item.target_modules)
        ? item.target_modules
        : base.default_preset.target_modules;
    const mergedBaseModels =
      Array.isArray(item.base_models) && item.base_models.length > 0
        ? item.base_models
        : Array.isArray(base.base_models)
          ? base.base_models
          : [];
    const mergedBaseModel =
      backendPreset.base_model ||
      (mergedBaseModels.length > 0 ? mergedBaseModels[0] : base.default_preset.base_model);

    merged.push({
      ...base,
      label: item.label || item.name || base.label,
      description: item.description || base.description,
      methods: backendMethods.length > 0 ? backendMethods : base.methods,
      dataset_formats: backendFormats.length > 0 ? backendFormats : base.dataset_formats,
      base_models: mergedBaseModels,
      post_training_presets: Array.isArray(item.post_training_presets) ? item.post_training_presets : [],
      default_preset: {
        ...base.default_preset,
        ...backendPreset,
        base_model: mergedBaseModel,
        target_modules: mergedTargetModules,
        modality: modKey,
      },
    });
    fallbackMap.delete(modKey);
  }

  for (const remaining of fallbackMap.values()) {
    merged.push(remaining);
  }
  return merged;
}

function renderRuntimeSection() {
  const summaryGrid = $('runtime-summary-grid');
  const envList = $('runtime-env-list');
  const pkgGrid = $('runtime-packages-grid');
  const pkgSummary = $('pkg-summary-pill');
  const rt = state.runtime;

  if (summaryGrid) {
    const cudaOk = Boolean(rt?.cuda_available);
    const gpuName = rt?.gpu_name || (rt ? 'No CUDA GPU detected' : 'Awaiting host probe');
    const vramVal = numOrNull(rt?.gpu_vram_gb);
    const pyPath = rt?.shared_python || rt?.python_executable || '—';

    setChildren(
      summaryGrid,
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'CUDA Accelerator' }),
        el('div', { className: 'kpi-value', text: cudaOk ? 'Available' : rt ? 'Unavailable' : 'Pending' }),
        el('div', { className: 'kpi-sub', text: gpuName, title: gpuName })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'GPU VRAM' }),
        el('div', { className: 'kpi-value tabular', text: vramVal !== null ? `${vramVal.toFixed(1)} GB` : '—' }),
        el('div', { className: 'kpi-sub', text: vramVal !== null && vramVal >= 24 ? 'High-VRAM 24 GB+ class' : 'Adapter training' })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Shared ML Python' }),
        el('div', { className: 'kpi-value mono', text: pyPath.split('/').slice(-3).join('/') || pyPath, title: pyPath }),
        el('div', { className: 'kpi-sub', text: rt?.python_version ? `Python ${rt.python_version}` : 'Overlay runtime' })
      )
    );
  }

  if (envList) {
    const envs = rt?.env_vars && typeof rt.env_vars === 'object' ? Object.entries(rt.env_vars) : [];
    if (envs.length === 0) {
      setChildren(
        envList,
        el(
          'div',
          { className: 'env-row' },
          el('span', { className: 'env-key', text: 'STORAGE_GUARD' }),
          el('span', { className: 'env-val', text: '/var/lib/agent-rocko (zero C: writes)' })
        )
      );
    } else {
      setChildren(
        envList,
        envs.map(([k, v]) =>
          el(
            'div',
            { className: 'env-row' },
            el('span', { className: 'env-key', text: k }),
            el('span', { className: 'env-val', text: String(v), title: String(v) })
          )
        )
      );
    }
  }

  if (pkgGrid) {
    const entries = normalizePackages(rt?.packages);
    const installedCount = entries.filter((p) => p.installed).length;
    if (pkgSummary) {
      pkgSummary.textContent = `${installedCount} / ${entries.length} installed`;
      pkgSummary.className = installedCount > 0 ? 'pill pill-emerald tabular' : 'pill pill-muted tabular';
    }
    setChildren(
      pkgGrid,
      entries.map((pkg) => {
        const label = pkg.installed && pkg.version ? `${pkg.name} ${pkg.version}` : pkg.name;
        return el('span', {
          className: pkg.installed ? 'pill pill-emerald tabular' : 'pill pill-muted',
          text: label,
          title: pkg.installed ? `Installed: ${pkg.version || 'yes'}` : 'Not installed in active runtime',
        });
      })
    );
  }
}

function normalizePackages(rawPackages) {
  const seen = new Map();
  if (Array.isArray(rawPackages)) {
    for (const item of rawPackages) {
      if (!item) continue;
      if (typeof item === 'string') {
        seen.set(item, { name: item, installed: true, version: '' });
      } else if (typeof item === 'object' && item.name) {
        seen.set(item.name, {
          name: item.name,
          installed: Boolean(item.installed ?? item.available ?? item.version),
          version: item.version ? String(item.version) : '',
        });
      }
    }
  } else if (rawPackages && typeof rawPackages === 'object') {
    for (const [name, info] of Object.entries(rawPackages)) {
      if (typeof info === 'string') {
        seen.set(name, { name, installed: Boolean(info), version: info });
      } else if (typeof info === 'boolean') {
        seen.set(name, { name, installed: info, version: '' });
      } else if (info && typeof info === 'object') {
        seen.set(name, {
          name,
          installed: Boolean(info.installed ?? info.available ?? info.version),
          version: info.version ? String(info.version) : '',
        });
      }
    }
  }
  if (seen.size === 0) {
    for (const name of CORE_PACKAGES) {
      seen.set(name, { name, installed: false, version: '' });
    }
  }
  return Array.from(seen.values());
}

function renderModalityFilters() {
  const bar = $('modality-filter-bar');
  if (!bar) return;
  const filters = [
    { key: 'all', label: `All (${state.catalog.length})` },
    { key: 'text_vision', label: 'Text & Vision' },
    { key: 'audio_voice', label: 'Audio & Voice' },
    { key: 'media_rag', label: 'Diffusion & RAG' },
  ];
  setChildren(
    bar,
    filters.map((f) =>
      el('button', {
        type: 'button',
        className: `filter-btn${state.modalityFilter === f.key ? ' is-active' : ''}`,
        text: f.label,
        onClick: () => {
          state.modalityFilter = f.key;
          renderModalityFilters();
          renderPresetsGrid();
        },
      })
    )
  );
}

function renderPresetsGrid() {
  const grid = $('presets-grid');
  if (!grid) return;
  const items =
    state.modalityFilter === 'all'
      ? state.catalog
      : state.catalog.filter((m) => m.category === state.modalityFilter);

  setChildren(
    grid,
    items.map((mod) => {
      const p = mod.default_preset || {};
      const methodChips = (mod.methods || []).slice(0, 6).map((m) => el('span', { className: 'chip', text: m }));
      if ((mod.methods || []).length > 6) {
        methodChips.push(el('span', { className: 'chip', text: `+${mod.methods.length - 6} more` }));
      }
      const badgeTone =
        mod.modality === 'audio_music'
          ? 'pill pill-violet'
          : mod.modality === 'llm' || mod.modality === 'vlm'
            ? 'pill pill-blue'
            : 'pill pill-emerald';

      const modelList = Array.isArray(mod.base_models) ? mod.base_models : [];
      const modelChips = modelList.slice(0, 5).map((bm) =>
        el('button', {
          type: 'button',
          className: 'chip',
          text: bm.includes('/') ? bm.split('/').slice(-1)[0] : bm,
          title: `Load ${bm} in Builder`,
          onClick: () =>
            loadPresetIntoBuilder({
              ...mod,
              default_preset: {
                ...p,
                base_model: bm,
                model_params_b: inferModelParamsB(bm, p.model_params_b),
              },
            }),
        })
      );
      if (modelList.length > 5) {
        modelChips.push(
          el('span', { className: 'chip', text: `+${modelList.length - 5} models`, title: modelList.join(', ') })
        );
      }

      return el(
        'article',
        { className: 'preset-card' },
        el(
          'div',
          { className: 'preset-top' },
          el('h3', { className: 'preset-title', text: mod.label }),
          el('span', { className: badgeTone, text: mod.badge || mod.modality })
        ),
        el('p', { className: 'preset-desc', text: mod.description }),
        el('div', { className: 'chip-wrap' }, methodChips),
        modelChips.length > 0 ? el('div', { className: 'chip-wrap' }, modelChips) : null,
        (mod.post_training_presets || []).map((preset) => el('div', { className: 'preset-meta-item' }, [
          el('span', { className: 'preset-meta-k', text: `${preset.label} · ${preset.license}` }),
          el('span', { className: 'preset-meta-v', text: preset.description }),
          el('button', { type: 'button', className: 'btn btn-sm', text: 'Apply to recipe', onClick: () => {
            loadPresetIntoBuilder(mod);
            switchTab('builder');
            const method = $('cfg-method');
            if (method && Array.from(method.options).some((option) => option.value === 'diffusers_lora')) method.value = 'diffusers_lora';
            const options = $('cfg-method-options');
            if (options) options.value = JSON.stringify({ distillation_preset: preset.id }, null, 2);
            scheduleVramEstimate(60);
          } }),
        ])),
        el(
          'div',
          { className: 'preset-meta' },
          el(
            'div',
            { className: 'preset-meta-item' },
            el('span', { className: 'preset-meta-k', text: 'Recommended Base' }),
            el('span', { className: 'preset-meta-v mono', text: p.base_model || 'Custom', title: p.base_model || '' })
          ),
          el(
            'div',
            { className: 'preset-meta-item' },
            el('span', { className: 'preset-meta-k', text: 'Default Method' }),
            el('span', { className: 'preset-meta-v mono', text: p.method || (mod.methods[0] || '—') })
          ),
          el(
            'div',
            { className: 'preset-meta-item' },
            el('span', { className: 'preset-meta-k', text: 'LoRA / Precision' }),
            el('span', {
              className: 'preset-meta-v tabular',
              text: `r=${p.lora_rank ?? 16} · ${p.precision || 'bf16'} · seq ${p.max_seq_len ?? 2048}`,
            })
          ),
          el(
            'div',
            { className: 'preset-meta-item' },
            el('span', { className: 'preset-meta-k', text: 'Dataset Formats' }),
            el('span', {
              className: 'preset-meta-v mono',
              text: (mod.dataset_formats || []).slice(0, 2).join(', ') || 'jsonl',
              title: (mod.dataset_formats || []).join(', '),
            })
          )
        ),
        el(
          'div',
          { className: 'preset-footer' },
          el('span', { className: 'field-hint mono', text: mod.modality }),
          el('button', {
            type: 'button',
            className: 'btn btn-primary btn-sm',
            text: 'Load Preset in Builder',
            onClick: () => loadPresetIntoBuilder(mod),
          })
        )
      );
    })
  );
}

function loadPresetIntoBuilder(mod) {
  const p = mod.default_preset || {};
  state.activeRecipeId = null;
  state.activeRecipeRevision = null;
  state.preflightResult = null;
  state.pendingLiveLaunch = false;
  applyRecipeToForm(
    {
      modality: mod.modality,
      method: p.method || mod.methods[0] || 'qlora_4bit',
      base_model: p.base_model || '',
      output_slug: p.output_slug || `${mod.modality}-adapter`,
      dataset_id: '',
      trigger_word: p.trigger_word || '',
      lora_rank: p.lora_rank ?? 16,
      lora_alpha: p.lora_alpha ?? 32,
      lora_dropout: p.lora_dropout ?? 0.05,
      target_modules: Array.isArray(p.target_modules) ? p.target_modules : [],
      learning_rate: p.learning_rate ?? 0.0002,
      lr_scheduler: ALLOWED_LR_SCHEDULERS.has(p.lr_scheduler) ? p.lr_scheduler : 'cosine',
      epochs: p.epochs ?? 3,
      max_steps: Math.max(0, Math.trunc(Number(p.max_steps ?? 0) || 0)),
      batch_size: p.batch_size ?? 2,
      grad_accum: p.grad_accum ?? 4,
      max_seq_len: p.max_seq_len ?? 2048,
      precision: ALLOWED_PRECISIONS.has(p.precision) ? p.precision : 'bf16',
      optimizer: ALLOWED_OPTIMIZERS.has(p.optimizer) ? p.optimizer : 'adamw',
      grad_checkpointing: p.grad_checkpointing ?? true,
      save_steps: p.save_steps ?? 200,
      eval_steps: p.eval_steps ?? 100,
      method_options: p.method_options || {},
    },
    p.model_params_b
  );
  renderRecipeSelector();
  renderPreflightResult();
  renderLaunchConfirm();
  switchTab('builder');
  showBanner(`Loaded "${mod.label}" preset into Train Builder.`, 'info');
}

// ---------------- TAB 2: DATASETS ----------------

function populateDatasetModalityControls() {
  const modSel = $('ds-modality');
  if (!modSel) return;
  const current = modSel.value || 'llm';
  setChildren(
    modSel,
    state.catalog.map((m) => el('option', { value: m.modality, text: m.label }))
  );
  modSel.value = state.catalog.some((m) => m.modality === current) ? current : state.catalog[0].modality;
  populateDatasetFormatOptions();
}

function populateDatasetFormatOptions() {
  const modSel = $('ds-modality');
  const fmtSel = $('ds-format');
  if (!modSel || !fmtSel) return;
  const mod = state.catalog.find((m) => m.modality === modSel.value) || state.catalog[0];
  const formats = mod?.dataset_formats?.length ? mod.dataset_formats : ['chatml_jsonl'];
  const current = fmtSel.value;
  setChildren(
    fmtSel,
    formats.map((f) => el('option', { value: f, text: f }))
  );
  if (formats.includes(current)) {
    fmtSel.value = current;
  }
  syncDatasetInlineAvailability();
}

function syncDatasetInlineAvailability() {
  const fmt = $('ds-format')?.value || 'chatml_jsonl';
  const folderOnly = FOLDER_ONLY_FORMATS.has(fmt);
  const inlineBtn = $('ds-mode-inline-btn');
  if (inlineBtn) {
    inlineBtn.disabled = folderOnly;
    inlineBtn.title = folderOnly
      ? `${fmt} requires a local folder path; inline starter rows are not supported.`
      : 'Create a starter dataset from inline sample_rows';
  }
  if (folderOnly && state.dsRegisterMode === 'inline') {
    setDatasetRegisterMode('path');
  }
}

function setDatasetRegisterMode(mode) {
  const fmt = $('ds-format')?.value || 'chatml_jsonl';
  if (mode === 'inline' && FOLDER_ONLY_FORMATS.has(fmt)) {
    state.dsRegisterMode = 'path';
    showBanner(`Format "${fmt}" requires a local folder path; inline starter mode is disabled.`, 'warning');
  } else {
    state.dsRegisterMode = mode === 'inline' ? 'inline' : 'path';
  }
  const pathBtn = $('ds-mode-path-btn');
  const inlineBtn = $('ds-mode-inline-btn');
  const pathGroup = $('ds-path-group');
  const inlineGroup = $('ds-inline-group');
  if (pathBtn) pathBtn.classList.toggle('is-active', state.dsRegisterMode === 'path');
  if (inlineBtn) inlineBtn.classList.toggle('is-active', state.dsRegisterMode === 'inline');
  if (pathGroup) pathGroup.hidden = state.dsRegisterMode !== 'path';
  if (inlineGroup) inlineGroup.hidden = state.dsRegisterMode !== 'inline';
}

function fillInlineDatasetExample() {
  const fmt = $('ds-format')?.value || 'chatml_jsonl';
  if (FOLDER_ONLY_FORMATS.has(fmt)) {
    showBanner(`Format "${fmt}" requires a local folder path; inline examples do not apply.`, 'warning');
    return;
  }
  const rows = INLINE_FORMAT_EXAMPLES[fmt] || INLINE_FORMAT_EXAMPLES.chatml_jsonl;
  const area = $('ds-samples-json');
  if (area) {
    area.value = JSON.stringify(rows, null, 2);
  }
}

function parseInlineSampleRows(rawInput, format) {
  const serializeItem = (item, idx) => {
    if (format === 'plain_text') {
      if (typeof item === 'string') {
        const cleaned = item.trim();
        if (!cleaned) throw new Error(`Row ${idx + 1} is empty.`);
        return cleaned;
      }
      if (item && typeof item === 'object' && !Array.isArray(item) && typeof item.text === 'string' && item.text.trim()) {
        return item.text.trim();
      }
      throw new Error(`Row ${idx + 1} for plain_text must be a non-empty string or {"text": "..."} object.`);
    }
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error(`Row ${idx + 1} for ${format} must be a JSON object.`);
    }
    return JSON.stringify(item);
  };

  let rows = null;
  try {
    const parsed = JSON.parse(rawInput);
    if (Array.isArray(parsed)) {
      rows = parsed.map((item, idx) => serializeItem(item, idx));
    } else if (parsed && typeof parsed === 'object') {
      rows = [serializeItem(parsed, 0)];
    } else if (format === 'plain_text' && typeof parsed === 'string') {
      rows = [serializeItem(parsed, 0)];
    } else {
      throw new Error('Input must be a JSON array of objects or newline-delimited JSONL rows.');
    }
  } catch (arrayErr) {
    const lines = rawInput
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
    if (lines.length === 0) {
      throw new Error('Inline sample_rows must contain at least one row.');
    }
    if (format === 'plain_text') {
      rows = lines.map((line, idx) => {
        try {
          return serializeItem(JSON.parse(line), idx);
        } catch (_plainErr) {
          return line;
        }
      });
    } else {
      rows = lines.map((line, idx) => {
        let parsedLine;
        try {
          parsedLine = JSON.parse(line);
        } catch (parseErr) {
          throw new Error(`Line ${idx + 1} is not valid JSON: ${parseErr.message}`);
        }
        return serializeItem(parsedLine, idx);
      });
    }
    if (!rows || rows.length === 0) {
      throw arrayErr;
    }
  }

  if (rows.length === 0) {
    throw new Error('Inline sample_rows must contain at least one row.');
  }
  if (rows.length > MAX_SAMPLE_ROWS) {
    throw new Error(`Inline sample_rows supports at most ${MAX_SAMPLE_ROWS} rows (got ${rows.length}).`);
  }
  for (let i = 0; i < rows.length; i += 1) {
    if (rows[i].length > MAX_SAMPLE_ROW_LENGTH) {
      throw new Error(`Row ${i + 1} exceeds the ${MAX_SAMPLE_ROW_LENGTH}-character limit.`);
    }
  }
  return rows;
}

async function handleDatasetRegisterSubmit(event) {
  event.preventDefault();
  const name = ($('ds-name')?.value || '').trim();
  const modality = $('ds-modality')?.value || 'llm';
  const format = $('ds-format')?.value || 'chatml_jsonl';

  if (!name) {
    showBanner('Enter a dataset name before registering.', 'warning');
    return;
  }

  const payload = { name, modality, format };
  if (state.dsRegisterMode === 'path') {
    const pathVal = ($('ds-path')?.value || '').trim();
    if (!pathVal) {
      showBanner('Provide a valid E: or /var/lib/agent-rocko dataset path.', 'warning');
      return;
    }
    payload.path = pathVal;
  } else {
    if (FOLDER_ONLY_FORMATS.has(format)) {
      showBanner(`Format "${format}" requires a local folder path and cannot be created from inline sample_rows.`, 'warning');
      setDatasetRegisterMode('path');
      return;
    }
    const rawJson = ($('ds-samples-json')?.value || '').trim();
    if (!rawJson) {
      showBanner('Enter inline sample_rows or click "Insert Format Example".', 'warning');
      return;
    }
    try {
      payload.sample_rows = parseInlineSampleRows(rawJson, format);
    } catch (parseErr) {
      showBanner(`Invalid inline sample_rows: ${parseErr.message}`, 'error');
      return;
    }
  }

  const submitBtn = $('ds-register-submit-btn');
  if (submitBtn) submitBtn.disabled = true;
  try {
    const resp = await callTool('dataset_register', payload);
    state.selectedDatasetId = resp.dataset_id || null;
    state.datasetValidation = resp;
    await loadDatasets({ silent: true });
    renderDatasetValidation();
    showBanner(`Registered dataset "${name}" (${resp.valid_count ?? resp.item_count ?? 0} valid items).`, 'success');
  } catch (err) {
    handleToolError(err, 'Register dataset');
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
}

async function validateDataset(datasetId) {
  try {
    const resp = await callTool('dataset_validate', { dataset_id: datasetId });
    state.selectedDatasetId = datasetId;
    state.datasetValidation = resp;
    renderDatasetsList();
    renderDatasetValidation();
    const invalid = numOrNull(resp.invalid_count) || 0;
    showBanner(
      invalid === 0
        ? `Dataset validated cleanly (${resp.valid_count ?? resp.item_count ?? 0} valid rows).`
        : `Dataset validation found ${invalid} invalid row(s).`,
      invalid === 0 ? 'success' : 'warning'
    );
  } catch (err) {
    handleToolError(err, 'Validate dataset');
  }
}

async function confirmDeleteDataset(ds, deleteFiles) {
  const payload = {
    dataset_id: ds.dataset_id || ds.id,
    delete_files: Boolean(deleteFiles),
  };
  const rev = numOrNull(ds.revision);
  if (rev !== null) {
    payload.expected_revision = rev;
  }
  try {
    await callTool('dataset_delete', payload);
    state.pendingDeleteDatasetId = null;
    if (state.selectedDatasetId === payload.dataset_id) {
      state.selectedDatasetId = null;
      state.datasetValidation = null;
    }
    await loadDatasets({ silent: true });
    renderDatasetValidation();
    showBanner(`Deleted dataset "${ds.name || payload.dataset_id}".`, 'info');
  } catch (err) {
    handleToolError(err, 'Delete dataset');
  }
}

function renderDatasetsList() {
  const host = $('datasets-list-host');
  if (!host) return;
  if (state.datasets.length === 0) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'No registered datasets yet. Register a local E: / /var/lib/agent-rocko path or create an inline starter dataset.',
      })
    );
    return;
  }

  setChildren(
    host,
    state.datasets.map((ds) => {
      const dsId = ds.dataset_id || ds.id;
      const isSelected = state.selectedDatasetId === dsId;
      const isDeleting = state.pendingDeleteDatasetId === dsId;
      const validCount = numOrNull(ds.valid_count);
      const itemCount = numOrNull(ds.item_count);
      const countLabel =
        validCount !== null && itemCount !== null
          ? `${validCount}/${itemCount} valid`
          : itemCount !== null
            ? `${itemCount} items`
            : 'unverified';

      let deleteConfirmEl = null;
      if (isDeleting) {
        const delFilesCheckbox = el('input', { type: 'checkbox', checked: false });
        deleteConfirmEl = el(
          'div',
          { className: 'inline-confirm is-danger' },
          el('div', { text: `Remove dataset "${ds.name || dsId}" from Rocko Train Studio?` }),
          el(
            'label',
            { className: 'checkbox-inline' },
            delFilesCheckbox,
            el('span', { text: 'Also delete app-created starter files on disk' })
          ),
          el(
            'div',
            { className: 'action-row' },
            el('button', {
              type: 'button',
              className: 'btn btn-danger btn-xs',
              text: 'Confirm Delete',
              onClick: () => confirmDeleteDataset(ds, delFilesCheckbox.checked),
            }),
            el('button', {
              type: 'button',
              className: 'btn btn-ghost btn-xs',
              text: 'Cancel',
              onClick: () => {
                state.pendingDeleteDatasetId = null;
                renderDatasetsList();
              },
            })
          )
        );
      }

      return el(
        'div',
        { className: `item-card${isSelected ? ' is-selected' : ''}` },
        el(
          'div',
          { className: 'item-card-top' },
          el(
            'div',
            {},
            el('div', { className: 'item-title', text: ds.name || dsId }),
            el('div', { className: 'item-path', text: ds.path || 'inline' })
          ),
          el(
            'div',
            { className: 'chip-wrap' },
            el('span', { className: 'pill pill-blue', text: ds.modality || 'llm' }),
            el('span', { className: 'pill pill-muted mono', text: ds.format || 'jsonl' }),
            el('span', {
              className: ds.invalid_count > 0 ? 'pill pill-amber tabular' : 'pill pill-emerald tabular',
              text: countLabel,
            }),
            ds.revision !== undefined
              ? el('span', { className: 'pill pill-muted tabular', text: `rev ${ds.revision}` })
              : null
          )
        ),
        el(
          'div',
          { className: 'action-row' },
          el('button', {
            type: 'button',
            className: 'btn btn-secondary btn-xs',
            text: 'Validate & Inspect',
            onClick: () => validateDataset(dsId),
          }),
          el('button', {
            type: 'button',
            className: 'btn btn-blue btn-xs',
            text: 'Use in Builder',
            onClick: () => {
              const dsSelect = $('cfg-dataset-id');
              if (dsSelect) dsSelect.value = dsId;
              const modSelect = $('cfg-modality');
              if (ds.modality && modSelect && modSelect.value !== ds.modality) {
                modSelect.value = ds.modality;
                syncBuilderMethodsForModality();
              }
              switchTab('builder');
              showBanner(`Selected dataset "${ds.name || dsId}" in Train Builder.`, 'info');
            },
          }),
          el('button', {
            type: 'button',
            className: 'btn btn-danger btn-xs',
            text: 'Delete',
            onClick: () => {
              state.pendingDeleteDatasetId = dsId;
              renderDatasetsList();
            },
          })
        ),
        deleteConfirmEl
      );
    })
  );
}

function renderDatasetValidation() {
  const host = $('dataset-validation-host');
  const subtitle = $('ds-validation-subtitle');
  if (!host) return;
  const report = state.datasetValidation;
  if (!report) {
    if (subtitle) subtitle.textContent = 'Select or register a dataset to view schema checks and sample rows';
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'No validation report loaded yet. Click "Validate & Inspect" on any dataset.',
      })
    );
    return;
  }

  if (subtitle) {
    subtitle.textContent = `Dataset ID: ${report.dataset_id || state.selectedDatasetId || '—'}`;
  }

  const itemCount = numOrNull(report.item_count) ?? 0;
  const validCount = numOrNull(report.valid_count) ?? 0;
  const invalidCount = numOrNull(report.invalid_count) ?? 0;
  const missingFiles = Array.isArray(report.missing_files) ? report.missing_files : [];
  const errors = Array.isArray(report.errors) ? report.errors : [];
  const samples = Array.isArray(report.samples) ? report.samples : [];
  const labelCounts = Array.isArray(report.label_counts)
    ? report.label_counts
        .filter((entry) => entry && typeof entry === 'object' && entry.label !== undefined)
        .map((entry) => [String(entry.label), entry.count ?? 0])
    : report.label_counts && typeof report.label_counts === 'object'
      ? Object.entries(report.label_counts)
      : [];

  const blocks = [
    el(
      'div',
      { className: 'kpi-grid' },
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Total Rows' }),
        el('div', { className: 'kpi-value tabular', text: String(itemCount) })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Valid' }),
        el('div', { className: 'kpi-value tabular', text: String(validCount) })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Invalid' }),
        el('div', { className: 'kpi-value tabular', text: String(invalidCount) })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Missing Files' }),
        el('div', { className: 'kpi-value tabular', text: String(missingFiles.length) })
      )
    ),
  ];

  if (labelCounts.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: 'Label Distribution' }),
        el(
          'div',
          { className: 'chip-wrap' },
          labelCounts.map(([lbl, cnt]) =>
            el('span', { className: 'pill pill-blue tabular', text: `${lbl}: ${cnt}` })
          )
        )
      )
    );
  }

  if (missingFiles.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: 'Missing File References' }),
        missingFiles.slice(0, 10).map((f) =>
          el('div', { className: 'issue-row issue-error mono', text: String(f) })
        )
      )
    );
  }

  if (errors.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: `Validation Errors (${errors.length})` }),
        errors.slice(0, 15).map((e) => {
          const text =
            typeof e === 'string'
              ? e
              : e && typeof e === 'object'
                ? `${e.line !== undefined ? `Line ${e.line}: ` : ''}${e.message || JSON.stringify(e)}`
                : String(e);
          return el('div', { className: 'issue-row issue-warning', text });
        })
      )
    );
  }

  if (samples.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: `Sample Preview (${samples.length})` }),
        samples.slice(0, 5).map((sample) =>
          el('pre', {
            className: 'sample-box',
            text: typeof sample === 'string' ? sample : JSON.stringify(sample, null, 2),
          })
        )
      )
    );
  } else {
    blocks.push(el('div', { className: 'field-hint', text: 'No sample rows returned for preview.' }));
  }

  setChildren(host, blocks);
}

function populateSplitAuditSelectors() {
  const trainSel = $('audit-train-ds');
  const evalSel = $('audit-eval-ds');
  if (!trainSel || !evalSel) return;
  const prevTrain = trainSel.value;
  const prevEval = evalSel.value;

  const makeOpts = (placeholder) => [
    el('option', { value: '', text: placeholder }),
    ...state.datasets.map((ds) => {
      const id = ds.dataset_id || ds.id;
      return el('option', {
        value: id,
        text: `${ds.name || id} (${ds.format || 'jsonl'}, ${ds.item_count ?? 0} rows)`,
      });
    }),
  ];

  setChildren(trainSel, makeOpts('Select training split…'));
  setChildren(evalSel, makeOpts('Select val/test split…'));

  if (prevTrain && state.datasets.some((d) => (d.dataset_id || d.id) === prevTrain)) {
    trainSel.value = prevTrain;
  } else if (state.datasets.length >= 1) {
    trainSel.value = state.datasets[0].dataset_id || state.datasets[0].id;
  }

  if (prevEval && state.datasets.some((d) => (d.dataset_id || d.id) === prevEval)) {
    evalSel.value = prevEval;
  } else if (state.datasets.length >= 2) {
    evalSel.value = state.datasets[1].dataset_id || state.datasets[1].id;
  }
}

async function handleRunSplitAudit() {
  const trainId = $('audit-train-ds')?.value || '';
  const evalId = $('audit-eval-ds')?.value || '';
  if (!trainId || !evalId) {
    showBanner('Select both a Train Split Dataset and a Val/Test Split Dataset first.', 'warning');
    return;
  }
  const paramsB = numOrNull($('audit-model-params')?.value);
  const effBatch = numOrNull($('audit-target-eff')?.value);
  const payload = {
    train_dataset_id: trainId,
    eval_dataset_id: evalId,
  };
  if (paramsB !== null && paramsB >= 0.01) payload.model_params_b = paramsB;
  if (effBatch !== null && effBatch >= 1) payload.target_effective_batch = Math.trunc(effBatch);

  const btn = $('run-split-audit-btn');
  if (btn) btn.disabled = true;
  try {
    const resp = await callTool('dataset_split_audit', payload);
    state.splitAuditResult = resp;
    renderSplitAuditResult();
    const leaked = numOrNull(resp.total_leaked_eval_rows) ?? 0;
    showBanner(
      resp.status === 'clean'
        ? `Split audit clean across ${resp.train_count ?? 0} train & ${resp.eval_count ?? 0} eval rows.`
        : leaked === 0
          ? 'No overlap found in usable rows. Review skipped rows before trusting the split.'
        : `Split audit detected ${leaked} leaked eval row(s) (${(resp.leakage_pct ?? 0).toFixed(1)}%).`,
      resp.status === 'clean' ? 'success' : 'warning'
    );
  } catch (err) {
    handleToolError(err, 'Split leakage audit');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function applyBatchRecToBuilder(rec, auditRes) {
  const batchEl = $('cfg-batch-size');
  const accumEl = $('cfg-grad-accum');
  const seqEl = $('cfg-max-seq-len');
  const gcEl = $('cfg-grad-checkpointing');
  const gpuEl = $('vram-gpu-gb');
  const paramsEl = $('vram-model-params');
  if (batchEl) batchEl.value = String(rec.micro_batch_size);
  if (accumEl) accumEl.value = String(rec.grad_accum);
  if (seqEl && rec.seq_len) seqEl.value = String(rec.seq_len);
  if (gcEl) gcEl.checked = Boolean(rec.grad_checkpointing);
  if (gpuEl) gpuEl.value = String(rec.gpu_vram_gb);
  if (paramsEl && auditRes?.model_params_b) paramsEl.value = String(auditRes.model_params_b);
  switchTab('builder');
  scheduleVramEstimate(40);
  showBanner(
    `Applied ${rec.gpu_vram_gb} GB batch preset (micro-batch ${rec.micro_batch_size} × grad_accum ${rec.grad_accum}, seq ${rec.seq_len}).`,
    'info'
  );
}

function renderSplitAuditResult() {
  const host = $('split-audit-host');
  const pill = $('split-audit-status-pill');
  if (!host) return;
  const r = state.splitAuditResult;
  if (!r) {
    if (pill) {
      pill.textContent = 'Idle';
      pill.className = 'pill pill-muted';
    }
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'Choose train and validation/test splits above, then click "Run Split Leakage Audit" to check exact/normalized overlap, token percentiles, and 12/24/48 GB batch recommendations.',
      })
    );
    return;
  }

  const st = String(r.status || 'clean');
  if (pill) {
    pill.textContent = st === 'clean' ? 'Clean · 0% Leakage' : st === 'warning' ? `Warning · ${Number(r.leakage_pct || 0).toFixed(1)}%` : `Leaked · ${Number(r.leakage_pct || 0).toFixed(1)}%`;
    pill.className = st === 'clean' ? 'pill pill-emerald tabular' : st === 'warning' ? 'pill pill-amber tabular' : 'pill pill-red tabular';
  }

  const ts = r.token_stats || {};
  const blocks = [
    el(
      'div',
      { className: 'kpi-grid' },
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Train / Eval Rows' }),
        el('div', { className: 'kpi-value tabular', text: `${r.train_count ?? 0} / ${r.eval_count ?? 0}` }),
        el('div', { className: 'kpi-sub tabular', text: `dups: ${r.train_internal_duplicates ?? 0} / ${r.eval_internal_duplicates ?? 0}` })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Exact Leaks' }),
        el('div', { className: 'kpi-value tabular', text: `${r.exact_sample_leaks ?? 0} sample · ${r.exact_prompt_leaks ?? 0} prompt` }),
        el('div', { className: 'kpi-sub tabular', text: `total leaked rows: ${r.total_leaked_eval_rows ?? 0}` })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Normalized Leaks' }),
        el('div', { className: 'kpi-value tabular', text: `${r.normalized_sample_leaks ?? 0} sample · ${r.normalized_prompt_leaks ?? 0} prompt` }),
        el('div', { className: 'kpi-sub tabular', text: `leakage rate: ${Number(r.leakage_pct ?? 0).toFixed(2)}%` })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Token p50 / p95 / Max' }),
        el('div', { className: 'kpi-value tabular', text: `${ts.p50 ?? 0} / ${ts.p95 ?? 0} / ${ts.max ?? 0}` }),
        el('div', { className: 'kpi-sub tabular', text: `rec. max_seq_len: ${ts.recommended_max_seq_len ?? 1024}` })
      )
    ),
  ];

  const gpuRecs = Array.isArray(r.gpu_recommendations) ? r.gpu_recommendations : [];
  if (gpuRecs.length > 0) {
    const hdr = el(
      'tr',
      {},
      el('th', { text: 'GPU Tier' }),
      el('th', { text: 'Fit' }),
      el('th', { text: 'Micro-Batch' }),
      el('th', { text: 'Grad Accum' }),
      el('th', { text: 'Eff. Batch' }),
      el('th', { text: 'Seq Len' }),
      el('th', { text: 'Est. VRAM / Headroom' }),
      el('th', { text: 'Action' })
    );
    const body = gpuRecs.map((rec) =>
      el(
        'tr',
        {},
        el('td', { className: 'tabular mono', text: `${rec.gpu_vram_gb} GB` }),
        el('td', {}, el('span', { className: statusPillClass(rec.status), text: rec.status })),
        el('td', { className: 'tabular', text: String(rec.micro_batch_size) }),
        el('td', { className: 'tabular', text: String(rec.grad_accum) }),
        el('td', { className: 'tabular', text: String(rec.effective_batch_size) }),
        el('td', { className: 'tabular', text: String(rec.seq_len) }),
        el('td', { className: 'tabular', text: `${Number(rec.estimated_vram_gb).toFixed(2)} GB (${Number(rec.headroom_gb) >= 0 ? '+' : ''}${Number(rec.headroom_gb).toFixed(2)} GB)` }),
        el(
          'td',
          {},
          el('button', {
            type: 'button',
            className: 'btn btn-blue btn-xs',
            text: 'Apply to Builder',
            disabled: !rec.fits,
            title: rec.note,
            onClick: () => applyBatchRecToBuilder(rec, r),
          })
        )
      )
    );
    blocks.push(
      el(
        'div',
        { className: 'table-wrap' },
        el('table', { className: 'data-table' }, el('thead', {}, hdr), el('tbody', {}, body))
      )
    );
  }

  const recs = Array.isArray(r.recommendations) ? r.recommendations : [];
  if (recs.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'recs-list' },
        recs.map((txt) =>
          el('div', { className: `rec-item${st === 'clean' ? ' is-good' : ''}`, text: txt })
        )
      )
    );
  }

  const examples = Array.isArray(r.leak_examples) ? r.leak_examples : [];
  if (examples.length > 0) {
    const exHdr = el(
      'tr',
      {},
      el('th', { text: 'Eval Row #' }),
      el('th', { text: 'Leak Type' }),
      el('th', { text: 'Prompt Preview' })
    );
    const exBody = examples.map((ex) =>
      el(
        'tr',
        {},
        el('td', { className: 'tabular mono', text: String(ex.eval_index) }),
        el('td', {}, el('span', { className: 'pill pill-red mono', text: ex.kind })),
        el('td', { className: 'mono leak-preview-cell', text: ex.preview || '' })
      )
    );
    blocks.push(
      el(
        'div',
        { className: 'table-wrap' },
        el('table', { className: 'data-table' }, el('thead', {}, exHdr), el('tbody', {}, exBody))
      )
    );
  }

  setChildren(host, blocks);
}

// ---------------- TAB 3: TRAIN BUILDER & VRAM ----------------

function populateBuilderControls() {
  const modSel = $('cfg-modality');
  if (modSel) {
    const prev = modSel.value || 'llm';
    setChildren(
      modSel,
      state.catalog.map((m) => el('option', { value: m.modality, text: m.label }))
    );
    modSel.value = state.catalog.some((m) => m.modality === prev) ? prev : state.catalog[0].modality;
  }
  syncBuilderMethodsForModality();
  populateBuilderDatasetDropdown();
  renderRecipeSelector();
}

function syncBuilderMethodsForModality(preferredMethod = null) {
  const modKey = $('cfg-modality')?.value || 'llm';
  const methodSel = $('cfg-method');
  if (!methodSel) return;
  const mod = state.catalog.find((m) => m.modality === modKey) || state.catalog[0];
  const methods = mod?.methods?.length ? mod.methods : ['qlora_4bit'];
  const prev = preferredMethod || methodSel.value;
  setChildren(
    methodSel,
    methods.map((m) => el('option', { value: m, text: m }))
  );
  methodSel.value = methods.includes(prev) ? prev : methods[0];
  const modelListEl = $('cfg-base-model-list');
  if (modelListEl) {
    const models = Array.isArray(mod?.base_models) ? mod.base_models : [];
    setChildren(
      modelListEl,
      models.map((bm) => el('option', { value: bm }))
    );
  }
  renderMethodQuickOptions();
}

function renderMethodQuickOptions() {
  const host = $('method-quick-options');
  if (!host) return;
  const mod = $('cfg-modality')?.value || 'llm';
  const method = $('cfg-method')?.value || '';
  const presets = [];
  if (mod === 'llm' && method === 'lora_plus') {
    presets.push({ label: 'LoRA+ Ratio 16', obj: { lora_plus_ratio: 16 } });
  } else if (mod === 'llm' && method === 'dpo') {
    presets.push({ label: 'Set dpo_beta: 0.1', obj: { dpo_beta: 0.1 } });
  } else if (mod === 'llm' && method === 'orpo') {
    presets.push({ label: 'Set orpo_lambda: 0.1', obj: { orpo_lambda: 0.1 } });
  } else if (mod === 'llm' && method === 'grpo') {
    presets.push({ label: 'GRPO Group 4', obj: { group_size: 4, max_new_tokens: 256 } });
  } else if (mod === 'llm') {
    presets.push({ label: '10% Eval Split', obj: { eval_split: 0.1 } });
  } else if (mod === 'vlm') {
    presets.push({ label: 'Train Vision Projector', obj: { train_vision_projector: true } });
  } else if (mod === 'audio_music') {
    presets.push({
      label: 'ACE-Step LoKr Defaults',
      obj: { lokr_linear_dim: 16, lokr_linear_alpha: 32, lokr_factor: -1, training_shift: 3.0 },
    });
  } else if (mod === 'tts_voice' && method === 'coqui_tts_finetune') {
    presets.push({ label: 'English Coqui', obj: { language: 'en', eval_split: 0.1 } });
  } else if (mod === 'tts_voice' && method === 'tts_lora_generic') {
    presets.push({ label: 'Audio Token Offset', obj: { audio_token_offset: 0 } });
  } else if (mod === 'asr_whisper') {
    presets.push({ label: 'English Transcribe', obj: { language: 'en', task: 'transcribe' } });
  } else if (mod === 'diffusion') {
    presets.push({ label: '1024px FLUX.2 / Diffusion', obj: { resolution: 1024 } });
    presets.push({ label: 'AnyFlow 4-Step Distill', obj: { resolution: 1024, distillation_preset: 'anyflow_fast_steps' } });
  } else if (mod === 'embedding_cls') {
    presets.push({ label: 'InfoNCE temp 0.05', obj: { loss_type: 'infonce', temperature: 0.05 } });
  }

  setChildren(
    host,
    presets.map((p) =>
      el('button', {
        type: 'button',
        className: 'btn btn-ghost btn-xs',
        text: p.label,
        onClick: () => {
          const area = $('cfg-method-options');
          if (area) area.value = JSON.stringify(p.obj, null, 2);
        },
      })
    )
  );
}

function populateBuilderDatasetDropdown() {
  const sel = $('cfg-dataset-id');
  if (!sel) return;
  const prev = sel.value;
  const options = [el('option', { value: '', text: '— None selected —' })];
  for (const ds of state.datasets) {
    const id = ds.dataset_id || ds.id;
    options.push(
      el('option', {
        value: id,
        text: `${ds.name || id} (${ds.modality || '?'} · ${ds.format || '?'})`,
      })
    );
  }
  setChildren(sel, options);
  if (prev && state.datasets.some((d) => (d.dataset_id || d.id) === prev)) {
    sel.value = prev;
  }
}

function normalizeRecipeItem(item) {
  if (!item || typeof item !== 'object') return {};
  const nested = item.recipe && typeof item.recipe === 'object' ? item.recipe : {};
  return {
    ...nested,
    ...item,
    recipe_id: item.recipe_id || item.id || nested.recipe_id || nested.id,
    revision: item.revision ?? nested.revision,
  };
}

function renderRecipeSelector() {
  const sel = $('recipe-select');
  const revPill = $('recipe-rev-pill');
  if (sel) {
    const opts = [el('option', { value: '', text: '— Unsaved draft / New recipe —' })];
    for (const raw of state.recipes) {
      const r = normalizeRecipeItem(raw);
      const id = r.recipe_id;
      if (!id) continue;
      opts.push(
        el('option', {
          value: id,
          text: `${r.output_slug || r.name || id} [${r.modality || '?'} / ${r.method || '?'}]`,
        })
      );
    }
    setChildren(sel, opts);
    sel.value = state.activeRecipeId || '';
  }
  if (revPill) {
    if (state.activeRecipeId) {
      revPill.textContent = `ID: ${state.activeRecipeId.slice(0, 14)} · rev ${state.activeRecipeRevision ?? 1}`;
      revPill.className = 'pill pill-emerald tabular';
    } else {
      revPill.textContent = 'Unsaved draft';
      revPill.className = 'pill pill-muted tabular';
    }
  }
}

function applyRecipeToForm(recipe, explicitParamsB = null) {
  if (!recipe || typeof recipe !== 'object') return;
  const modSel = $('cfg-modality');
  if (modSel && recipe.modality) {
    modSel.value = recipe.modality;
  }
  syncBuilderMethodsForModality(recipe.method);

  const setVal = (id, v) => {
    const input = $(id);
    if (input && v !== undefined && v !== null) input.value = String(v);
  };

  setVal('cfg-base-model', recipe.base_model ?? '');
  setVal('cfg-output-slug', recipe.output_slug ?? '');
  setVal('cfg-dataset-id', recipe.dataset_id ?? '');
  setVal('cfg-trigger-word', recipe.trigger_word ?? '');
  setVal('cfg-lora-rank', recipe.lora_rank ?? 16);
  setVal('cfg-lora-alpha', recipe.lora_alpha ?? 32);
  setVal('cfg-lora-dropout', recipe.lora_dropout ?? 0.05);
  setVal('cfg-precision', ALLOWED_PRECISIONS.has(recipe.precision) ? recipe.precision : 'bf16');

  const tm = Array.isArray(recipe.target_modules)
    ? recipe.target_modules.join(', ')
    : typeof recipe.target_modules === 'string'
      ? recipe.target_modules
      : '';
  setVal('cfg-target-modules', tm);

  setVal('cfg-learning-rate', recipe.learning_rate ?? 0.0002);
  setVal('cfg-lr-scheduler', ALLOWED_LR_SCHEDULERS.has(recipe.lr_scheduler) ? recipe.lr_scheduler : 'cosine');
  setVal('cfg-optimizer', ALLOWED_OPTIMIZERS.has(recipe.optimizer) ? recipe.optimizer : 'adamw');
  setVal('cfg-epochs', recipe.epochs ?? 3);
  setVal('cfg-max-steps', Math.max(0, Math.trunc(Number(recipe.max_steps ?? 0) || 0)));
  setVal('cfg-batch-size', recipe.batch_size ?? 2);
  setVal('cfg-grad-accum', recipe.grad_accum ?? 4);
  setVal('cfg-max-seq-len', recipe.max_seq_len ?? 2048);
  setVal('cfg-save-steps', recipe.save_steps ?? 200);
  setVal('cfg-eval-steps', recipe.eval_steps ?? 100);

  const gc = $('cfg-grad-checkpointing');
  if (gc) gc.checked = recipe.grad_checkpointing !== false;

  const mo = $('cfg-method-options');
  if (mo) {
    mo.value =
      recipe.method_options && typeof recipe.method_options === 'object' && Object.keys(recipe.method_options).length > 0
        ? JSON.stringify(recipe.method_options, null, 2)
        : '';
  }

  const paramsInput = $('vram-model-params');
  if (paramsInput) {
    const inferred =
      explicitParamsB !== null && explicitParamsB !== undefined
        ? explicitParamsB
        : numOrNull(recipe.model_params_b) !== null
          ? Number(recipe.model_params_b)
          : inferModelParamsB(recipe.base_model, Number(paramsInput.value) || 8.0);
    paramsInput.value = String(inferred);
  }
  const gpuInput = $('vram-gpu-gb');
  if (gpuInput && numOrNull(recipe.gpu_vram_gb) !== null) {
    gpuInput.value = String(Number(recipe.gpu_vram_gb));
  }

  scheduleVramEstimate(60);
}

function collectRecipePayload() {
  const targetModulesRaw = ($('cfg-target-modules')?.value || '').trim();
  const targetModules = targetModulesRaw
    ? targetModulesRaw
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
    : [];

  let methodOptions = {};
  const moRaw = ($('cfg-method-options')?.value || '').trim();
  if (moRaw) {
    const parsed = JSON.parse(moRaw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
      throw new Error('method_options must be a JSON object.');
    }
    const invalidKeys = Object.keys(parsed).filter((k) => !ALLOWED_METHOD_OPTION_KEYS.has(k));
    if (invalidKeys.length > 0) {
      throw new Error(`Unsupported method_options key(s): ${invalidKeys.join(', ')}`);
    }
    methodOptions = parsed;
  }

  const precisionVal = $('cfg-precision')?.value || 'bf16';
  const lrSchedulerVal = $('cfg-lr-scheduler')?.value || 'cosine';
  const optimizerVal = $('cfg-optimizer')?.value || 'adamw';
  const rawMaxSteps = Number($('cfg-max-steps')?.value ?? 0);

  const payload = {
    modality: $('cfg-modality')?.value || 'llm',
    method: $('cfg-method')?.value || 'qlora_4bit',
    base_model: ($('cfg-base-model')?.value || '').trim(),
    output_slug: ($('cfg-output-slug')?.value || '').trim(),
    lora_rank: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-lora-rank')?.value || 16)))),
    lora_alpha: Math.max(1, Math.min(1024, Math.trunc(Number($('cfg-lora-alpha')?.value || 32)))),
    lora_dropout: Math.max(0, Math.min(0.9, Number($('cfg-lora-dropout')?.value ?? 0.05))),
    target_modules: targetModules.slice(0, 64),
    learning_rate: Math.max(0, Math.min(1, Number($('cfg-learning-rate')?.value || 0.0002))),
    lr_scheduler: ALLOWED_LR_SCHEDULERS.has(lrSchedulerVal) ? lrSchedulerVal : 'cosine',
    epochs: Math.max(1, Math.min(10000, Math.trunc(Number($('cfg-epochs')?.value || 3)))),
    max_steps: Number.isFinite(rawMaxSteps) ? Math.max(0, Math.min(10000000, Math.trunc(rawMaxSteps))) : 0,
    batch_size: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-batch-size')?.value || 2)))),
    grad_accum: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-grad-accum')?.value || 4)))),
    max_seq_len: Math.max(16, Math.min(1000000, Math.trunc(Number($('cfg-max-seq-len')?.value || 2048)))),
    precision: ALLOWED_PRECISIONS.has(precisionVal) ? precisionVal : 'bf16',
    optimizer: ALLOWED_OPTIMIZERS.has(optimizerVal) ? optimizerVal : 'adamw',
    grad_checkpointing: Boolean($('cfg-grad-checkpointing')?.checked),
    save_steps: Math.max(1, Math.min(1000000, Math.trunc(Number($('cfg-save-steps')?.value || 200)))),
    eval_steps: Math.max(1, Math.min(1000000, Math.trunc(Number($('cfg-eval-steps')?.value || 100)))),
    method_options: methodOptions,
  };

  const modelParamsB = numOrNull($('vram-model-params')?.value);
  if (modelParamsB !== null) {
    payload.model_params_b = Math.max(0.01, Math.min(1000, modelParamsB));
  }
  const gpuVramGb = numOrNull($('vram-gpu-gb')?.value);
  if (gpuVramGb !== null) {
    payload.gpu_vram_gb = Math.max(1, Math.min(1024, gpuVramGb));
  }

  const datasetId = ($('cfg-dataset-id')?.value || '').trim();
  if (datasetId) payload.dataset_id = datasetId;

  const triggerWord = ($('cfg-trigger-word')?.value || '').trim();
  if (triggerWord) payload.trigger_word = triggerWord;

  if (state.activeRecipeId) {
    payload.recipe_id = state.activeRecipeId;
    if (numOrNull(state.activeRecipeRevision) !== null) {
      payload.expected_revision = Number(state.activeRecipeRevision);
    }
  }
  return payload;
}

async function saveCurrentRecipe({ silentSuccess = false } = {}) {
  let payload;
  try {
    payload = collectRecipePayload();
  } catch (parseErr) {
    showBanner(parseErr.message, 'warning');
    return null;
  }
  if (!payload.base_model || !payload.output_slug) {
    showBanner('Base model and output slug are required to save a recipe.', 'warning');
    return null;
  }

  const saveBtn = $('save-recipe-btn');
  if (saveBtn) saveBtn.disabled = true;
  try {
    const resp = await callTool('recipe_save', payload);
    state.activeRecipeId = resp.recipe_id || resp.recipe?.recipe_id || state.activeRecipeId;
    state.activeRecipeRevision = resp.revision ?? resp.recipe?.revision ?? 1;
    await loadRecipes({ silent: true });
    renderRecipeSelector();
    if (!silentSuccess) {
      showBanner(`Saved recipe "${payload.output_slug}" (rev ${state.activeRecipeRevision}).`, 'success');
    }
    return state.activeRecipeId;
  } catch (err) {
    handleToolError(err, 'Save recipe');
    return null;
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

function collectVramInputs() {
  const precisionVal = $('cfg-precision')?.value || 'bf16';
  const optimizerVal = $('cfg-optimizer')?.value || 'adamw';
  return {
    modality: $('cfg-modality')?.value || 'llm',
    method: $('cfg-method')?.value || 'qlora_4bit',
    model_params_b: Math.max(0.01, Math.min(1000, Number($('vram-model-params')?.value || 8))),
    seq_len: Math.max(16, Math.min(1000000, Math.trunc(Number($('cfg-max-seq-len')?.value || 2048)))),
    batch_size: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-batch-size')?.value || 2)))),
    grad_accum: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-grad-accum')?.value || 4)))),
    lora_rank: Math.max(1, Math.min(512, Math.trunc(Number($('cfg-lora-rank')?.value || 16)))),
    precision: ALLOWED_PRECISIONS.has(precisionVal) ? precisionVal : 'bf16',
    grad_checkpointing: Boolean($('cfg-grad-checkpointing')?.checked),
    gpu_vram_gb: Math.max(1, Math.min(1024, Number($('vram-gpu-gb')?.value || 24))),
    optimizer: ALLOWED_OPTIMIZERS.has(optimizerVal) ? optimizerVal : 'adamw',
  };
}

function computeLocalVramPreview(inp) {
  const bytesPerParam =
    inp.method === 'qlora_4bit' || inp.precision === '4bit'
      ? 0.6
      : inp.precision === '8bit' || inp.method === 'whisper_lora_8bit'
        ? 1.05
        : inp.precision === 'fp32'
          ? 4.0
          : 2.0;
  const weights = inp.model_params_b * bytesPerParam;
  const isFull = inp.method === 'full_sft' || inp.method === 'cpt';
  const trainableFrac = isFull ? 1.0 : Math.min(0.12, (inp.lora_rank / 16) * 0.015);
  const gradients = inp.model_params_b * trainableFrac * 2.0;
  const optimizer = inp.model_params_b * trainableFrac * (isFull ? 4.0 : 2.5);
  const ckptFactor = inp.grad_checkpointing ? 0.35 : 1.0;
  const activations = Math.max(0.35, (inp.batch_size * inp.seq_len * Math.sqrt(inp.model_params_b)) / 3200 * ckptFactor);
  const overhead = 1.1;
  const total = weights + optimizer + gradients + activations + overhead;
  const util = (total / inp.gpu_vram_gb) * 100;
  const headroom = inp.gpu_vram_gb - total;
  return {
    weights_gb: weights,
    optimizer_gb: optimizer,
    gradients_gb: gradients,
    activations_gb: activations,
    overhead_gb: overhead,
    total_gb: total,
    fits: headroom >= 0,
    headroom_gb: headroom,
    utilization_pct: util,
    recommendations:
      headroom >= 0
        ? ['Standalone preview estimate; connect to host for exact backend breakdown.']
        : ['Reduce micro batch size, seq_len, or switch to qlora_4bit with gradient checkpointing.'],
    _preview: true,
  };
}

function scheduleVramEstimate(delayMs = 240) {
  if (state.vramTimer) clearTimeout(state.vramTimer);
  state.vramTimer = setTimeout(() => {
    runVramEstimate();
  }, delayMs);
}

async function runVramEstimate() {
  const inp = collectVramInputs();
  if (!state.bridgeReady) {
    state.vramEstimate = computeLocalVramPreview(inp);
    renderVramBudget();
    return;
  }
  try {
    const resp = await callTool('vram_estimate', inp);
    state.vramEstimate = resp;
    renderVramBudget();
  } catch (_err) {
    state.vramEstimate = computeLocalVramPreview(inp);
    renderVramBudget();
  }
}

function renderVramBudget() {
  const est = state.vramEstimate;
  const gpuGb = Math.max(4, Number($('vram-gpu-gb')?.value || 24));
  const fitPill = $('vram-fit-pill');
  const totalEl = $('vram-total-readout');
  const utilEl = $('vram-util-readout');
  const track = $('vram-bar-track');
  const legend = $('vram-legend');
  const recs = $('vram-recommendations');
  const tabDot = $('tab-vram-dot');

  if (!est) return;

  const weights = numOrNull(est.weights_gb) ?? 0;
  const optimizer = numOrNull(est.optimizer_gb) ?? 0;
  const gradients = numOrNull(est.gradients_gb) ?? 0;
  const activations = numOrNull(est.activations_gb) ?? 0;
  const overhead = numOrNull(est.overhead_gb) ?? 0;
  const total = numOrNull(est.total_gb) ?? weights + optimizer + gradients + activations + overhead;
  const headroom = numOrNull(est.headroom_gb) ?? gpuGb - total;
  const utilPct = numOrNull(est.utilization_pct) ?? (total / gpuGb) * 100;
  const fits = Boolean(est.fits ?? headroom >= 0);
  const tight = fits && utilPct >= 85;

  if (fitPill) {
    fitPill.textContent = !fits
      ? `Exceeds by ${Math.abs(headroom).toFixed(2)} GB`
      : tight
        ? `Tight Fit (${headroom.toFixed(2)} GB free)`
        : `Fits (${headroom.toFixed(2)} GB headroom)`;
    fitPill.className = !fits ? 'pill pill-red tabular' : tight ? 'pill pill-amber tabular' : 'pill pill-emerald tabular';
  }
  if (tabDot) {
    tabDot.className = !fits ? 'tab-dot is-oom' : tight ? 'tab-dot is-tight' : 'tab-dot is-fit';
  }
  if (totalEl) {
    totalEl.textContent = `${total.toFixed(2)} / ${gpuGb.toFixed(1)} GB`;
  }
  if (utilEl) {
    utilEl.textContent = `${utilPct.toFixed(1)}%${est._preview ? ' (preview)' : ''}`;
  }

  const denom = Math.max(gpuGb, total, 0.01);
  const segments = [
    { key: 'weights', label: 'Weights', val: weights, cls: 'vram-seg-weights', color: '#3b82f6' },
    { key: 'optimizer', label: 'Optimizer', val: optimizer, cls: 'vram-seg-optimizer', color: '#8b5cf6' },
    { key: 'gradients', label: 'Gradients', val: gradients, cls: 'vram-seg-gradients', color: '#06b6d4' },
    { key: 'activations', label: 'Activations', val: activations, cls: 'vram-seg-activations', color: '#f59e0b' },
    { key: 'overhead', label: 'Overhead', val: overhead, cls: 'vram-seg-overhead', color: '#64748b' },
  ];

  if (track) {
    setChildren(
      track,
      segments.map((seg) =>
        el('div', {
          className: `vram-seg ${seg.cls}`,
          style: { width: `${Math.max(0, (seg.val / denom) * 100).toFixed(2)}%` },
          title: `${seg.label}: ${seg.val.toFixed(2)} GB`,
        })
      )
    );
  }

  if (legend) {
    setChildren(
      legend,
      segments.map((seg) =>
        el(
          'div',
          { className: 'vram-legend-item' },
          el(
            'span',
            { className: 'vram-legend-left' },
            el('span', { className: 'swatch', style: { backgroundColor: seg.color } }),
            el('span', { text: seg.label })
          ),
          el('span', { className: 'tabular', text: `${seg.val.toFixed(2)} GB` })
        )
      )
    );
  }

  if (recs) {
    const list = Array.isArray(est.recommendations) ? est.recommendations : [];
    setChildren(
      recs,
      list.length > 0
        ? list.map((msg) =>
            el('div', {
              className: `rec-item${fits && !tight ? ' is-good' : ''}`,
              text: String(msg),
            })
          )
        : el('div', {
            className: 'rec-item is-good',
            text: 'Memory profile looks balanced for the target GPU.',
          })
    );
  }
}

async function handleRunPreflight() {
  const recipeId = await saveCurrentRecipe({ silentSuccess: true });
  if (!recipeId) return;
  const btn = $('run-preflight-btn');
  if (btn) btn.disabled = true;
  try {
    const resp = await callTool('preflight', { recipe_id: recipeId });
    state.preflightResult = resp;
    if (resp.vram && typeof resp.vram === 'object') {
      state.vramEstimate = resp.vram;
      renderVramBudget();
    }
    renderPreflightResult();
    showBanner(
      resp.ready ? 'Preflight passed — ready to launch training.' : 'Preflight flagged issues to resolve before live launch.',
      resp.ready ? 'success' : 'warning'
    );
  } catch (err) {
    handleToolError(err, 'Preflight');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderPreflightResult() {
  const host = $('preflight-result-host');
  if (!host) return;
  const pf = state.preflightResult;
  if (!pf) {
    setChildren(host);
    return;
  }
  const issues = Array.isArray(pf.issues) ? pf.issues : [];
  const vramFits = pf.vram?.fits;

  const pills = el(
    'div',
    { className: 'chip-wrap' },
    el('span', {
      className: pf.ready ? 'pill pill-emerald' : 'pill pill-amber',
      text: pf.ready ? 'Preflight Ready' : 'Preflight Blocked',
    }),
    pf.packages_ok !== undefined
      ? el('span', {
          className: pf.packages_ok ? 'pill pill-emerald' : 'pill pill-amber',
          text: pf.packages_ok ? 'Packages OK' : 'Missing Packages',
        })
      : null,
    pf.dataset_ok !== undefined
      ? el('span', {
          className: pf.dataset_ok ? 'pill pill-emerald' : 'pill pill-red',
          text: pf.dataset_ok ? 'Dataset OK' : 'Dataset Issue',
        })
      : null,
    vramFits !== undefined
      ? el('span', {
          className: vramFits ? 'pill pill-emerald' : 'pill pill-red',
          text: vramFits ? 'VRAM Fits' : 'VRAM OOM Risk',
        })
      : null,
    pf.free_bytes !== undefined
      ? el('span', {
          className: 'pill pill-muted tabular',
          text: `E: Free ${fmtBytes(pf.free_bytes)}`,
        })
      : null
  );

  const outputRow = pf.output_dir
    ? el(
        'div',
        { className: 'env-row' },
        el('span', { className: 'env-key', text: 'output_dir' }),
        el('span', { className: 'env-val', text: pf.output_dir, title: pf.output_dir })
      )
    : null;

  const issueNodes = issues.map((iss) => {
    const level = typeof iss === 'object' ? String(iss.level || 'warning').toLowerCase() : 'warning';
    const text = typeof iss === 'object' ? iss.message || JSON.stringify(iss) : String(iss);
    const cls = level === 'error' ? 'issue-row issue-error' : 'issue-row issue-warning';
    return el('div', { className: cls, text });
  });

  setChildren(host, pills, outputRow, issueNodes);
}

function renderLaunchConfirm() {
  const host = $('launch-confirm-host');
  if (!host) return;
  if (!state.pendingLiveLaunch) {
    setChildren(host);
    return;
  }
  const slug = ($('cfg-output-slug')?.value || '').trim() || 'adapter-run';
  const gpuLabel = state.runtime?.gpu_name || 'Local CUDA GPU';
  setChildren(
    host,
    el(
      'div',
      { className: 'inline-confirm' },
      el('div', {
        text: `Confirm Live GPU Launch for "${slug}" on ${gpuLabel}? Worker will execute using Agent Rocko shared ML Python with all caches under /var/lib/agent-rocko.`,
      }),
      el(
        'div',
        { className: 'action-row' },
        el('button', {
          type: 'button',
          className: 'btn btn-emerald btn-xs',
          text: 'Confirm Launch GPU Run',
          onClick: () => {
            state.pendingLiveLaunch = false;
            renderLaunchConfirm();
            launchRun('live');
          },
        }),
        el('button', {
          type: 'button',
          className: 'btn btn-ghost btn-xs',
          text: 'Cancel',
          onClick: () => {
            state.pendingLiveLaunch = false;
            renderLaunchConfirm();
          },
        })
      )
    )
  );
}

async function launchRun(mode) {
  const recipeId = await saveCurrentRecipe({ silentSuccess: true });
  if (!recipeId) return;

  const dryBtn = $('launch-dry-run-btn');
  const liveBtn = $('launch-live-btn');
  if (dryBtn) dryBtn.disabled = true;
  if (liveBtn) liveBtn.disabled = true;
  try {
    const resp = await callTool('run_start', { recipe_id: recipeId, mode });
    state.selectedRunId = resp.run_id || null;
    await loadRuns({ silent: true });
    if (state.selectedRunId) {
      await fetchRunLogs(state.selectedRunId, { silent: true });
    }
    switchTab('runs');
    showBanner(
      mode === 'dry_run'
        ? `Started dry-run verification (${resp.run_id || 'new run'}).`
        : `Launched live GPU training run (${resp.run_id || 'new run'}).`,
      'success'
    );
    ensureRunPolling();
  } catch (err) {
    handleToolError(err, mode === 'dry_run' ? 'Dry-run start' : 'Live GPU launch');
  } finally {
    if (dryBtn) dryBtn.disabled = false;
    if (liveBtn) liveBtn.disabled = false;
  }
}

// ---------------- TAB 4: LIVE RUNS & CURVES ----------------

function renderRunsFilterBar() {
  const bar = $('runs-filter-bar');
  if (!bar) return;
  const opts = [
    { key: 'all', label: 'All' },
    { key: 'active', label: 'Active' },
    { key: 'completed', label: 'Completed' },
    { key: 'failed', label: 'Failed / Cancelled' },
  ];
  setChildren(
    bar,
    opts.map((o) =>
      el('button', {
        type: 'button',
        className: `filter-btn${state.runsFilter === o.key ? ' is-active' : ''}`,
        text: o.label,
        onClick: () => {
          state.runsFilter = o.key;
          renderRunsFilterBar();
          renderRunsTable();
        },
      })
    )
  );
}

function filteredRuns() {
  if (state.runsFilter === 'all') return state.runs;
  return state.runs.filter((r) => {
    const s = String(r.status || '').toLowerCase();
    if (state.runsFilter === 'active') return ACTIVE_RUN_STATUSES.has(s);
    if (state.runsFilter === 'completed') return s === 'completed';
    return s === 'failed' || s === 'cancelled';
  });
}

function getSelectedRun() {
  if (!state.selectedRunId) return null;
  return state.runs.find((r) => (r.run_id || r.id) === state.selectedRunId) || null;
}

function renderRunsTable() {
  updateCompareControls();
  const host = $('runs-table-host');
  if (!host) return;
  const rows = filteredRuns();
  if (rows.length === 0) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text:
          state.runs.length === 0
            ? 'No training runs recorded yet. Launch a Dry-Run or GPU training job from Train Builder.'
            : 'No runs match the current status filter.',
      })
    );
    return;
  }

  const headerRow = el(
    'tr',
    {},
    el('th', { className: 'compare-check-cell', text: 'Cmp' }),
    el('th', { text: 'Run ID / Target' }),
    el('th', { text: 'Modality / Method' }),
    el('th', { text: 'Mode' }),
    el('th', { text: 'Status' }),
    el('th', { text: 'Progress' }),
    el('th', { text: 'Step' }),
    el('th', { text: 'Train Loss' }),
    el('th', { text: 'VRAM' })
  );

  const bodyRows = rows.map((run) => {
    const runId = run.run_id || run.id;
    const isSel = runId === state.selectedRunId;
    const isCmp = state.compareRunIds.has(runId);
    const pct = Math.max(0, Math.min(100, numOrNull(run.progress_pct) ?? 0));
    const status = String(run.status || 'queued');
    const fillCls =
      status === 'completed'
        ? 'mini-progress-fill is-done'
        : status === 'failed' || status === 'cancelled'
          ? 'mini-progress-fill is-fail'
          : 'mini-progress-fill';
    const stepText =
      run.total_steps && run.total_steps > 0
        ? `${run.current_step ?? 0} / ${run.total_steps}`
        : `${run.current_step ?? 0}`;

    const cmpBox = el('input', {
      type: 'checkbox',
      checked: isCmp,
      attrs: { 'aria-label': `Select ${runId} for comparison` },
      onClick: (ev) => ev.stopPropagation(),
      onChange: (ev) => {
        if (ev.target.checked) {
          if (state.compareRunIds.size >= 6) {
            ev.target.checked = false;
            showBanner('Select at most 6 runs for side-by-side comparison.', 'warning');
            return;
          }
          state.compareRunIds.add(runId);
        } else {
          state.compareRunIds.delete(runId);
        }
        updateCompareControls();
      },
    });

    return el(
      'tr',
      {
        className: isSel ? 'is-selected' : '',
        onClick: () => selectRun(runId),
      },
      el('td', { className: 'compare-check-cell' }, cmpBox),
      el('td', { className: 'mono', text: run.output_slug || runId, title: runId }),
      el('td', { text: `${run.modality || '—'} · ${run.method || '—'}` }),
      el('td', {}, el('span', { className: run.mode === 'dry_run' ? 'pill pill-blue' : 'pill pill-violet', text: run.mode || 'live' })),
      el('td', {}, el('span', { className: statusPillClass(status), text: status })),
      el(
        'td',
        {},
        el(
          'div',
          { className: 'mini-progress' },
          el(
            'div',
            { className: 'mini-progress-track' },
            el('div', { className: fillCls, style: { width: `${pct.toFixed(1)}%` } })
          ),
          el('span', { className: 'tabular', text: `${pct.toFixed(0)}%` })
        )
      ),
      el('td', { className: 'tabular', text: stepText }),
      el('td', { className: 'tabular', text: fmtLoss(run.train_loss) }),
      el('td', { className: 'tabular', text: fmtGb(run.vram_gb) })
    );
  });

  setChildren(
    host,
    el('table', { className: 'data-table' }, el('thead', {}, headerRow), el('tbody', {}, bodyRows))
  );
}

function updateCompareControls() {
  const count = state.compareRunIds.size;
  const pill = $('compare-selected-pill');
  const btn = $('run-compare-btn');
  if (pill) {
    pill.textContent = `${count} selected`;
    pill.className = count >= 2 ? 'pill pill-blue tabular' : 'pill pill-muted tabular';
  }
  if (btn) {
    btn.disabled = count < 2 || count > 6;
  }
}

async function handleRunCompare() {
  const runIds = Array.from(state.compareRunIds);
  if (runIds.length < 2 || runIds.length > 6) {
    showBanner('Check between 2 and 6 runs in the table above to compare.', 'warning');
    return;
  }
  const metric = $('compare-metric-select')?.value || 'auto';
  const btn = $('run-compare-btn');
  if (btn) btn.disabled = true;
  try {
    const resp = await callTool('run_compare', { run_ids: runIds, primary_metric: metric });
    state.runCompareResult = resp;
    renderRunCompareResult();
    showBanner(`Compared ${runIds.length} runs by ${resp.metric_used || metric}.`, 'success');
  } catch (err) {
    handleToolError(err, 'Run comparison');
  } finally {
    updateCompareControls();
  }
}

function renderRunCompareResult() {
  const host = $('run-compare-host');
  if (!host) return;
  const cmp = state.runCompareResult;
  if (!cmp) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'Select 2–6 runs using the Cmp checkboxes above and click "Compare Runs" to see hyperparameter diffs, best loss deltas, and winner summary.',
      })
    );
    return;
  }

  const blocks = [];
  const winner = cmp.winner || {};
  const deltas = cmp.metric_deltas || {};
  const hasWinner = Boolean(winner.run_id);

  blocks.push(
    el(
      'div',
      { className: `compare-winner-banner${hasWinner ? '' : ' is-neutral'}` },
      el('span', { text: winner.summary || 'Comparison complete.' }),
      deltas.spread !== undefined
        ? el('span', {
            className: 'pill pill-emerald tabular mono',
            text: `spread: ${Number(deltas.spread).toFixed(4)}${deltas.spread_pct !== undefined ? ` (+${Number(deltas.spread_pct).toFixed(1)}%)` : ''}`,
          })
        : null
    )
  );

  const cmpRuns = Array.isArray(cmp.runs) ? cmp.runs : [];
  if (cmpRuns.length > 0) {
    const mHdr = el(
      'tr',
      {},
      el('th', { text: 'Run' }),
      el('th', { text: 'Status' }),
      el('th', { text: 'Best Eval Loss' }),
      el('th', { text: 'Best Train Loss' }),
      el('th', { text: 'Final Train Loss' }),
      el('th', { text: 'Delta vs Best' }),
      el('th', { text: 'Steps' }),
      el('th', { text: 'Peak VRAM' })
    );
    const mBody = cmpRuns.map((r) => {
      const deltaText =
        r.delta_vs_best === undefined
          ? '—'
          : r.delta_vs_best === 0
            ? (r.is_winner ? 'Winner (0.0000)' : 'Tied (0.0000)')
            : `+${Number(r.delta_vs_best).toFixed(4)}${r.delta_vs_best_pct !== undefined ? ` (+${Number(r.delta_vs_best_pct).toFixed(1)}%)` : ''}`;
      return el(
        'tr',
        { className: r.is_winner ? 'compare-winner-row' : '' },
        el(
          'td',
          {},
          el('div', { className: 'item-title', text: r.name || r.run_id }),
          el('div', { className: 'field-hint mono', text: r.run_id })
        ),
        el(
          'td',
          {},
          el('span', { className: statusPillClass(r.status), text: r.status }),
          r.is_winner ? el('span', { className: 'pill pill-emerald', text: 'Winner' }) : null
        ),
        el('td', { className: 'tabular mono', text: fmtLoss(r.best_eval_loss) }),
        el('td', { className: 'tabular mono', text: fmtLoss(r.best_train_loss) }),
        el('td', { className: 'tabular mono', text: fmtLoss(r.final_train_loss) }),
        el('td', { className: 'tabular mono', text: deltaText }),
        el('td', { className: 'tabular', text: `${r.current_step ?? 0}/${r.total_steps ?? 0}` }),
        el('td', { className: 'tabular', text: fmtGb(r.peak_vram_gb) })
      );
    });
    blocks.push(
      el(
        'div',
        { className: 'table-wrap' },
        el('table', { className: 'data-table' }, el('thead', {}, mHdr), el('tbody', {}, mBody))
      )
    );
  }

  const diffs = Array.isArray(cmp.hyperparam_diffs) ? cmp.hyperparam_diffs : [];
  if (diffs.length > 0) {
    const dHdr = el(
      'tr',
      {},
      el('th', { text: 'Differing Hyperparameter' }),
      ...cmpRuns.map((r) => el('th', { className: 'mono', text: r.name || r.run_id }))
    );
    const dBody = diffs.map((d) =>
      el(
        'tr',
        {},
        el('td', { className: 'mono', text: d.param }),
        ...(d.values || []).map((v) => el('td', { className: 'compare-diff-val tabular', text: v }))
      )
    );
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: `Hyperparameter Diffs (${diffs.length})` }),
        el(
          'div',
          { className: 'table-wrap' },
          el('table', { className: 'data-table' }, el('thead', {}, dHdr), el('tbody', {}, dBody))
        )
      )
    );
  } else {
    blocks.push(
      el('div', { className: 'rec-item is-good', text: 'All tracked recipe hyperparameters are identical across the compared runs.' })
    );
  }

  const shared = Array.isArray(cmp.shared_hyperparams) ? cmp.shared_hyperparams : [];
  if (shared.length > 0) {
    blocks.push(
      el(
        'div',
        { className: 'stack-col' },
        el('div', { className: 'kpi-label', text: 'Shared Settings' }),
        el(
          'div',
          { className: 'chip-wrap' },
          shared.map((s) => el('span', { className: 'chip tabular', text: `${s.param}=${s.value}` }))
        )
      )
    );
  }

  setChildren(host, blocks);
}

async function selectRun(runId) {
  state.selectedRunId = runId;
  state.pendingRunConfirm = null;
  renderRunsTable();
  renderRunDetail();
  if (state.bridgeReady) {
    await fetchRunLogs(runId, { silent: true });
  }
}

function estimateRunEta(run) {
  if (numOrNull(run.eta_seconds) !== null) return fmtEta(run.eta_seconds);
  const status = String(run.status || '').toLowerCase();
  if (status === 'completed') return 'Done';
  if (status === 'failed' || status === 'cancelled') return 'Stopped';
  const pct = numOrNull(run.progress_pct);
  const elapsed = numOrNull(run.elapsed_seconds);
  if (pct !== null && pct > 1 && pct < 100 && elapsed !== null && elapsed > 0) {
    return fmtEta((elapsed / pct) * (100 - pct));
  }
  return '—';
}

function renderRunDetail() {
  const run = getSelectedRun();
  const titleEl = $('run-detail-title');
  const subEl = $('run-detail-subtitle');
  const controlsEl = $('run-control-actions');
  const confirmEl = $('run-confirm-host');
  const kpisEl = $('run-telemetry-kpis');
  const chartHost = $('run-loss-chart-host');
  const pathsEl = $('run-paths-host');

  if (!run) {
    if (titleEl) titleEl.textContent = 'Loss Curve & Telemetry';
    if (subEl) subEl.textContent = 'Select a run above to inspect live step metrics and SVG loss curves';
    if (controlsEl) setChildren(controlsEl);
    if (confirmEl) setChildren(confirmEl);
    if (kpisEl) setChildren(kpisEl);
    if (chartHost) {
      setChildren(chartHost, el('div', { className: 'empty-state', text: 'Select a training run to render its SVG loss curve.' }));
    }
    if (pathsEl) setChildren(pathsEl);
    return;
  }

  const runId = run.run_id || run.id;
  const status = String(run.status || 'queued').toLowerCase();
  const canPause = status === 'running';
  const canResume = status === 'paused';
  const canCancel = ACTIVE_RUN_STATUSES.has(status);

  if (titleEl) titleEl.textContent = `Run ${run.output_slug || runId}`;
  if (subEl) {
    subEl.textContent = `ID: ${runId} · ${run.modality || '—'} / ${run.method || '—'} · rev ${run.revision ?? 1}`;
  }

  if (controlsEl) {
    setChildren(
      controlsEl,
      el('button', {
        type: 'button',
        className: 'btn btn-secondary btn-xs',
        text: 'Pause',
        disabled: !canPause,
        onClick: () => performRunControl(run, 'pause'),
      }),
      el('button', {
        type: 'button',
        className: 'btn btn-blue btn-xs',
        text: 'Resume',
        disabled: !canResume,
        onClick: () => performRunControl(run, 'resume'),
      }),
      el('button', {
        type: 'button',
        className: 'btn btn-danger btn-xs',
        text: 'Cancel',
        disabled: !canCancel,
        onClick: () => {
          state.pendingRunConfirm = { runId, action: 'cancel' };
          renderRunDetail();
        },
      }),
      el('button', {
        type: 'button',
        className: 'btn btn-ghost btn-xs',
        text: 'Delete',
        onClick: () => {
          state.pendingRunConfirm = { runId, action: 'delete' };
          renderRunDetail();
        },
      }),
      status === 'completed'
        ? el('button', {
            type: 'button',
            className: 'btn btn-emerald btn-xs',
            text: 'Export Adapter',
            onClick: () => {
              selectArtifactForExport({
                run_id: runId,
                adapter_path: run.output_dir || '',
                output_slug: run.output_slug || '',
                base_model: run.base_model || '',
                modality: run.modality || '',
              });
              switchTab('exports');
            },
          })
        : null
    );
  }

  if (confirmEl) {
    if (state.pendingRunConfirm && state.pendingRunConfirm.runId === runId) {
      const act = state.pendingRunConfirm.action;
      const msg =
        act === 'cancel'
          ? `Cancel active run "${runId}"? Sends SIGTERM for graceful shutdown.`
          : `Delete run record "${runId}"? This removes it from history.`;
      setChildren(
        confirmEl,
        el(
          'div',
          { className: 'inline-confirm is-danger' },
          el('div', { text: msg }),
          el(
            'div',
            { className: 'action-row' },
            el('button', {
              type: 'button',
              className: 'btn btn-danger btn-xs',
              text: act === 'cancel' ? 'Confirm Cancel Run' : 'Confirm Delete Run',
              onClick: () => {
                state.pendingRunConfirm = null;
                performRunControl(run, act);
              },
            }),
            el('button', {
              type: 'button',
              className: 'btn btn-ghost btn-xs',
              text: 'Keep Run',
              onClick: () => {
                state.pendingRunConfirm = null;
                renderRunDetail();
              },
            })
          )
        )
      );
    } else {
      setChildren(confirmEl);
    }
  }

  if (kpisEl) {
    const stepDisplay =
      run.total_steps && run.total_steps > 0
        ? `${run.current_step ?? 0} / ${run.total_steps}`
        : String(run.current_step ?? 0);
    const epochVal = run.epoch ?? run.current_epoch;
    setChildren(
      kpisEl,
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Status' }),
        el('div', { className: 'kpi-value' }, el('span', { className: statusPillClass(status), text: status }))
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Step' }),
        el('div', { className: 'kpi-value tabular', text: stepDisplay }),
        el('div', { className: 'kpi-sub tabular', text: `${(numOrNull(run.progress_pct) ?? 0).toFixed(1)}%` })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Epoch' }),
        el('div', {
          className: 'kpi-value tabular',
          text: numOrNull(epochVal) !== null ? Number(epochVal).toFixed(2) : '—',
        })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Train / Eval Loss' }),
        el('div', { className: 'kpi-value tabular', text: fmtLoss(run.train_loss) }),
        el('div', { className: 'kpi-sub tabular', text: `eval: ${fmtLoss(run.eval_loss)}` })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'Learning Rate' }),
        el('div', { className: 'kpi-value tabular mono', text: fmtLr(run.learning_rate) })
      ),
      el(
        'div',
        { className: 'kpi-tile' },
        el('div', { className: 'kpi-label', text: 'VRAM / ETA' }),
        el('div', { className: 'kpi-value tabular', text: fmtGb(run.vram_gb) }),
        el('div', { className: 'kpi-sub tabular', text: `ETA: ${estimateRunEta(run)}` })
      )
    );
  }

  renderLossChart(chartHost, run);

  if (pathsEl) {
    const rows = [];
    if (run.script_path) {
      rows.push(
        el(
          'div',
          { className: 'env-row' },
          el('span', { className: 'env-key', text: 'script_path' }),
          el('span', { className: 'env-val', text: run.script_path, title: run.script_path })
        )
      );
    }
    if (run.output_dir) {
      rows.push(
        el(
          'div',
          { className: 'env-row' },
          el('span', { className: 'env-key', text: 'output_dir' }),
          el('span', { className: 'env-val', text: run.output_dir, title: run.output_dir })
        )
      );
    }
    setChildren(pathsEl, rows);
  }
}

function extractLossPoints(run) {
  const raw =
    Array.isArray(run.loss_history) && run.loss_history.length > 0
      ? run.loss_history
      : Array.isArray(state.runTelemetry)
        ? state.runTelemetry
        : [];
  const points = [];
  for (let i = 0; i < raw.length; i += 1) {
    const pt = raw[i];
    if (typeof pt === 'number' && Number.isFinite(pt)) {
      points.push({ step: i + 1, train: pt, eval: null });
    } else if (pt && typeof pt === 'object') {
      const train = numOrNull(pt.train_loss ?? pt.loss);
      const ev = numOrNull(pt.eval_loss);
      const step = numOrNull(pt.step) ?? i + 1;
      if (train !== null || ev !== null) {
        points.push({ step, train, eval: ev });
      }
    }
  }
  if (points.length === 0 && (numOrNull(run.train_loss) !== null || numOrNull(run.eval_loss) !== null)) {
    points.push({
      step: numOrNull(run.current_step) ?? 1,
      train: numOrNull(run.train_loss),
      eval: numOrNull(run.eval_loss),
    });
  }
  points.sort((a, b) => a.step - b.step);
  return points;
}

function renderLossChart(host, run) {
  if (!host) return;
  const pts = extractLossPoints(run);
  if (pts.length === 0) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'Waiting for loss telemetry points (train_loss / eval_loss)...',
      })
    );
    return;
  }

  const allVals = [];
  for (const p of pts) {
    if (p.train !== null) allVals.push(p.train);
    if (p.eval !== null) allVals.push(p.eval);
  }
  let minVal = Math.min(...allVals);
  let maxVal = Math.max(...allVals);
  if (Math.abs(maxVal - minVal) < 1e-6) {
    minVal = Math.max(0, minVal - 0.1);
    maxVal = maxVal + 0.1;
  }
  const minStep = pts[0].step;
  const maxStep = Math.max(pts[pts.length - 1].step, minStep + 1);

  const width = 560;
  const height = 180;
  const padL = 48;
  const padR = 14;
  const padT = 12;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const mapX = (step) =>
    pts.length === 1 ? padL + plotW / 2 : padL + ((step - minStep) / (maxStep - minStep)) * plotW;
  const mapY = (val) => padT + (1 - (val - minVal) / (maxVal - minVal)) * plotH;

  const svgChildren = [];

  // Horizontal grid lines + Y labels
  for (let i = 0; i <= 3; i += 1) {
    const frac = i / 3;
    const y = padT + frac * plotH;
    const val = maxVal - frac * (maxVal - minVal);
    svgChildren.push(
      svgEl('line', {
        x1: padL,
        y1: y.toFixed(1),
        x2: width - padR,
        y2: y.toFixed(1),
        stroke: '#1f2937',
        'stroke-width': '1',
      })
    );
    const lbl = svgEl('text', {
      x: padL - 6,
      y: (y + 3.5).toFixed(1),
      fill: '#94a3b8',
      'font-size': '10',
      'text-anchor': 'end',
      'font-family': 'ui-monospace, monospace',
    });
    lbl.textContent = val.toFixed(3);
    svgChildren.push(lbl);
  }

  // X-axis step labels
  const startLbl = svgEl('text', {
    x: padL,
    y: height - 5,
    fill: '#64748b',
    'font-size': '10',
    'text-anchor': 'start',
    'font-family': 'ui-monospace, monospace',
  });
  startLbl.textContent = `step ${minStep}`;
  const endLbl = svgEl('text', {
    x: width - padR,
    y: height - 5,
    fill: '#64748b',
    'font-size': '10',
    'text-anchor': 'end',
    'font-family': 'ui-monospace, monospace',
  });
  endLbl.textContent = `step ${pts[pts.length - 1].step}`;
  svgChildren.push(startLbl, endLbl);

  // Train loss series
  const trainPts = pts.filter((p) => p.train !== null);
  if (trainPts.length > 0) {
    const coords = trainPts.map((p) => `${mapX(p.step).toFixed(1)},${mapY(p.train).toFixed(1)}`);
    if (trainPts.length >= 2) {
      const areaCoords = [
        `${mapX(trainPts[0].step).toFixed(1)},${(padT + plotH).toFixed(1)}`,
        ...coords,
        `${mapX(trainPts[trainPts.length - 1].step).toFixed(1)},${(padT + plotH).toFixed(1)}`,
      ];
      svgChildren.push(
        svgEl('polygon', {
          points: areaCoords.join(' '),
          fill: 'rgba(16, 185, 129, 0.14)',
        })
      );
      svgChildren.push(
        svgEl('polyline', {
          points: coords.join(' '),
          fill: 'none',
          stroke: '#10b981',
          'stroke-width': '2.2',
          'stroke-linejoin': 'round',
          'stroke-linecap': 'round',
        })
      );
    }
    const last = trainPts[trainPts.length - 1];
    svgChildren.push(
      svgEl('circle', {
        cx: mapX(last.step).toFixed(1),
        cy: mapY(last.train).toFixed(1),
        r: '3.6',
        fill: '#10b981',
        stroke: '#0b0f17',
        'stroke-width': '1.5',
      })
    );
  }

  // Eval loss series (amber dashed)
  const evalPts = pts.filter((p) => p.eval !== null);
  if (evalPts.length > 0) {
    const coords = evalPts.map((p) => `${mapX(p.step).toFixed(1)},${mapY(p.eval).toFixed(1)}`);
    if (evalPts.length >= 2) {
      svgChildren.push(
        svgEl('polyline', {
          points: coords.join(' '),
          fill: 'none',
          stroke: '#f59e0b',
          'stroke-width': '1.8',
          'stroke-dasharray': '5,3',
          'stroke-linejoin': 'round',
        })
      );
    }
    const lastE = evalPts[evalPts.length - 1];
    svgChildren.push(
      svgEl('circle', {
        cx: mapX(lastE.step).toFixed(1),
        cy: mapY(lastE.eval).toFixed(1),
        r: '3.2',
        fill: '#f59e0b',
      })
    );
  }

  const svgNode = svgEl(
    'svg',
    {
      class: 'loss-svg',
      viewBox: `0 0 ${width} ${height}`,
      preserveAspectRatio: 'none',
      role: 'img',
      'aria-label': `Loss curve across ${pts.length} steps`,
    },
    svgChildren
  );

  const header = el(
    'div',
    { className: 'chart-header' },
    el(
      'div',
      { className: 'chip-wrap' },
      el('span', { className: 'pill pill-emerald tabular', text: `Train Loss (${trainPts.length} pts)` }),
      evalPts.length > 0 ? el('span', { className: 'pill pill-amber tabular', text: `Eval Loss (${evalPts.length} pts)` }) : null
    ),
    el('span', {
      className: 'tabular mono',
      text: `min ${minVal.toFixed(4)} · max ${maxVal.toFixed(4)}`,
    })
  );

  setChildren(host, header, svgNode);
}

async function performRunControl(run, action) {
  const runId = run.run_id || run.id;
  const payload = { run_id: runId, action };
  const rev = numOrNull(run.revision);
  if (rev !== null) payload.expected_revision = rev;

  try {
    const resp = await callTool('run_control', payload);
    if (action === 'delete' || resp.deleted) {
      if (state.selectedRunId === runId) {
        state.selectedRunId = null;
        state.runLogsText = '';
        state.runTelemetry = [];
      }
      showBanner(`Deleted run "${runId}".`, 'info');
    } else {
      showBanner(`Run "${runId}" action "${action}" applied.`, 'success');
    }
    await loadRuns({ silent: true });
    if (state.selectedRunId && action !== 'delete') {
      await fetchRunLogs(state.selectedRunId, { silent: true });
    }
    renderRunLogViewer();
  } catch (err) {
    handleToolError(err, `Run ${action}`);
  }
}

async function fetchRunLogs(runId, { silent = false } = {}) {
  if (!runId) return;
  const payload = { run_id: runId, action: 'read_logs' };

  try {
    const resp = await callTool('run_control', payload);
    if (Array.isArray(resp.logs)) {
      state.runLogsText = resp.logs.join('\n');
    } else if (typeof resp.logs === 'string') {
      state.runLogsText = resp.logs;
    } else {
      state.runLogsText = '';
    }
    state.runTelemetry = Array.isArray(resp.telemetry) ? resp.telemetry : [];
    renderRunLogViewer();
    renderRunDetail();
  } catch (err) {
    if (!silent) handleToolError(err, 'Read worker logs');
  }
}

function renderRunLogViewer() {
  const pre = $('run-log-viewer');
  const meta = $('run-log-meta');
  if (!pre) return;
  if (!state.selectedRunId) {
    pre.textContent = 'Select a run to view worker output.';
    if (meta) meta.textContent = 'Live tail from run_control (read_logs)';
    return;
  }
  const text = state.runLogsText || '(No log lines captured yet.)';
  pre.textContent = text;
  const lineCount = state.runLogsText ? state.runLogsText.split('\n').length : 0;
  if (meta) meta.textContent = `${state.selectedRunId} · ${lineCount} lines`;
  const autoScroll = $('logs-autoscroll')?.checked;
  if (autoScroll) {
    pre.scrollTop = pre.scrollHeight;
  }
}

function ensureRunPolling() {
  const shouldPoll =
    state.bridgeReady &&
    Boolean($('runs-autopoll')?.checked) &&
    state.runs.some((r) => ['queued', 'preparing', 'running'].includes(String(r.status || '').toLowerCase()));

  if (!shouldPoll) {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    return;
  }
  if (state.pollTimer) return;
  state.pollTimer = setInterval(async () => {
    if (!state.bridgeReady || !$('runs-autopoll')?.checked) {
      ensureRunPolling();
      return;
    }
    await loadRuns({ silent: true });
    if (state.activeTab === 'runs' && state.selectedRunId) {
      await fetchRunLogs(state.selectedRunId, { silent: true });
    }
    ensureRunPolling();
  }, 3000);
}

// ---------------- TAB 5: EXPORTS & DEPLOY ----------------

function renderArtifactsList() {
  const host = $('artifacts-list-host');
  if (!host) return;
  if (state.artifacts.length === 0) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'No trained adapters found yet. Complete a run or dry-run, then click "Scan Adapters".',
      })
    );
    return;
  }

  setChildren(
    host,
    state.artifacts.map((art) => {
      const artPath = art.adapter_path || art.path || art.output_dir || '';
      const slug = art.slug || art.output_slug || art.name || artPath.split('/').filter(Boolean).pop() || 'adapter';
      const isSelected = Boolean(artPath && state.selectedArtifactPath === artPath);

      return el(
        'div',
        { className: `item-card${isSelected ? ' is-selected' : ''}` },
        el(
          'div',
          { className: 'item-card-top' },
          el(
            'div',
            {},
            el('div', { className: 'item-title', text: slug }),
            el('div', { className: 'item-path', text: artPath || '(path pending)' })
          ),
          el(
            'div',
            { className: 'chip-wrap' },
            art.modality ? el('span', { className: 'pill pill-blue', text: art.modality }) : null,
            art.format ? el('span', { className: 'pill pill-muted mono', text: art.format }) : null,
            art.size_bytes !== undefined
              ? el('span', { className: 'pill pill-muted tabular', text: fmtBytes(art.size_bytes) })
              : null
          )
        ),
        el(
          'div',
          { className: 'action-row' },
          el('button', {
            type: 'button',
            className: 'btn btn-secondary btn-xs',
            text: 'Select for Export',
            onClick: () => selectArtifactForExport(art),
          }),
          art.modality === 'audio_music'
            ? el('button', {
                type: 'button',
                className: 'btn btn-violet btn-xs',
                text: 'Register ACE-Step',
                onClick: () => {
                  selectArtifactForExport(art);
                  triggerArtifactExport('register_acestep');
                },
              })
            : null,
          el('button', {
            type: 'button',
            className: 'btn btn-emerald btn-xs',
            text: 'GGUF LoRA',
            onClick: () => {
              selectArtifactForExport(art);
              triggerArtifactExport('export_gguf_lora');
            },
          })
        )
      );
    })
  );
}

function selectArtifactForExport(art) {
  const artPath = art.adapter_path || art.path || art.output_dir || '';
  state.selectedArtifactPath = artPath;
  const runInput = $('exp-run-id');
  const slugInput = $('exp-output-slug');
  const pathInput = $('exp-adapter-path');
  const baseInput = $('exp-base-model');
  if (runInput) runInput.value = art.run_id || '';
  if (slugInput) slugInput.value = art.output_slug || art.slug || art.name || '';
  if (pathInput) pathInput.value = artPath;
  if (baseInput && art.base_model) baseInput.value = art.base_model;
  renderArtifactsList();
}

async function triggerArtifactExport(action) {
  const payload = { action };
  const runId = ($('exp-run-id')?.value || '').trim();
  const slug = ($('exp-output-slug')?.value || '').trim();
  const adapterPath = ($('exp-adapter-path')?.value || '').trim();
  const baseModel = ($('exp-base-model')?.value || '').trim();

  if (runId) payload.run_id = runId;
  if (adapterPath) payload.adapter_path = adapterPath;
  if (slug) payload.output_slug = slug;
  if (baseModel && (action === 'merge_safetensors' || action === 'export_gguf_lora' || action === 'eval_smoke')) {
    payload.base_model = baseModel;
  }

  if (!runId && !adapterPath) {
    showBanner('Select a trained adapter or enter a run_id / adapter_path first.', 'warning');
    return;
  }

  const btns = ['exp-btn-acestep', 'exp-btn-merge', 'exp-btn-gguf', 'exp-btn-eval'].map((id) => $(id)).filter(Boolean);
  for (const b of btns) b.disabled = true;

  try {
    const resp = await callTool('artifact_export', payload);
    state.exportReceipt = { action, ...resp };
    renderExportReceipt();
    if (action === 'register_acestep' || action === 'merge_safetensors' || action === 'export_gguf_lora') {
      await loadArtifacts({ silent: true });
    }
    showBanner(resp.message || `Export action "${action}" completed.`, 'success');
  } catch (err) {
    handleToolError(err, `Export (${action})`);
  } finally {
    for (const b of btns) b.disabled = false;
  }
}

function buildCopyCodeBlock(title, content) {
  const copyBtn = el('button', {
    type: 'button',
    className: 'btn btn-secondary btn-xs',
    text: 'Copy',
  });
  copyBtn.addEventListener('click', () => copyTextSafe(content, copyBtn));
  return el(
    'div',
    { className: 'code-block-card' },
    el('div', { className: 'code-block-head' }, el('span', { text: title }), copyBtn),
    el('pre', { className: 'code-block-pre', text: content })
  );
}

function renderExportReceipt() {
  const host = $('export-receipt-host');
  if (!host) return;
  const r = state.exportReceipt;
  if (!r) {
    setChildren(
      host,
      el('div', {
        className: 'empty-state',
        text: 'Run an export, ACE-Step registration, or smoke eval action to view generated paths and copyable commands.',
      })
    );
    return;
  }

  const nodes = [
    el(
      'div',
      { className: 'chip-wrap' },
      el('span', { className: 'pill pill-emerald', text: r.action || 'export' }),
      r.message ? el('span', { className: 'field-hint', text: r.message }) : null
    ),
  ];

  const pathRows = [];
  if (r.output_path) {
    pathRows.push(
      el(
        'div',
        { className: 'env-row' },
        el('span', { className: 'env-key', text: 'output_path' }),
        el('span', { className: 'env-val', text: r.output_path, title: r.output_path })
      )
    );
  }
  if (r.script_path) {
    pathRows.push(
      el(
        'div',
        { className: 'env-row' },
        el('span', { className: 'env-key', text: 'script_path' }),
        el('span', { className: 'env-val', text: r.script_path, title: r.script_path })
      )
    );
  }
  if (pathRows.length > 0) {
    nodes.push(el('div', { className: 'env-list' }, pathRows));
  }

  if (r.command) {
    nodes.push(buildCopyCodeBlock('CLI Command (llama-server --lora / export)', String(r.command)));
  }
  if (r.snippet) {
    const snippetText = typeof r.snippet === 'string' ? r.snippet : JSON.stringify(r.snippet, null, 2);
    nodes.push(buildCopyCodeBlock('Deploy / API Snippet', snippetText));
  }
  if (r.eval_result) {
    const evalText =
      typeof r.eval_result === 'string' ? r.eval_result : JSON.stringify(r.eval_result, null, 2);
    nodes.push(buildCopyCodeBlock('Smoke Eval Result (Base vs Adapter)', evalText));
  }

  setChildren(host, nodes);
}

// ---------------- DATA LOADERS ----------------

async function loadRuntime({ silent = false } = {}) {
  try {
    const resp = await callTool('runtime_status', {});
    state.runtime = resp;
    const detectedVram = numOrNull(resp.gpu_vram_gb);
    const gpuInput = $('vram-gpu-gb');
    if (detectedVram !== null && detectedVram >= 4 && gpuInput) {
      gpuInput.value = String(Math.round(detectedVram));
    }
    renderRuntimeSection();
    updateHeaderPills();
  } catch (err) {
    if (!silent) handleToolError(err, 'Runtime probe');
  }
}

async function loadCatalog({ silent = false } = {}) {
  try {
    const resp = await callTool('catalog_presets', {});
    state.catalog = normalizeCatalogResponse(resp);
    renderModalityFilters();
    renderPresetsGrid();
    populateDatasetModalityControls();
    populateBuilderControls();
    updateHeaderPills();
  } catch (err) {
    if (!silent) handleToolError(err, 'Catalog presets');
  }
}

async function loadDatasets({ silent = false } = {}) {
  try {
    const resp = await callTool('dataset_list', {});
    state.datasets = Array.isArray(resp.datasets) ? resp.datasets : [];
    renderDatasetsList();
    populateSplitAuditSelectors();
    populateBuilderDatasetDropdown();
    updateHeaderPills();
  } catch (err) {
    if (!silent) handleToolError(err, 'List datasets');
  }
}

async function loadRecipes({ silent = false } = {}) {
  try {
    const resp = await callTool('recipe_list', {});
    state.recipes = Array.isArray(resp.recipes) ? resp.recipes : [];
    if (state.activeRecipeId) {
      const match = state.recipes.find((r) => (r.recipe_id || r.id) === state.activeRecipeId);
      if (match && match.revision !== undefined) {
        state.activeRecipeRevision = match.revision;
      }
    }
    renderRecipeSelector();
  } catch (err) {
    if (!silent) handleToolError(err, 'List recipes');
  }
}

async function loadRuns({ silent = false } = {}) {
  try {
    const resp = await callTool('run_list', {});
    state.runs = Array.isArray(resp.runs) ? resp.runs : [];
    const liveIds = new Set(state.runs.map((r) => r.run_id || r.id));
    for (const cid of Array.from(state.compareRunIds)) {
      if (!liveIds.has(cid)) state.compareRunIds.delete(cid);
    }
    if (!state.selectedRunId && state.runs.length > 0) {
      state.selectedRunId = state.runs[0].run_id || state.runs[0].id;
    } else if (
      state.selectedRunId &&
      !state.runs.some((r) => (r.run_id || r.id) === state.selectedRunId)
    ) {
      state.selectedRunId = state.runs[0] ? state.runs[0].run_id || state.runs[0].id : null;
    }
    renderRunsTable();
    renderRunDetail();
    updateHeaderPills();
    ensureRunPolling();
  } catch (err) {
    if (!silent) handleToolError(err, 'List runs');
  }
}

async function loadArtifacts({ silent = false } = {}) {
  try {
    const resp = await callTool('artifact_export', { action: 'list' });
    state.artifacts = Array.isArray(resp.artifacts) ? resp.artifacts : [];
    renderArtifactsList();
    updateHeaderPills();
  } catch (err) {
    if (!silent) handleToolError(err, 'List adapters');
  }
}

async function refreshAllData({ silent = false } = {}) {
  if (!state.bridgeReady) {
    if (!silent) showBanner('Waiting for Agent Rocko host bridge connection.', 'info');
    return;
  }
  await Promise.all([
    loadRuntime({ silent }),
    loadCatalog({ silent }),
    loadDatasets({ silent }),
    loadRecipes({ silent }),
    loadRuns({ silent }),
    loadArtifacts({ silent }),
  ]);
  scheduleVramEstimate(50);
  if (!silent) showBanner('Refreshed runtime, datasets, recipes, runs, and adapters.', 'success');
}

async function bootstrapApp() {
  await Promise.all([
    loadRuntime({ silent: true }),
    loadCatalog({ silent: true }),
    loadDatasets({ silent: true }),
    loadRecipes({ silent: true }),
    loadRuns({ silent: true }),
    loadArtifacts({ silent: true }),
  ]);
  if (state.selectedRunId) {
    await fetchRunLogs(state.selectedRunId, { silent: true });
  }
  scheduleVramEstimate(40);
}

// ---------------- EVENT WIRING ----------------

function wireEvents() {
  // Tab switching + arrow key navigation
  const tabBtns = Array.from(document.querySelectorAll('.tab-btn[data-tab]'));
  for (let i = 0; i < tabBtns.length; i += 1) {
    const btn = tabBtns[i];
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
    btn.addEventListener('keydown', (ev) => {
      if (ev.key === 'ArrowRight' || ev.key === 'ArrowLeft') {
        ev.preventDefault();
        const delta = ev.key === 'ArrowRight' ? 1 : -1;
        const next = tabBtns[(i + delta + tabBtns.length) % tabBtns.length];
        next.focus();
        switchTab(next.dataset.tab);
      }
    });
  }

  $('active-runs-pill')?.addEventListener('click', () => switchTab('runs'));
  $('refresh-all-btn')?.addEventListener('click', () => refreshAllData());
  $('probe-runtime-btn')?.addEventListener('click', () => loadRuntime());

  // Tab 2: Datasets
  $('ds-mode-path-btn')?.addEventListener('click', () => setDatasetRegisterMode('path'));
  $('ds-mode-inline-btn')?.addEventListener('click', () => setDatasetRegisterMode('inline'));
  $('ds-modality')?.addEventListener('change', populateDatasetFormatOptions);
  $('ds-format')?.addEventListener('change', syncDatasetInlineAvailability);
  $('ds-fill-example-btn')?.addEventListener('click', fillInlineDatasetExample);
  $('dataset-register-form')?.addEventListener('submit', handleDatasetRegisterSubmit);
  $('refresh-datasets-btn')?.addEventListener('click', () => loadDatasets());
  $('run-split-audit-btn')?.addEventListener('click', handleRunSplitAudit);

  // Tab 3: Builder & VRAM
  $('recipe-select')?.addEventListener('change', (ev) => {
    const id = ev.target.value;
    if (!id) {
      state.activeRecipeId = null;
      state.activeRecipeRevision = null;
      renderRecipeSelector();
      return;
    }
    const found = state.recipes.find((r) => (r.recipe_id || r.id) === id);
    if (found) {
      const normalized = normalizeRecipeItem(found);
      state.activeRecipeId = normalized.recipe_id;
      state.activeRecipeRevision = normalized.revision ?? 1;
      applyRecipeToForm(normalized);
      renderRecipeSelector();
    }
  });

  $('new-recipe-btn')?.addEventListener('click', () => {
    state.activeRecipeId = null;
    state.activeRecipeRevision = null;
    state.preflightResult = null;
    state.pendingLiveLaunch = false;
    loadPresetIntoBuilder(state.catalog[0]);
  });

  $('save-recipe-btn')?.addEventListener('click', () => saveCurrentRecipe());

  $('cfg-modality')?.addEventListener('change', () => {
    syncBuilderMethodsForModality();
    const mod = state.catalog.find((m) => m.modality === $('cfg-modality')?.value);
    if (mod?.default_preset) {
      const tm = $('cfg-target-modules');
      if (tm && Array.isArray(mod.default_preset.target_modules)) {
        tm.value = mod.default_preset.target_modules.join(', ');
      }
      const paramsEl = $('vram-model-params');
      if (paramsEl && mod.default_preset.model_params_b) {
        paramsEl.value = String(mod.default_preset.model_params_b);
      }
    }
    scheduleVramEstimate(120);
  });

  $('cfg-method')?.addEventListener('change', () => {
    renderMethodQuickOptions();
    scheduleVramEstimate(120);
  });

  $('cfg-base-model')?.addEventListener('input', (ev) => {
    const inferred = inferModelParamsB(ev.target.value, null);
    const paramsInput = $('vram-model-params');
    if (inferred !== null && paramsInput) {
      paramsInput.value = String(inferred);
    }
    scheduleVramEstimate(240);
  });

  const vramWatchedIds = [
    'vram-model-params',
    'vram-gpu-gb',
    'cfg-max-seq-len',
    'cfg-batch-size',
    'cfg-grad-accum',
    'cfg-lora-rank',
    'cfg-precision',
    'cfg-optimizer',
    'cfg-grad-checkpointing',
  ];
  for (const id of vramWatchedIds) {
    const node = $(id);
    if (!node) continue;
    node.addEventListener('input', () => scheduleVramEstimate(220));
    node.addEventListener('change', () => scheduleVramEstimate(120));
  }

  $('run-preflight-btn')?.addEventListener('click', handleRunPreflight);
  $('launch-dry-run-btn')?.addEventListener('click', () => launchRun('dry_run'));
  $('launch-live-btn')?.addEventListener('click', () => {
    state.pendingLiveLaunch = true;
    renderLaunchConfirm();
  });

  // Tab 4: Live Runs
  $('refresh-runs-btn')?.addEventListener('click', async () => {
    await loadRuns();
    if (state.selectedRunId) await fetchRunLogs(state.selectedRunId, { silent: true });
  });
  $('run-compare-btn')?.addEventListener('click', handleRunCompare);
  $('clear-compare-btn')?.addEventListener('click', () => {
    state.compareRunIds.clear();
    state.runCompareResult = null;
    renderRunsTable();
    renderRunCompareResult();
  });
  $('runs-autopoll')?.addEventListener('change', ensureRunPolling);
  $('read-logs-btn')?.addEventListener('click', () => {
    if (state.selectedRunId) {
      fetchRunLogs(state.selectedRunId);
    } else {
      showBanner('Select a run first to fetch worker logs.', 'info');
    }
  });

  // Tab 5: Exports
  $('gguf-check-btn')?.addEventListener('click', async () => {
    const path = $('gguf-check-path')?.value.trim();
    const output = $('gguf-check-result');
    if (!path) { output.textContent = 'Enter a GGUF file path.'; return; }
    output.textContent = 'Scanning metadata…';
    try { output.textContent = JSON.stringify(await callTool('gguf_safety_check', { path }), null, 2); }
    catch (error) { output.textContent = `Scan failed: ${error.message || 'request error'}`; }
  });
  $('refresh-artifacts-btn')?.addEventListener('click', () => loadArtifacts());
  $('exp-btn-acestep')?.addEventListener('click', () => triggerArtifactExport('register_acestep'));
  $('exp-btn-merge')?.addEventListener('click', () => triggerArtifactExport('merge_safetensors'));
  $('exp-btn-gguf')?.addEventListener('click', () => triggerArtifactExport('export_gguf_lora'));
  $('exp-btn-eval')?.addEventListener('click', () => triggerArtifactExport('eval_smoke'));
}

// ---------------- INITIAL RENDER ----------------

function initUi() {
  renderRuntimeSection();
  renderModalityFilters();
  renderPresetsGrid();
  populateDatasetModalityControls();
  renderDatasetsList();
  populateSplitAuditSelectors();
  renderDatasetValidation();
  renderSplitAuditResult();
  populateBuilderControls();
  applyRecipeToForm(state.catalog[0].default_preset, state.catalog[0].default_preset.model_params_b);
  renderRunsFilterBar();
  renderRunsTable();
  renderRunCompareResult();
  renderRunDetail();
  renderArtifactsList();
  renderExportReceipt();
  updateHeaderPills();
  wireEvents();
}

initUi();
