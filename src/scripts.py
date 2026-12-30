"""Generate a self-contained, reproducible train_script.py for each modality.

Every script reads config.json next to it and appends JSONL telemetry.
Heavy libraries are imported only when the script runs.
"""
from __future__ import annotations

PREAMBLE = r'''
import csv, json, math, os, random, re, signal, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "config.json").read_text(encoding="utf-8"))
R = CFG["recipe"]
OPTS = R.get("method_options") or {}
METHOD = R["method"]
BASE = R["base_model"]
OUT = Path(CFG["output_dir"])
DATA = Path(CFG["dataset_path"])
FMT = CFG["dataset_format"]
TRUST = bool(OPTS.get("trust_remote_code", False))
if TRUST and os.environ.get("ROCKO_TRAIN_ALLOW_REMOTE_CODE") != "1":
    raise SystemExit("refused unapproved trust_remote_code")
STOP = {"flag": False}
_C_DRIVE_RE = re.compile(r"^(?:(?://[?.]/)?c:(?:/|$)|/mnt/c(?:/|$)|/cygdrive/c(?:/|$))", re.IGNORECASE)
_DENIED_SEGMENTS = frozenset({
    "cli-sign-in.json", "secrets", "auth", "tokens", "guardian-state", ".ssh", ".git",
})
_ALLOWED_DRIVES = set(CFG.get("portable_drives") or ["e"]) - {"c"}
_RAW_ROOTS = list(CFG.get("allowed_roots") or [str(DATA), str(OUT.parent)])


def _path_segments(p):
    s = str(p).replace("\\", "/")
    s = re.sub(r"^[A-Za-z]:/?", "", s)
    return [seg for seg in s.split("/") if seg]


def _check_denied(p, bases, resolved=False):
    segs = _path_segments(p)
    for seg in segs:
        low = seg.lower()
        if low in _DENIED_SEGMENTS or low.startswith(".env") or low == "agentrocko_apps":
            raise SystemExit(f"refused protected path segment: {seg!r}")
    if any(s.lower() == "agentrocko" for s in segs):
        ok = False
        for b in bases:
            bc = os.path.realpath(str(b)) if resolved else str(b)
            if _within(p, bc):
                rel = [s.lower() for s in segs[len(_path_segments(bc)):]]
                if "agentrocko" not in rel:
                    ok = True
                    break
        if not ok:
            raise SystemExit(f"refused protected AgentRocko path: {p!r}")


def _norm_cmp(p):
    s = str(p).replace("\\", "/")
    if len(s) > 1 and not re.match(r"^[A-Za-z]:/$", s):
        s = s.rstrip("/")
    return s.lower() if os.name == "nt" else s


def _within(p, b):
    pn, bn = _norm_cmp(p), _norm_cmp(b)
    if pn == bn:
        return True
    return pn.startswith(bn if bn.endswith("/") else bn + "/")


def _is_c_drive(s):
    norm = str(s or "").strip().replace("\\", "/")
    if not norm:
        return False
    if _C_DRIVE_RE.match(norm):
        return True
    m = re.match(r"^([A-Za-z]):", norm)
    return bool(m and m.group(1).lower() == "c")


def _has_symlink(target, stop_at=None):
    cur = Path(target)
    stop_key = _norm_cmp(stop_at) if stop_at is not None else ""
    seen = set()
    while True:
        key = _norm_cmp(cur)
        if key in seen:
            break
        seen.add(key)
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


def safe_path(value, relative_base=None):
    if not isinstance(value, str):
        raise SystemExit("refused non-string path")
    if any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value):
        raise SystemExit(f"refused path with control chars: {value!r}")
    slash = value.strip().replace("\\", "/")
    if not slash or slash.startswith("//") or re.match(r"^/cygdrive/[A-Za-z](/|$)", slash, re.I):
        raise SystemExit(f"refused path: {value!r}")
    if ".." in slash.split("/"):
        raise SystemExit(f"refused traversal path: {value!r}")
    drv = re.match(r"^([A-Za-z]):(.*)$", slash)
    is_abs = False
    if drv:
        letter, rest = drv.group(1).lower(), drv.group(2)
        if letter == "c" or letter not in _ALLOWED_DRIVES or not rest.startswith("/"):
            raise SystemExit(f"refused drive path: {value!r}")
        slash = f"{letter.upper()}:{rest}" if os.name == "nt" else f"/mnt/{letter}{rest}"
        is_abs = True
    else:
        mnt = re.match(r"^/mnt/([A-Za-z])(/.*|$)$", slash)
        if mnt:
            letter, rest = mnt.group(1).lower(), mnt.group(2) or "/"
            if letter == "c" or letter not in _ALLOWED_DRIVES:
                raise SystemExit(f"refused mount path: {value!r}")
            slash = f"{letter.upper()}:{rest}" if os.name == "nt" else f"/mnt/{letter}{mnt.group(2)}"
            is_abs = True
        elif slash.startswith("/"):
            is_abs = True
    bases = [b for b in _RAW_ROOTS if not _is_c_drive(b)]
    if not is_abs:
        if relative_base is None:
            raise SystemExit(f"refused relative path: {value!r}")
        candidate = Path(relative_base) / slash
        if _has_symlink(candidate, relative_base):
            raise SystemExit(f"refused symlink path: {value!r}")
    else:
        candidate = Path(os.path.normpath(slash))
        matching = [b for b in bases if _within(str(candidate), b)]
        stop_at = max(matching, key=lambda b: len(_norm_cmp(b))) if matching else None
        if _has_symlink(candidate, stop_at):
            raise SystemExit(f"refused symlink path: {value!r}")
    norm = os.path.normpath(str(candidate))
    if _is_c_drive(norm):
        raise SystemExit(f"refused C: path: {value!r}")
    _check_denied(norm, bases, resolved=False)
    if not any(_within(norm, b) for b in bases):
        raise SystemExit(f"refused path outside allowed roots: {value!r}")
    real = os.path.realpath(norm)
    if _is_c_drive(real) or not any(_within(real, os.path.realpath(str(b))) for b in bases):
        raise SystemExit(f"refused symlink escape path: {value!r}")
    _check_denied(real, bases, resolved=True)
    return real


def should_stop():
    return STOP["flag"] or (HERE / "cancel.flag").exists()


def wait_if_paused():
    while (HERE / "pause.flag").exists() and not should_stop():
        time.sleep(0.1)


def emit(kind="metric", **fields):
    fields.update(type=kind, ts=time.time())
    with open(CFG["telemetry_path"], "a", encoding="utf-8") as handle:
        handle.write(json.dumps(fields) + "\n")
    if kind == "log" and fields.get("message"):
        log(str(fields["message"]))


def log(message):
    print(message, flush=True)


def need(*modules):
    import importlib
    loaded = []
    for name in modules:
        try:
            loaded.append(importlib.import_module(name))
        except ImportError as exc:
            raise SystemExit(f"missing_dependency: '{name}' is required for {METHOD} ({exc}). Nothing was installed.")
    return loaded[0] if len(loaded) == 1 else loaded


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def dtype():
    import torch
    return {"fp16": torch.float16, "fp32": torch.float32}.get(R["precision"], torch.bfloat16)


def vram_gb():
    import torch
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3) if torch.cuda.is_available() else 0.0


def resolve(ref):
    base = DATA if DATA.is_dir() else DATA.parent
    return safe_path(ref, relative_base=base)


def data_file(pattern="*.jsonl"):
    safe_root = Path(safe_path(str(DATA)))
    target = safe_root if safe_root.is_file() else sorted(safe_root.glob(pattern))[0]
    return Path(safe_path(str(target)))


def rows():
    """Dataset rows as dicts for every text/audio format."""
    if FMT == "plain_text":
        safe_data = Path(safe_path(str(DATA)))
        if safe_data.is_file():
            if safe_data.suffix.lower() != ".txt":
                raise SystemExit("plain_text single-file dataset must have a .txt extension")
            files = [safe_data]
        else:
            files = [Path(safe_path(str(f))) for f in sorted(safe_data.glob("*.txt"))]
        out = [{"text": l.strip()} for f in files for l in f.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    elif FMT == "ljspeech":
        out = []
        with open(data_file("metadata.csv"), encoding="utf-8") as handle:
            for f in csv.reader(handle, delimiter="|", quoting=csv.QUOTE_NONE):
                if len(f) >= 2:
                    name = f[0] if f[0].lower().endswith(".wav") else f[0] + ".wav"
                    out.append({"audio": "wavs/" + name, "text": f[-1]})
    else:
        out = []
        for line in data_file().read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    if not out:
        raise SystemExit("dataset is empty")
    return out


def load_audio(path, rate):
    soundfile, torchaudio, torch = need("soundfile", "torchaudio", "torch")
    wave, sr = soundfile.read(path, dtype="float32", always_2d=True)
    tensor = torch.from_numpy(wave.mean(axis=1))
    return torchaudio.functional.resample(tensor, sr, rate) if sr != rate else tensor


def split(items):
    fraction = float(OPTS.get("eval_split", 0) or 0)
    if fraction <= 0 or len(items) < 2:
        return items, None
    items = list(items)
    random.Random(0).shuffle(items)
    n = max(1, int(len(items) * fraction))
    return items[n:], items[:n]


def lora_config(targets=None, **extra):
    from peft import LoraConfig
    chosen = R.get("target_modules") or targets or "all-linear"
    return LoraConfig(r=R["lora_rank"], lora_alpha=R["lora_alpha"], lora_dropout=R["lora_dropout"],
                      target_modules=chosen, use_dora=METHOD == "dora", **extra)


def make_optimizer(model_or_params):
    import torch
    lr = R["learning_rate"]
    if hasattr(model_or_params, "named_parameters"):
        named = [(n, p) for n, p in model_or_params.named_parameters() if p.requires_grad]
    else:
        named = [("", p) for p in model_or_params if p.requires_grad]
    if not named:
        raise SystemExit("no trainable parameters; check target_modules")
    groups = [{"params": [p for _, p in named]}]
    if METHOD == "lora_plus":
        ratio = float(OPTS.get("lora_plus_ratio", 16))
        groups = [{"params": [p for n, p in named if "lora_B" not in n]},
                  {"params": [p for n, p in named if "lora_B" in n], "lr": lr * ratio}]
    name = R.get("optimizer", "adamw")
    if name == "adamw_8bit":
        return need("bitsandbytes").optim.AdamW8bit(groups, lr=lr)
    if name == "lion":
        return need("lion_pytorch").Lion(groups, lr=lr)
    return torch.optim.AdamW(groups, lr=lr)


def telemetry_callback():
    from transformers import TrainerCallback

    class Telemetry(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            fields = {"step": state.global_step, "total_steps": state.max_steps, "vram_gb": vram_gb()}
            for src, dst in (("loss", "train_loss"), ("eval_loss", "eval_loss"), ("learning_rate", "learning_rate")):
                if src in logs:
                    fields[dst] = float(logs[src])
            emit(**fields)

        def on_step_end(self, args, state, control, **kw):
            wait_if_paused()
            if should_stop():
                STOP["flag"] = True
                control.should_save = False
                control.should_training_stop = True

    return Telemetry()


def train_args(cls, evaluate=False, **extra):
    base = dict(
        output_dir=str(OUT), per_device_train_batch_size=R["batch_size"],
        per_device_eval_batch_size=R["batch_size"], gradient_accumulation_steps=R["grad_accum"],
        num_train_epochs=R["epochs"], max_steps=R["max_steps"] or -1, learning_rate=R["learning_rate"],
        lr_scheduler_type=R["lr_scheduler"], save_steps=R["save_steps"], save_total_limit=3,
        logging_steps=1, report_to=[], remove_unused_columns=False,
        bf16=R["precision"] == "bf16" and device() == "cuda", fp16=R["precision"] == "fp16" and device() == "cuda",
        gradient_checkpointing=R["grad_checkpointing"],
    )
    if evaluate:
        base.update(eval_strategy="steps", eval_steps=R["eval_steps"])
    base.update(extra)
    return cls(**base)


def _sorted_checkpoints(out_dir):
    found = [p for p in out_dir.glob("checkpoint-*") if p.is_dir() and not p.is_symlink() and re.fullmatch(r"checkpoint-\d+", p.name)]
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


def fit(trainer):
    resume = None
    if CFG.get("resume"):
        found = _sorted_checkpoints(OUT)
        resume = str(found[-1]) if found else None
    trainer.train(resume_from_checkpoint=resume)
    if should_stop():
        raise SystemExit(143)


def run_loop(params, items, loss_fn, save_fn):
    """Plain torch loop for trainers that do not use transformers.Trainer, with atomic checkpoint resume."""
    import torch
    from transformers import get_scheduler
    batch, accum = R["batch_size"], R["grad_accum"]
    total = R["max_steps"] or max(1, math.ceil(len(items) / (batch * accum))) * R["epochs"]
    optimizer = make_optimizer(params)
    scheduler = get_scheduler(R["lr_scheduler"], optimizer, num_warmup_steps=0, num_training_steps=total)
    params = [p for g in optimizer.param_groups for p in g["params"]]
    start_step = 1
    if CFG.get("resume"):
        resumed = False
        for ckpt in reversed(_sorted_checkpoints(OUT)):
            state_path = ckpt / "rocko_loop_state.pt"
            if state_path.is_file() and not state_path.is_symlink():
                state = torch.load(safe_path(str(state_path)), map_location="cpu", weights_only=True)
                saved_params = state.get("params") or []
                if len(saved_params) != len(params):
                    raise SystemExit("resume_unsupported: checkpoint parameter count does not match model")
                with torch.no_grad():
                    for p, sp in zip(params, saved_params):
                        if tuple(p.shape) != tuple(sp.shape):
                            raise SystemExit("resume_unsupported: checkpoint parameter shape mismatch")
                        p.copy_(sp.to(device=p.device, dtype=p.dtype))
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                start_step = int(state["step"]) + 1
                emit("log", message=f"resumed run_loop from {ckpt.name} (next step {start_step}/{total})")
                resumed = True
                break
        if not resumed:
            raise SystemExit("resume_unsupported: no resumable run_loop checkpoint (rocko_loop_state.pt) found")
    order = []
    for step in range(start_step, total + 1):
        wait_if_paused()
        if should_stop():
            STOP["flag"] = True
            raise SystemExit(143)
        running = 0.0
        for _ in range(accum):
            chunk = []
            while len(chunk) < batch:
                if not order:
                    order = random.sample(range(len(items)), len(items))
                chunk.append(items[order.pop()])
            loss = loss_fn(chunk) / accum
            loss.backward()
            running += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        emit(step=step, total_steps=total, train_loss=running, learning_rate=scheduler.get_last_lr()[0], vram_gb=vram_gb())
        if should_stop():
            STOP["flag"] = True
            raise SystemExit(143)
        if step % R["save_steps"] == 0:
            ckpt_dir = OUT / f"checkpoint-{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            save_fn(ckpt_dir)
            tmp_state = ckpt_dir / f".rocko_loop_state.{os.getpid()}.tmp"
            torch.save({
                "step": step,
                "params": [p.detach().cpu() for p in params],
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }, tmp_state)
            os.replace(tmp_state, ckpt_dir / "rocko_loop_state.pt")
    if should_stop():
        raise SystemExit(143)
    save_fn(OUT)


def run():
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(flag=True))
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, lambda *_: STOP.update(flag=True))
    OUT.mkdir(parents=True, exist_ok=True)
    emit("log", message=f"starting {R['modality']}/{METHOD} on {BASE}")
    main()
    if should_stop():
        raise SystemExit(143)
    (OUT / "rocko_training.json").write_text(json.dumps({
        "modality": R["modality"], "method": METHOD, "base_model": BASE, "run_id": CFG["run_id"]}), encoding="utf-8")
    emit("log", message="training finished")
'''

LLM = r'''
def conversation(row):
    if FMT == "chatml_jsonl":
        return row["messages"]
    if FMT == "sharegpt_jsonl":
        names = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}
        return [{"role": names.get(m["from"], "user"), "content": m["value"]} for m in row["conversations"]]
    user = row["instruction"] + ("\n\n" + row["input"] if row.get("input") else "")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]


def render(tok, messages, add_prompt=False):
    if tok.chat_template:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_prompt)
    text = "".join(f"<|{m['role']}|>\n{m['content']}\n" for m in messages)
    return text + ("<|assistant|>\n" if add_prompt else (tok.eos_token or ""))


def encode(tok, text):
    return tok(text, add_special_tokens=False).input_ids


def supervised(tok, row):
    limit = R["max_seq_len"]
    if FMT == "plain_text":
        ids = tok(row["text"] + (tok.eos_token or ""), truncation=True, max_length=limit).input_ids
        return {"input_ids": ids, "labels": list(ids)}
    messages = conversation(row)
    ids = encode(tok, render(tok, messages))[:limit]
    start = len(encode(tok, render(tok, messages[:-1], True)))
    return {"input_ids": ids, "labels": [-100 if i < start else t for i, t in enumerate(ids)]}


def paired(tok, prompt, completion):
    head = encode(tok, render(tok, [{"role": "user", "content": prompt}], True))
    tail = encode(tok, completion + (tok.eos_token or ""))
    ids = (head + tail)[-R["max_seq_len"]:]
    cut = max(0, len(head) - (len(head) + len(tail) - len(ids)))
    return {"input_ids": ids, "labels": [-100] * cut + ids[cut:]}


def pad(items, pad_id):
    import torch
    width = max(len(i["input_ids"]) for i in items)
    fill = lambda key, value: torch.tensor([i[key] + [value] * (width - len(i[key])) for i in items])
    mask = torch.tensor([[1] * len(i["input_ids"]) + [0] * (width - len(i["input_ids"])) for i in items])
    return {"input_ids": fill("input_ids", pad_id), "labels": fill("labels", -100), "attention_mask": mask}


def sequence_logp(model, batch):
    import torch.nn.functional as F
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    picked = F.log_softmax(logits, -1).gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    total = (picked * mask).sum(-1)
    return total, total / mask.sum(-1).clamp(min=1)


def load_model():
    torch = need("torch")
    tf = need("transformers")
    tok = tf.AutoTokenizer.from_pretrained(BASE, trust_remote_code=TRUST)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs = {"torch_dtype": dtype(), "trust_remote_code": TRUST}
    if METHOD == "qlora_4bit":
        need("bitsandbytes")
        kwargs["quantization_config"] = tf.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    if device() == "cuda":
        kwargs["device_map"] = {"": 0}
    model = tf.AutoModelForCausalLM.from_pretrained(BASE, **kwargs)
    model.config.use_cache = False
    if METHOD not in ("full_sft", "cpt"):
        peft = need("peft")
        if METHOD == "qlora_4bit":
            model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=R["grad_checkpointing"])
        model = peft.get_peft_model(model, lora_config(task_type="CAUSAL_LM"))
        if R["grad_checkpointing"]:
            model.enable_input_require_grads()
    return tok, model


def train_grpo(tok, model, items):
    import re
    import torch
    group = int(OPTS.get("group_size", 4))
    if group < 2:
        raise SystemExit("grpo requires group_size >= 2")
    if R["grad_checkpointing"]:
        model.gradient_checkpointing_enable()

    def score(text, row):
        answer, kind = row["answer"].strip(), row.get("verifier", "exact")
        if kind == "contains":
            return float(answer in text)
        if kind == "numeric":
            found = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
            return float(bool(found) and float(found[-1]) == float(answer.replace(",", "")))
        return float(text.strip() == answer)

    def loss_fn(chunk):
        total = 0.0
        for row in chunk:
            head = encode(tok, render(tok, [{"role": "user", "content": row["prompt"]}], True))
            inputs = torch.tensor([head] * group, device=model.device)
            model.eval()
            with torch.no_grad():
                out = model.generate(inputs, attention_mask=torch.ones_like(inputs), do_sample=True,
                                     max_new_tokens=int(OPTS.get("max_new_tokens", 256)),
                                     pad_token_id=tok.pad_token_id, use_cache=True)
            model.train()
            done = [c.tolist() for c in out[:, len(head):]]
            done = [c[:c.index(tok.eos_token_id) + 1] if tok.eos_token_id in c else c for c in done]
            rewards = torch.tensor([score(tok.decode(c, skip_special_tokens=True), row) for c in done], device=model.device)
            adv = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)
            batch = pad([{"input_ids": head + c, "labels": [-100] * len(head) + c} for c in done], tok.pad_token_id)
            batch = {k: v.to(model.device) for k, v in batch.items()}
            total = total - (adv * sequence_logp(model, batch)[1]).mean()
        return total / len(chunk)

    def save(path):
        model.save_pretrained(path)
        tok.save_pretrained(path)

    run_loop(model, items, loss_fn, save)


def main():
    tf = need("transformers")
    tok, model = load_model()
    items = rows()
    if METHOD == "grpo":
        return train_grpo(tok, model, items)
    train, held = split(items)
    preference = METHOD in ("dpo", "orpo")
    if preference:
        encode_row = lambda r: {"chosen": paired(tok, r["prompt"], r["chosen"]), "rejected": paired(tok, r["prompt"], r["rejected"])}
    else:
        encode_row = lambda r: supervised(tok, r)

    def collate(batch):
        if preference:
            both = pad([b["chosen"] for b in batch] + [b["rejected"] for b in batch], tok.pad_token_id)
            return both
        return pad(batch, tok.pad_token_id)

    class Preference(tf.Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            import torch
            import torch.nn.functional as F
            total, mean = sequence_logp(model, inputs)
            half = total.shape[0] // 2
            if METHOD == "dpo":
                with torch.no_grad(), self.accelerator.unwrap_model(model).disable_adapter():
                    ref, _ = sequence_logp(model, inputs)
                margin = (total[:half] - total[half:]) - (ref[:half] - ref[half:])
                loss = -F.logsigmoid(float(OPTS.get("dpo_beta", 0.1)) * margin).mean()
            else:
                log_odds = mean - torch.log1p(-mean.exp().clamp(max=1 - 1e-6))
                ratio = log_odds[:half] - log_odds[half:]
                loss = (-mean[:half] - float(OPTS.get("orpo_lambda", 0.1)) * F.logsigmoid(ratio)).mean()
            return (loss, {"loss": loss}) if return_outputs else loss

        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
            import torch
            with torch.no_grad():
                loss = self.compute_loss(model, self._prepare_inputs(inputs))
            return loss.detach(), None, None

    cls = Preference if preference else tf.Trainer
    trainer = cls(model=model, args=train_args(tf.TrainingArguments, held is not None, label_names=["labels"]),
                  train_dataset=[encode_row(r) for r in train],
                  eval_dataset=[encode_row(r) for r in held] if held else None,
                  data_collator=collate, optimizers=(make_optimizer(model), None), callbacks=[telemetry_callback()])
    fit(trainer)
    trainer.save_model(str(OUT))
    tok.save_pretrained(OUT)
'''

VLM = r'''
def main():
    torch, tf, peft = need("torch", "transformers", "peft")
    Image = need("PIL.Image")
    processor = tf.AutoProcessor.from_pretrained(BASE, trust_remote_code=TRUST)
    kwargs = {"torch_dtype": dtype(), "trust_remote_code": TRUST}
    if METHOD == "qlora_4bit":
        need("bitsandbytes")
        kwargs["quantization_config"] = tf.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
    if device() == "cuda":
        kwargs["device_map"] = {"": 0}
    model = tf.AutoModelForImageTextToText.from_pretrained(BASE, **kwargs)
    if METHOD == "qlora_4bit":
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=R["grad_checkpointing"])
    leaves = R.get("target_modules") or ["q_proj", "k_proj", "v_proj", "o_proj"]
    names = [n for n, m in model.named_modules() if isinstance(getattr(m, "weight", None), torch.Tensor)]
    targets = [n for n in names if n.split(".")[-1] in leaves and "vision" not in n and "visual" not in n]
    if not targets:
        raise SystemExit("no language-model modules matched target_modules")
    keep = None
    if OPTS.get("train_vision_projector"):
        keep = [s for s in ("multi_modal_projector", "multimodal_projector", "merger", "embed_vision")
                if any(n.endswith("." + s) for n, _ in model.named_modules())] or None
    from peft import LoraConfig
    model = peft.get_peft_model(model, LoraConfig(
        r=R["lora_rank"], lora_alpha=R["lora_alpha"], lora_dropout=R["lora_dropout"], target_modules=targets,
        use_dora=METHOD == "dora", modules_to_save=keep))
    if R["grad_checkpointing"]:
        model.enable_input_require_grads()

    def collate(batch):
        texts, images = [], []
        for row in batch:
            messages, placed = [], False
            for msg in row["messages"]:
                content = [{"type": "text", "text": msg["content"]}]
                if msg["role"] == "user" and not placed:
                    content = [{"type": "image"}] * len(row["images"]) + content
                    placed = True
                messages.append({"role": msg["role"], "content": content})
            texts.append(processor.apply_chat_template(messages, tokenize=False))
            images.append([Image.open(resolve(p)).convert("RGB") for p in row["images"]])
        out = processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = out["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        for attr in ("image_token_id", "image_token_index"):
            token = getattr(model.config, attr, None)
            if token is not None:
                labels[labels == token] = -100
        out["labels"] = labels
        return out

    train, held = split(rows())
    trainer = tf.Trainer(model=model, args=train_args(tf.TrainingArguments, held is not None, label_names=["labels"]),
                         train_dataset=train, eval_dataset=held, data_collator=collate,
                         optimizers=(make_optimizer(model), None), callbacks=[telemetry_callback()])
    fit(trainer)
    trainer.save_model(str(OUT))
    processor.save_pretrained(OUT)
'''

AUDIO_MUSIC = r'''
def preprocess():
    """Use *.pt tensors if present, else run ACE-Step's own preprocessing."""
    safe_data = Path(safe_path(str(DATA)))
    ready = [Path(safe_path(str(p))) for p in sorted(safe_data.glob("*.pt"))]
    if ready:
        return ready
    handler_mod = need("acestep.handler")
    builder_mod = need("acestep.training.dataset_builder")
    handler = handler_mod.AceStepHandler()
    project_root = safe_path(OPTS["acestep_project_root"]) if OPTS.get("acestep_project_root") else safe_path(os.environ["HF_HOME"])
    status, ok = handler.initialize_service(project_root=project_root,
                                            config_path=BASE, device=device())
    if not ok:
        raise SystemExit(f"ACE-Step initialisation failed: {status}")
    builder = builder_mod.DatasetBuilder()
    builder.scan_directory(str(DATA))
    if R.get("trigger_word"):
        builder.set_custom_tag(R["trigger_word"])
    paths, status = builder.preprocess_to_tensors(handler, str(HERE / "tensors"))
    log(status)
    del handler
    return [Path(p) for p in paths]


def main():
    torch = need("torch")
    need("acestep")
    from transformers import AutoModel
    items = preprocess()
    if not items:
        raise SystemExit("no training tensors were produced")
    torch.cuda.empty_cache()
    source = safe_path(OPTS["acestep_checkpoint"]) if OPTS.get("acestep_checkpoint") else BASE
    model = AutoModel.from_pretrained(source, trust_remote_code=TRUST, torch_dtype=dtype()).to(device())
    model.requires_grad_(False)
    decoder = model.decoder
    if METHOD == "acestep_peft_lora":
        peft = need("peft")
        decoder = peft.get_peft_model(decoder, lora_config(["q_proj", "k_proj", "v_proj", "o_proj"]))
        params = [p for p in decoder.parameters() if p.requires_grad]

        def save(path):
            decoder.save_pretrained(path)
    else:
        lycoris = need("lycoris")
        lycoris.LycorisNetwork.apply_preset({"target_name": ["*q_proj", "*k_proj", "*v_proj", "*o_proj"]})
        net = lycoris.create_lycoris(
            decoder, 1.0, linear_dim=int(OPTS.get("lokr_linear_dim", 10000)),
            linear_alpha=float(OPTS.get("lokr_linear_alpha", 1)), algo="lokr",
            factor=int(OPTS.get("lokr_factor", -1)), weight_decompose=bool(OPTS.get("weight_decompose", False)))
        net.apply_to()
        net.to(device(), dtype=dtype())
        net.requires_grad_(True)
        params = list(net.parameters())

        def save(path):
            Path(path).mkdir(parents=True, exist_ok=True)
            net.save_weights(str(Path(path) / "lokr_weights.safetensors"), dtype(),
                             {"base_model": BASE, "algo": "lokr", "trigger_word": R.get("trigger_word", "")})

    if R["grad_checkpointing"] and hasattr(model.decoder, "gradient_checkpointing_enable"):
        model.decoder.gradient_checkpointing_enable()
    shift = float(OPTS.get("training_shift", 3.0))
    keys = ("target_latents", "attention_mask", "encoder_hidden_states", "encoder_attention_mask", "context_latents")

    def loss_fn(chunk):
        total = 0.0
        for path in chunk:
            data = torch.load(path, map_location="cpu", weights_only=True)
            x = {k: data[k].unsqueeze(0).to(device(), dtype=dtype()) for k in keys}
            x0 = x["target_latents"]
            u = torch.rand(1, device=x0.device)
            t = (shift * u / (1 + (shift - 1) * u)).to(x0.dtype)
            noise = torch.randn_like(x0)
            xt = t.view(1, 1, 1) * noise + (1 - t.view(1, 1, 1)) * x0
            pred = decoder(hidden_states=xt, timestep=t, timestep_r=t, attention_mask=x["attention_mask"],
                           encoder_hidden_states=x["encoder_hidden_states"],
                           encoder_attention_mask=x["encoder_attention_mask"],
                           context_latents=x["context_latents"])[0]
            total = total + torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())
        return total / len(chunk)

    run_loop(params, items, loss_fn, save)
'''

TTS = r'''
def chatterbox(items):
    torch, peft = need("torch", "peft")
    tts = need("chatterbox.tts")
    cond_mod = need("chatterbox.models.t3.modules.cond_enc")
    model = tts.ChatterboxTTS.from_pretrained(device=device())
    t3 = model.t3
    t3.requires_grad_(False)
    t3.tfmr = peft.get_peft_model(t3.tfmr, lora_config(["q_proj", "k_proj", "v_proj", "o_proj"]))
    hp = t3.hp

    def loss_fn(chunk):
        total = 0.0
        for row in chunk:
            wav16 = load_audio(resolve(row["audio"]), 16000).numpy()
            text = model.tokenizer.text_to_tokens(row["text"]).to(device())
            text = torch.nn.functional.pad(text, (1, 0), value=hp.start_text_token)
            text = torch.nn.functional.pad(text, (0, 1), value=hp.stop_text_token)
            with torch.no_grad():
                speech, _ = model.s3gen.tokenizer.forward([wav16])
                prompt, _ = model.s3gen.tokenizer.forward([wav16[:6 * 16000]], max_len=hp.speech_cond_prompt_len)
                speaker = torch.from_numpy(model.ve.embeds_from_wavs([wav16], sample_rate=16000)).mean(0, keepdim=True)
            speech = speech.to(device()).long()[:, :R["max_seq_len"]]
            speech = torch.nn.functional.pad(speech, (1, 0), value=hp.start_speech_token)
            speech = torch.nn.functional.pad(speech, (0, 1), value=hp.stop_speech_token)
            cond = cond_mod.T3Cond(speaker_emb=speaker.to(device()),
                                   cond_prompt_speech_tokens=torch.atleast_2d(prompt).to(device()),
                                   emotion_adv=0.5 * torch.ones(1, 1, 1)).to(device=device())
            loss_text, loss_speech = t3.loss(
                cond, text, torch.tensor([text.shape[1]], device=device()),
                speech, torch.tensor([speech.shape[1]], device=device()))
            total = total + loss_text * 0.01 + loss_speech
        return total / len(chunk)

    run_loop(list(t3.tfmr.parameters()), items, loss_fn, lambda p: t3.tfmr.save_pretrained(p))


def coqui(items):
    trainer_mod = need("trainer")
    need("TTS")
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.models.vits import Vits
    samples = [{"text": r["text"], "audio_file": resolve(r["audio"]), "speaker_name": "speaker",
                "language": OPTS.get("language", "en"), "root_path": str(DATA), "audio_unique_name": str(i)}
               for i, r in enumerate(items)]
    train, held = split(samples)
    config = VitsConfig(output_path=str(OUT), batch_size=R["batch_size"], eval_batch_size=R["batch_size"],
                        epochs=R["epochs"], lr_gen=R["learning_rate"], lr_disc=R["learning_rate"],
                        save_step=R["save_steps"], print_step=1, run_eval=held is not None,
                        mixed_precision=R["precision"] == "fp16", text_cleaner="english_cleaners",
                        use_phonemes=False, test_sentences=[])
    model = Vits.init_from_config(config)

    def on_step(tr):
        wait_if_paused()
        if should_stop():
            raise SystemExit(143)
        losses = getattr(tr, "keep_avg_train", None)
        values = {k: v for k, v in (losses.avg_values if losses else {}).items() if "loss" in k}
        emit(step=tr.total_steps_done, total_steps=R["max_steps"] or len(tr.train_loader) * R["epochs"],
             train_loss=float(next(iter(values.values()), 0.0)), learning_rate=R["learning_rate"], vram_gb=vram_gb())
        if R["max_steps"] and tr.total_steps_done >= R["max_steps"]:
            tr.save_checkpoint()
            raise SystemExit(0)

    restore = safe_path(BASE) if os.path.isfile(BASE) else ""
    args = trainer_mod.TrainerArgs(restore_path=restore)
    trainer_mod.Trainer(args, config, str(OUT), model=model, train_samples=train, eval_samples=held or train[:1],
                        callbacks={"on_train_step_end": on_step}).fit()


def lm_backbone(items):
    torch, tf, peft = need("torch", "transformers", "peft")
    tok = tf.AutoTokenizer.from_pretrained(BASE, trust_remote_code=TRUST)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    orpheus = "orpheus" in BASE.lower()
    codec = None
    if any("audio_codes" not in r for r in items):
        if not orpheus:
            raise SystemExit("rows need precomputed integer 'audio_codes' (only Orpheus is SNAC-encoded here; "
                             "F5-TTS is not a language-model backbone and is not supported)")
        codec = need("snac").SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device()).eval()

    def orpheus_codes(path):
        wave = load_audio(path, 24000).view(1, 1, -1).to(device())
        with torch.inference_mode():
            a, b, c = [x[0].tolist() for x in codec.encode(wave)]
        out = []
        for i in range(len(a)):
            frame = [a[i], b[2 * i], c[4 * i], c[4 * i + 1], b[2 * i + 1], c[4 * i + 2], c[4 * i + 3]]
            out.extend(128266 + k * 4096 + v for k, v in enumerate(frame))
        return out

    def example(row):
        offset = int(OPTS.get("audio_token_offset", 0))
        audio = [offset + int(v) for v in row["audio_codes"]] if "audio_codes" in row else orpheus_codes(resolve(row["audio"]))
        if orpheus:
            ids = [128259] + tok(row["text"]).input_ids + [128009, 128260, 128261, 128257] + audio + [128258, 128262]
        else:
            ids = tok(row["text"]).input_ids + audio + [tok.eos_token_id]
        return ids[:max(R["max_seq_len"], 64)]

    data = [example(r) for r in items]
    del codec
    model = tf.AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype(), trust_remote_code=TRUST).to(device())
    model.config.use_cache = False
    model = peft.get_peft_model(model, lora_config(["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    if R["grad_checkpointing"]:
        model.enable_input_require_grads()

    def collate(batch):
        width = max(len(b) for b in batch)
        pad = tok.pad_token_id
        return {"input_ids": torch.tensor([b + [pad] * (width - len(b)) for b in batch]),
                "labels": torch.tensor([b + [-100] * (width - len(b)) for b in batch]),
                "attention_mask": torch.tensor([[1] * len(b) + [0] * (width - len(b)) for b in batch])}

    trainer = tf.Trainer(model=model, args=train_args(tf.TrainingArguments, label_names=["labels"]),
                         train_dataset=data, data_collator=collate,
                         optimizers=(make_optimizer(model), None), callbacks=[telemetry_callback()])
    fit(trainer)
    trainer.save_model(str(OUT))


def main():
    items = rows()
    {"chatterbox_lora": chatterbox, "coqui_tts_finetune": coqui, "tts_lora_generic": lm_backbone}[METHOD](items)
'''

WHISPER = r'''
def main():
    torch, tf, peft = need("torch", "transformers", "peft")
    language, task = OPTS.get("language", "en"), OPTS.get("task", "transcribe")
    processor = tf.WhisperProcessor.from_pretrained(BASE, language=language, task=task, trust_remote_code=TRUST)
    kwargs = {"torch_dtype": dtype(), "trust_remote_code": TRUST}
    eight = METHOD == "whisper_lora_8bit"
    if eight:
        need("bitsandbytes")
        kwargs.update(quantization_config=tf.BitsAndBytesConfig(load_in_8bit=True), device_map={"": 0})
    model = tf.WhisperForConditionalGeneration.from_pretrained(BASE, **kwargs)
    if eight:
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=R["grad_checkpointing"])
    model.generation_config.language = language
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.config.use_cache = False
    model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    model = peft.get_peft_model(model, lora_config(["q_proj", "v_proj"]))
    weight_dtype = torch.float16 if eight else dtype()

    def encode(row):
        audio = load_audio(resolve(row["audio"]), 16000).numpy()
        return {"features": processor.feature_extractor(audio, sampling_rate=16000).input_features[0],
                "labels": processor.tokenizer(row["text"], truncation=True, max_length=448).input_ids}

    def collate(batch):
        features = processor.feature_extractor.pad([{"input_features": b["features"]} for b in batch], return_tensors="pt")
        labels = processor.tokenizer.pad([{"input_ids": b["labels"]} for b in batch], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if ids.shape[1] and (ids[:, 0] == model.config.decoder_start_token_id).all():
            ids = ids[:, 1:]
        return {"input_features": features["input_features"].to(weight_dtype), "labels": ids}

    train, held = split(rows())
    metrics = None
    if held:
        try:
            import jiwer

            def metrics(pred):
                pad = processor.tokenizer.pad_token_id
                labels = [[pad if t == -100 else t for t in row] for row in pred.label_ids]
                out = processor.batch_decode(pred.predictions, skip_special_tokens=True)
                ref = processor.batch_decode(labels, skip_special_tokens=True)
                wer = float(jiwer.wer(ref, out))
                emit("log", message=f"eval WER {wer:.4f}")
                return {"wer": wer}
        except ImportError:
            log("jiwer not installed: WER evaluation skipped")
    args = train_args(tf.Seq2SeqTrainingArguments, held is not None, label_names=["labels"],
                      predict_with_generate=metrics is not None)
    trainer = tf.Seq2SeqTrainer(model=model, args=args, train_dataset=[encode(r) for r in train],
                                eval_dataset=[encode(r) for r in held] if held else None,
                                data_collator=collate, compute_metrics=metrics,
                                optimizers=(make_optimizer(model), None), callbacks=[telemetry_callback()])
    fit(trainer)
    trainer.save_model(str(OUT))
    processor.save_pretrained(OUT)
'''

DIFFUSION = r'''
def main():
    torch, diffusers = need("torch", "diffusers")
    Image = need("PIL.Image")
    ImageOps = need("PIL.ImageOps")
    pipe = diffusers.DiffusionPipeline.from_pretrained(BASE, torch_dtype=dtype(), trust_remote_code=TRUST)
    kind = type(pipe).__name__
    family = next((f for f, names in (("sdxl", ("StableDiffusionXLPipeline",)), ("sd3", ("StableDiffusion3Pipeline",)),
                                      ("flux", ("FluxPipeline", "Flux2Pipeline"))) if kind in names), None)
    if family is None:
        raise SystemExit(f"unsupported pipeline {kind}: this script trains SDXL, SD3.5 and FLUX "
                         "(use Rocko LoRA Studio / ostris/ai-toolkit for Wan 2.2, Qwen-Image and LTX-Video)")
    anyflow = OPTS.get("distillation_preset") == "anyflow_fast_steps"
    if anyflow:
        emit("log", message="anyflow_fast_steps: using 4-step discrete distillation schedule")
    dev = device()
    res = int(OPTS.get("resolution") or 1024)
    res -= res % 64
    trigger = R.get("trigger_word", "")
    pipe.to(dev)
    pipe.vae.to(dtype=torch.float32)
    items = []
    safe_data = Path(safe_path(str(DATA)))
    for path in sorted(p for p in safe_data.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp")):
        img_safe = Path(safe_path(str(path)))
        cap_safe = Path(safe_path(str(path.with_suffix(".txt"))))
        caption = cap_safe.read_text(encoding="utf-8").strip()
        if trigger and trigger not in caption:
            caption = f"{trigger}, {caption}"
        image = ImageOps.fit(Image.open(img_safe).convert("RGB"), (res, res))
        pixels = pipe.image_processor.preprocess(image).to(dev, torch.float32)
        with torch.no_grad():
            latent = pipe.vae.encode(pixels).latent_dist.sample()
            shift = getattr(pipe.vae.config, "shift_factor", None) or 0.0
            entry = {"latent": ((latent - shift) * pipe.vae.config.scaling_factor).to(dtype()).cpu()}
            if family == "sdxl":
                embeds, _, pooled, _ = pipe.encode_prompt(prompt=caption, device=dev, do_classifier_free_guidance=False)
            elif family == "sd3":
                embeds, _, pooled, _ = pipe.encode_prompt(prompt=caption, prompt_2=None, prompt_3=None,
                                                          device=dev, do_classifier_free_guidance=False)
            else:
                embeds, pooled, text_ids = pipe.encode_prompt(prompt=caption, prompt_2=None, device=dev)
                entry["text_ids"] = text_ids.cpu()
        entry.update(embeds=embeds.to(dtype()).cpu(), pooled=pooled.to(dtype()).cpu())
        items.append(entry)
    if not items:
        raise SystemExit("no images found")

    net_model = pipe.unet if family == "sdxl" else pipe.transformer
    pipe.vae.to("cpu")
    for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        if getattr(pipe, name, None) is not None:
            getattr(pipe, name).to("cpu")
    torch.cuda.empty_cache()
    net_model.requires_grad_(False)
    if R["grad_checkpointing"]:
        net_model.enable_gradient_checkpointing()
    net_model.train()

    if METHOD.startswith("lycoris"):
        lycoris = need("lycoris")
        lycoris.LycorisNetwork.apply_preset({"target_module": ["Attention", "FluxAttention", "JointAttention"]})
        net = lycoris.create_lycoris(net_model, 1.0, linear_dim=R["lora_rank"], linear_alpha=R["lora_alpha"],
                                     algo=METHOD.split("_")[1], factor=int(OPTS.get("lokr_factor", -1)))
        net.apply_to()
        net.to(dev, dtype=torch.float32)
        net.requires_grad_(True)
        params = list(net.parameters())

        def save(path):
            Path(path).mkdir(parents=True, exist_ok=True)
            net.save_weights(str(Path(path) / "pytorch_lora_weights.safetensors"), dtype(), {"base_model": BASE})
    else:
        peft = need("peft")
        net_model.add_adapter(peft.LoraConfig(
            r=R["lora_rank"], lora_alpha=R["lora_alpha"], lora_dropout=R["lora_dropout"],
            init_lora_weights="gaussian", target_modules=R.get("target_modules") or ["to_q", "to_k", "to_v", "to_out.0"]))
        params = [p for p in net_model.parameters() if p.requires_grad]
        for p in params:
            p.data = p.data.float()
        convert = need("diffusers.utils").convert_state_dict_to_diffusers

        def save(path):
            state = convert(peft.get_peft_model_state_dict(net_model))
            key = "unet_lora_layers" if family == "sdxl" else "transformer_lora_layers"
            type(pipe).save_lora_weights(str(path), **{key: state})

    def loss_fn(chunk):
        total = 0.0
        for e in chunk:
            x0 = e["latent"].to(dev)
            embeds, pooled = e["embeds"].to(dev), e["pooled"].to(dev)
            noise = torch.randn_like(x0)
            with torch.autocast("cuda", dtype=dtype(), enabled=dev == "cuda"):
                if family == "sdxl":
                    sched = pipe.scheduler
                    if anyflow:
                        steps_4 = torch.tensor([999, 749, 499, 249], device=dev)
                        t = steps_4[torch.randint(0, 4, (1,), device=dev)]
                    else:
                        t = torch.randint(0, 1000, (1,), device=dev)
                    abar = sched.alphas_cumprod.to(dev)[t].view(-1, 1, 1, 1).to(x0.dtype)
                    xt = abar.sqrt() * x0 + (1 - abar).sqrt() * noise
                    ids = torch.tensor([[res, res, 0, 0, res, res]], device=dev, dtype=x0.dtype)
                    pred = net_model(xt, t, encoder_hidden_states=embeds,
                                     added_cond_kwargs={"text_embeds": pooled, "time_ids": ids}).sample
                    v = sched.config.prediction_type == "v_prediction"
                    target = abar.sqrt() * noise - (1 - abar).sqrt() * x0 if v else noise
                else:
                    if anyflow:
                        sigmas_4 = torch.tensor([1.0, 0.75, 0.5, 0.25], device=dev, dtype=x0.dtype)
                        sigma = sigmas_4[torch.randint(0, 4, (1,), device=dev)]
                    else:
                        sigma = torch.sigmoid(torch.randn(1, device=dev)).to(x0.dtype)
                    s = sigma.view(-1, 1, 1, 1)
                    xt = (1 - s) * x0 + s * noise
                    target = noise - x0
                    if family == "sd3":
                        pred = net_model(hidden_states=xt, timestep=sigma * 1000, encoder_hidden_states=embeds,
                                         pooled_projections=pooled).sample
                    else:
                        b, c, h, w = xt.shape
                        guidance = torch.full((b,), 1.0, device=dev) if net_model.config.guidance_embeds else None
                        pred = net_model(hidden_states=pipe._pack_latents(xt, b, c, h, w), timestep=sigma,
                                         guidance=guidance, pooled_projections=pooled, encoder_hidden_states=embeds,
                                         txt_ids=e["text_ids"].to(dev),
                                         img_ids=pipe._prepare_latent_image_ids(b, h // 2, w // 2, dev, x0.dtype)).sample
                        target = pipe._pack_latents(target, b, c, h, w)
            total = total + torch.nn.functional.mse_loss(pred.float(), target.float())
        return total / len(chunk)

    run_loop(params, items, loss_fn, save)
'''

EMBEDDING = r'''
def main():
    torch, tf, peft = need("torch", "transformers", "peft")
    F = torch.nn.functional
    tok = tf.AutoTokenizer.from_pretrained(BASE, trust_remote_code=TRUST)
    items = rows()
    limit = R["max_seq_len"]
    enc = lambda *texts: tok(*texts, padding=True, truncation=True, max_length=limit, return_tensors="pt").to(device())
    labels = sorted({str(r["label"]) for r in items}) if METHOD == "sequence_cls_lora" else []
    if METHOD == "embedding_contrastive_lora":
        model = tf.AutoModel.from_pretrained(BASE, trust_remote_code=TRUST)
        task = "FEATURE_EXTRACTION"
    else:
        num = len(labels) if labels else 1
        extra = {"id2label": dict(enumerate(labels)), "label2id": {l: i for i, l in enumerate(labels)}} if labels else {}
        model = tf.AutoModelForSequenceClassification.from_pretrained(
            BASE, num_labels=num, ignore_mismatched_sizes=True, trust_remote_code=TRUST, **extra)
        task = "SEQ_CLS"
    targets = R.get("target_modules")
    if not targets:
        leaves = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
        targets = sorted(leaves & {"query", "key", "value", "q_proj", "k_proj", "v_proj", "Wqkv"}) or "all-linear"
    model = peft.get_peft_model(model, peft.LoraConfig(
        r=R["lora_rank"], lora_alpha=R["lora_alpha"], lora_dropout=R["lora_dropout"],
        target_modules=targets, task_type=task)).to(device())
    model.train()

    def embed(texts):
        batch = enc(texts)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        return F.normalize((hidden * mask).sum(1) / mask.sum(1).clamp(min=1), dim=-1)

    def contrastive(chunk):
        q, p = embed([r["query"] for r in chunk]), embed([r["positive"] for r in chunk])
        negatives = [r["negative"] for r in chunk if r.get("negative")]
        n = embed(negatives) if negatives else None
        kind = OPTS.get("loss_type", "infonce")
        if kind in ("triplet", "cosine"):
            if n is None or len(negatives) != len(chunk):
                raise SystemExit(f"{kind} loss needs a 'negative' in every row")
            if kind == "triplet":
                return F.triplet_margin_loss(q, p, n, margin=0.3)
            return ((1 - (q * p).sum(-1)) + F.relu((q * n).sum(-1))).mean()
        candidates = p if n is None else torch.cat([p, n])
        logits = q @ candidates.T / float(OPTS.get("temperature", 0.05))
        return F.cross_entropy(logits, torch.arange(len(chunk), device=q.device))

    def rerank(chunk):
        pairs = [(r["query"], r["positive"], 1.0) for r in chunk]
        pairs += [(r["query"], r["negative"], 0.0) for r in chunk if r.get("negative")]
        logits = model(**enc([a for a, _, _ in pairs], [b for _, b, _ in pairs])).logits.view(-1)
        return F.binary_cross_entropy_with_logits(logits, torch.tensor([y for _, _, y in pairs], device=logits.device))

    def classify(chunk):
        logits = model(**enc([r["text"] for r in chunk])).logits
        return F.cross_entropy(logits, torch.tensor([labels.index(str(r["label"])) for r in chunk], device=logits.device))

    def save(path):
        model.save_pretrained(path)
        tok.save_pretrained(path)

    loss_fn = {"embedding_contrastive_lora": contrastive, "reranker_lora": rerank, "sequence_cls_lora": classify}[METHOD]
    run_loop(model, items, loss_fn, save)
'''

BODIES = {
    "llm": LLM, "vlm": VLM, "audio_music": AUDIO_MUSIC, "tts_voice": TTS,
    "asr_whisper": WHISPER, "diffusion": DIFFUSION, "embedding_cls": EMBEDDING,
}


def build(modality: str, method: str) -> str:
    header = f'#!/usr/bin/env python3\n"""Rocko Train Studio trainer: {modality} / {method}. Usage: python train_script.py config.json"""\n'
    return header + PREAMBLE + BODIES[modality] + '\n\nif __name__ == "__main__":\n    run()\n'
