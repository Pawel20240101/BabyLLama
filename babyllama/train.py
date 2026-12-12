"""Pętla treningowa: AdamW, rozgrzewka + kosinusowy spadek tempa uczenia, mieszana precyzja,
akumulacja gradientów, ocena na zbiorze walidacyjnym (perplexity) i zapis checkpointów.

Działa tak samo na CPU, Intel Arc (xpu) i NVIDIA (cuda). Wersję PyTorch trzeba wybrać
wcześniej (babyllama.backend), bo ten moduł importuje torch.

Zmiany względem wersji z kursu: tam było warmup_steps=1000 przy max_steps=10, więc tempo
uczenia nie przekroczyło 1% wartości docelowej i model nie uczył się wcale (strata 10,45
= poziom zgadywania). Tu rozgrzewka to ułamek wszystkich kroków.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    max_steps: int = 2000
    batch_size: int = 16            # sekwencji na krok (przed akumulacją)
    grad_accum: int = 2             # efektywny batch = batch_size * grad_accum
    learning_rate: float = 6e-4
    min_lr_ratio: float = 0.1       # tempo na końcu = 10% maksymalnego
    warmup_ratio: float = 0.05      # 5% kroków na rozgrzewkę
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    precision: str = "auto"         # auto / bf16 / fp16 / fp32
    eval_every: int = 200
    eval_batches: int = 20
    log_every: int = 20
    save_every: int = 0             # 0 = tylko na końcu
    out_dir: str = "artifacts/checkpoint"
    seed: int = 42
    history: list = field(default_factory=list, repr=False)


def lr_at(step: int, cfg: TrainConfig) -> float:
    warmup = max(1, int(cfg.max_steps * cfg.warmup_ratio))
    if step < warmup:
        return cfg.learning_rate * (step + 1) / warmup
    progress = (step - warmup) / max(1, cfg.max_steps - warmup)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return cfg.learning_rate * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def resolve_precision(device: torch.device, precision: str) -> str:
    if precision != "auto":
        return precision
    if device.type == "cpu":
        return "fp32"
    try:
        bf16 = torch.cuda.is_bf16_supported() if device.type == "cuda" else torch.xpu.is_bf16_supported()
    except Exception:  # noqa: BLE001
        bf16 = False
    return "bf16" if bf16 else "fp16"


def synchronize(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        torch.xpu.synchronize(device)


def make_optimizer(model, cfg: TrainConfig, device):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)  # bez weight decay dla wag RMSNorm
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    fused = device.type in ("cuda", "xpu")
    try:
        return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, 0.95), fused=fused)
    except (RuntimeError, TypeError):
        return torch.optim.AdamW(groups, lr=cfg.learning_rate, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model, loader, device, dtype, max_batches: int) -> float:
    model.eval()
    losses = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        ids = batch["input_ids"].to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            losses.append(model(ids, labels=ids).loss.item())
    model.train()
    return sum(losses) / max(1, len(losses))


def train(model, train_ds, valid_ds, device, cfg: TrainConfig, tokenizer=None, on_log=None):
    """Trenuje model. `on_log(rekord)` jest wywoływane przy każdym logu (np. do wykresu w notebooku)."""
    device = torch.device(device)
    torch.manual_seed(cfg.seed)
    precision = resolve_precision(device, cfg.precision)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
    scaler = torch.amp.GradScaler(device.type) if precision == "fp16" else None

    model.to(device).train()
    opt = make_optimizer(model, cfg, device)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=cfg.batch_size, shuffle=False)
    seq_len = train_ds[0]["input_ids"].numel()
    tokens_per_step = cfg.batch_size * cfg.grad_accum * seq_len
    epoch_steps = len(train_loader) // cfg.grad_accum
    print(f"Trening na {device} ({precision}) | {model.num_parameters() / 1e6:.1f} mln parametrów | "
          f"{cfg.max_steps} kroków po {tokens_per_step:,} tokenów | "
          f"1 epoka = {epoch_steps} kroków, razem {cfg.max_steps / max(1, epoch_steps):.1f} epok")

    it = iter(train_loader)
    t_log, tokens_since = time.perf_counter(), 0
    for step in range(cfg.max_steps):
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_sum = 0.0
        for _ in range(cfg.grad_accum):
            try:
                batch = next(it)
            except StopIteration:  # kolejna epoka
                it = iter(train_loader)
                batch = next(it)
            ids = batch["input_ids"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=dtype, enabled=precision != "fp32"):
                loss = model(ids, labels=ids).loss / cfg.grad_accum
            (scaler.scale(loss) if scaler else loss).backward()
            loss_sum += loss.item()
        if scaler:
            scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        tokens_since += tokens_per_step

        last = step == cfg.max_steps - 1
        if step % cfg.log_every == 0 or last or (cfg.eval_every and step % cfg.eval_every == 0):
            synchronize(device)
            elapsed = time.perf_counter() - t_log
            rec = {"step": step, "loss": loss_sum, "lr": lr, "grad_norm": grad_norm,
                   "tokens_per_s": tokens_since / elapsed if elapsed else 0.0}
            if (cfg.eval_every and step % cfg.eval_every == 0 and step > 0) or last:
                vl = evaluate(model, valid_loader, device, dtype, cfg.eval_batches)
                rec.update(val_loss=vl, val_ppl=math.exp(min(vl, 20)))
            cfg.history.append(rec)
            msg = (f"krok {step:>6} | strata {loss_sum:.3f} | lr {lr:.2e} | "
                   f"{rec['tokens_per_s']:,.0f} tok/s")
            if "val_loss" in rec:
                msg += f" | walidacja {rec['val_loss']:.3f} (perplexity {rec['val_ppl']:.1f})"
            print(msg, flush=True)
            if on_log:
                on_log(rec)
            t_log, tokens_since = time.perf_counter(), 0

        if cfg.save_every and step > 0 and step % cfg.save_every == 0:
            save_checkpoint(model, tokenizer, cfg)
    save_checkpoint(model, tokenizer, cfg)
    return cfg.history


def save_checkpoint(model, tokenizer, cfg: TrainConfig):
    import json

    out = Path(cfg.out_dir)
    model.save(out)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    (out / "train_config.json").write_text(
        json.dumps({k: v for k, v in asdict(cfg).items() if k != "history"}, indent=2), encoding="utf-8")
    (out / "history.json").write_text(json.dumps(cfg.history, indent=1), encoding="utf-8")
    print(f"Zapisano checkpoint: {out}")
