import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.tensorboard import SummaryWriter

from toyllm.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from toyllm.config import ModelConfig, TrainConfig
from toyllm.data import TokenShardDataset
from toyllm.model import ToyLLM
from toyllm.tokenizer import ToyTokenizer


def get_lr(step: int, tcfg: TrainConfig) -> float:
    if step < tcfg.warmup_steps:
        return tcfg.lr * (step + 1) / tcfg.warmup_steps
    if step >= tcfg.max_steps:
        return tcfg.min_lr
    progress = (step - tcfg.warmup_steps) / max(1, tcfg.max_steps - tcfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return tcfg.min_lr + coeff * (tcfg.lr - tcfg.min_lr)


def build_optimizer(model: torch.nn.Module, tcfg: TrainConfig):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": tcfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=tcfg.lr, betas=(tcfg.beta1, tcfg.beta2), fused=True)


@torch.no_grad()
def evaluate(model, dataset, tcfg: TrainConfig, device: str):
    model.eval()
    losses = torch.zeros(tcfg.eval_iters)
    for i in range(tcfg.eval_iters):
        x, y = dataset.get_batch(tcfg.micro_batch_size, tcfg.seq_len, device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


@torch.no_grad()
def sample_text(model, tok: ToyTokenizer, device: str, prompt: str = "The", max_new_tokens: int = 100,
                 repetition_penalty: float = 1.0, prompt_ids: list[int] | None = None):
    """prompt_ids, if given, overrides prompt — pass chat-template ids from
    toyllm.sft_data.chat_prompt_ids for SFT/DPO checkpoints."""
    model.eval()
    if prompt_ids is None:
        prompt_ids = tok.encode(prompt)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model.generate(ids, max_new_tokens=max_new_tokens, eos_id=tok.eos_id,
                              repetition_penalty=repetition_penalty)
    model.train()
    return tok.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--checkpoint-dir", default="checkpoints")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from-checkpoint", default=None,
                     help="Load model weights only (no optimizer state, no step count) from this "
                          "checkpoint path, then start a fresh schedule at step 0. For post-training "
                          "(SFT/DPO) runs that should begin from a pretrained base without touching "
                          "it or its optimizer state. Ignored if --resume finds an existing "
                          "checkpoint in --checkpoint-dir (so it's safe to pass both every time).")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--grad-accum-steps", type=int, default=None)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--hidden-size", type=int, default=None)
    ap.add_argument("--eval-interval", type=int, default=None)
    ap.add_argument("--save-interval", type=int, default=None)
    ap.add_argument("--sample-interval", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None, help="peak LR (default: TrainConfig.lr)")
    ap.add_argument("--min-lr", type=float, default=None, help="floor of the cosine decay")
    ap.add_argument("--keep-last-k", type=int, default=None,
                     help="rolling ckpt_<step>.pt files to keep (each ~6GB with optimizer state)")
    ap.add_argument("--milestone-interval", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tcfg = TrainConfig(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir)
    mcfg = ModelConfig()

    for name in ["max_steps", "warmup_steps", "seq_len", "micro_batch_size", "grad_accum_steps",
                 "eval_interval", "save_interval", "sample_interval", "lr", "min_lr", "keep_last_k",
                 "milestone_interval"]:
        val = getattr(args, name)
        if val is not None:
            setattr(tcfg, name, val)
    if args.n_layers is not None:
        mcfg.n_layers = args.n_layers
    if args.hidden_size is not None:
        mcfg.hidden_size = args.hidden_size
    if args.compile:
        tcfg.compile = True
    mcfg.max_seq_len = tcfg.seq_len

    torch.manual_seed(tcfg.seed)

    ckpt_dir = Path(tcfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"

    tok = ToyTokenizer(args.tokenizer)
    mcfg.vocab_size = tok.vocab_size

    train_ds = TokenShardDataset(Path(tcfg.data_dir) / "train.bin")
    val_ds = TokenShardDataset(Path(tcfg.data_dir) / "val.bin")

    model = ToyLLM(mcfg).to(device)
    model.grad_checkpointing = tcfg.grad_checkpointing
    if tcfg.compile:
        model = torch.compile(model)

    optimizer = build_optimizer(model, tcfg)

    start_step = 0
    latest_ckpt = ckpt_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        payload = load_checkpoint(latest_ckpt, map_location=device)
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_step = payload["step"] + 1
        print(f"resumed from step {start_step}")
    elif args.init_from_checkpoint:
        # Weights-only init: this is opened read-only and never written back to,
        # so the source checkpoint (e.g. a frozen pretrain milestone) is untouched.
        src_path = Path(args.init_from_checkpoint)
        payload = load_checkpoint(src_path, map_location=device)
        src_cfg = payload.get("model_cfg")
        if src_cfg is not None and (src_cfg.vocab_size, src_cfg.hidden_size, src_cfg.n_layers) != \
                (mcfg.vocab_size, mcfg.hidden_size, mcfg.n_layers):
            raise ValueError(
                f"--init-from-checkpoint architecture mismatch: source has "
                f"(vocab={src_cfg.vocab_size}, hidden={src_cfg.hidden_size}, layers={src_cfg.n_layers}), "
                f"current run configured for (vocab={mcfg.vocab_size}, hidden={mcfg.hidden_size}, "
                f"layers={mcfg.n_layers}). Match --n-layers/--hidden-size/tokenizer to the source, "
                f"or double-check you pointed at the right checkpoint."
            )
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(payload["model"])
        print(f"initialized weights from {src_path} (source step {payload['step']}); "
              f"starting fresh optimizer/schedule at step 0")

    # tcfg.seed only needs to be reproducible for the (deterministic) model
    # init above; re-seed from OS entropy now so data sampling in get_batch()
    # doesn't draw the same "random" batches at the start of every resume.
    torch.seed()

    n_params = (model._orig_mod if hasattr(model, "_orig_mod") else model).num_params()
    print(f"model params: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"config: {asdict(mcfg)}")
    print(f"train config: {asdict(tcfg)}")

    log_f = open(log_path, "a")
    tb = SummaryWriter(log_dir=str(ckpt_dir / "tb"))
    t_last = time.time()
    tokens_per_step = tcfg.micro_batch_size * tcfg.grad_accum_steps * tcfg.seq_len

    for step in range(start_step, tcfg.max_steps):
        lr = get_lr(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum = 0.0
        for micro in range(tcfg.grad_accum_steps):
            x, y = train_ds.get_batch(tcfg.micro_batch_size, tcfg.seq_len, device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
                loss = loss / tcfg.grad_accum_steps
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss ({loss.item()}) at step {step}, micro-batch {micro}. "
                    f"Halting immediately rather than continuing to train a corrupted model "
                    f"or overwrite good checkpoints. Resume from the last good checkpoint "
                    f"(see checkpoints/ckpt_*.pt) and investigate before retrying."
                )
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % args.log_every == 0:
            torch.cuda.synchronize()
            dt = time.time() - t_last
            t_last = time.time()
            toks_per_sec = tokens_per_step * args.log_every / dt if step > start_step else 0
            mem_gb = torch.cuda.max_memory_allocated() / 1e9
            pct = 100.0 * step / tcfg.max_steps
            gn = grad_norm.item()
            print(f"step {step:>7} ({pct:5.1f}%) | loss {loss_accum:.4f} | lr {lr:.2e} | "
                  f"grad_norm {gn:.2f} | tok/s {toks_per_sec:,.0f} | peak_mem {mem_gb:.1f}GB")
            log_f.write(json.dumps({
                "step": step, "progress_pct": pct, "train_loss": loss_accum, "lr": lr,
                "grad_norm": gn, "tok_per_sec": toks_per_sec, "peak_mem_gb": mem_gb,
                "time": time.time(),
            }) + "\n")
            log_f.flush()
            tb.add_scalar("train/loss", loss_accum, step)
            tb.add_scalar("train/lr", lr, step)
            tb.add_scalar("train/grad_norm", gn, step)
            tb.add_scalar("train/tokens_per_sec", toks_per_sec, step)
            tb.add_scalar("train/peak_mem_gb", mem_gb, step)
            tb.add_scalar("train/progress_pct", 100.0 * step / tcfg.max_steps, step)

        if step > start_step and step % tcfg.eval_interval == 0:
            val_loss = evaluate(model, val_ds, tcfg, device)
            print(f"  [eval] step {step} val_loss {val_loss:.4f}")
            log_f.write(json.dumps({"step": step, "val_loss": val_loss, "time": time.time()}) + "\n")
            log_f.flush()
            tb.add_scalar("val/loss", val_loss, step)

        if step > start_step and step % tcfg.sample_interval == 0:
            text = sample_text(model, tok, device)
            print(f"  [sample] {text!r}")
            tb.add_text("sample", text, step)
            text_rp = sample_text(model, tok, device, repetition_penalty=1.3)
            print(f"  [sample rep_penalty=1.3] {text_rp!r}")
            tb.add_text("sample_rep_penalty", text_rp, step)

        if step > start_step and step % tcfg.save_interval == 0:
            underlying = model._orig_mod if hasattr(model, "_orig_mod") else model
            milestone = step % tcfg.milestone_interval == 0
            save_checkpoint(ckpt_dir, step, underlying, optimizer, milestone=milestone)
            prune_checkpoints(ckpt_dir, tcfg.keep_last_k)

    underlying = model._orig_mod if hasattr(model, "_orig_mod") else model
    save_checkpoint(ckpt_dir, tcfg.max_steps - 1, underlying, optimizer, milestone=True)
    log_f.close()
    tb.close()


if __name__ == "__main__":
    main()
