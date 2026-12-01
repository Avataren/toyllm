import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.tensorboard import SummaryWriter

from toyllm.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from toyllm.config import ModelConfig, TrainConfig
from toyllm.model import ToyLLM
from toyllm.sft_data import SFTDataset, chat_prompt_ids
from toyllm.tokenizer import ToyTokenizer
from train import build_optimizer, evaluate, get_lr, sample_text


def main():
    ap = argparse.ArgumentParser(description=(
        "SFT fine-tuning on packed chat data (see prepare_sft_data.py). Loads "
        "pretrained weights via --init-from-checkpoint — that file is only ever "
        "read, never written to — and trains with a fresh optimizer/LR schedule "
        "into its own --checkpoint-dir, so the pretrain checkpoint is untouched."
    ))
    ap.add_argument("--data-dir", default="data/sft_smoltalk")
    ap.add_argument("--checkpoint-dir", default="checkpoints_sft")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--init-from-checkpoint", default="checkpoints_frozen/pretrain_20284.pt",
                     help="Pretrained base to fine-tune from (read-only). Ignored if --resume "
                          "finds an existing run in --checkpoint-dir.")
    ap.add_argument("--resume", action="store_true", help="resume this SFT run from its own checkpoint-dir")
    ap.add_argument("--max-steps", type=int, default=2_000)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seq-len", type=int, default=1024, help="must match the value used in prepare_sft_data.py")
    ap.add_argument("--micro-batch-size", type=int, default=4)
    ap.add_argument("--grad-accum-steps", type=int, default=16)
    ap.add_argument("--eval-interval", type=int, default=100)
    ap.add_argument("--eval-iters", type=int, default=20)
    ap.add_argument("--save-interval", type=int, default=200)
    ap.add_argument("--sample-interval", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--keep-last-k", type=int, default=3,
                     help="rolling checkpoints kept on disk (each ~6GB incl. optimizer state)")
    ap.add_argument("--max-memory-gb", type=float, default=None,
                     help="hard cap on this process's GPU memory (PyTorch allocator), e.g. to "
                          "leave room for other GPU apps; pair with a small --micro-batch-size, "
                          "since going over the cap is an out-of-memory error, not a slowdown")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.max_memory_gb and device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.max_memory_gb * 1e9 / total))

    tcfg = TrainConfig(data_dir=args.data_dir, checkpoint_dir=args.checkpoint_dir)
    tcfg.max_steps = args.max_steps
    tcfg.warmup_steps = args.warmup_steps
    tcfg.lr = args.lr
    tcfg.min_lr = args.min_lr
    tcfg.weight_decay = args.weight_decay
    tcfg.seq_len = args.seq_len
    tcfg.micro_batch_size = args.micro_batch_size
    tcfg.grad_accum_steps = args.grad_accum_steps
    tcfg.eval_interval = args.eval_interval
    tcfg.eval_iters = args.eval_iters
    tcfg.save_interval = args.save_interval
    tcfg.sample_interval = args.sample_interval
    tcfg.compile = args.compile
    tcfg.keep_last_k = args.keep_last_k

    mcfg = ModelConfig()
    mcfg.max_seq_len = tcfg.seq_len

    torch.manual_seed(tcfg.seed)

    ckpt_dir = Path(tcfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"

    tok = ToyTokenizer(args.tokenizer)
    mcfg.vocab_size = tok.vocab_size

    data_dir = Path(tcfg.data_dir)
    train_ds = SFTDataset(data_dir / "train_x.npy", data_dir / "train_y.npy")
    val_ds = SFTDataset(data_dir / "val_x.npy", data_dir / "val_y.npy")

    model = ToyLLM(mcfg).to(device)
    model.grad_checkpointing = True
    if tcfg.compile:
        model = torch.compile(model)

    optimizer = build_optimizer(model, tcfg)

    # Checkpoints load to CPU and are freed once copied in: a payload holds
    # the source run's optimizer state too (~6GB in all), which would
    # otherwise sit on the GPU, unused, for the whole run. load_state_dict
    # copies weights (and optimizer state) onto the parameters' device.
    start_step = 0
    payload = None
    latest_ckpt = ckpt_dir / "latest.pt"
    if args.resume and latest_ckpt.exists():
        payload = load_checkpoint(latest_ckpt, map_location="cpu")
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(payload["model"])
        optimizer.load_state_dict(payload["optimizer"])
        start_step = payload["step"] + 1
        print(f"resumed SFT run from step {start_step}")
    elif args.init_from_checkpoint:
        src_path = Path(args.init_from_checkpoint)
        payload = load_checkpoint(src_path, map_location="cpu")
        src_cfg = payload.get("model_cfg")
        if src_cfg is not None and (src_cfg.vocab_size, src_cfg.hidden_size, src_cfg.n_layers) != \
                (mcfg.vocab_size, mcfg.hidden_size, mcfg.n_layers):
            raise ValueError(
                f"--init-from-checkpoint architecture mismatch: source has "
                f"(vocab={src_cfg.vocab_size}, hidden={src_cfg.hidden_size}, layers={src_cfg.n_layers}), "
                f"current run configured for (vocab={mcfg.vocab_size}, hidden={mcfg.hidden_size}, "
                f"layers={mcfg.n_layers})."
            )
        (model._orig_mod if hasattr(model, "_orig_mod") else model).load_state_dict(payload["model"])
        print(f"initialized SFT run from {src_path} (source step {payload['step']}); "
              f"fresh optimizer/schedule at step 0 — source file untouched")
    else:
        print("WARNING: no --init-from-checkpoint or --resume given — training from random init.")
    del payload

    torch.seed()

    n_params = (model._orig_mod if hasattr(model, "_orig_mod") else model).num_params()
    print(f"model params: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"sft train config: {asdict(tcfg)}")
    print(f"train examples: {len(train_ds):,} | val examples: {len(val_ds):,}")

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
                    f"Non-finite loss ({loss.item()}) at step {step}, micro-batch {micro}. Halting "
                    f"immediately rather than overwriting good SFT checkpoints."
                )
            loss.backward()
            loss_accum += loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % args.log_every == 0:
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            dt = time.time() - t_last
            t_last = time.time()
            toks_per_sec = tokens_per_step * args.log_every / dt if step > start_step else 0
            mem_gb = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
            pct = 100.0 * step / tcfg.max_steps
            gn = grad_norm.item()
            print(f"step {step:>6} ({pct:5.1f}%) | loss {loss_accum:.4f} | lr {lr:.2e} | "
                  f"grad_norm {gn:.2f} | tok/s {toks_per_sec:,.0f} | peak_mem {mem_gb:.1f}GB")
            log_f.write(json.dumps({
                "step": step, "progress_pct": pct, "train_loss": loss_accum, "lr": lr,
                "grad_norm": gn, "tok_per_sec": toks_per_sec, "peak_mem_gb": mem_gb, "time": time.time(),
            }) + "\n")
            log_f.flush()
            tb.add_scalar("train/loss", loss_accum, step)
            tb.add_scalar("train/lr", lr, step)
            tb.add_scalar("train/grad_norm", gn, step)
            tb.add_scalar("train/tokens_per_sec", toks_per_sec, step)
            tb.add_scalar("train/peak_mem_gb", mem_gb, step)

        if step > start_step and step % tcfg.eval_interval == 0:
            val_loss = evaluate(model, val_ds, tcfg, device)
            print(f"  [eval] step {step} val_loss {val_loss:.4f}")
            log_f.write(json.dumps({"step": step, "val_loss": val_loss, "time": time.time()}) + "\n")
            log_f.flush()
            tb.add_scalar("val/loss", val_loss, step)

        if step > start_step and step % tcfg.sample_interval == 0:
            text = sample_text(
                model, tok, device,
                prompt_ids=chat_prompt_ids(tok, [{"role": "user", "content": "What is the capital of France?"}]),
                max_new_tokens=100,
            )
            print(f"  [sample] {text!r}")
            tb.add_text("sample", text, step)

        if step > start_step and step % tcfg.save_interval == 0:
            underlying = model._orig_mod if hasattr(model, "_orig_mod") else model
            save_checkpoint(ckpt_dir, step, underlying, optimizer, milestone=False)
            prune_checkpoints(ckpt_dir, tcfg.keep_last_k)

    underlying = model._orig_mod if hasattr(model, "_orig_mod") else model
    save_checkpoint(ckpt_dir, tcfg.max_steps - 1, underlying, optimizer, milestone=True)
    log_f.close()
    tb.close()


if __name__ == "__main__":
    main()
