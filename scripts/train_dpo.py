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
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from toyllm.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from toyllm.config import ModelConfig, TrainConfig
from toyllm.dpo_data import DPODataset, sequence_logprobs
from toyllm.model import ToyLLM
from toyllm.sft_data import chat_prompt_ids
from toyllm.tokenizer import ToyTokenizer
from train import build_optimizer, get_lr, sample_text


def load_weights_only(model, src_path: Path, mcfg: ModelConfig, device: str, label: str):
    payload = load_checkpoint(src_path, map_location=device)
    src_cfg = payload.get("model_cfg")
    if src_cfg is not None and (src_cfg.vocab_size, src_cfg.hidden_size, src_cfg.n_layers) != \
            (mcfg.vocab_size, mcfg.hidden_size, mcfg.n_layers):
        raise ValueError(
            f"--init-from-checkpoint architecture mismatch for {label}: source has "
            f"(vocab={src_cfg.vocab_size}, hidden={src_cfg.hidden_size}, layers={src_cfg.n_layers}), "
            f"current run configured for (vocab={mcfg.vocab_size}, hidden={mcfg.hidden_size}, "
            f"layers={mcfg.n_layers})."
        )
    model.load_state_dict(payload["model"])
    return payload["step"]


@torch.no_grad()
def evaluate_dpo(policy, ref, dataset, tcfg: TrainConfig, beta: float, device: str, length_normalize: bool):
    policy.eval()
    accs, losses = [], []
    for _ in range(tcfg.eval_iters):
        cx, cy, rx, ry = dataset.get_batch(tcfg.micro_batch_size, tcfg.seq_len, device)
        x_cat = torch.cat([cx, rx])
        y_cat = torch.cat([cy, ry])
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            pol_logp = sequence_logprobs(policy, x_cat, y_cat, length_normalize)
            ref_logp = sequence_logprobs(ref, x_cat, y_cat, length_normalize)
        pol_c, pol_r = pol_logp.chunk(2)
        ref_c, ref_r = ref_logp.chunk(2)
        logits = beta * ((pol_c - ref_c) - (pol_r - ref_r))
        losses.append(-F.logsigmoid(logits).mean().item())
        accs.append((logits > 0).float().mean().item())
    policy.train()
    return sum(losses) / len(losses), sum(accs) / len(accs)


def main():
    ap = argparse.ArgumentParser(description=(
        "DPO preference optimization on top of an SFT checkpoint (see "
        "prepare_dpo_data.py). Both the policy and the frozen reference model "
        "are initialized from --init-from-checkpoint, which is only ever read, "
        "never written to. Trains into its own --checkpoint-dir."
    ))
    ap.add_argument("--data-dir", default="data/dpo_ultrafeedback")
    ap.add_argument("--checkpoint-dir", default="checkpoints_dpo")
    ap.add_argument("--tokenizer", default="data/tokenizer/tokenizer.json")
    ap.add_argument("--init-from-checkpoint", default="checkpoints_sft/latest.pt",
                     help="SFT checkpoint to start both policy and reference model from (read-only). "
                          "Ignored for the policy if --resume finds an existing run in --checkpoint-dir "
                          "(the reference model always loads from here, every run).")
    ap.add_argument("--resume", action="store_true", help="resume this DPO run from its own checkpoint-dir")
    ap.add_argument("--beta", type=float, default=2.0,
                     help="DPO temperature; higher = stays closer to ref model. Calibrated for "
                          "length-normalized (mean per-token) log-probs — see --no-length-normalize.")
    ap.add_argument("--no-length-normalize", action="store_true",
                     help="Use raw summed log-probs instead of the mean per-token log-prob. Not "
                          "recommended: summing lets the policy inflate its reward margin by simply "
                          "generating more tokens, which in practice caused repetition-loop "
                          "degeneration within a few hundred steps (chosen responses in preference "
                          "data tend to run longer than rejected ones). If you do use this, drop "
                          "--beta back down (e.g. 0.1) to compensate for the much larger log-prob "
                          "magnitudes.")
    ap.add_argument("--max-steps", type=int, default=1_000)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--min-lr", type=float, default=5e-7)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seq-len", type=int, default=1024, help="must match the value used in prepare_dpo_data.py")
    ap.add_argument("--micro-batch-size", type=int, default=2,
                     help="each step forwards 2x this many sequences (chosen+rejected concatenated)")
    ap.add_argument("--grad-accum-steps", type=int, default=32)
    ap.add_argument("--eval-interval", type=int, default=50)
    ap.add_argument("--eval-iters", type=int, default=40)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--sample-interval", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--compile", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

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

    mcfg = ModelConfig()
    mcfg.max_seq_len = tcfg.seq_len

    torch.manual_seed(tcfg.seed)

    ckpt_dir = Path(tcfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"

    tok = ToyTokenizer(args.tokenizer)
    mcfg.vocab_size = tok.vocab_size

    data_dir = Path(tcfg.data_dir)
    train_ds = DPODataset(data_dir, "train")
    val_ds = DPODataset(data_dir, "val")

    policy = ToyLLM(mcfg).to(device)
    policy.grad_checkpointing = True

    # Reference model: frozen copy of the SFT policy, forward-only, bf16 to
    # halve its memory footprint since it never needs an fp32 master copy or
    # optimizer state. Built before any --resume load so it always reflects
    # the original SFT starting point, regardless of how far the policy has
    # since drifted across resumed runs.
    ref = ToyLLM(mcfg).to(device)

    start_step = 0
    latest_ckpt = ckpt_dir / "latest.pt"
    src_path = Path(args.init_from_checkpoint)
    ref_step = load_weights_only(ref, src_path, mcfg, device, label="reference model")
    ref = ref.to(dtype=torch.bfloat16).eval()
    ref.requires_grad_(False)
    print(f"reference model frozen from {src_path} (source step {ref_step})")

    if args.resume and latest_ckpt.exists():
        payload = load_checkpoint(latest_ckpt, map_location=device)
        (policy._orig_mod if hasattr(policy, "_orig_mod") else policy).load_state_dict(payload["model"])
        start_step = payload["step"] + 1
        print(f"resumed DPO policy from step {start_step}")
    else:
        load_weights_only(policy, src_path, mcfg, device, label="policy")
        print(f"initialized DPO policy from {src_path} (source step {ref_step}); "
              f"fresh optimizer/schedule at step 0 — source file untouched")

    if tcfg.compile:
        policy = torch.compile(policy)

    optimizer = build_optimizer(policy, tcfg)
    if args.resume and latest_ckpt.exists():
        optimizer.load_state_dict(payload["optimizer"])

    torch.seed()

    underlying_policy = policy._orig_mod if hasattr(policy, "_orig_mod") else policy
    n_params = underlying_policy.num_params()
    print(f"policy params: {n_params:,} ({n_params/1e6:.1f}M) | beta={args.beta} | "
          f"length_normalize={not args.no_length_normalize}")
    print(f"dpo train config: {asdict(tcfg)}")
    print(f"train pairs: {len(train_ds):,} | val pairs: {len(val_ds):,}")

    log_f = open(log_path, "a")
    tb = SummaryWriter(log_dir=str(ckpt_dir / "tb"))
    t_last = time.time()
    # 2x: each optimizer step forwards chosen+rejected concatenated
    tokens_per_step = 2 * tcfg.micro_batch_size * tcfg.grad_accum_steps * tcfg.seq_len

    for step in range(start_step, tcfg.max_steps):
        lr = get_lr(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        loss_accum, acc_accum = 0.0, 0.0
        for micro in range(tcfg.grad_accum_steps):
            cx, cy, rx, ry = train_ds.get_batch(tcfg.micro_batch_size, tcfg.seq_len, device)
            x_cat = torch.cat([cx, rx])
            y_cat = torch.cat([cy, ry])

            length_normalize = not args.no_length_normalize
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pol_logp = sequence_logprobs(policy, x_cat, y_cat, length_normalize)
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ref_logp = sequence_logprobs(ref, x_cat, y_cat, length_normalize)

            pol_c, pol_r = pol_logp.chunk(2)
            ref_c, ref_r = ref_logp.chunk(2)
            logits = args.beta * ((pol_c - ref_c) - (pol_r - ref_r))
            loss = -F.logsigmoid(logits).mean() / tcfg.grad_accum_steps

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite DPO loss ({loss.item()}) at step {step}, micro-batch {micro}. Halting "
                    f"immediately rather than overwriting good DPO checkpoints."
                )
            loss.backward()
            loss_accum += loss.item()
            acc_accum += (logits > 0).float().mean().item() / tcfg.grad_accum_steps

        grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), tcfg.grad_clip)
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
            print(f"step {step:>6} ({pct:5.1f}%) | loss {loss_accum:.4f} | acc {acc_accum:.3f} | "
                  f"lr {lr:.2e} | grad_norm {gn:.2f} | tok/s {toks_per_sec:,.0f} | peak_mem {mem_gb:.1f}GB")
            log_f.write(json.dumps({
                "step": step, "progress_pct": pct, "train_loss": loss_accum, "train_acc": acc_accum,
                "lr": lr, "grad_norm": gn, "tok_per_sec": toks_per_sec, "peak_mem_gb": mem_gb,
                "time": time.time(),
            }) + "\n")
            log_f.flush()
            tb.add_scalar("train/loss", loss_accum, step)
            tb.add_scalar("train/acc", acc_accum, step)
            tb.add_scalar("train/lr", lr, step)
            tb.add_scalar("train/grad_norm", gn, step)
            tb.add_scalar("train/tokens_per_sec", toks_per_sec, step)
            tb.add_scalar("train/peak_mem_gb", mem_gb, step)

        if step > start_step and step % tcfg.eval_interval == 0:
            val_loss, val_acc = evaluate_dpo(policy, ref, val_ds, tcfg, args.beta, device,
                                              length_normalize=not args.no_length_normalize)
            print(f"  [eval] step {step} val_loss {val_loss:.4f} val_acc {val_acc:.3f}")
            log_f.write(json.dumps({
                "step": step, "val_loss": val_loss, "val_acc": val_acc, "time": time.time(),
            }) + "\n")
            log_f.flush()
            tb.add_scalar("val/loss", val_loss, step)
            tb.add_scalar("val/acc", val_acc, step)

        if step > start_step and step % tcfg.sample_interval == 0:
            text = sample_text(
                policy, tok, device,
                prompt_ids=chat_prompt_ids(tok, [{"role": "user", "content": "What is the capital of France?"}]),
                max_new_tokens=100,
            )
            print(f"  [sample] {text!r}")
            tb.add_text("sample", text, step)

        if step > start_step and step % tcfg.save_interval == 0:
            save_checkpoint(ckpt_dir, step, underlying_policy, optimizer, milestone=False)
            prune_checkpoints(ckpt_dir, tcfg.keep_last_k)

    save_checkpoint(ckpt_dir, tcfg.max_steps - 1, underlying_policy, optimizer, milestone=True)
    log_f.close()
    tb.close()


if __name__ == "__main__":
    main()
