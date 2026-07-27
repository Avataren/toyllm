# toyllm

Pretraining a ~0.5B-param decoder-only transformer from scratch on a single
AMD Radeon RX 7900 XTX (24GB), using FineWeb-Edu. Target: ~10B tokens
(roughly this model's Chinchilla-optimal token count), run in manual
start/stop sessions rather than 24/7, since it's a personal machine.

## Setup

```
~/.local/bin/python3.12 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
pip install datasets tokenizers numpy tqdm tensorboard
```

Verified: torch 2.9.1+rocm6.4 on gfx1100 (RX 7900 XTX), bf16 matmul ~44 TFLOPS,
SDPA flash/memory-efficient backends work with
`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` (train.py/sample.py set this
automatically). Note: `expandable_segments` (a common CUDA OOM-fragmentation
mitigation) is not supported on this ROCm build, so it isn't used.

## Pipeline

1. `python scripts/prepare_tokenizer.py` — trains a 32k-vocab byte-level BPE
   tokenizer on a sample of FineWeb-Edu, saves to `data/tokenizer/`.
2. `python scripts/prepare_data.py --train-tokens N --val-tokens M` —
   streams FineWeb-Edu, tokenizes, packs into `data/train.bin` / `data/val.bin`
   (uint16 memmap). Resumable: re-running with a larger `--train-tokens`
   continues from where it left off (tracked in `data/prepare_state.json`).
3. `python scripts/estimate_params.py [--n-layers N --hidden-size H ...]` —
   sanity-check a model config's param count before committing to a run.
4. `python scripts/train.py [--resume] [overrides...]` — main training loop.
5. `python scripts/sample.py --checkpoint checkpoints/latest.pt --prompt "..."`
   — generate text from a checkpoint.

## Model

Llama-style decoder: RMSNorm, RoPE, grouped-query attention, SwiGLU MLP,
tied embeddings. Default config (`toyllm/config.py`): hidden=1536, layers=18,
12 query heads / 4 KV heads, vocab=32768 → ~503M params.

(An earlier ~1.01B config — hidden=2048, layers=20, 16/8 heads — was tried
first; abandoned in favor of ~0.5B because, given intermittent single-GPU
training, a smaller model reaches a much better tokens-per-param ratio in
the same wall-clock time. At ~2x the 1B model's tok/s, 0.5B params trained
on ~10B tokens lands close to compute-optimal; 1B params would stay badly
undertrained under the same time budget.)

## Training

- Mixed precision: fp32 master params/optimizer state, bf16 autocast compute.
- Per-block gradient checkpointing (needed to fit activations in 24GB even
  at 0.5B params — disabling it OOMs at batch sizes worth using).
- AdamW, cosine LR schedule w/ linear warmup, grad clipping, grad accumulation.
- Checkpoints saved to `checkpoints/` (`latest.pt` always the most recent;
  `ckpt_<step>.pt` keeps the last K; `milestone_<step>.pt` kept forever).
  Resume with `--resume`. Checkpoint writes are atomic (`latest.pt` written
  via tmp-file + rename), so it's always safe to kill the process at any
  point — worst case you lose progress back to the last `save_interval`.
- Metrics logged as JSONL to `checkpoints/train_log.jsonl` *and* live to
  TensorBoard (`checkpoints/tb/`) — loss, lr, tokens/sec, peak VRAM, val
  loss, `train/progress_pct`, and periodic text samples.

Measured on this machine: ~503M model, micro_batch=8, grad_accum=30,
seq_len=2048, grad checkpointing on → ~16.7GB peak VRAM, ~9,600 tok/s
sustained (~7GB of headroom below the 24GB card limit). At seq_len=4096
(current config), micro_batch=4, grad_accum=30 → ~18.7GB / ~7,880 tok/s
without `--compile`.

`--compile` (`torch.compile`, on by default in `resume.sh`) gives ~18%
higher throughput and ~25% lower peak memory (~14-16GB instead of ~18.7GB)
by fusing kernels — but it recompiles Triton kernels from scratch on every
process start, costing a few minutes before the first step logs. Worth it
for any session longer than a few minutes (the normal case here); skip it
(`python scripts/train.py --resume ...` without `--compile`) for quick
one-off tests where that startup cost would dominate.

## Watching progress

```
tensorboard --logdir checkpoints/tb --port 6006 --bind_all
```

then open http://localhost:6006. Scalars: `train/loss`, `train/lr`,
`train/tokens_per_sec`, `train/peak_mem_gb`, `train/progress_pct`,
`val/loss`; plus periodic generated-text samples under the Text tab.

## Running in manual sessions

Pick `max_steps` for the *total* intended training budget up front (so the
cosine LR schedule decays smoothly across the whole run). Then just:

```
./resume.sh   # start or resume training in the background, logs to logs/train.log
./stop.sh     # gracefully stop (SIGTERM, falls back to SIGKILL after 15s)
```

`resume.sh` refuses to double-launch if training is already running.
`stop.sh` is safe to run anytime — checkpoints are written atomically, so
worst case you lose progress back to the last `save_interval` boundary
(every 25 steps here). Both scripts hardcode the current run's settings
(`micro-batch-size 4, grad-accum-steps 30, seq-len 4096, max-steps 20285,
warmup-steps 300`) — edit `resume.sh` directly if you change the config.

If you eventually decide to extend past the original `max_steps`, training
continues fine — LR just stays flat at `min_lr` for the extra steps.
