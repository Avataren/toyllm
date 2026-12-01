#!/usr/bin/env bash
# Start or resume mid-training (continued pretraining on the data/midtrain/
# mixture from scripts/prepare_midtrain_data.sh) in the background.
#
# Initializes from the frozen pretrain checkpoint (read-only, never written)
# on the first launch; every later launch resumes from
# checkpoints_midtrain/latest.pt. Stop anytime with ./stop.sh.
#
# Schedule: re-warm to 1e-4 (a third of pretraining's 3e-4 peak, to limit
# forgetting) over 100 steps, then cosine-decay to 1e-5 — the decay over
# high-quality data is where annealing's gains come from. 2035 steps x
# 491,520 tokens/step = 1B tokens (one pass over the default mixture),
# ~30h at the ~9.3k tok/s this machine does with --compile at seq_len 4096.
set -euo pipefail
cd "$(dirname "$0")"

if pgrep -f "scripts/train.py" > /dev/null; then
    echo "Training already running (pid $(pgrep -f 'scripts/train.py' | tr '\n' ' '))."
    exit 1
fi
if [ ! -s data/midtrain/train.bin ]; then
    echo "data/midtrain/train.bin missing — run ./scripts/prepare_midtrain_data.sh first."
    exit 1
fi

source .venv/bin/activate

LOG=logs/train_midtrain.log
# Save every 25 steps (~22 min, same as pretraining) so a ./stop.sh loses at
# most that much; keep-last-k 2 bounds it to ~18GB of checkpoints on disk
# (each ~6GB incl. optimizer state), instead of TrainConfig's keep_last_k=40.
nohup python -u scripts/train.py --resume --compile \
  --init-from-checkpoint checkpoints_frozen/pretrain_20284.pt \
  --data-dir data/midtrain --checkpoint-dir checkpoints_midtrain \
  --micro-batch-size 4 --grad-accum-steps 30 --seq-len 4096 \
  --max-steps 2035 --warmup-steps 100 --lr 1e-4 --min-lr 1e-5 \
  --eval-interval 100 --save-interval 25 --keep-last-k 2 --sample-interval 200 \
  >> "$LOG" 2>&1 &
disown

echo "Mid-training started, pid $!. Logging to $LOG"
echo "torch.compile takes a few minutes before the first step logs."
echo "Benchmark a checkpoint with: python scripts/eval_bench.py --checkpoint checkpoints_midtrain/latest.pt"
