#!/usr/bin/env bash
# Chat fine-tune (SFT) of the mid-trained model on smol-smoltalk, in the
# background. Stop anytime with ./stop.sh; re-run this script to resume from
# checkpoints_sft_smol/latest.pt.
#
# Same compute and LR as SFT v2 (64 examples/step, LR 1e-5 -> 1e-6), but one
# epoch over ~400k unique conversations (prepared by
#   python scripts/prepare_sft_data.py --dataset smol-smoltalk --max-examples 400000
# ) instead of 4 epochs over 100k.
#
# GPU memory is capped at 12GB (micro-batch 1 x 64 accumulation, the same
# effective batch) so a game or other GPU app fits alongside. For full speed
# when the GPU is free: MICRO=4 MEM=24 ./sft_smol.sh (after ./stop.sh).
set -euo pipefail
cd "$(dirname "$0")"

MICRO=${MICRO:-1}
MEM=${MEM:-12}
DATA=data/sft_smol-smoltalk

if pgrep -f "scripts/train(_sft|_dpo)?\.py" > /dev/null; then
    echo "Training already running (pid $(pgrep -f 'scripts/train(_sft|_dpo)?\.py' | tr '\n' ' '))."
    exit 1
fi
if [ ! -s "$DATA/train_x.npy" ]; then
    echo "$DATA/train_x.npy missing — prepare it first (see the comment at the top of this script)."
    exit 1
fi

source .venv/bin/activate

# one epoch: train examples / 64 per step
STEPS=$(python -c "import numpy as np, sys; print(np.load(sys.argv[1], mmap_mode='r').shape[0] // 64)" "$DATA/train_x.npy")

LOG=logs/train_sft_smol.log
nohup python -u scripts/train_sft.py --resume --compile \
  --init-from-checkpoint checkpoints_midtrain/milestone_2034.pt \
  --data-dir "$DATA" --checkpoint-dir checkpoints_sft_smol \
  --micro-batch-size "$MICRO" --grad-accum-steps $(( 64 / MICRO )) --max-memory-gb "$MEM" \
  --max-steps "$STEPS" --warmup-steps 300 --lr 1e-5 --min-lr 1e-6 \
  --eval-interval 200 --save-interval 200 --sample-interval 300 --keep-last-k 3 \
  >> "$LOG" 2>&1 &
disown

echo "SFT started, pid $!, $STEPS steps (micro-batch $MICRO, GPU memory cap ${MEM}GB). Logging to $LOG"
echo "torch.compile takes a few minutes before the first step logs."
