#!/usr/bin/env bash
# Resume (or start) the toyllm pretraining run in the background.
set -euo pipefail
cd "$(dirname "$0")"

if pgrep -f "scripts/train.py" > /dev/null; then
    echo "Training already running (pid $(pgrep -f 'scripts/train.py' | tr '\n' ' '))."
    exit 1
fi

source .venv/bin/activate

LOG=logs/train.log
nohup python -u scripts/train.py --resume --compile \
  --micro-batch-size 4 --grad-accum-steps 30 --seq-len 4096 \
  --max-steps 20285 --warmup-steps 300 \
  --eval-interval 100 --save-interval 25 --sample-interval 200 \
  >> "$LOG" 2>&1 &
disown

echo "Training resumed, pid $!. Logging to $LOG"
echo "Note: torch.compile recompiles kernels on startup, expect a few minutes"
echo "before the first step logs (this is normal, not a hang)."
echo "Tail progress with: tail -f $LOG"
