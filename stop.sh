#!/usr/bin/env bash
# Gracefully stop the toyllm training run. Safe to run anytime — checkpoints
# are written atomically, so at worst you lose progress back to the last
# save_interval boundary (every 25 steps).
set -uo pipefail

PIDS=$(pgrep -f "scripts/train(_sft|_dpo)?\.py" || true)

if [ -z "$PIDS" ]; then
    echo "No training process running."
    exit 0
fi

echo "Stopping training (pid $PIDS)..."
kill -TERM $PIDS

for i in $(seq 1 15); do
    if ! pgrep -f "scripts/train(_sft|_dpo)?\.py" > /dev/null; then
        echo "Stopped cleanly."
        exit 0
    fi
    sleep 1
done

echo "Still running after 15s, forcing..."
kill -KILL $PIDS 2>/dev/null || true
echo "Stopped."
