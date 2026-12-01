#!/usr/bin/env bash
# Build the mid-training ("annealing") mixture in data/midtrain/: knowledge-
# and reasoning-dense sources the base model never saw, plus fresh
# FineWeb-Edu as replay so it doesn't drift from its pretraining distribution.
#
# Why: the 10B-token base model's gaps are knowledge gaps (few-shot, it
# answers "Milan" for Italy's capital and "Pluto" for the largest planet, and
# can't do 7x8), which SFT/DPO can't fill in. A short continued-pretraining
# phase on high-quality data, with the LR re-warmed and then decayed again, is
# the standard way small models (SmolLM2, OLMo 2, MiniCPM) get their biggest
# late-stage gains.
#
# Each source is streamed and appended to the same train.bin/val.bin up to
# its token quota, with its own resume state file — so this is safe to kill
# and re-run, and training's random-offset sampling then draws from each
# source in proportion to its quota.
#
#   ./scripts/prepare_midtrain_data.sh            # 1B tokens (default)
#   TOTAL=2000000000 ./scripts/prepare_midtrain_data.sh
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate

TOTAL=${TOTAL:-1000000000}
OUT=${OUT:-data/midtrain}
VAL_PER_SOURCE=${VAL_PER_SOURCE:-2000000}

# name                         hf dataset                    config          share (%)
SOURCES=(
  "fineweb_edu                 HuggingFaceFW/fineweb-edu     sample-100BT    40"
  "wikipedia                   wikimedia/wikipedia           20231101.en     25"
  "cosmopedia                  HuggingFaceTB/smollm-corpus   cosmopedia-v2   20"
  "finemath                    HuggingFaceTB/finemath        finemath-4plus  15"
)

# tokens written so far for a source, per its resume state file (0 if none)
written() {
  python -c "import json,sys; print(json.load(open(sys.argv[1]))['train_tokens_written'])" \
    "$OUT/prepare_state_$1.json" 2>/dev/null || echo 0
}

for row in "${SOURCES[@]}"; do
  read -r name dataset config share <<< "$row"
  tokens=$(( TOTAL * share / 100 ))
  if [ "$(written "$name")" -ge "$tokens" ]; then
    echo "=== $name: already complete ($tokens tokens), skipping ==="
    continue
  fi
  echo "=== $name: $dataset/$config -> $tokens train tokens ($share%) ==="
  # Judge success by the state file, not the exit code: after prepare_data.py
  # stops a stream early, the datasets library's background threads can abort
  # the interpreter at teardown ("terminate called without an active
  # exception") even though every token was written and the state saved.
  python -u scripts/prepare_data.py \
    --dataset "$dataset" --dataset-config "$config" \
    --out-dir "$OUT" --state-file "prepare_state_${name}.json" \
    --train-tokens "$tokens" --val-tokens "$VAL_PER_SOURCE" || true
  if [ "$(written "$name")" -lt "$tokens" ]; then
    echo "error: $name stopped at $(written "$name")/$tokens tokens — re-run this script to resume it."
    exit 1
  fi
done

echo "done: $(du -h "$OUT/train.bin" | cut -f1) train.bin, $(du -h "$OUT/val.bin" | cut -f1) val.bin in $OUT/"
