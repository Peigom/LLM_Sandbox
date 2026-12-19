#!/usr/bin/env bash
# One pass over a prepared bilingual corpus. Override DATA and OUT for a larger run.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
data=${DATA:-data/local/fi-en-pilot}
out=${OUT:-checkpoints/llama-fi-en-pilot}
for file in tokenizer.json manifest.json train.bin valid.bin; do
    if [[ ! -r "$data/$file" ]]; then
        echo "Missing $data/$file. See docs/bilingual.md for preparation." >&2
        exit 1
    fi
done
export PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}
exec .venv/bin/python -u -m llm.training.train_epoch \
    --architecture llama --size 500m --gradient-checkpointing --mmap \
    --tokenizer "$data/tokenizer.json" --data "$data" --out "$out" \
    --batch 8 --micro-batch 2 --epochs 1 --lr 0.0001 --save-every 100 "$@"
