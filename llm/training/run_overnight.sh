#!/usr/bin/env bash
# Run as your regular user in a terminal on the GPU host.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
source_best=checkpoints/fin-120m/best.pt
out=checkpoints/fin-120m-recovery
unit=fin-120m

architecture=transformer
micro_batch=16
preview=false
for option in "$@"; do
    case "$option" in
        --check) preview=true ;;
        --llama)
            architecture=llama
            out=checkpoints/llama-120m
            micro_batch=8
            ;;
        *) echo "Usage: bash run_overnight.sh [--llama] [--check]" >&2; exit 2 ;;
    esac
done
if (( EUID == 0 )); then
    echo "Run this script as your regular user. It calls sudo only for systemd-run." >&2
    exit 1
fi
for file in .venv/bin/python llm/training/train_epoch.py llm/tokenization/finnish_bpe.json data/local/fin-bpe8192/{manifest.json,train.bin,valid.bin}; do
    if [[ ! -r $file ]]; then
        echo "Missing or unreadable: $file" >&2
        exit 1
    fi
done

args=(--architecture "$architecture" --size 120m --epochs 3 --batch 32
      --micro-batch "$micro_batch" --lr 0.0001 --warmup 1000
      --save-every 2500 --out "$out" --stop-at 06:50)
if [[ -f $out/result.json ]]; then
    echo "Training already finished. See $out/result.json"
    exit 0
elif [[ -f $out/config.json ]]; then
    args+=(--resume)
elif [[ -e $out ]]; then
    echo "Unexpected output directory $out without config.json. Check its contents." >&2
    exit 1
elif [[ $architecture == transformer ]]; then
    if [[ ! -r $source_best || ! -r ${source_best%/*}/config.json ]]; then
        echo "Missing $source_best or its config.json" >&2
        exit 1
    fi
    args+=(--from-best "$source_best")
fi

# Only the system utilities acquire privileges. Drop them before executing
# anything from the project, including the Python interpreter.
launch=(sudo /usr/bin/systemd-run --unit="$unit" --collect --service-type=exec
        --working-directory="$PWD" --property=TimeoutStopSec=180s
        /usr/bin/systemd-inhibit --what=sleep:idle --mode=block --why="Finnish LM training"
        /usr/bin/setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups
        --reset-env --no-new-privs /usr/bin/env TZ=Europe/Helsinki
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        "$PWD/.venv/bin/python" -u -m llm.training.train_epoch "${args[@]}")

if [[ $preview == true ]]; then
    printf '%q ' "${launch[@]}"
    printf '\n'
    exit 0
fi
"${launch[@]}"
echo "Follow startup and progress with: sudo journalctl -fu $unit"
echo "Stop and save with: sudo systemctl stop $unit"
