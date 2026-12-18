#!/usr/bin/env bash
# Run as your regular user in a terminal on the GPU host.
set -euo pipefail
cd -- "$(dirname -- "$0")/../.."
source_best=checkpoints/fin-120m/best.pt
out=checkpoints/fin-120m-recovery
unit=fin-120m

usage() {
    echo "Usage: bash run_overnight.sh [--stable] [--llama|--hybrid|--recurrent] [--size 120m|300m|500m] [--iterations N] [--check]" >&2
    exit 2
}

architecture=transformer
size=
iterations=
preview=false
stable=false
while (( $# )); do
    case "$1" in
        --check) preview=true ;;
        --stable) stable=true ;;
        --llama|--hybrid|--recurrent)
            [[ $architecture == transformer ]] || usage
            architecture=${1#--} ;;
        --size) (( $# >= 2 )) || usage; size=$2; shift ;;
        --iterations) [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || usage; iterations=$2; shift ;;
        *) usage ;;
    esac
    shift
done
if [[ $architecture == hybrid || $architecture == recurrent ]]; then
    size=${size:-300m}
else
    size=${size:-120m}
fi
# Keep 32,768 tokens per full optimizer update across contexts.
case "$size" in
    120m) batch=32; micro_batch=8 ;;
    300m) batch=16; micro_batch=2 ;;
    500m) batch=8; micro_batch=1 ;;
    *) usage ;;
esac
if [[ $architecture == transformer ]]; then
    [[ $size == 120m ]] || usage
    micro_batch=16
else
    out=checkpoints/$architecture-$size
fi
if [[ $architecture == recurrent ]]; then
    iterations=${iterations:-2}
    out=$out-x$iterations
elif [[ -n $iterations ]]; then
    usage
fi
save_every=2500
if [[ $stable == true ]]; then
    if [[ $architecture == transformer ]]; then
        out=checkpoints/transformer-120m
        micro_batch=8
    fi
    out=$out-qknorm
    save_every=1000
fi
if (( EUID == 0 )); then
    echo "Run this script as your regular user. It calls sudo only for systemd-run." >&2
    exit 1
fi
tokenizer=llm/tokenization/finnish_bpe.json
data=data/local/fin-bpe8192
if [[ $architecture == llama && $size == 120m ]]; then
    tokenizer=llm/tokenization/finnish_bpe16384.json
    data=data/local/fin-bpe16384
fi
for file in .venv/bin/python llm/training/train_epoch.py "$tokenizer" "$data"/{manifest.json,train.bin,valid.bin}; do
    if [[ ! -r $file ]]; then
        echo "Missing or unreadable: $file" >&2
        exit 1
    fi
done

args=(--architecture "$architecture" --size "$size" --epochs 3 --batch "$batch"
      --tokenizer "$tokenizer" --data "$data"
      --micro-batch "$micro_batch" --lr 0.0001 --warmup 1000
      --save-every "$save_every" --out "$out" --stop-at 06:50)
if [[ $architecture == recurrent ]]; then
    args+=(--iterations "$iterations")
fi
if [[ $stable == true ]]; then
    args+=(--qk-norm --weight-decay 0.1 --pause-threshold 0.05)
fi
if [[ -f $out/result.json ]]; then
    echo "Training already finished. See $out/result.json"
    exit 0
elif [[ -f $out/config.json ]]; then
    args+=(--resume)
elif [[ -e $out ]]; then
    echo "Unexpected output directory $out without config.json. Check its contents." >&2
    exit 1
elif [[ $architecture == transformer && $stable == false ]]; then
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
        PYTORCH_ALLOC_CONF=expandable_segments:True
        "$PWD/.venv/bin/python" -u -m llm.training.train_epoch "${args[@]}")

if [[ $preview == true ]]; then
    printf '%q ' "${launch[@]}"
    printf '\n'
    exit 0
fi
"${launch[@]}"
echo "Follow startup and progress with: sudo journalctl -fu $unit"
echo "Stop and save with: sudo systemctl stop $unit"
