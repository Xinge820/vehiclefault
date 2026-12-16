#!/usr/bin/env bash
set -euo pipefail
mode="$1"
shift
usage() {
    echo "用法: bash ${mode}.sh {all|scania|ncmapss|chassis|aps|battery} [--check]$([[ $mode == test ]] && echo ' [--run 训练编号]' || true)"
}
case "${1:-}" in --help|-h) usage; exit 0;; all|scania|ncmapss|chassis|aps|battery) selected="$1"; shift;; *) usage >&2; exit 2;; esac
run_id=""
export CHECK_ONLY=0
while (($#)); do
    case "$1" in
        --check) CHECK_ONLY=1; shift;;
        --run)
            if [[ $mode != test || -n $run_id || ! ${2:-} =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then usage >&2; exit 2; fi
            run_id="$2"; shift 2;;
        *) usage >&2; exit 2;;
    esac
done
scripts=$(cd "$(dirname "$0")/.." && pwd -P)
export PROJECT_ROOT=$(realpath "$scripts/../src")
export ARCHIVE_ROOT="$PROJECT_ROOT/evaluation"
results=$(realpath -m "${RESULTS_ROOT:-$scripts/../results}")
export PYTHON="${PYTHON:-python}"
if ! "$PYTHON" -c 'import torch, sklearn' >/dev/null 2>&1; then
    echo "当前解释器缺少项目依赖，请先 conda activate vehicle-baselines，或指定 PYTHON 的绝对路径。" >&2
    exit 1
fi
PYTHON=$("$PYTHON" -c 'import sys; print(sys.executable)')
export DEVICE="${DEVICE:-cuda}" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${COMPARISON_BLAS_THREADS:-2}"
if [[ $DEVICE == cpu ]]; then export CUDA_VISIBLE_DEVICES=''; fi
if [[ $selected == all ]]; then groups=(scania ncmapss chassis aps battery); else groups=("$selected"); fi
if ((CHECK_ONLY)); then
    RUN_DIR=$(mktemp -d)
    trap 'rm -rf -- "$RUN_DIR"' EXIT
else
    mkdir -p "$results"
    RUN_DIR=$(mktemp -d "$results/${mode}-$(date +%Y%m%d-%H%M%S)-XXXXXX")
    echo "本次运行目录 $RUN_DIR"
fi
export RUN_DIR COMPARISON_DISPATCHED=1
if [[ $mode == test && -n $run_id ]]; then
    train_dir="$results/$run_id"
    for group in "${groups[@]}"; do
        if [[ ! -f "$train_dir/$group/train.complete" ]]; then
            echo "该次训练没有完成 $group：$train_dir" >&2; exit 1
        fi
    done
    export WEIGHTS_DIR="$train_dir/weights"
elif [[ $mode == train ]]; then
    if ((!CHECK_ONLY)); then
        weights_base=$(realpath -m "${CHECKPOINTS_ROOT:-$scripts/../checkpoints}/runs")
        mkdir -p "$weights_base"
        mkdir "$weights_base/$(basename "$RUN_DIR")"
        ln -sr "$weights_base/$(basename "$RUN_DIR")" "$RUN_DIR/weights"
    fi
    export WEIGHTS_DIR="$RUN_DIR/weights"
else
    export WEIGHTS_DIR="$ARCHIVE_ROOT"
fi
for group in "${groups[@]}"; do
    echo "[$mode/$group]"
    mkdir -p "$RUN_DIR/$group"
    if ((CHECK_ONLY)); then
        bash "$scripts/$mode/$group.sh"
    elif [[ $mode == test ]]; then
        log="$RUN_DIR/$group/console.log"
        if (cd "$RUN_DIR/$group" && bash "$scripts/$mode/$group.sh") 2>&1 | tee "$log" | sed -un '/^\[[1-4]\/4\] /p'; then
            :
        else
            rc=$?
            reason=$(grep -Em1 '^[[:alnum:]_.]+(Error|Exception):' "$log" || true)
            echo "$group 测试失败（退出码 $rc） ${reason}" >&2
            echo "详细日志 $log" >&2
            exit "$rc"
        fi
    else
        (cd "$RUN_DIR/$group" && bash "$scripts/$mode/$group.sh") 2>&1 | tee "$RUN_DIR/$group/console.log"
        if [[ $mode == train ]]; then touch "$RUN_DIR/$group/train.complete"; fi
    fi
done
if [[ $mode == test && $CHECK_ONLY == 0 ]]; then
    "$PYTHON" "$scripts/lib/summary.py" "$RUN_DIR" "${groups[@]}"
fi
if ((!CHECK_ONLY)) && [[ $mode == train ]]; then
    echo "结果 $RUN_DIR"
    if [[ $mode == train ]]; then echo "测试命令：bash scripts/test.sh $selected --run $(basename "$RUN_DIR")"; fi
fi
