#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root="$PWD"
py="${VEHICLE_PYTHON:-$HOME/miniconda3/envs/vehicle-baselines/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONDONTWRITEBYTECODE=1

models() {
    "$py" fair.py
    for seed in 42 1 2 24; do "$py" sequence.py --seed "$seed"; done
    "$py" legacy303.py
    "$py" upstream_history.py
}
table8() {
    "$py" table_runs.py
    "$py" table_evidence.py
}
snapshots() (
    cd "$root/classical/snapshot"
    cache="${SCANIA_SNAPSHOT_CACHE:-${TMPDIR:-/tmp}/vehicle-scania-seed-snapshots}"
    "$py" 快照.py "$cache"
    "$py" 复测.py "$cache" CPH SSVM GBSA RSF DeepHit SurvTRACE
    "$py" 整理.py
)
old_snapshots() (
    cd "$root/classical/legacy"
    "$py" 复测.py
)
tf_candidate() (
    cd "$root/dynamic_tf"
    "$py" inspect_checkpoint.py
    temporary=$(mktemp -d)
    trap 'rm -rf -- "$temporary"' EXIT
    "$py" candidate.py prepare "$temporary/data.npz"
    docker run --rm --network none --memory 2g --cpus 2 \
        --user "$(id -u):$(id -g)" \
        -v "$PWD:/study:ro" -v "$temporary:/data" \
        tensorflow/tensorflow@sha256:181ff142e73ed8efe350f49288c7b0f5681fde66534a76d8de4fc75d4e30d571 \
        python /study/candidate.py infer /data/data.npz --report /data/report.json
    cp "$temporary/report.json" candidate_forward.json
)
case "${1:-all}" in
    all) models; table8; snapshots; old_snapshots ;;
    table8) table8 ;;
    models) models ;;
    snapshot205) snapshots ;;
    snapshot213) old_snapshots ;;
    tf) tf_candidate ;;
    merge) ;;
    --help|-h) echo "bash 复测.sh [all|table8|models|snapshot205|snapshot213|tf|merge]"; exit 0 ;;
    *) echo "未知参数 $1" >&2; exit 2 ;;
esac
"$py" 整理.py
