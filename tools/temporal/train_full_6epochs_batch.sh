#!/usr/bin/env bash
# Run after: source use_radarocc5060.sh
# Preview commands without starting training: bash tools/temporal/train_full_6epochs_batch.sh --dry-run
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" && "$#" -eq 1 ]]; then
    DRY_RUN=1
elif [[ "$#" -ne 0 ]]; then
    echo "Usage: bash tools/temporal/train_full_6epochs_batch.sh [--dry-run]" >&2
    exit 2
fi

TRAIN_ANN=data/annotations/kradar_dict_train_official_temporal_doppler8.pkl
VAL_ANN=data/annotations/kradar_dict_val_official_temporal_doppler8.pkl
OUTPUT_ROOT=work_dirs/geometry_v2/projection_fixed_20261112
for annotation in "$TRAIN_ANN" "$VAL_ANN"; do
    [[ -f "$annotation" ]] || { echo "Missing annotation: $annotation" >&2; exit 1; }
done

# Sequential, single-GPU, scratch training; stop the batch if any run fails.
# max_epochs=6 also makes the inherited cosine schedule span six epochs.
for method in ra_adta unaligned_memory centerformer; do
    config="temporal/experiments_v2/configs/${method}.py"
    output="${OUTPUT_ROOT}/${method}_full_6ep"
    command=(bash tools/dist_train.sh "$config" 1
        --seed 42 --work-dir "$output"
        --cfg-options
        "data.train.ann_file=$TRAIN_ANN"
        "data.val.ann_file=$VAL_ANN"
        "data.test.ann_file=$VAL_ANN"
        runner.max_epochs=6
        evaluation.interval=1
        load_from=None resume_from=None)

    printf '\n[%s] %s: full dataset, 6 epochs, seed 42\n' "$(date -Is)" "$method"
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$output"
        "${command[@]}" 2>&1 | tee "$output/batch_console_$(date +%Y%m%d_%H%M%S).log"
    fi
done
