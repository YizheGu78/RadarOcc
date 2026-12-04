#!/usr/bin/env bash
# Compatibility entry: evaluate existing best weights using nested rectangle shells.
set -euo pipefail
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_ROOT"
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" && "$#" -eq 1 ]]; then
    DRY_RUN=1
elif [[ "$#" -ne 0 ]]; then
    echo "Usage: bash tools/temporal/eval_full_distance_bands_legacy_y.sh [--dry-run]" >&2
    exit 2
fi
WORK=work_dirs/geometry_v2/projection_fixed_20261112
OUT=outputs/geometry_v2/projection_fixed_20261112/full_distance_shells

while read -r method config; do
    config_path="$WORK/$method/$config.py"
    [[ -f "$config_path" ]] || { echo "Missing configuration: $config_path" >&2; exit 1; }
    shopt -s nullglob
    checkpoints=("$WORK/$method"/best_SSC_mean_epoch_*.pth)
    [[ "${#checkpoints[@]}" -eq 1 ]] || { echo "Expected exactly one best checkpoint: $method" >&2; exit 1; }
    command=(python tools/test.py "$config_path" "${checkpoints[0]}"
        --eval occupancy --seed 42 --metrics-json "$OUT/$method.json")
    printf '\n%s: nested shells: R12.8, R25.6 minus R12.8, R51.2 minus R25.6\n' "$method"
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$OUT"
        "${command[@]}" 2>&1 | tee "$OUT/$method.log"
    fi
done <<'EXPERIMENTS'
current_only_full current_only
knn_full knn
ra_adta_full_6ep ra_adta
unaligned_memory_full_6ep unaligned_memory
centerformer_full_6ep centerformer
rodnet_tdc_hybrid_full rodnet_tdc
box_z3_c_full_readwrite box_z3
EXPERIMENTS

if [[ "$DRY_RUN" -eq 0 ]]; then
python - "$OUT" <<'PY'
import csv, json, sys
from pathlib import Path
import numpy as np
root = Path(sys.argv[1])
methods = [('current_only_full', '单帧Baseline'), ('knn_full', '普通KNN'),
           ('ra_adta_full_6ep', 'RA-ADTA'), ('unaligned_memory_full_6ep', '无对齐'),
           ('box_z3_c_full_readwrite', '先验框搜索（C＋Z3）'),
           ('centerformer_full_6ep', 'CenterFormer'), ('rodnet_tdc_hybrid_full', 'RODNet TDC Hybrid')]
values = []
for method, _ in methods:
    data = json.loads((root/f'{method}.json').read_text())
    with np.load(root/f'{method}_confusions.npz') as counts:
        assert counts['band_protocol'].item() == 'nested_roi_shells_v1'
        for kind in ('SC', 'SSC'):
            np.testing.assert_array_equal(counts[f'{kind}_near_metric'], counts[f'{kind}_metric_2'])
            np.testing.assert_array_equal(sum(counts[f'{kind}_{b}_metric'] for b in ('near','mid','far')), counts[f'{kind}_metric'])
    for suffix in ('free', 'Background', 'Foreground', 'mean'):
        assert data[f'SSC_near_{suffix}'] == data[f'SSC2_{suffix}']
    assert data['SC_near_non-empty'] == data['SC2_non-empty']
    values.append(data)
header = ['距离', '指标'] + [name for _, name in methods]
rows = []
lines = ['# 全数据集：原嵌套矩形框差集', '',
         '单位：%；R12.8/R25.6/R51.2的Y分别为±6.4/±12.8/±25.6m，Z沿用原范围。',
         '近层=小框，中层=中框减小框，外层=大框减中框。中/外层包含左右侧翼，并非纯X分段。', '',
         '| ' + ' | '.join(header) + ' |', '|---|---|' + '---:|'*len(methods)]
for label, band in [('近层：R12.8', 'near'), ('中层：R25.6−R12.8', 'mid'),
                    ('外层：R51.2−R25.6', 'far'), ('全范围：R51.2', None)]:
    for metric, kind, suffix in [('SC IoU', 'SC', 'non-empty'), ('SSC mIoU', 'SSC', 'mean'),
                                 ('Background', 'SSC', 'Background'), ('Foreground', 'SSC', 'Foreground')]:
        key = f'{kind}_{band}_{suffix}' if band else f'{kind}_{suffix}'
        scores = [data[key]*100 for data in values]
        rows.append([label, metric] + [f'{score:.2f}' for score in scores])
        lines.append('| ' + label + ' | ' + metric + ' | ' + ' | '.join(
            f'**{score:.2f}**' if score == max(scores) else f'{score:.2f}' for score in scores) + ' |')
(root/'comparison_by_distance.md').write_text('\n'.join(lines)+'\n')
with (root/'comparison_by_distance.csv').open('w', newline='', encoding='utf-8-sig') as stream:
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
print('Saved:', root/'comparison_by_distance.md')
PY
fi
