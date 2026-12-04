#!/usr/bin/env python3
"""Find grid-aligned Y bounds covering all evaluated occupied voxels."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BANDS = [('near', 0, 32, 6.4), ('mid', 32, 64, 12.8), ('far', 64, 128, 25.6)]
METHODS = [('current_only_full', '单帧'), ('knn_full', '普通KNN'),
           ('ra_adta_full_6ep', 'RA-ADTA'), ('unaligned_memory_full_6ep', '无对齐'),
           ('centerformer_full_6ep', 'CenterFormer'), ('rodnet_tdc_hybrid_full', 'RODNet TDC Hybrid'),
           ('box_z3_c_full_readwrite', '高power框＋C门限＋Z3')]


def extent(counts):
    """Use outer voxel faces, not just point centers, on the 0.4m grid."""
    selected = np.flatnonzero(counts)
    if not len(selected):
        return dict(count=0, center_y_min=None, center_y_max=None, voxel_y_min=None,
                    voxel_y_max=None, symmetric_half_width=0., symmetric_width=0.)
    lo, hi = int(selected[0]), int(selected[-1])
    # Integer indices avoid floating-point rounding in the symmetric width.
    half = max(64-lo, hi+1-64)*.4
    return dict(count=int(counts.sum()), center_y_min=round((lo-64+.5)*.4, 4),
                center_y_max=round((hi-64+.5)*.4, 4), voxel_y_min=round((lo-64)*.4, 4),
                voxel_y_max=round((hi+1-64)*.4, 4), symmetric_half_width=round(half, 4),
                symmetric_width=round(2*half, 4))


def load_gt(path):
    raw = np.load(path).astype(np.int64)
    xyz = raw[:, :3]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or (xyz < 0).any() or (xyz >= [128,128,14]).any():
        raise ValueError(f'GT grid coordinates outside [128,128,14]: {path}')
    # Match LoadOccupancy: raw 0 becomes ignored 255; 1=background, >=2=foreground.
    labels = np.where(raw[:, -1] == 1, 1, np.where((raw[:, -1] >= 2) & (raw[:, -1] != 255), 2, 255))
    ids = np.ravel_multi_index(xyz.T, (128,128,14))
    unique, inverse = np.unique(ids, return_inverse=True)
    if len(unique) != len(ids):
        # Match nb_process_label majority voting, including lowest-class tie break.
        categories = np.where(labels == 1, 0, np.where(labels == 2, 1, 2))
        votes = np.bincount(3*inverse+categories, minlength=3*len(unique)).reshape(-1,3)
        labels = np.array([1,2,255])[votes.argmax(1)]
        xyz = np.stack(np.unravel_index(unique, (128,128,14)), axis=1)
    return xyz[labels != 255], labels[labels != 255]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotation', type=Path, default=ROOT/'data/annotations/kradar_dict_val_official_temporal_doppler8.pkl')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'outputs/geometry_v2/projection_fixed_20261112/minimum_y_extent')
    args = parser.parse_args()
    content = pickle.load(args.annotation.open('rb'))
    infos = content['infos'] if isinstance(content, dict) else content
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    gt_counts = np.zeros((3,128,3), dtype=np.int64)
    witnesses = [[None,None] for _ in BANDS]
    extremes = [[128,-1] for _ in BANDS]
    frame_rows = []
    for info in infos:
        xyz, labels = load_gt(info['occ_path'])
        for i, (band, lo, hi, old_half) in enumerate(BANDS):
            selected = (xyz[:,0] >= lo) & (xyz[:,0] < hi)
            points, classes = xyz[selected], labels[selected]
            for label in (1,2):
                gt_counts[i,:,label] += np.bincount(points[classes == label,1], minlength=128)
            counts = np.bincount(points[:,1], minlength=128)
            row = extent(counts)
            frame_rows.append(dict(token=info['token'], band=band, **row))
            if len(points):
                for side, j in enumerate((int(points[:,1].min()),int(points[:,1].max()))):
                    if (side == 0 and j < extremes[i][0]) or (side == 1 and j > extremes[i][1]):
                        extremes[i][side] = j
                        point = points[np.flatnonzero(points[:,1] == j)[0]]
                        witnesses[i][side] = dict(token=info['token'], gt=info['occ_path'], voxel_xyz=point.tolist())
    ground_truth = []
    for i, (band, lo, hi, old_half) in enumerate(BANDS):
        counts = gt_counts[i,:,1:].sum(1)
        y = (np.arange(128)-64+.5)*.4
        outside = int(counts[(y < -old_half) | (y >= old_half)].sum())
        ground_truth.append(dict(band=band, x_m=[lo*.4,hi*.4], old_half_width=old_half,
            occupied=extent(counts), background=extent(gt_counts[i,:,1]),
            foreground=extent(gt_counts[i,:,2]), outside_old_y=outside,
            old_y_coverage=1-outside/int(counts.sum()), witnesses=witnesses[i]))
    report = dict(annotation=str(args.annotation), frames=len(infos),
        grid=dict(shape=[128,128,14], voxel_size=.4, pc_range=[0,-25.6,-2.6,51.2,25.6,3]),
        definition='Valid GT!=255; occupied=1 or 2. Symmetric Y about zero, outer voxel faces.',
        ground_truth=ground_truth, methods=[])
    for method, name in METHODS:
        path = out/f'{method}_confusions.npz'
        if not path.is_file():
            report['methods'].append(dict(method=method,name=name,status='pending'))
            continue
        with np.load(path) as arrays:
            if 'SSC_y_profile_metric' not in arrays:
                report['methods'].append(dict(method=method,name=name,status='missing_y_profile'))
                continue
            profile = arrays['SSC_y_profile_metric']
            assert profile.shape == (3,128,3,3)
            np.testing.assert_array_equal(profile.sum(3)[:,:,1:],gt_counts[:,:,1:])
            np.testing.assert_array_equal(profile.sum((0,1)),arrays['SSC_metric'])
            bands=[]
            for i, (band, _, _, _) in enumerate(BANDS):
                per_y = profile[i]
                predicted = per_y[:,:,1:].sum((1,2))
                union = per_y.sum((1,2))-per_y[:,0,0]
                bands.append(dict(band=band,prediction=extent(predicted),gt_union_prediction=extent(union)))
            report['methods'].append(dict(method=method,name=name,status='complete',bands=bands))
    common=[]
    for i,(band,_,_,_) in enumerate(BANDS):
        completed=[m for m in report['methods'] if m['status']=='complete']
        known=max([ground_truth[i]['occupied']['symmetric_half_width']]+
                  [m['bands'][i]['gt_union_prediction']['symmetric_half_width'] for m in completed])
        common.append(dict(band=band,half_width=known,width=2*known,complete=len(completed)==len(METHODS)))
    report['common_gt_and_all_predictions']=common
    (out/'y_extent_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    with (out/'gt_per_frame_y_extent.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(frame_rows[0]));writer.writeheader();writer.writerows(frame_rows)
    lines=['# 完整验证集：覆盖全部占用体素的最小Y范围','',
           f'验证集{len(infos)}帧，按X分段，不限制Y。GT=背景和前景；预测仅统计有效GT网格（GT≠255）。',
           '半宽以Y=0为中心，按0.4m体素外边界取值；总宽=半宽×2。点中心范围另存JSON。','',
           '| X范围 | GT最小Y范围 | 总宽 | 旧Y范围 | 旧范围覆盖GT比例 |',
           '|---|---:|---:|---:|---:|']
    for row in ground_truth:
        lo,hi=row['x_m'];half=row['occupied']['symmetric_half_width']
        lines.append(f'| {lo:g}～{hi:g}m | ±{half:g}m | {2*half:g}m | ±{row["old_half_width"]:g}m | {row["old_y_coverage"]:.2%} |')
    lines+=['','## 各模型：GT与预测占用体素并集','','| 方案 | 近场最小半宽 | 中场最小半宽 | 远场最小半宽 |','|---|---:|---:|---:|']
    for row in report['methods']:
        values=[f'±{b["gt_union_prediction"]["symmetric_half_width"]:g}m' for b in row.get('bands',[])]
        lines.append('| '+row['name']+' | '+' | '.join(values if values else ['待统计']*3)+' |')
    if all(v['complete'] for v in common):
        lines.append('| **全部方案统一** | '+' | '.join(f'**±{v["half_width"]:g}m**' for v in common)+' |')
    else:
        lines+=['','预测统计未全部完成，不能把GT所需范围直接视为覆盖全部模型预测的最小范围。']
    lines+=['','该结果只保证覆盖本次完整验证集与这些checkpoint，不代表未来数据也能被相同最小范围覆盖。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    main()
