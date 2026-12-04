#!/usr/bin/env python3
"""Recompute nested-ROI shell IoUs from saved counts without running a model."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('shell_metrics', ROOT/'projects/occ_plugin/utils/metric_util.py')
metrics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metrics)
METHODS = [('current_only_full','单帧Baseline'), ('knn_full','普通KNN'),
           ('ra_adta_full_6ep','RA-ADTA'), ('unaligned_memory_full_6ep','无对齐'),
           ('box_z3_c_full_readwrite','先验框搜索（C＋Z3）'),
           ('centerformer_full_6ep','CenterFormer'), ('rodnet_tdc_hybrid_full','RODNet TDC Hybrid')]


def scalar_metrics(counts, prefix, kind):
    diagonal = np.diag(counts)
    union = counts.sum(0)+counts.sum(1)-diagonal
    iou = np.divide(diagonal, union, out=np.full(len(counts),np.nan), where=union!=0)
    if kind == 'SC':
        return {prefix+'_non-empty':float(iou[1])}
    return {prefix+'_free':float(iou[0]), prefix+'_Background':float(iou[1]),
            prefix+'_Foreground':float(iou[2]), prefix+'_mean':float(iou[1:].mean())}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    series=ROOT/'outputs/geometry_v2/projection_fixed_20261112'
    parser.add_argument('--input-dir',type=Path,default=series/'full_distance_bands_legacy_y')
    parser.add_argument('--output-dir',type=Path,default=series/'full_distance_shells')
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args()
    if args.input_dir.resolve()==args.output_dir.resolve():
        parser.error('Use a separate output directory to preserve the original protocol')
    values=[];provenance=[];reference_gt_counts=None
    for method,_ in METHODS:
        source=args.input_dir/f'{method}_confusions.npz'
        source_json=args.input_dir/f'{method}.json'
        with np.load(source) as arrays:
            cumulative={key:arrays[key].copy() for kind in ('SC','SSC')
                        for key in (kind+'_metric',kind+'_metric_1',kind+'_metric_2')}
            profiles=arrays['SSC_y_profile_metric'].copy() if 'SSC_y_profile_metric' in arrays else None
        shells=metrics.nested_roi_shell_histograms(cumulative)
        gt_counts={key:matrix.sum(1) for key,matrix in cumulative.items()}
        if reference_gt_counts is None:
            reference_gt_counts=gt_counts
        else:
            for key,counts in gt_counts.items():
                np.testing.assert_array_equal(counts,reference_gt_counts[key],err_msg='Validation GT differs across methods')
        original=json.loads(source_json.read_text())
        result={key:value for key,value in original.items()
                if key.startswith(('SC_','SC1_','SC2_','SSC_','SSC1_','SSC2_'))
                and not key.startswith(tuple(f'{kind}_{b}_' for kind in ('SC','SSC') for b in ('near','mid','far')))}
        # Verify original metric values belong to these saved cumulative counts.
        for kind in ('SC','SSC'):
            for suffix,label in [('',kind),('_1',kind+'1'),('_2',kind+'2')]:
                for key,value in scalar_metrics(cumulative[kind+'_metric'+suffix],label,kind).items():
                    prior=original[key]
                    assert np.isclose(value,np.nan if prior is None else prior,rtol=0,atol=1e-12,equal_nan=True),key
            np.testing.assert_array_equal(sum(shells[f'{kind}_{b}_metric'] for b in ('near','mid','far')),
                                          cumulative[f'{kind}_metric'])
            for b in ('near','mid','far'):
                result.update(scalar_metrics(shells[f'{kind}_{b}_metric'],kind+'_'+b,kind))
            for key,value in scalar_metrics(shells[f'{kind}_near_metric'],kind+'2',kind).items():
                assert np.isclose(value,original[key],rtol=0,atol=1e-12,equal_nan=True)
        values.append(result)
        provenance.append(dict(method=method,source=str(source.resolve()),sha256=sha256(source),
                               source_json=str(source_json.resolve()),source_json_sha256=sha256(source_json)))
        print(method, 'shell SSC mIoU:',*[f'{result[f"SSC_{b}_mean"]*100:.4f}%' for b in ('near','mid','far')])
        if not args.dry_run:
            args.output_dir.mkdir(parents=True,exist_ok=True)
            safe={k:(float(v) if np.isfinite(v) else None) for k,v in result.items()}
            (args.output_dir/f'{method}.json').write_text(json.dumps(safe,indent=2,allow_nan=False)+'\n')
            save=dict(cumulative,**shells,band_protocol=np.asarray(metrics.X_IOU_PROTOCOL))
            if profiles is not None:
                save['SSC_y_profile_metric']=profiles
            np.savez_compressed(args.output_dir/f'{method}_confusions.npz',**save)
    if args.dry_run:
        print('Validated all seven inputs; no files written.')
        return
    protocol=dict(name=metrics.X_IOU_PROTOCOL,inference_required=False,
        near='R12.8',mid='R25.6 minus R12.8',far='R51.2 minus R25.6',
        rectangle='RL: X=[0,L), Y=[-L/2,L/2), Z=[-2.6,3)',
        includes_lateral_wings=True,partitions_full_roi=True,sources=provenance)
    (args.output_dir/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    header=['区域','指标']+[name for _,name in METHODS]
    lines=['# 全数据集：原嵌套矩形框差集评价','',
           '单位：%；每行最高值加粗。使用各方案原全范围SSC_mean最佳权重，无需再次推理。',
           '小框R12.8：X=[0,12.8)、Y=±6.4m；中框R25.6：X=[0,25.6)、Y=±12.8m；大框R51.2：X=[0,51.2)、Y=±25.6m；Z不变。',
           '近层=小框；中层=中框减小框；外层=大框减中框。中/外层包含左右侧翼，不能称为纯X距离分段。',
           '通过累计混淆矩阵相减后重算IoU，未对IoU做减法。已检查非负、近层与旧12.8m一致，以及三层计数之和等于全范围计数。','',
           '| '+' | '.join(header)+' |','|---|---|'+'---:|'*len(METHODS)]
    rows=[]
    for region,band in [('近层：R12.8','near'),('中层：R25.6−R12.8','mid'),
                        ('外层：R51.2−R25.6','far'),('全范围：R51.2',None)]:
        for label,kind,suffix in [('SC IoU','SC','non-empty'),('SSC mIoU','SSC','mean'),
                                   ('Background','SSC','Background'),('Foreground','SSC','Foreground')]:
            key=f'{kind}_{band}_{suffix}' if band else f'{kind}_{suffix}'
            scores=[d[key]*100 for d in values]
            rows.append([region,label]+[f'{v:.2f}' for v in scores])
            lines.append('| '+region+' | '+label+' | '+' | '.join(
                f'**{v:.2f}**' if v==max(scores) else f'{v:.2f}' for v in scores)+' |')
    lines+=['','## 复现','', '```bash', 'source use_radarocc5060.sh',
            'python tools/temporal/recompute_distance_shells.py','```']
    (args.output_dir/'comparison_by_distance.md').write_text('\n'.join(lines)+'\n')
    with (args.output_dir/'comparison_by_distance.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(header);writer.writerows(rows)
    print('Saved:',args.output_dir/'comparison_by_distance.md')


if __name__=='__main__':
    main()
