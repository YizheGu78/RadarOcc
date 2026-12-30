#!/usr/bin/env python3
"""Materialize and run the controlled P0 Doppler ablations, one GPU job at a time."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from temporal.experiments_v2.registry import WORK, RUN_OUT, TRAIN, VAL, RANKER

BASES = dict(current_only='current_only', knn='knn', learned_knn='learned_knn',
             ra_adta='ra_adta', prior_box='box_z3', unaligned_memory='unaligned_memory')
ARMS = ('original', 'a', 'b', 'ab')
MATRIX = {key: (('original',) if key == 'current_only' else
                ('original', 'b') if key == 'unaligned_memory' else ARMS) for key in BASES}


def build_config(model, arm, protocol='full6', strength_a=.5, strength_b=.5, sigma=.5,
                 sign=1, bin_shift=32):
    if arm not in MATRIX[model] or protocol not in ('full6', 'subset15'):
        raise ValueError(f'Unsupported experiment {model}/{arm}/{protocol}')
    if not all(math.isfinite(x) and x > 0 for x in (strength_a, strength_b, sigma)):
        raise ValueError('Use positive finite strengths and sigma, select ablations with --arms')
    run = protocol
    if (strength_a, strength_b, sigma, sign, bin_shift) != (.5, .5, .5, 1, 32):
        run += f'_a{strength_a}_b{strength_b}_s{sigma}_sign{sign}_shift{bin_shift}'
    options = dict(enabled=arm != 'original', use_ranking=arm in ('a', 'ab'),
                   use_attention=arm in ('b', 'ab'), use_circular=True, use_top3_peaks=True,
                   power_weighted=True, lambda_ranking=strength_a, lambda_attention=strength_b,
                   sigma_mps=sigma, doppler_sign=sign, bin_shift=bin_shift,
                   doppler_bins='data/K-Radar-official-meta/resources/arr_doppler.mat')
    return configure_p0(model, arm, protocol, run, options, 'doppler_p0')


def configure_p0(model, arm, protocol, run, options, directory):
    """Keep the P0 search, fusion and training protocol common to both score definitions."""
    from mmcv import Config
    config = Config.fromfile(str(ROOT/'temporal/experiments_v2/configs'/f'{BASES[model]}.py'))
    key = f'{model}_{arm}'
    config.work_dir = f'{WORK}/{directory}/{run}/{key}'
    if protocol == 'full6':
        config.data.train.ann_file = TRAIN
        config.data.val.ann_file = config.data.test.ann_file = VAL
        config.runner.max_epochs = 6
    if model in ('knn', 'learned_knn', 'ra_adta'):
        temporal = config.model.temporal_cfg
        temporal.doppler_guidance = options
        if model == 'knn':
            temporal.attention.search_k = 64
        if model == 'ra_adta':
            temporal.attention.search_pool_size = 64
    elif model == 'unaligned_memory':
        config.model.unaligned_temporal.doppler_guidance = options
    elif model == 'prior_box':
        config.plugin_dir = 'temporal/experiments_v2/doppler_plugin/'
        box = config.model.box_z_cfg
        box.diagnostic_path = config.work_dir+'/eval_diagnostics.jsonl'
        box.doppler_guidance = dict(options, enabled=options['use_attention'], use_ranking=False)
        for split in ('train', 'val', 'test'):
            data = config.data[split]
            data.box_pair_mode = 'online'
            data.pop('box_cache', None)
            if options['use_ranking']:
                data.type = 'DopplerBoxDataset'
                data.doppler_guidance = dict(options, use_attention=False)
    config.doppler_experiment = dict(model=model, arm=arm, run=run, position='P0', **options)
    return config


def collect(configs, out):
    metrics = ['SSC_mean', 'SSC_Foreground', 'SC_non-empty', 'SSC_near_mean',
               'SSC_mid_mean', 'SSC_far_mean', 'SSC_far_Foreground']
    rows = []
    for cfg in configs:
        work = Path(cfg.work_dir)
        row = dict(model=cfg.doppler_experiment.model, arm=cfg.doppler_experiment.arm,
                   epochs=cfg.runner.max_epochs, status='missing')
        records = {}
        for log in sorted(work.glob('*.log.json')):
            for line in log.read_text().splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get('mode') == 'val' and 'SSC_mean' in record:
                    records[record['epoch']] = record
        if records:
            best = max(records.values(), key=lambda x: x['SSC_mean'])
            row.update(status='complete' if cfg.runner.max_epochs in records else 'partial',
                       best_epoch=best['epoch'], **{m: best.get(m) for m in metrics})
        rows.append(row)
    baseline = {r['model']: r['SSC_mean'] for r in rows
                if r['arm'] == 'original' and r['status'] == 'complete'}
    for row in rows:
        if row['model'] in baseline and row['status'] == 'complete':
            row['delta_SSC_mean_pp'] = 100*(row['SSC_mean'] - baseline[row['model']])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', 'arm', 'epochs', 'status', 'best_epoch',
                                                    *metrics, 'delta_SSC_mean_pp'])
        writer.writeheader()
        writer.writerows(rows)
    print(out)


def cpu_check(config, index):
    """Run the actual dataset and detector up to the input of Range Attention."""
    import importlib
    import torch
    from mmcv import Config
    from mmcv.parallel import collate
    from mmdet3d.models import build_model
    cfg = Config.fromfile(str(config))
    importlib.import_module(cfg.plugin_dir.rstrip('/').replace('/', '.'))
    from projects.occ_plugin.datasets.builder import custom_build_dataset
    from projects.occ_plugin.occupancy.detectors.radarocc_self_small import RadarOcc_small
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    model.eval()
    data = cfg.data.train
    data.pop('samples_per_gpu', None)
    dataset = custom_build_dataset(data)
    sample = collate([dataset[index]], samples_per_gpu=1)
    raw, indices, _ = RadarOcc_small._prepare_p1_frame(model, sample['sparse_radar'])
    result = dict(config=str(config), train_index=index, tokens=len(raw),
                  parameters=sum(p.numel() for p in model.parameters()))

    class ReachedEncoder(Exception):
        pass

    def inspect_input(layer, inputs):
        features, coords, _ = inputs
        if not (torch.isfinite(features).all() and torch.equal(features, raw)
                and torch.equal(coords, indices)):
            raise RuntimeError('P0 initialization or anchor preservation failed')
        if hasattr(model, 'box_z_fusion'):
            result.update(model.box_z_fusion.diagnostics)
        elif model.temporal_plugin is not None:
            result.update(model.temporal_debug)
        raise ReachedEncoder

    handle = model.pts_middle_encoder.register_forward_pre_hook(inspect_input)
    try:
        with torch.no_grad():
            model.forward_train(**sample)
    except ReachedEncoder:
        return dict(result, identity=True, whole_model=False)
    finally:
        handle.remove()
    raise RuntimeError('Range Attention input was never reached')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list', 'configs', 'cpu-check', 'smoke', 'train', 'resume', 'val', 'collect'])
    parser.add_argument('--protocol', choices=['full6', 'subset15'], default='full6')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--models', nargs='+', choices=list(BASES))
    group.add_argument('--all', action='store_true', help='All supported cells, including optional RA ranking')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    parser.add_argument('--lambda-a', type=float, default=.5)
    parser.add_argument('--lambda-b', type=float, default=.5)
    parser.add_argument('--sigma', type=float, default=.5)
    parser.add_argument('--sign', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--bin-shift', type=int, choices=[0, 32], default=32)
    parser.add_argument('--index', type=int, default=10, help='Sample for CPU or CUDA checks')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--associations', action='store_true',
                        help='Also measure object associations during KNN validation')
    parser.add_argument('--use-knn-full', action='store_true',
                        help='Use the archived 15-epoch knn_full for the original arm')
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.associations and (args.action != 'val' or args.models != ['knn']):
        parser.error('--associations requires val --models knn')
    if args.use_knn_full and (not args.associations or args.protocol != 'full6'
                              or (args.arms and 'original' not in args.arms)):
        parser.error('--use-knn-full requires full6 KNN associations including original')
    if args.action in ('train', 'resume', 'val', 'smoke') and not (args.models or args.all):
        parser.error('Choose --models or --all')
    cells = [(m, a) for m in args.models or BASES for a in args.arms or MATRIX[m]]
    unsupported = [(m, a) for m, a in cells if a not in MATRIX[m]]
    if unsupported and args.models:
        parser.error(f'Unsupported model/arm pairs: {unsupported}')
    cells = list(dict.fromkeys((m, a) for m, a in cells if a in MATRIX[m]))
    if args.action == 'list':
        for model, arm in cells:
            print(model, arm)
        print(len(cells), 'experiments')
        return
    configs = [build_config(m, a, args.protocol, args.lambda_a, args.lambda_b, args.sigma,
                            args.sign, args.bin_shift) for m, a in cells]
    run_configs(args, configs, 'doppler_p0')


def run_configs(args, configs, directory):
    out = Path(RUN_OUT)/directory/configs[0].doppler_experiment.run
    if args.action == 'collect':
        if not args.dry_run:
            collect(configs, out/'summary.csv')
        return
    for cfg in configs:
        work = Path(cfg.work_dir)
        key = work.name
        config = out/'configs'/(key+'.py')
        required = [RANKER] if cfg.doppler_experiment.model == 'learned_knn' else []
        if args.action in ('configs', 'train', 'smoke', 'cpu-check') and not args.dry_run:
            config.parent.mkdir(parents=True, exist_ok=True)
            cfg.dump(str(config))
        if args.action == 'configs':
            print(config)
            continue
        if args.action == 'cpu-check':
            print('CPU P0', config, 'index', args.index, flush=True)
            if not args.dry_run:
                report = cpu_check(config, args.index)
                path = out/'cpu_check'/f'{key}_{args.index}.json'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(report, indent=2)+'\n')
                print(report, flush=True)
            continue
        if args.action == 'smoke':
            print('CUDA smoke', config, 'index', args.index, flush=True)
            if not args.dry_run:
                from tools.temporal.run_geometry_v2 import model_smoke
                model_smoke(f'{directory}/{out.name}/{key}', index=args.index,
                            spec=dict(kind='occupancy-training', config=str(config), required=required))
            continue
        if args.action in ('resume', 'val'):
            config = work/config.name  # use the saved training configuration
            if args.use_knn_full and key == 'knn_original':
                key = 'knn_full'
                work = Path(WORK)/key
                config = work/'knn.py'
            if not args.dry_run and not config.is_file():
                raise FileNotFoundError(config)
        if args.action == 'val':
            best = list(work.glob('best_SSC_mean_epoch_*.pth'))
            if not args.dry_run and len(best) != 1:
                raise RuntimeError(f'Expected one best checkpoint in {work}, found {len(best)}')
            checkpoint = best[0] if best else work/'best_SSC_mean_epoch_*.pth'
            cmd = [sys.executable, 'tools/test.py', str(config), str(checkpoint), '--eval', 'occupancy',
                   '--seed', '42', '--metrics-json', str(out/'val'/(key+'.json'))]
            if args.associations:
                cmd += ['--association-json', str(out/'val'/(key+'_associations.json'))]
        else:
            cmd = ['bash', 'tools/dist_train.sh', str(config), '1', '--seed', '42']
            if args.action == 'resume':
                latest = work/'latest.pth'
                if not args.dry_run and not latest.is_file():
                    raise FileNotFoundError(latest)
                cmd += ['--resume-from', str(latest)]
            elif not args.dry_run and (any(work.glob('*.pth')) or any(work.glob('*.log.json'))):
                if (work/f'epoch_{cfg.runner.max_epochs}.pth').is_file():
                    print('Already trained, skipping', work)
                    continue
                raise FileExistsError(f'Existing run in {work}. Use resume for this cell.')
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            for path in required:
                if not Path(path).is_file():
                    raise FileNotFoundError(path)
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
