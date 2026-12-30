#!/usr/bin/env python3
"""P0 circular Top-3 Doppler distribution experiments. Only guided arms are run."""
import argparse
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.temporal.run_p0_doppler import configure_p0, run_configs

DEFAULT_SIGMA_BINS = 3.0
DIRECTORY = 'doppler_distribution_p0'
MATRIX = dict(knn=('a', 'b', 'ab'), learned_knn=('a', 'b', 'ab'),
              ra_adta=('a', 'b', 'ab'), prior_box=('a', 'b', 'ab'), unaligned_memory=('b',))


def build_config(model, arm, protocol='full6', strength_a=.5, strength_b=.5, sigma_bins=DEFAULT_SIGMA_BINS):
    if arm not in MATRIX.get(model, ()) or protocol not in ('full6', 'subset15'):
        raise ValueError(f'Unsupported distribution experiment {model}/{arm}/{protocol}')
    if not all(math.isfinite(x) and x > 0 for x in (strength_a, strength_b, sigma_bins)):
        raise ValueError('Expected positive finite strengths and sigma_bins')
    run = protocol
    # Unsuffixed paths belong to the initial 8.28-bin experiments.
    sigma_bins = float(sigma_bins)
    if (strength_a, strength_b, sigma_bins) != (.5, .5, 8.28):
        run += f'_a{strength_a}_b{strength_b}_bins{sigma_bins}'
    options = dict(kind='doppler_distribution', enabled=True, use_ranking='a' in arm,
                   use_attention='b' in arm, lambda_ranking=strength_a,
                   lambda_attention=strength_b, sigma_bins=sigma_bins)
    return configure_p0(model, arm, protocol, run, options, DIRECTORY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['list', 'configs', 'cpu-check', 'smoke', 'train', 'resume', 'val', 'collect'])
    parser.add_argument('--protocol', choices=['full6', 'subset15'], default='full6')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--models', nargs='+', choices=list(MATRIX))
    group.add_argument('--all', action='store_true', help='All supported models, including learned_knn')
    parser.add_argument('--arms', nargs='+', choices=['a', 'b', 'ab'], help='Default: A and B separately where supported')
    parser.add_argument('--lambda-a', type=float, default=.5)
    parser.add_argument('--lambda-b', type=float, default=.5)
    parser.add_argument('--sigma-bins', type=float, default=DEFAULT_SIGMA_BINS)
    parser.add_argument('--index', type=int, default=10)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--associations', action='store_true', help='KNN validation only')
    parser.set_defaults(use_knn_full=False)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.associations and (args.action != 'val' or args.models != ['knn']):
        parser.error('--associations requires val --models knn')
    if args.action in ('train', 'resume', 'val', 'smoke') and not (args.models or args.all):
        parser.error('Choose --models or --all')
    cells = []
    for model in args.models or MATRIX:
        for arm in args.arms or ('a', 'b'):
            if arm in MATRIX[model]:
                cells.append((model, arm))
            elif args.models and args.arms:
                parser.error(f'{model} does not support {arm}')
    cells = list(dict.fromkeys(cells))
    if args.action == 'list':
        for model, arm in cells:
            print(model, arm)
        return
    configs = [build_config(model, arm, args.protocol, args.lambda_a, args.lambda_b,
                            args.sigma_bins) for model, arm in cells]
    run_configs(args, configs, DIRECTORY)


if __name__ == '__main__':
    main()
