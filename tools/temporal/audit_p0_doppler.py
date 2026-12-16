#!/usr/bin/env python3
"""Train-only sensor check and same-object proxy evaluation at fixed candidate budget."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from temporal.core.box_candidates import box_candidates
from temporal.core.doppler_guidance import DopplerGuidance
from temporal.core.doppler_query_pruning import circular_peaks, wrap_velocity
from temporal.core.learned_topk import load_ranker, masked_topk, DEFAULT_POLICY
from temporal.experiments_v2.registry import TRAIN, CONVENTION, RANKER, RUN_OUT
from tools.temporal.train_top8_ranker import RankerDataset, ranker_memberships, transform, va


def frame_loader(data):
    """Read the P0 order and label unambiguous boxes for offline scoring only."""
    @lru_cache(maxsize=4)
    def frame(order):
        path = data.by_order[order]['radar_path']
        coords, _ = va.load_p1(path)
        with np.load(path, allow_pickle=False) as archive:
            raw = torch.from_numpy(archive['power_val'][:8, :len(coords)].T.astype(np.float32))
        ids = raw[:, 2].reshape(175, 250).argsort(1, descending=True)
        ids = (ids + 250*torch.arange(175)[:, None]).flatten()
        xyz = data.geometry.to_xyz(coords[ids.numpy()])
        boxes, tokens, _ = data.annotation(order)
        labels = ranker_memberships(transform(xyz, data.ext), boxes, tokens)
        return xyz, raw[ids], coords[ids.numpy(), 0], labels, tokens
    return frame


def evaluate(counts, scores, valid, positive, scorable, consistency, strength):
    # Within each query only, compare a same-ID candidate to a different-ID
    # or background candidate. Ties count as half, ambiguous memberships abstain.
    pos = positive & scorable
    neg = ~positive & scorable
    p, q = pos.sum(1), neg.sum(1)
    ranks = rankdata(np.where(scorable, consistency, np.inf), axis=1)
    counts['concordant'] += float(((ranks * pos).sum(1) - p*(p+1)/2).sum())
    counts['comparisons'] += int((p*q).sum())
    counts['queries'] += len(p)
    counts['covered'] += int(pos.any(1).sum())
    selected = []
    for arm, gain in [('original', 0.), ('a', strength)]:
        order, mask = masked_topk(scores + gain*torch.from_numpy(consistency), torch.from_numpy(valid))
        index, mask = order.numpy(), mask.numpy()
        take = np.take_along_axis(scorable, index, 1) & mask
        same = np.take_along_axis(pos, index, 1) & take
        counts[arm+'_selected'] += int(take.sum())
        counts[arm+'_same'] += int(same.sum())
        counts[arm+'_hit'] += int(same.any(1).sum())
        selected.append(np.sort(np.where(mask, index, -1), axis=1))
    counts['changed'] += int((selected[0] != selected[1]).any(1).sum())


def report(c):
    def ratio(a, b):
        return c[a]/c[b] if c[b] else None
    out = dict(queries=c['queries'], within_query_auc=ratio('concordant', 'comparisons'),
               pool_hit=ratio('covered', 'queries'), changed_fraction=ratio('changed', 'queries'))
    for arm in ('original', 'a'):
        out[arm] = dict(hit_at_8=ratio(arm+'_hit', 'queries'),
                        precision=ratio(arm+'_same', arm+'_selected'))
    return out


@torch.no_grad()
def audit(args):
    guidance = DopplerGuidance(use_ranking=True, sigma_mps=args.sigma, bin_shift=args.bin_shift,
                               doppler_sign=args.sign, lambda_ranking=args.strength)
    ranker = load_ranker(RANKER, DEFAULT_POLICY, CONVENTION)[0].eval() if not args.knn_only else None
    table = DopplerGuidance(bin_shift=0).table
    calibration, results = defaultdict(list), defaultdict(Counter)
    for scene in args.scenes:
        data = RankerDataset(SimpleNamespace(ann_file=TRAIN, scene=scene, extrinsic=None,
            bbox_root=Path('data/K-RadarOcc/train'), coordinate_convention=CONVENTION,
            bins='data/K-Radar-official-meta/resources/info_arr.mat'))

        frame = frame_loader(data)
        for order in range(args.start, args.end+1, args.stride):
            if order not in data.by_order:
                continue
            current, raw, r, labels, tokens = frame(order)
            pose = data.pose(order) @ data.ext
            for slot in (1, 2, 3):
                past = order-slot
                if past not in data.by_order:
                    continue
                xyz, hraw, hr, hlabels, htokens = frame(past)
                old_pose = data.pose(past) @ data.ext
                times = np.array([[data.time(past), data.time(order)]])
                dt = times[0, 1]-times[0, 0]
                aligned = transform(xyz, np.linalg.inv(pose) @ old_pose)
                if slot == 1:
                    # No object labels are used for this calibration proxy.
                    v = old_pose[:3, :3].T @ (pose[:3, 3]-old_pose[:3, 3])/dt
                    peaks = circular_peaks(hraw.numpy(), table)
                    radii = np.linalg.norm(xyz, axis=-1)
                    use = (radii > 5) & peaks['reliable'] & (hraw[:, 2].numpy() > np.percentile(hraw[:, 2], 80))
                    if use.any():
                        projection = (xyz[use] @ v) / radii[use]
                        for shift in (0, 32):
                            for sign in (1, -1):
                                folded = peaks['folded_mps'][use] + shift * guidance.period/len(table)
                                residual = wrap_velocity(sign*folded + projection, guidance.period)
                                calibration[f'shift{shift}_sign{sign:+d}'].append(float(np.median(abs(residual))))
                targets = np.full(len(current), -1)
                for i, token in enumerate(tokens):
                    match = np.flatnonzero(htokens == token)
                    if len(match) == 1 and (hlabels == match[0]).any():
                        targets[labels == i] = match[0]
                query = np.flatnonzero(targets >= 0)
                if not len(query):
                    continue
                motion = guidance.prepare(torch.stack([hraw, raw])[None], np.stack([hr, r])[None],
                                          data.geometry.bins[0], times, [[True, True]])
                for kind in (['knn'] if ranker is None else ['knn', 'learned_knn']):
                    if kind == 'knn':
                        dist, ix = cKDTree(aligned).query(current[query], k=64, distance_upper_bound=2.)
                        valid = np.isfinite(dist)
                        ix = np.where(valid, ix, 0)
                        scores = -torch.from_numpy(dist)
                    else:
                        ix, valid = box_candidates(current[query], aligned, (2+2*slot, 1.5, 1.), 64)
                        relative = torch.from_numpy(aligned[ix] - current[query, None])
                        scores = ranker(raw[query], hraw[ix], relative, raw.new_full((len(query),), -dt))
                    consistency = motion.score(0, query, torch.from_numpy(ix)).numpy()
                    positive = hlabels[ix] == targets[query, None]
                    scorable = valid & (hlabels[ix] != -2)
                    for key in (kind, f'{kind}/t-{slot}', f'{kind}/scene-{scene}'):
                        evaluate(results[key], scores, valid, positive, scorable, consistency, guidance.ranking)
        frame.cache_clear()
        data.annotation.cache_clear()
    if not results or not calibration:
        raise ValueError('No evaluable train queries or calibration returns')
    return dict(train=TRAIN, settings=vars(args), period_mps=guidance.period,
                calibration_frames=len(next(iter(calibration.values()))),
                mean_frame_median_static_residual_mps={k: float(np.mean(v)) for k, v in calibration.items()},
                summary={k: report(c) for k, c in results.items()}, counts=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', nargs='+', default=['7', '11', '16', '19', '27'])
    parser.add_argument('--start', type=int, default=80)
    parser.add_argument('--end', type=int, default=200)
    parser.add_argument('--stride', type=int, default=30)
    parser.add_argument('--bin-shift', type=int, default=32)
    parser.add_argument('--sign', type=int, choices=[-1, 1], default=1)
    parser.add_argument('--sigma', type=float, default=.5)
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--knn-only', action='store_true')
    parser.add_argument('--output', default=RUN_OUT+'/doppler_p0/audit.json')
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = audit(args)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({**result, 'counts': None, 'summary': {
        k: v for k, v in result['summary'].items() if '/' not in k}}, indent=2))
