#!/usr/bin/env python3
"""Replay P0 on a fixed validation cohort with trained, frozen local attention."""
import argparse
from collections import Counter, defaultdict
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
from temporal.core.ego_alignment import align_to_current
from temporal.core.learned_topk import masked_topk
from temporal.experiments_v2.registry import CONVENTION, RANKER, RUN_OUT, VAL20, WORK
from temporal.fusion.local_attention import LocalTemporalAttention
from tools.temporal.audit_p0_doppler import frame_loader
from tools.temporal.train_top8_ranker import RankerDataset, transform, va, write_json
from tools.temporal_vis.audit_dynamic_objects import write_csv

DEFAULT_OUT = Path(RUN_OUT)/'doppler_p0'/'replay_val20'
LAGS = (3, 2, 1)
BINS = 24


def load_model(method, path):
    # Load only the temporal parameters into RAM. These checkpoints are local,
    # trusted training outputs, with full optimizer and config metadata.
    ck = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    cfg = ck['meta']['config']
    required = [CONVENTION, "mode='ego_attention'", 'neighbors_per_frame=8',
                'radius_m=2.0', 'time_scale_frames=3.0', 'num_heads=4']
    if method == 'learned_knn':
        required += ['x_half_by_history=[4.0,6.0,8.0]', 'y_half=1.5', 'z_half=1.0']
    if any(field not in ''.join(cfg.split()) for field in required):
        raise ValueError(f'Expected a physical-v2 local attention checkpoint at {path}')
    options = dict(search_k=64) if method == 'knn' else dict(
        selection=dict(checkpoint=RANKER, coordinate_convention=CONVENTION))
    model = LocalTemporalAttention(**options)
    prefix = 'temporal_plugin.fusion.'
    state = {k[len(prefix):]: v for k, v in ck['state_dict'].items() if k.startswith(prefix)}
    model.load_state_dict(state, strict=True)
    return model.eval(), dict(path=str(path), epoch=ck['meta']['epoch'], size_bytes=path.stat().st_size)


def range_shuffle(ranges, rng):
    """Shuffle whole peak triplets within each native range of a historical frame."""
    r = np.asarray(ranges).reshape(-1, 250)
    if np.any(r != r[:, :1]):
        raise ValueError('Expected consecutive 250-point groups per range')
    return torch.from_numpy(rng.permuted(np.arange(r.size).reshape(r.shape), axis=1).ravel())


def spatial_pool(model, current, previous, query, aligned, dt, lag):
    """The same per-frame search and scores as online, only for audited queries."""
    xyz, raw = current[:2]
    qxyz = xyz[query]
    if model.selector is None:
        dist, ix = cKDTree(aligned).query(qxyz, k=model.search_k, distance_upper_bound=model.radius_m)
        valid = np.isfinite(dist)
        ix = np.where(valid, ix, 0)
        relative = torch.from_numpy(aligned[ix]).float() - torch.from_numpy(qxyz[:, None]).float()
        score = -torch.linalg.vector_norm(relative, dim=-1)
    else:
        p = model.selector.policy
        half = (p['x_half_by_history'][lag-1], p['y_half'], p['z_half'])
        ix, valid = box_candidates(qxyz, aligned, half, p['candidate_k'])
        score = model.selector.ranker(raw[query], previous[1][ix],
            torch.from_numpy(aligned[ix]-qxyz[:, None]), raw.new_full((len(query),), -dt))
    return torch.from_numpy(ix), torch.from_numpy(valid), score


def attention(model, raw, xyz, q, ids, valid, signals, per_head=False):
    """Input encoder is pointwise, so no need to evaluate the other 43k queries."""
    def encode(x):
        return model.input(x.sign() * x.abs().log1p())
    rel = (xyz[:-1].flatten(0, 1)[ids] - xyz[-1, q, None]) / model.radius_m
    offset = (ids // raw.shape[1] - len(LAGS)).float() / model.time_scale
    position = model.position(torch.cat((rel, offset[..., None]), -1))
    logits = model.attention_logits(encode(raw[-1, q]), encode(raw[:-1].flatten(0, 1)[ids]), position)
    weights = [model.attention_weights(logits, valid, bias) for bias in signals]
    return weights if per_head else [w.mean(-1) for w in weights]


def residuals(motion, q, ids):
    v = (motion.current[0, q, None] - motion.history[0, ids]) / motion.dt[0, ids]
    period = motion.config.period
    errors = ((v[..., None] - motion.speed[0, ids] + period/2) % period - period/2).abs()
    return errors, motion.weights[0, ids]


def ranking_stats(valid, same, signal, orders, keep, errors, power, hist):
    """Within-query AUC avoids comparisons between unrelated queries."""
    valid = valid & keep[:, None]
    pos = valid & same
    neg = valid & ~same
    p, n = pos.sum(1).numpy(), neg.sum(1).numpy()
    ranks = rankdata(signal.masked_fill(~valid, torch.inf).numpy(), axis=1)
    out = dict(n=int(valid.any(1).sum()), pairs=int((p*n).sum()),
               concordance=float(((ranks*pos.numpy()).sum(1) - p*(p+1)/2).sum()))
    for i, mask in enumerate((pos, neg)):
        hist[i] += np.histogram(errors[mask].numpy(), bins=BINS, range=(0, hist[2]),
                                weights=power[mask].double().numpy())[0]
    sets, counts = [], []
    for arm, order in zip(('off', 'real', 'shuffle'), orders):
        chosen = valid.gather(1, order)
        hits = pos.gather(1, order).sum(1)
        sets.append(order.masked_fill(~chosen, -1).sort(1).values)
        counts.append(hits)
        out[arm] = int(hits.sum())
    out.update(slots=int(chosen.sum()), changed=int((sets[0] != sets[1]).any(1).sum()),
               gain=int((counts[1] > counts[0]).sum()), loss=int((counts[1] < counts[0]).sum()))
    return out, counts[1]-counts[0]


def attention_stats(weights, same, keep):
    mass = [(w*same).sum(1).double() for w in weights]
    delta = mass[1]-mass[0]
    tv = (weights[1]-weights[0]).abs().sum(1)*.5
    return dict(n=int(keep.sum()), off=float(mass[0][keep].sum()), real=float(mass[1][keep].sum()),
                shuffle=float(mass[2][keep].sum()), tv=float(tv[keep].double().sum()),
                gain=int((delta[keep] > 1e-6).sum()), loss=int((delta[keep] < -1e-6).sum())), delta


def save_cases(cases, method, scene, order, query, frames, xyz, pools, selections, same, signals,
               weights, valid, change, delta, motion, baseline_heads, selected_ids):
    # First qualifying example in scene/order/query order, never the maximum.
    for sign, label in ((1, 'gain'), (-1, 'loss')):
        name = method+'_'+label
        if name in cases:
            continue
        picked = torch.where(valid.all(1) & (sign*change >= 2) & (sign*delta >= .01))[0]
        if not len(picked):
            continue
        i = int(picked[0])
        qi = int(query[i])
        ids, good, score, s, _, match, _ = pools[-1]
        mask = good[i]
        h = ids[i, mask]
        errors, power = residuals(motion, [qi], h[None])
        radial = (motion.current[0, qi] - motion.history[0, h]) / motion.dt[0, h]
        cases[name] = dict(scene=scene, order=order, query=qi, xyz=xyz[-1, qi].tolist(),
            token=str(frames[-1][4][frames[-1][3][qi]]), lag=1, delta_mass=float(delta[i]),
            pool=dict(relative=(xyz[-2, h % len(xyz[-2])] - xyz[-1, qi]).tolist(),
                      id=(h % len(xyz[-2])).tolist(), same=match[i, mask].tolist(),
                      score=score[i, mask].tolist(), consistency=s[i, mask].tolist(),
                      errors=errors[0].tolist(), peak_weights=power[0].tolist(),
                      radial=radial.tolist(), velocity=motion.speed[0, h].tolist(),
                      original=selections[-1][0][i].tolist(), guided=selections[-1][1][i].tolist()),
            attention=dict(same=same[i].tolist(), consistency=signals[i].tolist(),
                           original_heads=baseline_heads[i].tolist(),
                           id=(selected_ids[i] % len(xyz[-2])).tolist(),
                           original=weights[0][i].tolist(), guided=weights[1][i].tolist()))


def footprint(box, to_current, origin):
    """Project the historical GT box base into the current query's local BEV."""
    x, y, z, dx, dy, _, yaw = box
    corners = np.array([[-1,-1], [-1,1], [1,1], [1,-1]]) * [dx/2, dy/2]
    c, s = np.cos(yaw), np.sin(yaw)
    xy = corners @ np.array([[c, s], [-s, c]]) + [x, y]
    return (transform(np.c_[xy, np.full(4,z)], to_current) - origin)[:, :2].tolist()


def replay_frame(model, method, frames, xyz, raw, times, motion, permutation, query, targets,
                 hist, cases, scene, order):
    n = len(frames[-1][0])
    pools, selections, rows = [], [], []
    keep = torch.ones(len(query), dtype=torch.bool)
    for j, lag in enumerate(LAGS):
        ix, valid, score = spatial_pool(model, frames[-1], frames[j], query, xyz[j],
                                        times[-1]-times[j], lag)
        ids = ix + j*n
        signal = motion.score(0, query, ids)
        placebo = motion.score(0, query, permutation[j][ix]+j*n)
        labels = torch.from_numpy(frames[j][3])[ix]
        keep &= ~((labels == -2) & valid).any(1)
        same = labels == torch.from_numpy(targets[j, query, None])
        # Plain KNN keeps the tree's exact order, even under FP32 near-ties.
        orig = (torch.arange(model.k).expand(len(ix), -1) if model.selector is None
                else masked_topk(score, valid)[0])
        ranks = [orig] + [masked_topk(score + motion.ranking*s, valid)[0] for s in (signal, placebo)]
        pools.append((ids, valid, score, signal, placebo, same, lag))
        selections.append(ranks)
    attrs = dict(method=method, scene=scene, order=order, eligible=len(query), ambiguous=int((~keep).sum()))
    for (ids, valid, _, signal, _, same, lag), ranks in zip(pools, selections):
        stats, change = ranking_stats(valid, same, signal, ranks, keep,
                                      *residuals(motion, query, ids), hist[method, lag])
        rows.append(dict(**attrs, stage='A', lag=lag, **stats))
    xyz = torch.from_numpy(xyz).float()
    for arm, label in enumerate(('B', 'B_after_A')):
        def take(col):
            return torch.cat([pool[col].gather(1, ranks[arm])
                              for pool, ranks in zip(pools, selections)], dim=1)
        ids, valid, signal, placebo, same = map(take, (0, 1, 3, 4, 5))
        valid &= keep[:, None]
        heads = attention(model, raw, xyz, query, ids, valid,
                          [None, motion.attention*signal, motion.attention*placebo], per_head=True)
        weights = [w.mean(-1) for w in heads]
        stats, delta = attention_stats(weights, same, valid.any(1))
        rows.append(dict(**attrs, stage=label, lag=0, **stats))
        if not arm:
            save_cases(cases, method, scene, order, query, frames, xyz, pools, selections,
                       same, signal, weights, valid, change, delta, motion, heads[0], ids)
    return rows


def summary(rows):
    totals = defaultdict(Counter)
    for row in rows:
        counts = {k: v for k, v in row.items() if k not in ('scene', 'order', 'lag', 'method', 'stage')}
        key = row['method']+'/'+row['stage']
        totals[key].update(counts)
        if row['lag']:
            totals[key+'/t-'+str(row['lag'])].update(counts)
    result = {}
    for key, c in totals.items():
        n = c['n']
        denom = c.get('slots', n)
        val = {k: c[k]/denom if denom else None for k in ('off','real','shuffle')}
        for k in ('changed', 'gain', 'loss', 'tv'):
            if k in c:
                val[k] = c[k]/n if n else None
        if 'pairs' in c:
            val['auc'] = c['concordance']/c['pairs'] if c['pairs'] else None
        result[key] = dict(n=n, denominator=denom, **val)
    return result


@torch.inference_mode()
def run(args):
    guidance = DopplerGuidance(use_ranking=True, use_attention=True, lambda_ranking=args.strength,
                               lambda_attention=args.strength, sigma_mps=args.sigma)
    models, checkpoints = {}, {}
    for method in ('knn','learned_knn'):
        models[method], checkpoints[method] = load_model(method, getattr(args, method))
    hist = defaultdict(lambda: [np.zeros(BINS), np.zeros(BINS), guidance.period/2])
    cases, rows, coverage = {}, [], Counter()
    scenes = sorted({str(f['scene_id']) for f in va.read_infos(args.ann_file)})
    for scene in scenes:
        data = RankerDataset(SimpleNamespace(ann_file=args.ann_file, scene=scene, extrinsic=None,
            bbox_root=Path('data/K-RadarOcc/train'), coordinate_convention=CONVENTION,
            bins='data/K-Radar-official-meta/resources/info_arr.mat'))
        frame = frame_loader(data)
        coverage['available'] += len(data.orders)
        full = [i for i in data.orders if all(i-lag in data.by_order for lag in LAGS)]
        for idx, order in enumerate(full[:args.limit]):
            coverage['complete'] += 1
            orders = list(range(order-3, order+1))
            frames = [frame(i) for i in orders]
            _, _, _, labels, tokens = frames[-1]
            targets = np.full((3,len(labels)), -1, dtype=np.int64)
            for j, (_, _, _, hl, ht) in enumerate(frames[:-1]):
                for i, token in enumerate(tokens):
                    match = np.flatnonzero(ht == token)
                    if len(match) == 1 and (hl == match[0]).any():
                        targets[j, labels == i] = match[0]
            query = np.flatnonzero((targets >= 0).all(0))
            coverage['unique_box_queries'] += int((labels >= 0).sum())
            coverage['eligible_queries'] += len(query)
            if not len(query):
                continue
            coverage['scored_frames'] += 1
            times = np.array([data.time(i) for i in orders])
            poses = np.stack([data.pose(i) for i in orders])
            aligned, transforms = align_to_current(np.stack([f[0] for f in frames])[None],
                                                   poses[None], data.ext)
            xyz = aligned[0]
            raw = torch.stack([f[1] for f in frames])
            ranges = np.stack([f[2] for f in frames])
            motion = guidance.prepare(raw[None], ranges[None], data.geometry.bins[0],
                                       times[None], np.ones((1,4), bool))
            perm = [range_shuffle(r, np.random.default_rng([args.seed, int(scene), i]))
                    for r, i in zip(ranges[:-1], orders)]
            for method, model in models.items():
                rows += replay_frame(model, method, frames, xyz, raw, times, motion, perm, query,
                                     targets, hist, cases, scene, order)
            for case in cases.values():
                if (case['scene'], case['order']) == (scene, order):
                    box = data.annotation(order-1)[0][targets[-1, case['query']]]
                    case['footprint'] = footprint(box, transforms[0, -2] @ np.linalg.inv(data.ext),
                                                  case['xyz'])
            if idx % 20 == 0:
                print(scene, order, dict(coverage), list(cases), flush=True)
        frame.cache_clear()
        data.annotation.cache_clear()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/'frames.csv', rows)
    write_json(out/'cases.json', cases)
    write_csv(out/'residuals.csv', [dict(method=m, lag=lag, left=i*half/BINS, right=(i+1)*half/BINS,
        same=pos[i], other=neg[i]) for (m,lag),(pos,neg,half) in hist.items() for i in range(BINS)])
    report = dict(ann_file=str(args.ann_file), scenes=scenes, coverage=coverage,
        checkpoints=checkpoints, settings=dict(strength=args.strength, sigma=args.sigma, seed=args.seed,
        period=guidance.period, shift=32, sign=1, limit=args.limit), summary=summary(rows),
        by_scene={s: summary([r for r in rows if r['scene'] == s]) for s in scenes})
    write_json(out/'report.json', report)
    print(dict(coverage), list(cases), out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-file', type=Path, default=Path(VAL20))
    for method in ('knn','learned_knn'):
        parser.add_argument('--'+method.replace('_','-'), type=Path,
                            default=Path(WORK)/method/'best_SSC_mean_epoch_2.pth')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--limit', type=int, help='First N complete windows per scene for quick checks')
    parser.add_argument('--strength', type=float, default=.5)
    parser.add_argument('--sigma', type=float, default=.5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)
