"""Cache GT-labelled KNN examples and score histograms on CPU, without the occupancy network."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from temporal.experiments_v2.registry import CONVENTION, VAL, WORK
from tools.temporal_vis.replay_p0_doppler import (
    DopplerGuidance, LAGS, RankerDataset, align_to_current, attention, footprint,
    frame_loader, load_model, masked_topk, spatial_pool, va, write_json,
)

CHECKPOINT = Path(WORK)/'doppler_p0/full6/knn_b/best_SSC_mean_epoch_1.pth'


def add_scores(hist, scores, same, valid):
    for group, mask in enumerate((same, ~same)):
        values = scores[valid & mask].numpy().clip(0, 1)
        hist[group] += np.histogram(values, bins=hist.shape[1], range=(0, 1))[0]


def example(cases, model, data, order, frames, xyz, transforms, query, target, pools):
    ids, valid, signal, same = [torch.cat([p[i][:, :8] for p in pools], 1) for i in range(4)]
    raw = torch.stack([f[1] for f in frames])
    before, after = attention(model, raw, torch.from_numpy(xyz).float(), query, ids,
                              valid, [None, .5*signal])
    pool, good, score, match, distance, labels = pools[-1]
    selected = masked_topk(distance + .5*score, good)[0]
    change = match.gather(1, selected).sum(1) - match[:, :8].sum(1)
    delta = (after-before)*same
    for sign, name in [(1, 'gain'), (-1, 'loss')]:
        if name in cases:
            continue
        take = (valid.all(1) & (sign*change >= 2) & (sign*delta.sum(1) >= .01)
                & (sign*delta[:, -8:].sum(1) >= .005))
        for i in torch.where(take)[0].tolist():
            q = int(query[i])
            origin = xyz[-1, q]
            ix = pool[i, good[i]].numpy() % len(xyz[-1])
            xy = (xyz[-2, ix] - origin)[:, :2]
            # Do not jitter coincident BEV projections to make the example legible.
            if len(np.unique(xy[:8], axis=0)) < 7 or not match[i, :8].any() or match[i, :8].all():
                continue
            box = data.annotation(order-1)[0][target[-1, q]]
            cases[name] = dict(scene=data.args.scene, order=order, query=q,
                track=str(frames[-1][4][frames[-1][3][q]]), xy=xy.tolist(), ids=ix.tolist(),
                footprint=footprint(box, transforms[0, -2] @ np.linalg.inv(data.ext), origin),
                same=match[i, good[i]].tolist(), outside=(labels[i, good[i]] == -1).tolist(),
                guided=selected[i].tolist(), before=before[i].tolist(), after=after[i].tolist(),
                same24=same[i].tolist())
            break


@torch.inference_mode()
def prepare(args):
    model, checkpoint = load_model('knn', args.checkpoint)
    circular = DopplerGuidance(use_ranking=True, use_attention=True)
    linear = DopplerGuidance(use_circular=False)
    hist = np.zeros((2, 2, 25), dtype=np.int64)
    cases = {}
    windows = queries = 0
    for scene in sorted({str(f['scene_id']) for f in va.read_infos(args.ann_file)}):
        data = RankerDataset(SimpleNamespace(ann_file=args.ann_file, scene=scene, extrinsic=None,
            bbox_root=Path('data/K-RadarOcc/train'), coordinate_convention=CONVENTION,
            bins='data/K-Radar-official-meta/resources/info_arr.mat'))
        frame = frame_loader(data)
        for order in data.orders:
            if not all(order-lag in data.by_order for lag in LAGS):
                continue
            orders = range(order-3, order+1)
            frames = [frame(i) for i in orders]
            labels, tokens = frames[-1][3:]
            target = np.full((3, len(labels)), -1, dtype=int)
            for j, (_, _, _, hl, ht) in enumerate(frames[:-1]):
                for i, token in enumerate(tokens):
                    match = np.flatnonzero(ht == token)
                    if len(match) == 1 and (hl == match[0]).any():
                        target[j, labels == i] = match[0]
            q = np.flatnonzero((target >= 0).all(0))
            if not len(q):
                continue
            times = np.array([data.time(i) for i in orders])
            aligned, transforms = align_to_current(np.stack([f[0] for f in frames])[None],
                np.stack([data.pose(i) for i in orders])[None], data.ext)
            xyz = aligned[0]
            motion = circular.prepare(torch.stack([f[1] for f in frames])[None],
                np.stack([f[2] for f in frames])[None], data.geometry.bins[0], times[None], [[True]*4])
            pools = []
            for j, lag in enumerate(LAGS):
                ix, valid, distance = spatial_pool(model, frames[-1], frames[j], q, xyz[j],
                                                    times[-1]-times[j], lag)
                ids = ix + j*len(labels)
                hl = torch.from_numpy(frames[j][3])[ix]
                same = hl == torch.from_numpy(target[j, q, None])
                pools.append((ids, valid, motion.score(0, q, ids), same, distance, hl))
            keep = ~torch.stack([((p[5] == -2) & p[1]).any(1) for p in pools]).any(0)
            for ids, valid, signal, same, _, _ in pools:
                radial = (motion.current[0, q, None]-motion.history[0, ids])/motion.dt[0, ids]
                plain = linear.consistency(radial, motion.speed[0, ids], motion.weights[0, ids])
                use = valid & keep[:, None] & (motion.weights[0, ids].sum(-1) > 0)
                add_scores(hist[0], plain, same, use)
                add_scores(hist[1], signal, same, use)
            if len(cases) < 2 and keep.any():
                example(cases, model, data, order, frames, xyz, transforms, q[keep.numpy()], target,
                        [tuple(x[keep] for x in p) for p in pools])
            windows += 1
            queries += int(keep.sum())
            if windows % 100 == 0:
                print(scene, order, windows, list(cases), flush=True)
        frame.cache_clear()
        data.annotation.cache_clear()
    if not hist.sum() or not np.array_equal(hist[0].sum(1), hist[1].sum(1)):
        raise ValueError('Missing or unmatched GT candidate populations')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(ann_file=str(args.ann_file), checkpoint=checkpoint, cases=cases,
        windows=windows, queries=queries, linear=hist[0].tolist(), periodic=hist[1].tolist()))
    print(args.output, windows, queries, hist[0].sum(1), list(cases))


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ann-file', type=Path, default=Path(VAL))
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path, default=Path('outputs/vis/doppler/cache.json'))
    torch.set_num_threads(2)
    prepare(parser.parse_args())
