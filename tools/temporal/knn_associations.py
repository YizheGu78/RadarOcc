"""Inference-only object association diagnostics for dense P0 KNN."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from temporal.core.ego_alignment import radar_to_lidar_default
from temporal.experiments_v2.registry import CONVENTION
from tools.temporal.train_top8_ranker import load_box_annotation, ranker_memberships, transform, write_json
from tools.temporal_vis.audit_dynamic_objects import write_csv

REGIONS = ('near', 'mid', 'far', 'full')
HISTORY = ('t-3', 't-2', 't-1', 'all')


def shells(points):
    """Nested occupancy rectangles in LiDAR coordinates, -1 outside the ROI."""
    x, y, z = points.T
    region = np.full(len(x), -1)
    for i, size in reversed(list(enumerate((12.8, 25.6, 51.2)))):
        region[(x >= 0) & (x < size) & (y >= -size/2) & (y < size/2)
               & (z >= -2.6) & (z < 3.)] = i
    return region


def memberships(points, boxes, tokens):
    # Assign the same integer to each track in all four frames.
    ids = {token: i for i, token in enumerate(np.unique(np.concatenate(tokens)))}
    result = []
    for xyz, geometry, names in zip(points, boxes, tokens):
        labels = ranker_memberships(xyz, geometry, names)
        valid = labels >= 0
        labels[valid] = np.asarray([ids[k] for k in names], dtype=int)[labels[valid]]
        result.append(labels)
    return np.stack(result)


class AssociationRecorder:
    def __init__(self, plugin, dataset):
        if (getattr(plugin, 'mode', None) != 'ego_attention' or plugin.query_budget is not None
                or plugin.fusion.selector is not None or plugin.geometry.coordinate_convention != CONVENTION
                or plugin.power_mask_enabled or plugin.recorder is not None or dataset.frame_nums != 4):
            raise ValueError('Expected dense physical-v2 four-frame KNN with no other recorder')
        self.dataset = dataset
        self.ext = plugin.alignment_cfg.get('radar_to_lidar')
        if self.ext is None:
            self.ext = radar_to_lidar_default()
        self.ext = np.asarray(self.ext)
        self.has_bias = bool(plugin.guidance and plugin.guidance.attention)
        self.k = plugin.fusion.k
        self.chunks = []
        self.coverage = Counter()
        self.totals = defaultdict(Counter)
        plugin.recorder = plugin.fusion.association_recorder = self

    def capture(self, ids, valid, weights, off):
        # Keep only head averages, never keys/values or the 64-candidate pool.
        self.chunks.append((ids.masked_fill(~valid, -1), weights.mean(-1),
                            off.mean(-1) if off is not None else None))

    def record(self, coords_raw_xyz, valid_mask, **kwargs):
        self.xyz = coords_raw_xyz[0]
        self.complete = bool(valid_mask.all())

    def update(self, indices):
        chunks, self.chunks = self.chunks, []
        self.coverage['frames'] += 1
        if not self.complete:
            return
        infos = [self.dataset.data_infos[i] for i in indices[0].tolist()]
        scene = str(infos[-1]['scene_id'])
        orders = [int(f['order_in_scene']) for f in infos]
        if any(str(f['scene_id']) != scene for f in infos) or np.any(np.diff(orders) != 1):
            raise ValueError(f'Expected consecutive history in scene {scene}: {orders}')
        self.coverage['complete_frames'] += 1
        root = Path(self.dataset.occ_root)/scene/'bbox'
        boxes, tokens, _ = zip(*(load_box_annotation(root, int(f['occ_frame_idx'])) for f in infos))
        points = transform(self.xyz, self.ext)
        labels = memberships(points, boxes, tokens)
        region = shells(points[-1])
        eligible = (labels[-1] >= 0) & (region >= 0)
        self.coverage['foreground_roi_queries'] += int(eligible.sum())
        for history in labels[:-1]:
            eligible &= np.isin(labels[-1], history)
        q = np.flatnonzero(eligible)
        self.coverage['eligible_queries'] += len(q)
        if not len(q) or not chunks:
            return
        if sum(len(chunk[0]) for chunk in chunks) != len(region):
            raise RuntimeError('Attention chunks do not cover the current frame')
        query = torch.as_tensor(q, device=chunks[0][0].device)
        def selected(column):
            return torch.cat([chunk[column] for chunk in chunks])[query].cpu().numpy()
        ids = selected(0)
        valid = ids >= 0
        neighbors = labels[:-1].reshape(-1)[np.maximum(ids, 0)]
        ambiguous = ((neighbors == -2) & valid).any(1)
        keep = valid.any(1) & ~ambiguous
        self.coverage['ambiguous_queries'] += int(ambiguous.sum())
        self.coverage['no_neighbor_queries'] += int((~valid.any(1)).sum())
        if not keep.any():
            return
        self.coverage['scored_frames'] += 1
        self.coverage['scored_queries'] += int(keep.sum())
        self.accumulate(region[q][keep], labels[-1, q][keep], neighbors[keep], valid[keep],
                        selected(1)[keep], selected(2)[keep] if self.has_bias else None)

    def accumulate(self, region, target, neighbors, valid, weights, off):
        same = (neighbors == target[:, None]) & valid
        if off is not None:
            delta = np.where(valid & ~same, weights.astype(np.float64) - off, 0.)
        for i, name in enumerate(REGIONS):
            rows = region >= 0 if name == 'full' else region == i
            if not rows.any():
                continue
            for j, lag in enumerate(HISTORY):
                # Keep the actual joint softmax. Lag contributions add to All.
                col = slice(None) if lag == 'all' else slice(j*self.k, (j+1)*self.k)
                c = self.totals[name, lag]
                c['queries'] += int(rows.sum())
                c['slots'] += int(valid[rows, col].sum())
                hit = same[rows, col]
                c['same'] += int(hit.sum())
                c['same_mass'] += float(weights[rows, col][hit].sum(dtype=np.float64))
                if off is not None:
                    c['delta_false'] += float(delta[rows, col].sum())

    def rows(self):
        for region in REGIONS:
            for lag in HISTORY:
                c = self.totals[region, lag]
                n, k = c['queries'], c['slots']
                yield dict(region=region, history=lag,
                           same_rate=c['same']/k if k else None,
                           same_attention=c['same_mass']/n if n else None,
                           delta_false=c['delta_false']/n if n and self.has_bias else None)

    def save(self, path, checkpoint):
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows = list(self.rows())
        write_json(out, dict(checkpoint=str(checkpoint), ann_file=str(self.dataset.ann_file),
                             coverage=self.coverage, bias_enabled=self.has_bias, rows=rows))
        write_csv(out.with_suffix('.csv'), rows)
        print('KNN associations', out, rows[-1])
