"""GT-free box matching and observation-normalized consistency at P0."""
import numpy as np
from scipy.spatial import cKDTree
import torch


def guided_match(region, candidates, current_xyz, motion, slot, y_gate, center_gate):
    """Same XY gates and cost as C/Z3. Compare corresponding support returns."""
    query = region['support_point_ids']
    point = current_xyz[query]
    winners = []
    for candidate in candidates:
        center, size = candidate['aligned_center'], candidate['aligned_size']
        delta = center[:2] - region['center'][:2]
        distance = np.linalg.norm(delta)
        if abs(delta[1]) > y_gate + 1e-10 or distance > center_gate + 1e-10:
            continue
        # Fixed geometric map (Z3 at initialization). The downstream learned
        # scale/shift is applied only after this discrete association.
        mapped = center + (point-region['center'])*size/region['box_size']
        _, nearest = candidate['tree'].query(mapped)
        history = candidate['ids'][nearest] + slot*len(current_xyz)
        supported = motion.weights[0, history].sum(-1).numpy() > 0
        supported &= (np.abs(mapped-center) <= size/2 + 1e-6).all(1)
        score = 0.
        if supported.any():
            consistency = motion.score(0, query[supported], torch.as_tensor(history[supported]))
            score = float(np.median(consistency.numpy()))
        cost = distance/center_gate - motion.ranking*score
        winners.append((cost, distance, candidate['id'], candidate))
    return min(winners, key=lambda x: x[:3])[-1] if winners else None


def guided_pairs(example, geometry, extrinsic, region_config, y_gates, center_gates, guidance):
    """Build fresh region candidates from NPZ order, before the one-best cache."""
    from tools.temporal_vis.p1_reflection_regions import extract_regions
    from tools.temporal_vis.benchmark_region_matching import aligned_box
    from .ego_alignment import validate_transform
    valid = np.asarray(example['temporal_valid_mask'], bool)
    poses = validate_transform(example['temporal_ego_poses']) @ extrinsic
    ranges = np.repeat(np.arange(175), 250)
    n = len(ranges)
    radar = example['temporal_sparse_radar']
    raw = np.stack([np.asarray(r['power_val'])[:8, :n].T for r in radar]).astype(np.float32)
    motion = guidance.prepare(torch.from_numpy(raw)[None], np.tile(ranges, (1, 4, 1)),
                              geometry.bins[0], example['temporal_timestamps'][None], valid[None])

    def regions(slot):
        r = radar[slot]
        coords = np.stack((ranges, r['azimuth_ind'][:n], r['elevation_ind'][:n]), -1)
        xyz = geometry.to_xyz(coords)
        result = extract_regions(xyz, np.asarray(r['power_val'])[2, :n], region_config)
        return xyz, [box for box in result['regions'] if box['accepted']]

    current_xyz, boxes = regions(3)
    current = np.array([np.r_[r['center'], r['box_size']] for r in boxes]).reshape(-1, 6)
    history = np.broadcast_to(current[:, None], (len(current), 3, 6)).copy()
    matched = np.zeros((len(current), 3), bool)
    inverse = np.repeat(np.eye(4)[None], 3, axis=0)
    for j in range(3):
        slot = 2-j
        if not valid[slot]:
            continue
        if example['frame_offsets'][slot] != -1-j:
            raise ValueError('Prior Box requires consecutive history')
        relative = np.linalg.inv(poses[-1]) @ poses[slot]
        inverse[j] = np.linalg.inv(relative)
        xyz, past = regions(slot)
        candidates = []
        for box in past:
            center, size = aligned_box(box['center'], box['box_size'], relative)
            ids = box['support_point_ids']
            points = xyz[ids] @ relative[:3, :3].T + relative[:3, 3]
            candidates.append(dict(id=box['id'], aligned_center=center, aligned_size=size,
                                   ids=ids, tree=cKDTree(points)))
        for k, box in enumerate(boxes):
            chosen = guided_match(box, candidates, current_xyz, motion, slot, y_gates[j], center_gates[j])
            if chosen is not None:
                history[k, j] = np.r_[chosen['aligned_center'], chosen['aligned_size']]
                matched[k, j] = True
    return dict(current=current.astype(np.float32), history=history.astype(np.float32),
                matched=matched, inverse=inverse)


class SparseScoreGrid:
    """Gather original tokens at the eight corners of a trilinear sample.

    Reduce duplicate returns within each cell before spatial interpolation,
    matching scatter_field. The descriptor's discrete bins never enter S as
    interpolated velocities.
    """
    def __init__(self, coords, shape, slot):
        self.shape = coords.new_tensor(shape)
        self.stride = coords.new_tensor([shape[1]*shape[2], shape[2], 1])
        self.keys, order = (coords*self.stride).sum(-1).sort()
        self.ids = order + slot*len(coords)
        self.corners = torch.cartesian_prod(*[torch.arange(2, device=coords.device)]*3)

    def sample(self, motion, queries, grid, min_weight):
        # Undo align_corners=False normalization, converting E,A,R to R,A,E.
        p = (grid.flip(-1)+1)*self.shape/2 - .5
        corner = p.floor().long()[..., None, :] + self.corners
        inside = ((corner >= 0) & (corner < self.shape)).all(-1)
        key = (corner*self.stride).sum(-1)
        start = torch.searchsorted(self.keys, key)
        count = (torch.searchsorted(self.keys, key, right=True)-start) * inside
        cells = torch.arange(count.numel(), device=grid.device).repeat_interleave(count.flatten())
        offsets = torch.arange(len(cells), device=grid.device) - (count.flatten().cumsum(0)-count.flatten())[cells]
        ids = self.ids[start.flatten()[cells] + offsets]
        q = queries[:, None, None].expand_as(key).reshape(-1)[cells]
        values = motion.score(0, q, ids)
        means = values.new_zeros(count.numel()).scatter_add_(0, cells, values).view_as(count)
        means = means/count.clamp_min(1)
        weight = (1-(p[..., None, :]-corner).abs()).clamp_min(0).prod(-1) * (count > 0)
        return (means*weight).sum(-1)/weight.sum(-1).clamp_min(min_weight)
