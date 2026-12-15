"""Ordinary P0 KNN attention adapted to dense LiDAR-frame Cartesian features.

Only the boundary changes: C-dimensional voxel features replace eight-channel
radar descriptors, and all C channels receive the original bounded log scale.
No feature warping/interpolation, occupancy masking, or GT is used here.
"""
import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.checkpoint import checkpoint

from temporal.core.ego_alignment import validate_transform
from temporal.fusion.local_attention import LocalTemporalAttention


class CartesianGridKNN:
    """Exact Euclidean KNN on a rigidly moved grid, using one native KD-tree.

    Querying inverse(T) @ current centres in the historical native grid gives
    the same distances as moving every historical centre into the current
    frame. Coordinates are LiDAR/GT XYZ: no radar extrinsic is applied again.
    Flatten order is [X,Y,Z], matching RadarOcc Small's Cartesian volume.
    """
    def __init__(self, grid_shape, point_cloud_range, k=8, radius_m=2.):
        shape = tuple(grid_shape)
        bounds = np.asarray(point_cloud_range, dtype=np.float64)
        if (len(shape) != 3 or any(int(n) != n or n < 1 for n in shape)
                or bounds.shape != (6,) or not np.isfinite(bounds).all()
                or (bounds[3:] <= bounds[:3]).any()):
            raise ValueError('Expected positive XYZ grid shape and finite increasing XYZ bounds')
        if int(k) != k or k < 1 or not math.isfinite(radius_m) or radius_m <= 0:
            raise ValueError('K and radius must be positive')
        self.shape, self.k, self.radius = tuple(map(int, shape)), int(k), float(radius_m)
        self.bounds = bounds
        step = (bounds[3:] - bounds[:3]) / np.asarray(self.shape)
        axes = [bounds[d] + (np.arange(self.shape[d]) + .5)*step[d] for d in range(3)]
        self.centres = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
        self.tree = cKDTree(self.centres)

    def neighbors(self, world_from_lidar, valid_mask):
        poses = validate_transform(world_from_lidar, 'Cartesian LiDAR ego poses')
        valid = np.asarray(valid_mask, dtype=bool)
        if poses.ndim != 3 or valid.shape != (len(poses),) or not valid[-1]:
            raise ValueError('Expected one [T,4,4] pose sequence with a valid current slot')
        frames, n = len(poses)-1, len(self.centres)
        ids = np.zeros((n, frames, self.k), dtype=np.int64)
        good = np.zeros_like(ids, dtype=bool)
        relative = np.zeros(ids.shape+(3,), dtype=np.float32)
        transforms = np.linalg.inv(poses[-1])[None] @ poses
        for frame in range(frames):
            if not valid[frame]:
                continue
            transform = transforms[frame]
            rot, translation = transform[:3, :3], transform[:3, 3]
            native_query = (self.centres-translation) @ rot
            distances, index = self.tree.query(native_query, k=list(range(1, self.k+1)),
                                               distance_upper_bound=self.radius, workers=1)
            mask = np.isfinite(distances) & (index < n)
            index = np.where(mask, index, 0)
            ids[:, frame], good[:, frame] = index, mask
            aligned = self.centres[index] @ rot.T + translation
            relative[:, frame] = ((aligned-self.centres[:, None])/self.radius)*mask[..., None]
        return ids, good, relative


class CartesianKNNFusion(LocalTemporalAttention):
    """Reuse P0 Q/K/V, position MLP and bounded multiplicative correction.

    Embeddings are computed for unique neighbors inside each query chunk.
    Linear/LayerNorm operations are pointwise, so this is mathematically the
    same as embedding a whole historical volume before gathering; it avoids
    materializing multiple full-size 256-channel grids and preserves gradients
    to the historical input/K/V projections even when raw history is detached.
    """
    def __init__(self, channels=144, embed_dims=256, num_heads=4,
                 grid_shape=(128, 128, 14),
                 point_cloud_range=(0., -25.6, -2.6, 51.2, 25.6, 3.),
                 neighbors_per_frame=8, radius_m=2., chunk_size=1024,
                 time_scale_frames=3., max_log_correction=.5,
                 checkpoint_chunks=True, enabled=True):
        if int(channels) != channels or channels < 1:
            raise ValueError('Cartesian feature channels must be positive')
        # Retain exactly the ordinary KNN attention parameterization, replacing
        # only its descriptor input and five-channel correction output adapters.
        super().__init__(channels=8, embed_dims=embed_dims, num_heads=num_heads,
            neighbors_per_frame=neighbors_per_frame, radius_m=radius_m,
            chunk_size=chunk_size, time_scale_frames=time_scale_frames,
            max_log_correction=max_log_correction)
        self.channels = int(channels)
        self.input = torch.nn.Sequential(torch.nn.Linear(self.channels, embed_dims),
                                         torch.nn.LayerNorm(embed_dims))
        self.output = torch.nn.Linear(embed_dims, self.channels)
        self.reset_output()
        self.enabled = bool(enabled)
        self.checkpoint_chunks = bool(checkpoint_chunks)
        self.geometry = CartesianGridKNN(grid_shape, point_cloud_range,
                                         neighbors_per_frame, radius_m)
        self.diagnostics = {}

    def reset_output(self):
        torch.nn.init.zeros_(self.output.weight)
        torch.nn.init.zeros_(self.output.bias)

    def _identity(self, current):
        self.diagnostics = dict(used_history=False, queries_with_history=0)
        # Preserve parameter participation at scene starts without changing
        # feature values. Disabled mode bypasses this module at detector level.
        anchor = sum((p.reshape(-1)[0]*0 for p in self.parameters()), current.new_zeros(()))
        return current + anchor

    def _chunk(self, current, ids, good, relative, times, *history):
        encode = lambda x: self.input(torch.sign(x)*torch.log1p(x.abs()))
        query = self.q(encode(current)).view(-1, self.heads, self.dim)
        keys, values = [], []
        for frame, raw in enumerate(history):
            unique, inverse = torch.unique(ids[:, frame], return_inverse=True)
            encoded = encode(raw[unique])
            key = self.k_proj(encoded)[inverse]
            value = self.v(encoded)[inverse]
            dt = times[frame].expand(*ids[:, frame].shape, 1) / self.time_scale
            position = self.position(torch.cat((relative[:, frame], dt), -1))
            keys.append(key+position)
            values.append(value+position)
        key = torch.cat(keys, 1).view(len(current), -1, self.heads, self.dim)
        value = torch.cat(values, 1).view_as(key)
        mask = good.flatten(1)
        logits = (query[:, None]*key).sum(-1)/self.dim**.5
        weights = logits.masked_fill(~mask[..., None], -1e9).softmax(1)*mask[..., None]
        weights = weights/weights.sum(1, keepdim=True).clamp_min(1e-9)
        mixed = (weights[..., None]*value).sum(1).flatten(1)
        delta = self.max_correction*self.output(mixed).tanh()*mask.any(1, keepdim=True)
        # Same relative residual as P0. All channels now represent continuous
        # hidden features; there are no Doppler ID channels to pass through.
        return current + current*torch.expm1(delta)

    def forward(self, current, history, poses, frame_offsets, valid_mask):
        if not self.enabled:
            return current
        expected = (self.channels, *self.geometry.shape)
        if current.ndim != 5 or tuple(current.shape[1:]) != expected:
            raise ValueError(f'Cartesian current must be [B,{expected}], got {tuple(current.shape)}')
        if any(h.shape != current.shape or h.device != current.device for h in history):
            raise ValueError('Historical Cartesian features must match current shape/device')
        b, t = len(current), len(history)+1
        numpy = lambda x: x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        valid = numpy(valid_mask).astype(bool)
        times = numpy(frame_offsets)
        poses = numpy(poses)
        if (valid.shape != (b,t) or times.shape != (b,t) or poses.shape != (b,t,4,4)
                or not valid[:, -1].all() or not np.isfinite(times).all()
                or (times[:, -1] != 0).any() or (times[:, :-1][valid[:, :-1]] >= 0).any()):
            raise ValueError('Expected valid past-only Cartesian sequence and offset-zero current frame')
        if not valid[:, :-1].any():
            return self._identity(current)
        if not torch.isfinite(current).all() or any(not torch.isfinite(h).all() for h in history):
            raise ValueError('Nonfinite Cartesian feature')
        outputs, count = [], 0
        # The parent Small decoder is FP32, even under an outer autocast.
        with torch.autocast(device_type=current.device.type, enabled=False):
            for batch in range(b):
                ids, good, relative = self.geometry.neighbors(poses[batch], valid[batch])
                count += int(good.any(axis=(1,2)).sum())
                ids = torch.as_tensor(ids, device=current.device)
                good = torch.as_tensor(good, device=current.device)
                relative = torch.as_tensor(relative, device=current.device)
                dt = torch.as_tensor(times[batch, :-1], dtype=torch.float32, device=current.device)
                query = current[batch].float().flatten(1).T
                source = [h[batch].float().flatten(1).T for h in history]
                chunks = []
                for start in range(0, len(query), self.chunk_size):
                    end = start+self.chunk_size
                    args = (query[start:end], ids[start:end], good[start:end], relative[start:end], dt, *source)
                    if self.checkpoint_chunks and self.training and torch.is_grad_enabled():
                        chunks.append(checkpoint(self._chunk, *args, use_reentrant=False))
                    else:
                        chunks.append(self._chunk(*args))
                outputs.append(torch.cat(chunks).T.reshape(expected))
        self.diagnostics = dict(used_history=count > 0, queries_with_history=count,
                                temporal_queries=b*len(self.geometry.centres))
        return torch.stack(outputs).to(current.dtype)
