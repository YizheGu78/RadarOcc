"""Soft token routing over the existing CenterFormer and RA-ADTA plugins.

Both children consume the SAME selected current/history tokens. Only their
current-anchor descriptor corrections are mixed; the detector executes Range
Attention, the occupancy backbone and the head once after this boundary.
"""
import math

import torch
from torch import nn

from temporal.centerformer.fusion import CenterFormerP0
from temporal.p0_common import CONTINUOUS
from temporal.temporal_plugin import TemporalPlugin


class CenterFormerRAADTAMoE(nn.Module):
    """Dense two-expert MoE at the post-Top-K/pre-Range-Attention boundary.

    ``routing='soft'`` learns two weights per current token. ``mean`` is the
    equal-weight ablation; ``centerformer``/``ra_adta`` execute just that child.
    Unsupported queries retain each child's existing current-frame fallback.
    No GT, occupancy prediction, or fixed near/mid/far thresholds enter routing.
    """

    def __init__(self, bins_path, coordinate_convention='kradar_physical_v2',
                 frame_nums=4, centerformer=None, ra_adta=None, gate_hidden=32,
                 gate_temperature=1., routing='soft', enabled=True,
                 record_routing=False, radar_to_lidar=None):
        super().__init__()
        if (not isinstance(frame_nums, int) or isinstance(frame_nums, bool)
                or frame_nums < 2):
            raise ValueError('MoE requires at least two temporal frames')
        if (not isinstance(gate_hidden, int) or isinstance(gate_hidden, bool)
                or gate_hidden < 1):
            raise ValueError('gate_hidden must be a positive integer')
        if not math.isfinite(gate_temperature) or gate_temperature <= 0:
            raise ValueError('gate_temperature must be finite and positive')
        if routing not in ('soft', 'mean', 'centerformer', 'ra_adta'):
            raise ValueError('Unsupported MoE routing mode: '+str(routing))
        common = dict(bins_path=bins_path,
                      coordinate_convention=coordinate_convention,
                      frame_nums=frame_nums, radar_to_lidar=radar_to_lidar)
        center_options = dict(centerformer or {})
        if set(center_options) & (set(common) | {'enabled'}):
            raise ValueError('Configure shared geometry/frame count/enabled on the MoE')
        self.centerformer = CenterFormerP0(**common, **center_options)
        alignment = dict(bins_path=bins_path,
                         coordinate_convention=coordinate_convention,
                         radar_to_lidar=radar_to_lidar)
        self.ra_adta = TemporalPlugin(mode='ra_adta', position='P1',
                                     alignment=alignment, attention=dict(ra_adta or {}))
        # Current 5 continuous descriptors + each expert's 5 signed-log
        # differences + XYZ and slant range, all in normalized finite scales.
        self.gate = nn.Sequential(nn.Linear(19, gate_hidden), nn.SiLU(),
                                  nn.Linear(gate_hidden, 2))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)
        self.frame_nums = frame_nums
        self.gate_temperature = float(gate_temperature)
        self.routing = routing
        self.enabled = bool(enabled)
        self.record_routing = bool(record_routing)
        self.diagnostics = {}

    @staticmethod
    def _signed_log(value):
        return torch.sign(value) * torch.log1p(value.abs()) / 80.

    def _parameter_anchor(self, reference):
        # Scene starts, empty candidate sets, and ablations may bypass whole
        # children. Keep ALL parameters in the graph for DDP in these cases.
        return sum((p.reshape(-1)[0] * 0 for p in self.parameters()),
                   reference.new_zeros(()))

    def _route(self, current, cf, ra, coords):
        b, n, _ = current.shape
        if self.routing == 'mean':
            return current.new_full((b, n, 2), .5)
        if self.routing in ('centerformer', 'ra_adta'):
            weights = current.new_zeros((b, n, 2))
            weights[..., 0 if self.routing == 'centerformer' else 1] = 1.
            return weights
        # Reuse the child's physical geometry: the current frame needs no warp.
        xyz = self.centerformer.geometry.to_xyz(coords[:, -1].detach().cpu().numpy())
        xyz = torch.as_tensor(xyz, device=current.device, dtype=torch.float32)
        base = self._signed_log(current[..., list(CONTINUOUS)])
        cf_delta = self._signed_log(cf[..., list(CONTINUOUS)]) - base
        ra_delta = self._signed_log(ra[..., list(CONTINUOUS)]) - base
        gate_input = torch.cat((base, cf_delta, ra_delta, xyz / 80.,
                                torch.linalg.vector_norm(xyz, dim=-1, keepdim=True) / 80.), -1)
        return (self.gate(gate_input) / self.gate_temperature).softmax(-1)

    def forward(self, features, coords, poses=None, frame_offsets=None,
                doppler=None, valid_mask=None, timestamps=None):
        if (features.ndim != 4 or features.shape[-1] != 8
                or min(features.shape[:3]) < 1
                or not bool(torch.isfinite(features).all())):
            raise ValueError('MoE expects finite features [B,T,N,8]')
        if coords.shape != features.shape[:-1] + (3,):
            raise ValueError('MoE coordinates must match [B,T,N,3]')
        current = features[:, -1]
        anchor = self._parameter_anchor(current)
        if not self.enabled:
            self.diagnostics = dict(used_history=False, queries_with_history=0,
                                    enabled=False)
            return current + anchor, dict(self.diagnostics)
        b, t, n, _ = features.shape
        if t != self.frame_nums:
            raise ValueError('MoE frame count disagrees with configuration')
        if poses is None or frame_offsets is None or valid_mask is None:
            raise ValueError('MoE requires poses, frame_offsets and valid_mask')
        mask = torch.as_tensor(valid_mask, device=features.device, dtype=torch.bool)
        offsets = torch.as_tensor(frame_offsets, device=features.device)
        if mask.shape != (b, t) or not bool(mask[:, -1].all()):
            raise ValueError('MoE valid_mask must be [B,T] with valid current slots')
        if (offsets.shape != (b, t) or not bool(torch.isfinite(offsets).all())
                or bool((offsets[:, -1] != 0).any())
                or bool((offsets[:, :-1][mask[:, :-1]] >= 0).any())):
            raise ValueError('MoE accepts past frames and a current offset of zero only')
        arguments = dict(features=features, coords=coords, poses=poses,
                         frame_offsets=frame_offsets, doppler=doppler,
                         valid_mask=valid_mask, timestamps=timestamps)
        # Expert implementations own their alignment, candidate search and
        # attention; no copy of either expert algorithm is implemented here.
        cf, cf_info = (self.centerformer(**arguments)
                       if self.routing != 'ra_adta' else (current, {}))
        ra, ra_info = (self.ra_adta(**arguments)
                       if self.routing != 'centerformer' else (current, {}))
        with torch.autocast(device_type=features.device.type, enabled=False):
            raw, cf, ra = current.float(), cf.float(), ra.float()
            weights = self._route(raw, cf, ra, coords)
            # Identical identity outputs produce exactly zero corrections.
            # Avoid w*raw+(1-w)*raw, which needlessly rounds huge raw powers.
            ids = list(CONTINUOUS)
            value = raw[..., ids]
            mixed = (value + weights[..., :1] * (cf[..., ids] - value)
                     + weights[..., 1:] * (ra[..., ids] - value))
            # These are Doppler indices, not continuous features to blend.
            result = torch.cat((mixed[..., :3], raw[..., 3:6], mixed[..., 3:]), -1)
        cf_count = int(cf_info.get('queries_with_history', 0))
        ra_count = int(ra_info.get('queries_with_history', 0))
        # Both expert counts may overlap; never label their sum as a union.
        detached = weights.detach()
        self.diagnostics = dict(
            used_history=bool(cf_info.get('used_history', False)
                              or ra_info.get('used_history', False)),
            centerformer_queries_with_history=cf_count,
            ra_adta_queries_with_history=ra_count,
            gate_centerformer_mean=float(detached[..., 0].mean()),
            gate_ra_adta_mean=float(detached[..., 1].mean()),
            gate_centerformer_std=float(detached[..., 0].std(unbiased=False)),
            gate_entropy=float(-(detached * detached.clamp_min(1e-8).log()).sum(-1).mean()),
            enabled=True)
        debug = dict(self.diagnostics)
        if self.record_routing:
            debug['routing_weights'] = detached
        return result.to(features.dtype) + anchor, debug
