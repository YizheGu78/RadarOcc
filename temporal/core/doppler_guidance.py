"""Alias-aware P0 guidance. Geometry search may warp XYZ, this code never does."""
import math

import numpy as np
import torch

from .doppler_query_pruning import fft_period
from .query_budget import load_table


class DopplerGuidance:
    """Fixed sensor model shared by ranking, attention and offline diagnostics."""

    def __init__(self, use_ranking=False, use_attention=False, lambda_ranking=.5,
                 lambda_attention=.5, sigma_mps=.5, doppler_sign=1, bin_shift=32,
                 doppler_bins='data/K-Radar-official-meta/resources/arr_doppler.mat',
                 use_circular=True, use_top3_peaks=True, power_weighted=True):
        table = load_table(doppler_bins)
        self.period = fft_period(table)
        if doppler_sign not in (-1, 1) or not isinstance(bin_shift, int):
            raise ValueError('Expected sign +/-1 and integer Doppler bin shift')
        if (not all(math.isfinite(x) for x in (sigma_mps, lambda_ranking, lambda_attention))
                or sigma_mps <= 0 or min(lambda_ranking, lambda_attention) < 0):
            raise ValueError('Require positive sigma and nonnegative finite guidance strengths')
        self.table = doppler_sign * np.roll(table, -bin_shift)
        self.sigma, self.circular = sigma_mps, use_circular
        self.top3, self.weighted = use_top3_peaks, power_weighted
        self.ranking = lambda_ranking if use_ranking else 0.
        self.attention = lambda_attention if use_attention else 0.

    def decode(self, raw):
        """Raw NPZ peaks are paired, but not guaranteed to be power sorted."""
        power, ids = raw[..., :3].float(), raw[..., 3:6].float()
        ok = (torch.isfinite(power) & (power > 0) & (ids >= 0)
              & (ids < len(self.table)) & (ids == ids.floor()))
        power = torch.where(ok, power, 0.)
        table = torch.as_tensor(self.table, device=raw.device, dtype=torch.float32)
        velocity = table[torch.where(ok, ids, 0.).long()]
        if not self.top3:
            best = power.argmax(-1, keepdim=True)
            return velocity.gather(-1, best), ok.gather(-1, best).float()
        # Normalize before adding raw powers to avoid float32 overflow.
        weights = power / power.amax(-1, keepdim=True).clamp_min(torch.finfo(power.dtype).tiny)
        if not self.weighted:
            weights = ok.float()
        return velocity, weights / weights.sum(-1, keepdim=True).clamp_min(1.)

    def consistency(self, radial, velocity, weights):
        residual = radial[..., None] - velocity
        if self.circular:
            residual = torch.remainder(residual + self.period/2, self.period) - self.period/2
        return (weights * torch.exp(-.5 * (residual / self.sigma).square())).sum(-1)

    @torch.no_grad()
    def prepare(self, features, range_indices, range_bins, timestamps, valid):
        """Use measured ranges and subtract epoch timestamps BEFORE casting to FP32."""
        b, t, n, _ = features.shape
        device = features.device
        valid = torch.as_tensor(valid, device=device, dtype=torch.bool)
        if timestamps is None:
            raise ValueError('Doppler guidance requires real timestamps in seconds')
        times = torch.as_tensor(timestamps, dtype=torch.float64, device=device)
        if times.shape != (b, t) or valid.shape != (b, t) or not valid[:, -1].all():
            raise ValueError('Expected [B,T] timestamps and frame validity')
        dt = times[:, -1:] - times[:, :-1]
        if not torch.isfinite(times[valid]).all() or (dt[valid[:, :-1]] <= 0).any():
            raise ValueError('Valid history must have finite timestamps before current')
        dt = torch.where(valid[:, :-1], dt, 1.).float()
        bins = torch.as_tensor(range_bins, device=device, dtype=torch.float32)
        ix = torch.as_tensor(range_indices, device=device)
        ix = torch.where(valid[..., None], ix, 0)
        if ix.shape != (b, t, n) or not ((ix >= 0) & (ix < len(bins)) & (ix == ix.long())).all():
            raise ValueError('Invalid original range indices')
        r = bins[ix.long()]
        speed, weights = self.decode(features[:, :-1])
        weights = weights * valid[:, :-1, None, None]
        return DopplerBatch(self, r[:, -1], r[:, :-1].reshape(b, -1),
                            dt.repeat_interleave(n, 1), speed.flatten(1, 2), weights.flatten(1, 2))


def build_guidance(config):
    options = dict(config or {})
    if not options or not options.pop('enabled', True):
        return None
    guidance = DopplerGuidance(**options)
    return guidance if guidance.ranking or guidance.attention else None


class DopplerBatch:
    """History IDs are flattened oldest first, as in the P0 search code."""

    def __init__(self, config, current, history, dt, speed, weights):
        self.config = config
        self.current, self.history, self.dt = current, history, dt
        self.speed, self.weights = speed, weights
        self.ranking, self.attention = config.ranking, config.attention

    def score(self, batch, query_ids, history_ids):
        r = self.current[batch, query_ids]
        r = r.reshape(r.shape + (1,) * (history_ids.ndim - r.ndim))
        radial = (r - self.history[batch, history_ids]) / self.dt[batch, history_ids]
        return self.config.consistency(radial, self.speed[batch, history_ids],
                                       self.weights[batch, history_ids])
