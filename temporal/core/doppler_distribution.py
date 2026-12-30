"""P0 Top-3 Doppler distribution similarity on the 64-bin circle."""
import math

import torch


class DopplerDistributionGuidance:
    num_bins = 64

    def __init__(self, use_ranking=False, use_attention=False, lambda_ranking=.5,
                 lambda_attention=.5, sigma_bins=3.0):
        if (not all(math.isfinite(x) for x in (sigma_bins, lambda_ranking, lambda_attention))
                or sigma_bins <= 0 or min(lambda_ranking, lambda_attention) < 0):
            raise ValueError('Require positive sigma_bins and nonnegative finite strengths')
        self.ranking = lambda_ranking if use_ranking else 0.
        self.attention = lambda_attention if use_attention else 0.
        bins = torch.arange(self.num_bins)
        d = (bins[:, None] - bins).abs()
        distance = torch.minimum(d, self.num_bins - d)
        self.kernel = torch.exp(-.5 * (distance.double() / sigma_bins).square()).float()

    def decode(self, raw):
        power, ids = raw[..., :3].float(), raw[..., 3:6].float()
        ok = (torch.isfinite(power) & (power > 0) & (ids >= 0)
              & (ids < self.num_bins) & (ids == ids.floor()))
        power = torch.where(ok, power, 0.)
        # Rescale before summing: raw power can nearly fill the FP32 range.
        peak = power.amax(-1, keepdim=True)
        weights = power / torch.where(peak > 0, peak, 1.)
        return torch.where(ok, ids, 0.).long(), weights / weights.sum(-1, keepdim=True).clamp_min(1.)

    @torch.no_grad()
    def prepare(self, features, range_indices=None, range_bins=None, timestamps=None, valid=None):
        """The shared P0 interface supplies ranges and times. Only peaks and validity enter S."""
        if features.ndim != 4 or features.shape[-1] != 8 or features.shape[1] < 1:
            raise ValueError('Expected [B,T,N,8] raw Doppler descriptors')
        ids, weights = self.decode(features)
        if valid is not None:
            mask = torch.as_tensor(valid, device=features.device, dtype=torch.bool)
            if mask.shape != features.shape[:2] or not mask[:, -1].all():
                raise ValueError('Expected [B,T] validity with a valid current frame')
            weights = weights * mask[..., None, None]

        # Sum the three current peaks once for every possible historical bin.
        # Gathering three entries per candidate gives exactly the 3 x 3 kernel sum.
        kernel = self.kernel.to(features.device)
        response = (kernel[ids[:, -1]] * weights[:, -1, :, :, None]).sum(-2)
        return DistributionBatch(response, ids[:, :-1].flatten(1, 2),
                                 weights[:, :-1].flatten(1, 2), self.ranking, self.attention)


class DistributionBatch:
    def __init__(self, response, ids, weights, ranking, attention):
        self.response = response
        self.ids, self.weights = ids, weights
        self.ranking, self.attention = ranking, attention
        self.queries = torch.arange(response.shape[1], device=response.device)

    def score(self, batch, query_ids, history_ids):
        """Support point pairs, [Q,K] and [Q,T-1,K] with oldest-first history IDs."""
        q = self.queries[query_ids]
        bins = self.ids[batch, history_ids]
        q = q.reshape(q.shape + (1,) * (bins.ndim - q.ndim))
        return (self.response[batch, q, bins] * self.weights[batch, history_ids]).sum(-1)

    def memory_distribution(self, batch, frame, compressor):
        """Aggregate the historical bin distributions before matching latent tokens."""
        n = self.response.shape[1]
        slot = slice(frame*n, (frame+1)*n)
        hist = torch.zeros_like(self.response[batch])
        hist.scatter_add_(1, self.ids[batch, slot], self.weights[batch, slot])
        return (hist.T @ compressor.T) * self.attention
