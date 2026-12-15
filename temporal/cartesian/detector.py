"""Opt-in Cartesian boundary, leaving RadarOcc Small and P0 code unchanged."""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext

import torch
from mmdet.models import DETECTORS

from projects.occ_plugin.occupancy.detectors.radarocc_self_small import RadarOcc_small
from .fusion import CartesianKNNFusion


def sample_metadata(value):
    """Unwrap one MMCV cpu-only DataContainer / B=1 metadata item."""
    while not isinstance(value, dict):
        if hasattr(value, 'data') and not torch.is_tensor(value):
            value = value.data
        elif isinstance(value, (tuple, list)) and len(value) == 1:
            value = value[0]
        else:
            raise ValueError('Cartesian caching requires B=1 CartesianTemporalDataset metadata')
    return value


@DETECTORS.register_module()
class RadarOccCartesianTemporal(RadarOcc_small):
    """A new scheme, selected by model type and cartesian_temporal_cfg.

    A None/disabled config directly delegates to the original single-frame
    method. Nothing is installed into the existing P0 detector or base model.
    The cache is transient, native-frame, single-frame and never checkpointed.
    """
    PREFIX = ('pts_middle_encoder', 'self_transformer', 'transformer',
              'positional_encoding', 'cart_voxel_emb')

    def __init__(self, cartesian_temporal_cfg=None, **kwargs):
        if kwargs.pop('p0_temporal_cfg', None) is not None:
            raise ValueError('Select the P0 detector or the Cartesian detector, not both')
        if cartesian_temporal_cfg is not None and kwargs.get('temporal_cfg') is not None:
            raise ValueError('Cartesian and P0 temporal fusion cannot be enabled together')
        super().__init__(**kwargs)
        self.cartesian_fusion = None
        self.cache_mode, self.detach_history = 'off', True
        self.cache_size, self.deterministic_prefix = 3, True
        self._cartesian_cache = OrderedDict()
        self._cartesian_context = None
        self._cartesian_prefix_version = None
        self._cartesian_scene = None
        self._cartesian_last_order = None
        self._cartesian_generation = 0
        self._cartesian_cache_generations = {}
        self.cartesian_debug = {}
        if cartesian_temporal_cfg is not None:
            cfg = dict(cartesian_temporal_cfg)
            self.cache_mode = cfg.pop('cache_mode', 'clip')
            self.detach_history = bool(cfg.pop('detach_history', True))
            self.cache_size = int(cfg.pop('history_frames', 3))
            self.deterministic_prefix = bool(cfg.pop('deterministic_prefix', True))
            if self.cache_mode not in ('off', 'eval', 'clip', 'sliding') or self.cache_size != 3:
                raise ValueError('Expected cache_mode off/eval/clip/sliding and three history frames')
            if self.cache_mode in ('clip', 'sliding') and (not self.detach_history or not self.deterministic_prefix):
                raise ValueError('Training cache requires detached history and deterministic_prefix=True')
            cfg.setdefault('channels', self.embed_dims)
            if cfg['channels'] != self.embed_dims:
                raise ValueError('Cartesian channels must equal the Small decoder embed_dims')
            self.cartesian_fusion = CartesianKNNFusion(**cfg)
            if self.cartesian_enabled and self.deterministic_prefix:
                for name in self.PREFIX:
                    getattr(self, name).eval()

    def init_weights(self):
        super().init_weights()
        if self.cartesian_fusion is not None:
            self.cartesian_fusion.reset_output()

    @property
    def cartesian_enabled(self):
        return self.cartesian_fusion is not None and self.cartesian_fusion.enabled

    def clear_cartesian_cache(self):
        self._cartesian_cache.clear()
        self._cartesian_prefix_version = None
        self._cartesian_scene = None
        self._cartesian_last_order = None
        self._cartesian_generation = 0
        self._cartesian_cache_generations = {}

    def _load_from_state_dict(self, *args, **kwargs):
        # Sliding mode intentionally tolerates optimizer updates, but must
        # never keep history produced by another loaded checkpoint.
        self.clear_cartesian_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def train(self, mode=True):
        if mode != self.training:
            self.clear_cartesian_cache()
        result = super().train(mode)
        if mode and self.cartesian_enabled and self.deterministic_prefix:
            # eval controls BN/dropout, not requires_grad. Current-frame prefix
            # parameters still learn. Both warmup and current use this mode.
            for name in self.PREFIX:
                getattr(self, name).eval()
        return result

    def _apply(self, function):
        self.clear_cartesian_cache()
        return super()._apply(function)

    @contextmanager
    def _metadata(self, value):
        previous = self._cartesian_context
        self._cartesian_context = sample_metadata(value) if value is not None else None
        try:
            yield
        finally:
            self._cartesian_context = previous

    def forward_train(self, *args, **kwargs):
        with self._metadata(kwargs.pop('cartesian_meta', None)):
            losses = super().forward_train(*args, **kwargs)
        if self.cartesian_enabled:
            device = next(self.cartesian_fusion.parameters()).device
            for key, value in self.cartesian_debug.items():
                # Do not accidentally add these diagnostics to optimized loss.
                losses['cart_'+key] = torch.tensor(float(value), device=device)
        return losses

    def simple_test(self, *args, **kwargs):
        with self._metadata(kwargs.pop('cartesian_meta', None)):
            return super().simple_test(*args, **kwargs)

    def _prefix_version(self):
        return tuple((id(p), p._version) for name in self.PREFIX
                     for p in getattr(self, name).parameters())

    def extract_pts_feat(self, rdr_cube, temporal_rdr_cubes=None, temporal_ego_poses=None,
                         frame_offsets=None, temporal_valid_mask=None, temporal_timestamps=None):
        if not self.cartesian_enabled:
            # No temporal preprocessing, caching, or changed base computation.
            return super().extract_pts_feat(rdr_cube)
        if temporal_rdr_cubes is None or len(temporal_rdr_cubes) != self.cache_size+1:
            raise ValueError('Cartesian KNN requires four real temporal radar slots')
        if temporal_valid_mask is None or temporal_ego_poses is None or frame_offsets is None:
            raise ValueError('Cartesian KNN requires poses, offsets and validity masks')
        valid = torch.as_tensor(temporal_valid_mask).detach().cpu().bool()
        if valid.shape != (1,4) or not valid[0,-1]:
            raise ValueError('The Cartesian Small experiment currently requires B=1,T=4')
        caching = self.cache_mode in ('clip', 'sliding') or (self.cache_mode == 'eval' and not self.training)
        approximate = self.cache_mode == 'sliding' and self.training
        meta = self._cartesian_context
        if caching and meta is None:
            raise ValueError('Feature caching requires data.type=CartesianTemporalDataset')
        if caching:
            version = self._prefix_version()
            clip = meta.get('clip')
            if approximate and 'order' not in meta:
                raise ValueError('Sliding training requires chronological frame order metadata')
            discontinuity = (approximate and self._cartesian_last_order is not None
                             and meta['order'] != self._cartesian_last_order+1)
            if ((not approximate and version != self._cartesian_prefix_version)
                    or self._cartesian_scene != meta['scene'] or discontinuity
                    or (self.training and clip is not None and clip['position'] == 0)):
                self.clear_cartesian_cache()
                self._cartesian_scene = meta['scene']
            elif approximate and version != self._cartesian_prefix_version:
                self._cartesian_generation += 1
            self._cartesian_prefix_version = version
            keys = meta['frame_keys']
            if len(keys) != 4:
                raise ValueError('Expected four source identities for Cartesian cache')

        def prefix(raw):
            # Explicitly bypass this override: history/current each stop just
            # after Cartesian projection, before occ_encoder and the head.
            return super(RadarOccCartesianTemporal, self).extract_pts_feat(raw)

        history, hit, computed, stale_hits, max_age = [], 0, 0, 0, 0
        for frame in range(3):
            if not valid[0,frame]:
                history.append(None)
                continue
            key = keys[frame] if caching else None
            if caching and key in self._cartesian_cache:
                volume = self._cartesian_cache[key]
                self._cartesian_cache.move_to_end(key)
                hit += 1
                age = self._cartesian_generation-self._cartesian_cache_generations[key]
                stale_hits += int(age > 0)
                max_age = max(max_age, age)
            else:
                context = torch.no_grad() if self.detach_history else nullcontext()
                with context:
                    volume, _ = prefix(temporal_rdr_cubes[frame])
                computed += 1
                if self.detach_history:
                    volume = volume.detach()
                if caching:
                    self._cartesian_cache[key] = volume.detach()
                    self._cartesian_cache_generations[key] = self._cartesian_generation
                    while len(self._cartesian_cache) > self.cache_size:
                        old, _ = self._cartesian_cache.popitem(last=False)
                        self._cartesian_cache_generations.pop(old)
            history.append(volume)
        current, pts_feats = prefix(rdr_cube)
        computed += 1
        if caching:
            self._cartesian_cache[keys[-1]] = current.detach()
            self._cartesian_cache_generations[keys[-1]] = self._cartesian_generation
            self._cartesian_cache.move_to_end(keys[-1])
            while len(self._cartesian_cache) > self.cache_size:
                old, _ = self._cartesian_cache.popitem(last=False)
                self._cartesian_cache_generations.pop(old)
            self._cartesian_last_order = meta.get('order')
        # Invalid slots share one masked placeholder at scene starts.
        empty = torch.zeros_like(current) if any(h is None for h in history) else None
        history = [empty if h is None else h for h in history]
        fused = self.cartesian_fusion(current, history, temporal_ego_poses,
                                     frame_offsets, temporal_valid_mask)
        self.cartesian_debug = dict(self.cartesian_fusion.diagnostics,
            cache_hits=hit, prefix_forwards=computed, cache_entries=len(self._cartesian_cache),
            stale_cache_hits=stale_hits, cache_max_age_updates=max_age)
        return fused, pts_feats
