"""Clip-local training: sequential samples, detached cache, one update/clip.

This opt-in experiment supports one GPU and B=1. It does not change the default
RadarOcc sampler/optimizer hooks. Every training frame is supervised once per
epoch; short scene-end clips use their actual length rather than padding.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from mmcv.parallel import DataContainer
from mmcv.runner import HOOKS, OptimizerHook
from mmdet.datasets import DATASETS
from torch.utils.data import Sampler

from projects.occ_plugin.datasets.samplers.sampler import SAMPLER
from projects.occ_plugin.datasets.temporal_kradar_dataset import TemporalKRadarDataset
from .detector import sample_metadata


def continuous_groups(infos):
    groups, scenes = [], {}
    for i, info in enumerate(infos):
        scene = TemporalKRadarDataset._scene_id(info)
        scenes.setdefault(scene, []).append(i)
    for scene, indices in sorted(scenes.items()):
        ordered = sorted(indices, key=lambda i: TemporalKRadarDataset._order_in_scene(infos[i]))
        group = []
        for i in ordered:
            if group and infos[i]['order_in_scene'] != infos[group[-1]]['order_in_scene']+1:
                groups.append(group)
                group = []
            group.append(i)
        if group:
            groups.append(group)
    return groups


@DATASETS.register_module()
class CartesianTemporalDataset(TemporalKRadarDataset):
    """Existing four-frame payload plus cache identities and clip metadata."""
    def __init__(self, clip_length=8, **kwargs):
        if int(clip_length) != clip_length or clip_length < 1:
            raise ValueError('clip_length must be a positive integer')
        self.clip_length = int(clip_length)
        # History NPZs are loaded outside the current-frame pipeline. Refuse
        # input augmentation that would make one frame have different features
        # depending on which training sample happens to request it.
        allowed = {'LoadSparseRadar','LoadOccupancy','OccDefaultFormatBundle3D','Collect3D'}
        for transform in kwargs.get('pipeline', []):
            if transform['type'] not in allowed:
                raise ValueError('Cartesian cache needs augmentation-consistent radar inputs; '
                                 f'unsupported pipeline transform {transform["type"]}')
        super().__init__(**kwargs)
        if self.frame_nums != 4:
            raise ValueError('Cartesian KNN dataset requires frame_nums=4')

    def _build_sequence_indices(self):
        indices = [None]*len(self.data_infos)
        valid = np.zeros((len(indices), self.frame_nums), dtype=bool)
        offsets = np.tile(np.arange(-self.frame_nums+1, 1), (len(indices),1))
        # Break at missing frame orders instead of pretending row neighbors
        # across a subset gap are consecutive t-1/t-2/t-3 frames.
        for group in continuous_groups(self.data_infos):
            for position, current in enumerate(group):
                rows = []
                for slot, p in enumerate(range(position-self.frame_nums+1, position+1)):
                    rows.append(group[max(0,p)])
                    valid[current,slot] = p >= 0
                indices[current] = rows
        return indices, valid, offsets

    def _attach_temporal_payload(self, example, index):
        example = super()._attach_temporal_payload(example, index)
        infos = [self.data_infos[i] for i in self.sequence_indices[index]]
        keys = []
        for info in infos:
            path = Path(info.get('sparse_radar_path') or info['radar_path']).resolve()
            stat = path.stat()
            source = (str(path),stat.st_size,stat.st_mtime_ns)
            keys.append(hashlib.sha256(json.dumps(source).encode()).hexdigest())
        example['cartesian_meta'] = DataContainer(dict(
            scene=self._scene_id(infos[-1]), order=self._order_in_scene(infos[-1]),
            frame_keys=keys, clip=None), cpu_only=True)
        return example

    def __getitem__(self, index):
        clip = None
        if isinstance(index, tuple):
            index, epoch, chunk, position, length = index
            clip = dict(token=(int(epoch),int(chunk)), position=int(position), length=int(length))
        # Avoid the parent random-refetch path: changing the frame would break
        # the sampler's chronological and accumulation contract.
        if self.test_mode:
            example = self.prepare_test_data(index)
        else:
            example = self.prepare_train_data(index)
        if example is None:
            raise RuntimeError('Cartesian clip sample was filtered; random refetch would break temporal order')
        if clip is not None:
            if 'cartesian_meta' not in example:
                # Supports a fully disabled model/current-only data path too.
                example['cartesian_meta'] = DataContainer(dict(clip=clip), cpu_only=True)
            else:
                example['cartesian_meta'].data['clip'] = clip
        return example


@SAMPLER.register_module()
class CartesianClipSampler(Sampler):
    def __init__(self, dataset, samples_per_gpu=1, num_replicas=1, rank=0, seed=42,
                 whole_sequence=False, **kwargs):
        if samples_per_gpu != 1 or num_replicas != 1 or rank != 0:
            raise ValueError('Cartesian clip training currently supports one GPU, samples_per_gpu=1')
        self.dataset, self.seed, self.epoch = dataset, int(seed or 0), 0
        groups = continuous_groups(dataset.data_infos)
        self.clips = (groups if whole_sequence else
                      [group[start:start+dataset.clip_length] for group in groups
                       for start in range(0,len(group),dataset.clip_length)])

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        order = np.random.RandomState(self.seed+self.epoch).permutation(len(self.clips))
        for chunk in order:
            clip = self.clips[chunk]
            for position, index in enumerate(clip):
                yield (index, self.epoch, int(chunk), position, len(clip))


@HOOKS.register_module()
class CartesianClipOptimizerHook(OptimizerHook):
    """Average per-frame losses; backward now, step only at actual clip end."""
    def __init__(self, clip_length=8, **kwargs):
        super().__init__(**kwargs)
        self.clip_length = int(clip_length)
        self._active = None

    @staticmethod
    def _model(runner):
        return getattr(runner.model, 'module', runner.model)

    def before_run(self, runner):
        model = self._model(runner)
        if not hasattr(model, 'clear_cartesian_cache'):
            raise ValueError('CartesianClipOptimizerHook requires RadarOccCartesianTemporal')
        if isinstance(runner.optimizer, dict):
            raise ValueError('Cartesian clip hook expects a single optimizer')
        runner.optimizer.zero_grad(set_to_none=True)
        model.clear_cartesian_cache()

    def before_train_epoch(self, runner):
        if self._active is not None:
            raise RuntimeError('Unfinished Cartesian clip at epoch boundary')
        self._model(runner).clear_cartesian_cache()

    def before_train_iter(self, runner):
        self._begin_frame(runner, max_length=self.clip_length)

    def _begin_frame(self, runner, max_length=None):
        meta = sample_metadata(runner.data_batch.get('cartesian_meta'))
        clip = meta.get('clip')
        if clip is None:
            raise ValueError('Use CartesianClipSampler through tools/dist_train.sh ... 1; '
                             'random frame sampling cannot reuse a training feature cache safely')
        token = tuple(clip['token'])
        length, position = clip['length'], clip['position']
        if not (1 <= length and 0 <= position < length) or (max_length is not None and length > max_length):
            raise ValueError('Invalid Cartesian clip position/length')
        if position == 0:
            if self._active is not None:
                raise RuntimeError('A new clip arrived before the previous clip ended')
            runner.optimizer.zero_grad(set_to_none=True)
            self._model(runner).clear_cartesian_cache()
            self._active = (token, length, 0)
        if self._active != (token,length,position):
            raise RuntimeError('Cartesian frames must be delivered consecutively inside each clip')
        self._clip = clip

    def after_train_iter(self, runner):
        length, position = self._clip['length'], self._clip['position']
        loss = runner.outputs['loss']/length
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError('Nonfinite Cartesian clip loss')
        loss.backward()
        if position+1 == length:
            if self.grad_clip is not None:
                norm = self.clip_grads(runner.model.parameters())
                if norm is not None:
                    runner.log_buffer.update({'grad_norm':float(norm)}, runner.outputs['num_samples'])
            runner.optimizer.step()
            runner.optimizer.zero_grad(set_to_none=True)
            self._model(runner).clear_cartesian_cache()
            self._active = None
        else:
            self._active = (tuple(self._clip['token']),length,position+1)

    def after_train_epoch(self, runner):
        if self._active is not None:
            raise RuntimeError('The sampler ended in the middle of a Cartesian clip')


@HOOKS.register_module()
class CartesianFrameOptimizerHook(CartesianClipOptimizerHook):
    """One update/frame; keep detached sliding history across parameter updates.

    The same hook also supports cache_mode=off for a matched fresh-history
    control. Neither mode averages eight frames or retains any history graph.
    """
    def before_run(self, runner):
        super().before_run(runner)
        model = self._model(runner)
        if model.cache_mode not in ('sliding', 'off') or not model.detach_history:
            raise ValueError('Frame optimizer requires sliding/off cache and detached history')

    def before_train_iter(self, runner):
        self._begin_frame(runner)

    def after_train_iter(self, runner):
        if not torch.isfinite(runner.outputs['loss'].detach()):
            raise FloatingPointError('Nonfinite Cartesian frame loss')
        # Standard MMCV zero_grad/backward/clip/step, without cache clearing.
        OptimizerHook.after_train_iter(self, runner)
        length, position = self._clip['length'], self._clip['position']
        self._active = (None if position+1 == length else
                        (tuple(self._clip['token']), length, position+1))

    def after_train_epoch(self, runner):
        super().after_train_epoch(runner)
        self._model(runner).clear_cartesian_cache()


@HOOKS.register_module()
class CartesianSlidingAccumOptimizerHook(CartesianFrameOptimizerHook):
    """Average consecutive frames while keeping sliding history across updates."""
    def __init__(self, accumulation_steps=8, **kwargs):
        super().__init__(**kwargs)
        if int(accumulation_steps) != accumulation_steps or accumulation_steps < 1:
            raise ValueError('accumulation_steps must be a positive integer')
        self.accumulation_steps = int(accumulation_steps)

    def after_train_iter(self, runner):
        length, position = self._clip['length'], self._clip['position']
        start = position // self.accumulation_steps * self.accumulation_steps
        count = min(self.accumulation_steps, length-start)
        loss = runner.outputs['loss']/count
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError('Nonfinite Cartesian accumulated loss')
        loss.backward()
        if position+1 == start+count:
            if self.grad_clip is not None:
                norm = self.clip_grads(runner.model.parameters())
                if norm is not None:
                    runner.log_buffer.update({'grad_norm':float(norm)}, runner.outputs['num_samples'])
            runner.optimizer.step()
            runner.optimizer.zero_grad(set_to_none=True)
        self._active = (None if position+1 == length else
                        (tuple(self._clip['token']), length, position+1))
