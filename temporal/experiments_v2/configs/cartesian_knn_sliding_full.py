"""Approximate streaming: one update/frame, detached stale history, full/6ep.

Whole continuous sequences are shuffled; frames within a sequence are ordered.
Only raw pre-fusion Cartesian features are retained, never an autograd graph.
"""
_base_ = ['./cartesian_knn_full.py']
model = dict(cartesian_temporal_cfg=dict(cache_mode='sliding'))
data = dict(shuffler_sampler=dict(whole_sequence=True))
optimizer_config = dict(_delete_=True, type='CartesianFrameOptimizerHook',
                        grad_clip=dict(max_norm=35, norm_type=2))
work_dir = 'work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn_sliding_full_6ep'
