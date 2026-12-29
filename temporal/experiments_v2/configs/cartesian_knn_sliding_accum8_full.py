"""Sliding detached history, eight-frame gradient averaging, full/10ep."""
_base_ = ['./cartesian_knn_sliding_full.py']
optimizer_config = dict(
    _delete_=True, type='CartesianSlidingAccumOptimizerHook',
    accumulation_steps=8, grad_clip=dict(max_norm=35, norm_type=2))
runner = dict(type='EpochBasedRunner', max_epochs=10)
work_dir = 'work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn_sliding_accum8_full_10ep'
