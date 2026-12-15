"""Opt-in Cartesian KNN; the existing P0 and single-frame configs are unchanged.

Single GPU, one current frame per iteration. Average eight supervised frames
per optimizer step, keeping prefix weights fixed inside each clip. See
temporal/cartesian/README.md for the changed training protocol and cache scope.
"""
_base_ = ['../base.py']

model = dict(
    type='RadarOccCartesianTemporal',
    temporal_cfg=None,
    cartesian_temporal_cfg=dict(
        channels=144, embed_dims=256, num_heads=4,
        grid_shape=(128,128,14),
        point_cloud_range=(0.,-25.6,-2.6,51.2,25.6,3.),
        neighbors_per_frame=8, radius_m=2., chunk_size=1024,
        time_scale_frames=3., max_log_correction=.5,
        checkpoint_chunks=True, enabled=True,
        history_frames=3, detach_history=True,
        cache_mode='clip', deterministic_prefix=True))

data = dict(
    samples_per_gpu=1, workers_per_gpu=0,
    shuffler_sampler=dict(type='CartesianClipSampler'),
    train=dict(type='CartesianTemporalDataset',current_only=False,clip_length=8),
    val=dict(type='CartesianTemporalDataset',current_only=False,clip_length=8),
    test=dict(type='CartesianTemporalDataset',current_only=False,clip_length=8))

optimizer_config = dict(_delete_=True, type='CartesianClipOptimizerHook',
                        clip_length=8, grad_clip=dict(max_norm=35,norm_type=2))
work_dir = 'work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn'
