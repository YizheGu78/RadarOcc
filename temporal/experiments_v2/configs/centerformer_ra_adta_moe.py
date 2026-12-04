"""Two existing temporal experts, one shared RadarOcc; scratch joint training."""
_base_ = ['../base.py']

model = dict(
    type='RadarOccP0Temporal',
    temporal_cfg=None,
    p0_temporal_cfg=dict(
        method='centerformer_ra_adta_moe',
        bins_path='data/K-Radar-official-meta/resources/info_arr.mat',
        coordinate_convention='kradar_physical_v2',
        frame_nums=4,
        # Match the T10 CenterFormer expert. This calls CenterFormerP0;
        # attention, alignment and rasterization are not reimplemented here.
        centerformer=dict(
            channels=32, chunk_size=1024,
            bev_bounds=(-4.0, -64.0, 84.0, 64.0), cell_size=0.8,
            height_bounds=(-4.0, 8.0), height_cell_size=1.0,
            checkpoint_chunks=True, max_log_correction=0.5,
            time_scale_frames=3.0, heads=4, points=4),
        # Match the T12 TemporalPlugin(mode='ra_adta') attention settings.
        ra_adta=dict(
            channels=8, embed_dims=32, num_heads=4,
            sampling_points_per_head=2, candidate_pool_size=8,
            search_mode='anisotropic_knn', alpha_range=3.0,
            alpha_azimuth=3.0, alpha_elevation=3.0,
            min_angular_scale_m=0.25, offset_bound=0.5,
            temperature=0.5, interpolation_cutoff=2.0,
            chunk_size=512, search_chunk_size=1024,
            checkpoint_chunks=True, time_scale_frames=3.0,
            max_log_correction=0.5),
        gate_hidden=32, gate_temperature=1.0,
        routing='soft', enabled=True, record_routing=False))

data = dict(train=dict(current_only=False), val=dict(current_only=False),
            test=dict(current_only=False))
work_dir = 'work_dirs/geometry_v2/projection_fixed_20261112/centerformer_ra_adta_moe'
