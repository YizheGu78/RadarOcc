"""Full official temporal train/val split; six-epoch Cartesian KNN experiment."""
_base_ = ['./cartesian_knn.py']
data = dict(
    train=dict(ann_file='data/annotations/kradar_dict_train_official_temporal_doppler8.pkl'),
    val=dict(ann_file='data/annotations/kradar_dict_val_official_temporal_doppler8.pkl'),
    test=dict(ann_file='data/annotations/kradar_dict_val_official_temporal_doppler8.pkl'))
runner = dict(type='EpochBasedRunner',max_epochs=6)
work_dir = 'work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn_full_6ep'
