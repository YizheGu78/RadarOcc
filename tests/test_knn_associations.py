from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from temporal.experiments_v2.registry import CONVENTION
from tools.temporal.knn_associations import AssociationRecorder, memberships, shells


def recorder(bias=True):
    plugin = SimpleNamespace(mode='ego_attention', query_budget=None, power_mask_enabled=False,
        alignment_cfg=dict(radar_to_lidar=np.eye(4)), geometry=SimpleNamespace(coordinate_convention=CONVENTION),
        fusion=SimpleNamespace(selector=None, k=1), recorder=None, guidance=SimpleNamespace(attention=bias))
    infos = [dict(scene_id=1, order_in_scene=i, occ_frame_idx=i+20) for i in range(4)]
    return AssociationRecorder(plugin, SimpleNamespace(frame_nums=4, occ_root='unused', data_infos=infos))


def test_history_ids_and_joint_mass():
    rec = recorder()
    # Box order changes, token 7 is the same moving object throughout.
    def annotation(path, idx):
        x = idx-20+3
        boxes = np.array([[x, 0, -1, 1, 1, 2, 0], [10, 0, -1, 1, 1, 2, 0]])
        order = [0, 1] if idx%2 else [1, 0]
        return boxes[order], np.array(['7', '9'])[order], None

    xyz = np.array([[[i+3, 0, 0], [10, 0, 0], [8, 0, 0]] for i in range(4)])
    rec.record(xyz[None], np.ones((1, 4), bool))
    ids = torch.tensor([[0, 4, 8], [1, 4, 7], [2, 5, 8]])
    valid = torch.tensor([[1, 1, 1], [0, 0, 0], [1, 1, 1]], dtype=torch.bool)
    weights = torch.tensor([[.2, .4], [.4, .6], [.4, 0.]]).expand(3, -1, -1)
    for sl in (slice(0, 1), slice(1, 3)):
        rec.capture(ids[sl], valid[sl], weights[sl], torch.full_like(weights[sl], 1/3))
    with patch('tools.temporal.knn_associations.load_box_annotation', side_effect=annotation):
        rec.update(torch.arange(4)[None])
    assert rec.coverage['no_neighbor_queries'] == 1
    assert rec.coverage['scored_queries'] == 1
    rows = list(rec.rows())
    assert len(rows) == 16
    full = rows[-1]
    assert set(full) == {'region', 'history', 'same_rate', 'same_attention', 'delta_false'}
    assert full['same_rate'] == pytest.approx(1/3)
    assert full['same_attention'] == pytest.approx(.3)
    assert full['delta_false'] == pytest.approx(.7 - 2/3)
    for key in ('same_attention', 'delta_false'):
        assert sum(r[key] for r in rows[-4:-1]) == pytest.approx(full[key])
    assert rows[7]['same_rate'] is None
    assert not rec.chunks


def test_boundaries_ambiguity_and_missing_bias():
    xyz = np.array([[1, 6.4, 0], [12.8, 0, 0], [25.6, 0, 0], [51.2, 0, 0],
                    [0, -6.4, -2.6], [1, 0, 3]])
    np.testing.assert_array_equal(shells(xyz), [1, 1, 2, -1, 0, -1])
    boxes = np.array([[1, 0, -1, 1, 1, 2, 0], [2, 0, -1, 1, 1, 2, 0]])
    labels = memberships([np.array([[1, 0, 0], [2, 0, 0]])], [boxes], [np.array(['1', '1'])])
    assert (labels == -2).all()
    rec = recorder(False)
    rec.record(xyz[None], np.array([[False, True, True, True]]))
    rec.update(None)
    assert rec.coverage['complete_frames'] == 0
    rec.accumulate(np.array([0]), np.array([3]), np.array([[3, 0, -1]]),
                   np.array([[True, False, False]]), np.array([[1., 0., 0.]]), None)
    full = list(rec.rows())[-1]
    assert full['delta_false'] is None
    assert full['same_rate'] == 1
