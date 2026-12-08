"""Distance-weighted CE: physical X, original CE parity, and real-head gradients."""
import importlib
import math
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F
from mmcv import Config
from mmdet.models import HEADS

importlib.import_module('temporal.experiments_v2.plugin')
from projects.occ_plugin.occupancy.dense_heads.occ_head_fp16 import OccHead
from projects.occ_plugin.utils.semkitti import CE_ssc_loss


ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (0., -25.6, -2.6, 51.2, 25.6, 3.)


class DistanceWeightedCETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)

    @staticmethod
    def head(**kwargs):
        options = dict(in_channels=[8], out_channel=3,
                       norm_cfg=dict(type='GN', num_groups=1),
                       point_cloud_range=BOUNDS, final_occ_size=[4, 3, 2])
        options.update(kwargs)
        return OccHead(**options)

    def test_default_and_zero_match_original_value_and_gradient_exactly(self):
        target = torch.arange(24).reshape(1, 4, 3, 2).remainder(3)
        target[0, 0, 0, 0] = 255
        for weights in (None, torch.tensor([.1, .7, 1.3], dtype=torch.float64)):
            reference = torch.randn(1, 3, 4, 3, 2, dtype=torch.float64, requires_grad=True)
            expected = F.cross_entropy(reference, target, weight=weights, ignore_index=255)
            expected_grad, = torch.autograd.grad(expected, reference)
            for options in ({}, dict(distance_lambda=0., point_cloud_range=BOUNDS)):
                logits = reference.detach().clone().requires_grad_()
                actual = CE_ssc_loss(logits, target, weights, **options)
                actual_grad, = torch.autograd.grad(actual, logits)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_weighted_mean_matches_independent_voxel_oracle(self):
        # Non-square grid, two batches, nonzero X origin, and ignored voxels.
        bounds = (2., -3., -1., 10., 3., 1.)
        labels = torch.arange(48).reshape(2, 4, 3, 2).remainder(3)
        labels[0, 3, 1, 0] = 255
        for weights in (None, torch.tensor([.2, .8, 1.7], dtype=torch.float64)):
            logits = torch.randn(2, 3, 4, 3, 2, dtype=torch.float64, requires_grad=True)
            numerator, denominator = logits.sum() * 0, 0.
            for b, x, y, z in torch.cartesian_prod(
                    torch.arange(2), torch.arange(4), torch.arange(3), torch.arange(2)).tolist():
                label = int(labels[b, x, y, z])
                if label == 255:
                    continue
                physical_x = 2. + (x + .5) * 2.
                weight = (1 + .5 * (physical_x / 10.)**2)
                weight *= 1. if weights is None else float(weights[label])
                numerator = numerator - weight * logits[b, :, x, y, z].log_softmax(0)[label]
                denominator += weight
            expected = numerator / denominator
            actual = CE_ssc_loss(logits, labels, weights, distance_lambda=.5,
                                 point_cloud_range=bounds)
            torch.testing.assert_close(actual, expected)
            actual_grad, = torch.autograd.grad(actual, logits, retain_graph=True)
            expected_grad, = torch.autograd.grad(expected, logits)
            torch.testing.assert_close(actual_grad, expected_grad)

    def test_far_error_has_more_gradient_even_after_dynamic_normalization(self):
        labels = torch.ones(1, 4, 2, 1, dtype=torch.long)
        norms = []
        for strength in (0., .5):
            logits = torch.zeros(1, 3, 4, 2, 1, requires_grad=True)
            loss = CE_ssc_loss(logits, labels, distance_lambda=strength,
                               point_cloud_range=BOUNDS)
            used = loss / loss.detach().abs().clamp_min(1e-3)
            used.backward()
            norms.append(logits.grad.abs().sum(dim=(0, 1, 3, 4)))
        self.assertAlmostEqual(float(norms[0][-1] / norms[0][0]), 1.)
        expected = (1 + .5 * (.875**2)) / (1 + .5 * (.125**2))
        self.assertAlmostEqual(float(norms[1][-1] / norms[1][0]), expected, places=6)
        self.assertGreater(float(norms[1][-1]), float(norms[1][0]))

    def test_ignored_voxels_have_zero_gradient_and_do_not_change_loss(self):
        logits = torch.randn(1, 3, 4, 3, 2, requires_grad=True)
        labels = torch.ones(1, 4, 3, 2, dtype=torch.long)
        labels[:, -1] = 255
        before = CE_ssc_loss(logits, labels, distance_lambda=.5, point_cloud_range=BOUNDS)
        changed = logits.detach().clone()
        changed[:, :, -1] = torch.randn_like(changed[:, :, -1]) * 100
        after = CE_ssc_loss(changed, labels, distance_lambda=.5, point_cloud_range=BOUNDS)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        before.backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad[:, :, -1])), 0)
        for strength in (0., .5):
            logits = torch.randn(1, 3, 4, 3, 2, requires_grad=True)
            ignored = torch.full((1, 4, 3, 2), 255)
            loss = CE_ssc_loss(logits, ignored, distance_lambda=strength,
                               point_cloud_range=BOUNDS)
            loss.backward()
            self.assertEqual(float(loss), 0.)
            self.assertEqual(int(torch.count_nonzero(logits.grad)), 0)

    def test_weighted_reduction_does_not_overflow_half_precision(self):
        logits = torch.zeros(1, 3, 128, 128, 14, dtype=torch.float16, requires_grad=True)
        labels = torch.ones(1, 128, 128, 14, dtype=torch.long)
        loss = CE_ssc_loss(logits, labels, torch.ones(3, dtype=torch.float16),
                           distance_lambda=.5, point_cloud_range=BOUNDS)
        self.assertEqual(loss.dtype, torch.float32)
        self.assertAlmostEqual(float(loss), math.log(3), places=5)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_real_head_changes_only_ce_and_preserves_checkpoint_keys(self):
        baseline, weighted = self.head(), self.head(ce_distance_lambda=.5)
        self.assertEqual(baseline.ce_distance_lambda, 0.)
        weighted.load_state_dict(baseline.state_dict(), strict=True)
        logits = torch.randn(1, 3, 4, 3, 2, requires_grad=True)
        labels = torch.arange(24).reshape(1, 4, 3, 2).remainder(3)
        labels[0, 1, 0, 0] = 255
        old = baseline.loss_voxel(logits, labels, 'probe')
        new = weighted.loss_voxel(logits, labels, 'probe')
        torch.testing.assert_close(old['loss_voxel_ce_probe'], F.cross_entropy(
            logits, labels, weight=baseline.class_weights.type_as(logits), ignore_index=255),
            rtol=0, atol=0)
        self.assertNotEqual(float(old['loss_voxel_ce_probe']), float(new['loss_voxel_ce_probe']))
        self.assertEqual(set(old), set(new))
        for key in old:
            if key != 'loss_voxel_ce_probe':
                torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
        sum(new.values()).backward()
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))

    def test_centerformer_config_accepts_cli_override_in_actual_registry(self):
        config = Config.fromfile(str(ROOT/'temporal/experiments_v2/configs/centerformer.py'))
        self.assertEqual(config.model.pts_bbox_head.ce_distance_lambda, 0.)
        config.merge_from_dict({'model.pts_bbox_head.ce_distance_lambda': .5})
        head = HEADS.build(config.model.pts_bbox_head)
        self.assertIsInstance(head, OccHead)
        self.assertEqual(head.ce_distance_lambda, .5)
        self.assertEqual(config.model.p0_temporal_cfg.method, 'centerformer')

    def test_invalid_settings_fail_early(self):
        logits = torch.zeros(1, 3, 4, 2, 1)
        labels = torch.ones(1, 4, 2, 1, dtype=torch.long)
        for value in (-.5, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                self.head(ce_distance_lambda=value)
            with self.assertRaises(ValueError):
                CE_ssc_loss(logits, labels, distance_lambda=value, point_cloud_range=BOUNDS)
        with self.assertRaises(ValueError):
            self.head(ce_distance_lambda=.5, cascade_ratio=2)
        for bounds in (None, [0, 1], [-1, -2, -3, 10, 2, 3], [0, 0, 0, 0, 1, 1]):
            with self.assertRaises(ValueError):
                CE_ssc_loss(logits, labels, distance_lambda=.5, point_cloud_range=bounds)


if __name__ == '__main__':
    unittest.main()
