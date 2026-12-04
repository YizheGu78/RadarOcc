"""CPU checks for real CenterFormer/RA-ADTA reuse at the shared P1 hook."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from temporal.centerformer.fusion import CenterFormerP0
from temporal.moe.fusion import CenterFormerRAADTAMoE
from temporal.temporal_plugin import TemporalPlugin


CONTINUOUS = [0, 1, 2, 6, 7]


class CenterFormerRAADTAMoETest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.tmp = tempfile.TemporaryDirectory()
        self.bins = str(Path(self.tmp.name) / 'bins.npz')
        # RA-ADTA derives physical spacings on all three axes.
        np.savez(self.bins, range_m=np.arange(1., 10.),
                 azimuth_rad=np.array([-.3, 0., .3]),
                 elevation_rad=np.array([-.2, 0., .2]))
        self.features = torch.rand(2, 4, 6, 8) + 1
        self.coords = torch.ones(2, 4, 6, 3)
        self.coords[..., 0] = torch.arange(1, 7)
        self.poses = torch.eye(4).repeat(2, 4, 1, 1)
        self.offsets = torch.tensor([[-3., -2., -1., 0.]]).repeat(2, 1)
        self.valid = torch.ones(2, 4, dtype=torch.bool)

    def tearDown(self):
        self.tmp.cleanup()

    def model(self, **kwargs):
        return CenterFormerRAADTAMoE(
            bins_path=self.bins, frame_nums=4, gate_hidden=8,
            centerformer=dict(channels=8, chunk_size=3,
                              bev_bounds=(-2., -4., 12., 4.), cell_size=1.,
                              height_bounds=(-3., 3.), height_cell_size=1.,
                              heads=2, points=2, checkpoint_chunks=True),
            ra_adta=dict(embed_dims=8, num_heads=2,
                         sampling_points_per_head=1, candidate_pool_size=4,
                         search_mode='anisotropic_knn', chunk_size=3,
                         search_chunk_size=4, checkpoint_chunks=True),
            **kwargs)

    def inputs(self, features=None, coords=None, valid=None):
        return dict(features=self.features if features is None else features,
                    coords=self.coords if coords is None else coords,
                    poses=self.poses, frame_offsets=self.offsets,
                    valid_mask=self.valid if valid is None else valid)

    @staticmethod
    def activate(model):
        """Use distinct nonzero expert corrections after identity initialization."""
        with torch.no_grad():
            model.centerformer.output.weight.normal_(std=.025)
            model.centerformer.output.bias.copy_(torch.tensor([.2, -.1, .1, -.2, .15]))
            model.ra_adta.fusion.output.weight.normal_(std=.025)
            model.ra_adta.fusion.output.bias.copy_(torch.tensor([-.2, .2, -.15, .1, -.1]))
            model.gate[-1].weight.normal_(std=.04)
            model.gate[-1].bias.copy_(torch.tensor([.35, -.35]))

    def test_real_experts_identity_and_descriptor_preservation(self):
        model = self.model(record_routing=True)
        self.assertIsInstance(model.centerformer, CenterFormerP0)
        self.assertIsInstance(model.ra_adta, TemporalPlugin)
        self.assertEqual(model.ra_adta.mode, 'ra_adta')
        self.assertEqual(model.centerformer.geometry.coordinate_convention,
                         'kradar_physical_v2')
        self.assertEqual(model.ra_adta.geometry.coordinate_convention,
                         'kradar_physical_v2')
        features = self.features.clone()
        features[..., 7] = 2.98e34
        before = features.clone()
        with patch.object(model.centerformer, 'forward', wraps=model.centerformer.forward) as cf:
            with patch.object(model.ra_adta, 'forward', wraps=model.ra_adta.forward) as ra:
                out, debug = model(**self.inputs(features=features))
        self.assertEqual(cf.call_count, 1)
        self.assertEqual(ra.call_count, 1)
        self.assertTrue(torch.equal(out, before[:, -1]))
        self.assertTrue(torch.equal(features, before))
        weights = debug['routing_weights']
        self.assertEqual(tuple(weights.shape), (2, 6, 2))
        self.assertFalse(weights.requires_grad)
        torch.testing.assert_close(weights, torch.full_like(weights, .5))
        self.assertTrue(all(isinstance(value, (bool, int, float))
                            for value in model.diagnostics.values()))

    def test_learned_soft_routing_equals_explicit_real_expert_blend(self):
        model = self.model(record_routing=True)
        self.activate(model)
        source = self.features.clone()
        out, debug = model(**self.inputs())
        cf, _ = model.centerformer(**self.inputs())
        ra, _ = model.ra_adta(**self.inputs())
        weights = debug['routing_weights']
        self.assertTrue(bool((weights > 0).all()))
        torch.testing.assert_close(weights.sum(-1), torch.ones(2, 6))
        self.assertGreater((weights[..., 0] - .5).abs().max().item(), .01)
        current = self.features[:, -1]
        expected = current.clone()
        expected[..., CONTINUOUS] = (
            current[..., CONTINUOUS]
            + weights[..., :1] * (cf[..., CONTINUOUS] - current[..., CONTINUOUS])
            + weights[..., 1:] * (ra[..., CONTINUOUS] - current[..., CONTINUOUS]))
        torch.testing.assert_close(out, expected)
        self.assertTrue(torch.equal(out[..., 3:6], current[..., 3:6]))
        self.assertTrue(torch.equal(self.features, source))

    def test_configured_routing_matches_each_existing_expert_and_mean(self):
        model = self.model(record_routing=True)
        self.activate(model)
        cf, _ = model.centerformer(**self.inputs())
        ra, _ = model.ra_adta(**self.inputs())
        current = self.features[:, -1]
        for routing, expected, cf_weight in (
                ('centerformer', cf, 1.), ('ra_adta', ra, 0.),
                ('mean', current + .5 * (cf - current) + .5 * (ra - current), .5)):
            with self.subTest(routing=routing):
                model.routing = routing
                with patch.object(model.centerformer, 'forward', wraps=model.centerformer.forward) as cf_call:
                    with patch.object(model.ra_adta, 'forward', wraps=model.ra_adta.forward) as ra_call:
                        out, debug = model(**self.inputs())
                self.assertEqual(cf_call.call_count, int(routing != 'ra_adta'))
                self.assertEqual(ra_call.call_count, int(routing != 'centerformer'))
                torch.testing.assert_close(out, expected)
                self.assertTrue(torch.equal(out[..., 3:6], current[..., 3:6]))
                torch.testing.assert_close(debug['routing_weights'][..., 0],
                                           torch.full((2, 6), cf_weight))

    def test_no_history_and_disabled_paths_connect_all_parameters(self):
        no_history = self.valid.clone()
        no_history[:, :-1] = False
        for enabled, valid in ((True, no_history), (False, self.valid)):
            with self.subTest(enabled=enabled):
                model = self.model(enabled=enabled)
                self.activate(model)
                out, debug = model(**self.inputs(valid=valid))
                self.assertTrue(torch.equal(out, self.features[:, -1]))
                self.assertFalse(debug['used_history'])
                out.sum().backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)

    def test_invalid_history_has_no_effect_and_batch_fallback_is_exact(self):
        model = self.model()
        self.activate(model)
        valid = self.valid.clone()
        valid[0, :-1] = False
        valid[1, :2] = False
        expected, _ = model(**self.inputs(valid=valid))
        changed_features = self.features.clone()
        changed_features[~valid] = 1e20
        changed_coords = self.coords.clone()
        changed_coords[~valid] = 0
        actual, _ = model(**self.inputs(features=changed_features,
                                       coords=changed_coords, valid=valid))
        self.assertTrue(torch.equal(actual[0], self.features[0, -1]))
        torch.testing.assert_close(actual, expected)

    def test_large_power_keeps_gate_and_both_expert_gradients_finite(self):
        model = self.model()
        self.activate(model)
        features = self.features.clone()
        features[..., 7] = 2.98e34
        source = features.clone()
        out, _ = model(**self.inputs(features=features))
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(torch.equal(out[..., 3:6], features[:, -1, :, 3:6]))
        self.assertTrue(torch.equal(features, source))
        # Squaring raw powers would overflow independently of the model.
        log_features = torch.sign(out[..., CONTINUOUS]) * torch.log1p(out[..., CONTINUOUS].abs()) / 80.
        log_features.square().mean().backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        for parameter in (model.gate[0].weight, model.gate[-1].weight,
                          model.centerformer.output.weight,
                          model.ra_adta.fusion.output.weight):
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_checkpointed_and_ordinary_expert_outputs_and_gradients_agree(self):
        model = self.model()
        self.activate(model)
        ordinary = copy.deepcopy(model)
        ordinary.centerformer.checkpoint_chunks = False
        ordinary.ra_adta.fusion.checkpoint_chunks = False
        actual, _ = model(**self.inputs())
        expected, _ = ordinary(**self.inputs())
        torch.testing.assert_close(actual, expected)
        actual.square().mean().backward()
        expected.square().mean().backward()
        ordinary_parameters = dict(ordinary.named_parameters())
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(parameter.grad, ordinary_parameters[name].grad,
                                       atol=2e-5, rtol=2e-4, msg=name)


if __name__ == '__main__':
    unittest.main()
