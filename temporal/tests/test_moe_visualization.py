"""CPU checks for faithful per-token gate visualization (no trained inference)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tools.temporal_vis.visualize_moe_routing import (
    load_checkpoint_weights, rasterize_weights, render, sequence_indices, token_statistics, validate_tokens)


class MoERoutingVisualizationTest(unittest.TestCase):
    @staticmethod
    def checkpoint_fixture():
        import torch
        model = torch.nn.Linear(2, 2)
        state = model.state_dict()
        for i, key in enumerate(('azimuth_indices', 'elevation_indices', 'range_indices')):
            value = torch.arange(6, dtype=torch.float32).reshape(2, 3) + i
            model.register_buffer(key, value, persistent=False)
            state[key] = value.clone()
        return model, state

    def test_checkpoint_accepts_only_identical_legacy_tables_and_preserves_input(self):
        import torch
        model, state = self.checkpoint_fixture()
        prefixed = {'module.'+key: value.clone() for key, value in state.items()}
        original_keys = set(prefixed)
        expected_weight = state['weight'].clone()
        with torch.no_grad():
            model.weight.zero_()
        verified = load_checkpoint_weights(model, prefixed)
        self.assertEqual(verified, ['azimuth_indices', 'elevation_indices', 'range_indices'])
        self.assertEqual(set(prefixed), original_keys)
        torch.testing.assert_close(model.weight, expected_weight)
        self.assertEqual(load_checkpoint_weights(model, model.state_dict()), [])

    def test_checkpoint_rejects_mismatched_interpolation_table(self):
        model, state = self.checkpoint_fixture()
        state['range_indices'][0, 0] += .01
        with self.assertRaisesRegex(RuntimeError, 'range_indices differs'):
            load_checkpoint_weights(model, state)

    def test_checkpoint_keeps_strict_checks_for_learned_parameters_and_extra_keys(self):
        import torch
        model, state = self.checkpoint_fixture()
        missing = dict(state)
        missing.pop('weight')
        with self.assertRaisesRegex(RuntimeError, 'Missing key'):
            load_checkpoint_weights(model, missing)
        extra = dict(state, unrelated_weight=torch.ones(1))
        with self.assertRaisesRegex(RuntimeError, 'Unexpected key'):
            load_checkpoint_weights(model, extra)
        wrong_shape = dict(state, weight=torch.ones(3, 3))
        with self.assertRaisesRegex(RuntimeError, 'size mismatch'):
            load_checkpoint_weights(model, wrong_shape)

    def test_grid_means_all_heights_and_leaves_unobserved_cells_empty(self):
        xyz = np.array([[.2, .2, -2.], [.7, .8, 8.], [1.5, .2, 0.]])
        weights = np.array([[.2, .8], [.8, .2], [.9, .1]])
        grid, counts, extent = rasterize_weights(xyz, weights, [0, 0, 2, 2], 1.)
        np.testing.assert_array_equal(counts, [[2, 1], [0, 0]])
        np.testing.assert_allclose(grid[0], [[.5, .5], [.9, .1]])
        self.assertTrue(np.isnan(grid[1]).all())
        self.assertEqual(extent, (0, 2, 0, 2))
        np.testing.assert_allclose(np.nansum(grid, axis=-1)[counts > 0], 1.)

    def test_routing_validation_rejects_bad_probabilities(self):
        xyz = np.zeros((2, 3))
        for bad in (np.array([[.3, .3], [.5, .5]]),
                    np.array([[1.1, -.1], [.5, .5]]),
                    np.array([[np.nan, .5], [.5, .5]]), np.zeros((2, 1))):
            with self.subTest(weights=bad.tolist()), self.assertRaises(ValueError):
                validate_tokens(xyz, bad)

    def test_original_token_statistics_do_not_claim_identical_or_cf_dominant_gates(self):
        weights = np.array([[.33, .67], [.38, .62], [.42, .58]])
        summary = token_statistics(weights)
        self.assertEqual(summary['tokens'], 3)
        self.assertEqual(summary['cf_larger_tokens'], 0)
        self.assertEqual(summary['ra_larger_tokens'], 3)
        self.assertEqual(summary['cf_min'], .33)
        self.assertEqual(summary['cf_max'], .42)
        self.assertGreater(summary['cf_std'], 0)

    def test_sequence_selects_exact_consecutive_orders_not_list_positions(self):
        infos = [dict(scene_id=3, order_in_scene=430),
                 dict(scene_id=1, order_in_scene=428),
                 dict(scene_id=3, order_in_scene=428),
                 dict(scene_id=3, order_in_scene=429)]
        self.assertEqual(sequence_indices(infos, 3, 428, 3), [2, 3, 0])
        with self.assertRaises(ValueError):
            sequence_indices(infos, 3, 428, 4)
        with self.assertRaises(ValueError):
            sequence_indices(infos+[infos[0]], 3, 428, 3)

    def test_render_sequence_keeps_fixed_color_scale_and_records_provenance(self):
        # A tiny labelled fixture tests rendering and animation only; no model
        # inference or accuracy claim is made from these synthetic numbers.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            camera = root/'camera.png'
            Image.new('RGB', (160, 90), 'gray').save(camera)
            rows = []
            for order, cf in [(428, .2), (429, .8)]:
                folder = root/'frames'/f'{order:06d}'
                folder.mkdir(parents=True)
                weights = np.array([[cf, 1-cf], [cf+.01, .99-cf]])
                np.savez_compressed(folder/'routing.npz', xyz=[[1., -1., 0.], [3., 1., 2.]],
                                    weights=weights, prediction_xyz=np.zeros((4, 4, 2), np.uint8))
                rows.append(dict(order=order, token=f'3_{order}', camera=str(camera),
                                 folder=str(folder.relative_to(root)), tokens=2,
                                 cf_mean=cf, ra_mean=1-cf, cf_std=0., entropy=.5,
                                 history_valid=[True]*4))
            manifest = dict(completed=True, scene=3, num_frames=2, epoch='synthetic fixture',
                            pc_range=[0, -2, -1, 4, 2, 1], frames=rows)
            (root/'manifest.json').write_text(json.dumps(manifest))
            render(root, cell_size=1., fps=2.)
            self.assertTrue((root/'index.html').is_file())
            self.assertTrue((root/'summary.csv').is_file())
            self.assertTrue((root/'token_details.html').is_file())
            self.assertTrue((root/'routing_tokens.gif').is_file())
            encoded = (root/'tokens_data.js').read_text()
            tokens = json.loads(encoded.removeprefix('window.MOE_TOKEN_DATA=').strip().removesuffix(';'))
            self.assertEqual(len(tokens['frames']), 2)
            # Every original token survives, in the same order, with XYZ +
            # two gates; no grid averaging or subsampling in this export.
            np.testing.assert_allclose(tokens['frames'][0]['xyz'], [1., -1., 0., 3., 1., 2.])
            np.testing.assert_allclose(tokens['frames'][0]['weights'], [.2, .8, .21, .79])
            np.testing.assert_allclose(tokens['limits'], [[.2, .81], [.19, .8]])
            self.assertIn('token_details.html', (root/'index.html').read_text())
            for row in rows:
                self.assertTrue((root/row['folder']/'token_weights.csv').is_file())
            settings = json.loads((root/'render_settings.json').read_text())
            self.assertEqual(settings['color_limits'], [0, 1])
            self.assertEqual(settings['empty_cells'], 'transparent')
            with Image.open(root/'routing.gif') as clip:
                self.assertEqual(clip.n_frames, 2)
            for row in rows:
                self.assertTrue((root/row['folder']/'panel.png').is_file())
            manifest['completed'] = False
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                render(root)


if __name__ == '__main__':
    unittest.main()
