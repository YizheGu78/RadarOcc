"""CPU checks for faithful per-token gate visualization (no trained inference)."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from tools.temporal_vis.visualize_moe_routing import (
    rasterize_weights, render, sequence_indices, validate_tokens)


class MoERoutingVisualizationTest(unittest.TestCase):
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
                weights = np.array([[cf, 1-cf], [cf, 1-cf]])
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
