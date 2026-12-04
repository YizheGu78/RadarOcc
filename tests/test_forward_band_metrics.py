"""CPU tests of real histogram, evaluator and single/DDP collection code."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
from types import MethodType
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT/path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load_file('band_metric_util', 'projects/occ_plugin/utils/metric_util.py')
formatting = load_file('band_formatting', 'projects/occ_plugin/utils/formating.py')


def extract_function(path, name, namespace, class_name=None):
    tree = ast.parse((ROOT/path).read_text())
    nodes = tree.body
    if class_name:
        nodes = next(n.body for n in nodes if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


class ForwardBandTest(unittest.TestCase):
    def test_detector_reports_bands_without_changing_original_counts(self):
        import copy
        path = 'projects/occ_plugin/occupancy/detectors/radarocc_self_small.py'
        ns = dict(torch=torch, np=np, copy=copy,
                  forward_band_histograms=metrics.forward_band_histograms)
        extract_function(path, 'fast_hist', ns)
        evaluate = extract_function(path, 'evaluation_semantic', ns, 'RadarOcc_small')
        simple_test = extract_function(path, 'simple_test', ns, 'RadarOcc_small')
        gt = torch.zeros((1, 128, 128, 14), dtype=torch.long)
        gt[:, 32, 32, 0] = 2
        gt[:, 0, 0, 0] = 255
        pred = torch.zeros((1, 3, 128, 128, 14))
        pred[:, 0] = 1.
        pred[:, 2, 32, 32, 0] = 2.
        model = SimpleNamespace(record_time=False, empty_idx=0,
            extract_feat=lambda **kw: (None, None, None, None),
            pts_bbox_head=lambda **kw: dict(output_voxels=[pred], output_voxels_fine=None))
        model.evaluation_semantic = MethodType(evaluate, model)
        expected = model.evaluation_semantic(pred, gt, 'SSC')
        result = simple_test(model, [], gt_occ=gt, sparse_radar=None)
        for key, counts in zip(('SSC_metric', 'SSC_metric_1', 'SSC_metric_2'), expected):
            np.testing.assert_array_equal(result[key], counts)
        self.assertEqual(result['SSC_mid_metric'][2, 2], 1)
        np.testing.assert_array_equal(result['SSC_near_metric'], expected[2])
        np.testing.assert_array_equal(result['SSC_y_profile_metric'].sum((0, 1)), expected[0])

    def test_rectangle_shell_boundaries_side_wings_and_conservation(self):
        gt = np.zeros((128, 128, 14), dtype=np.uint8)
        pred = gt.copy()
        # Side wings at X<12.8 belong to mid/far rather than being dropped.
        for x, y, label in [(31, 48, 1), (32, 32, 2), (63, 95, 2), (64, 127, 1),
                             (0, 47, 2), (0, 80, 2), (32, 31, 2), (32, 96, 2)]:
            gt[x, y, 0] = label
            pred[x, y, 0] = label
        gt[0, 48, 0] = 255
        original = gt.copy()
        counts = metrics.forward_band_histograms(pred, gt)
        self.assertEqual(counts['SSC_near_metric'][1, 1], 1)
        self.assertEqual(counts['SSC_mid_metric'][2, 2], 4)
        self.assertEqual(counts['SSC_far_metric'][1, 1], 1)
        self.assertEqual(counts['SSC_far_metric'][2, 2], 2)
        self.assertEqual(sum(counts[f'SSC_{b}_metric'].sum() for b, _, _ in metrics.X_IOU_BANDS),
                         gt.size-1)
        np.testing.assert_array_equal(sum(counts[f'SSC_{b}_metric'] for b, _, _ in metrics.X_IOU_BANDS),
                                      metrics.fast_hist(pred, gt, 3))
        profiles = counts['SSC_y_profile_metric']
        np.testing.assert_array_equal(profiles[0,48:80].sum(0), counts['SSC_near_metric'])
        np.testing.assert_array_equal(profiles[:2,32:96].sum((0,1))-counts['SSC_near_metric'],
                                      counts['SSC_mid_metric'])
        np.testing.assert_array_equal(profiles.sum((0,1))-profiles[:2,32:96].sum((0,1)),
                                      counts['SSC_far_metric'])
        np.testing.assert_array_equal(profiles.sum((0,1)), metrics.fast_hist(pred, gt, 3))
        np.testing.assert_array_equal(gt, original)

    def test_offline_subtraction_matches_direct_mask_counts(self):
        rng = np.random.default_rng(42)
        gt = rng.integers(0, 3, size=(128,128,14))
        pred = rng.integers(0, 3, size=gt.shape)
        gt[::7,::5,::3] = 255
        direct = metrics.forward_band_histograms(pred, gt)
        saved = {}
        for kind, n in [('SC',2), ('SSC',3)]:
            p = (pred != 0).astype(int) if kind == 'SC' else pred
            g = np.where(gt == 255, 255, (gt != 0).astype(int)) if kind == 'SC' else gt
            for suffix,xs,ys in [('_2',slice(0,32),slice(48,80)),
                                 ('_1',slice(0,64),slice(32,96)),
                                 ('',slice(0,128),slice(0,128))]:
                saved[kind+'_metric'+suffix] = metrics.fast_hist(p[xs,ys],g[xs,ys],n)
        offline = metrics.nested_roi_shell_histograms(saved)
        for key in offline:
            np.testing.assert_array_equal(offline[key], direct[key])
        saved['SSC_metric_1'] = np.zeros((3,3), dtype=int)
        with self.assertRaises(ValueError):
            metrics.nested_roi_shell_histograms(saved)

    def test_empty_class_and_dataset_weighting(self):
        evaluate = extract_function('projects/occ_plugin/datasets/nuscenes_occ_dataset.py',
            'evaluate', dict(np=np, X_IOU_BANDS=metrics.X_IOU_BANDS, X_IOU_Y_HALF=metrics.X_IOU_Y_HALF,
                            cm_to_ious=formatting.cm_to_ious,
                            format_SC_results=formatting.format_SC_results,
                            format_SSC_results=formatting.format_SSC_results), 'NuscOCCDataset')
        base = {'SC_metric': [np.eye(2)], 'SC_metric_1': [np.eye(2)],
                'SC_metric_2': [np.eye(2)], 'SSC_metric': [np.eye(3)],
                'SSC_metric_1': [np.eye(3)], 'SSC_metric_2': [np.eye(3)]}
        first = np.diag([20, 1, 1])
        second = np.array([[10, 0, 9], [0, 1, 0], [0, 0, 0]])
        base['SSC_near_metric'] = [first, second]
        base['SSC_far_metric'] = [np.diag([1, 0, 0])]
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(invalid='ignore'):
            values = evaluate(None, base)
        self.assertAlmostEqual(values['SSC_near_Foreground'], .1)
        self.assertAlmostEqual(values['SSC_near_mean'], .55)
        self.assertTrue(np.isnan(values['SSC_far_Foreground']))
        self.assertEqual(values['SSC_mean'], 1.)  # Existing checkpoint score.

    def test_single_and_distributed_collection(self):
        hist = metrics.forward_band_histograms(np.ones((128, 1, 1), dtype=int),
                                               np.ones((128, 1, 1), dtype=int))
        result = dict(hist, SC_metric=np.eye(2, dtype=int), SC_metric_1=np.eye(2, dtype=int),
                      SC_metric_2=np.eye(2, dtype=int), SSC_metric=np.eye(3, dtype=int),
                      SSC_metric_1=np.eye(3, dtype=int), SSC_metric_2=np.eye(3, dtype=int))
        class Model:
            def eval(self): pass
            def __call__(self, **kwargs): return result
        class Loader:
            dataset = [0, 1]
            def __iter__(self): return iter([{}, {}])
        ns = dict(torch=torch, X_IOU_KEYS=metrics.X_IOU_KEYS,
                  mmcv=SimpleNamespace(ProgressBar=lambda n: SimpleNamespace(update=lambda: None)),
                  get_root_logger=lambda: SimpleNamespace(info=lambda *a: None),
                  parameter_count_table=lambda model: '',
                  cm_to_ious=formatting.cm_to_ious,
                  format_SC_results=formatting.format_SC_results,
                  format_SSC_results=formatting.format_SSC_results,
                  get_dist_info=lambda: (0, 2), time=SimpleNamespace(sleep=lambda _: None),
                  collect_results_cpu=lambda local, size, tmpdir: local + local)
        path = 'projects/occ_plugin/occupancy/apis/test.py'
        single = extract_function(path, 'custom_single_gpu_test', ns)
        multi = extract_function(path, 'custom_multi_gpu_test', ns)
        with contextlib.redirect_stdout(io.StringIO()):
            one = single(Model(), Loader())
            two = multi(Model(), Loader(), tmpdir='/tmp/unused')
        for key in metrics.X_IOU_KEYS:
            np.testing.assert_array_equal(sum(one[key]), 2*hist[key])
            np.testing.assert_array_equal(sum(two[key]), 4*hist[key])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'epoch_001.npz'
            metrics.save_occupancy_histograms(p, two)
            with np.load(p) as saved:
                np.testing.assert_array_equal(saved['SSC_mid_metric'], 4*hist['SSC_mid_metric'])
                self.assertEqual(saved['band_protocol'].item(), 'nested_roi_shells_v1')


if __name__ == '__main__':
    unittest.main()
