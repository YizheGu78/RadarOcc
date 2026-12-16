"""Sensor math, independent interventions and the actual P0 experiment matrix."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree
import torch

from temporal.core.doppler_guidance import DopplerGuidance, build_guidance
from temporal.core.doppler_box import guided_match, SparseScoreGrid
from temporal.core.ego_alignment import RadarBinGeometry
from temporal.core.learned_topk import BoxTopKSelector, PairRanker, save_ranker
from temporal.fusion.local_attention import LocalTemporalAttention
from temporal.fusion.ra_adta import RangeAwareDeformableTemporalAttention
from temporal.fusion.unaligned_memory import UnalignedMemoryTemporal
from temporal.fusion.box_z_p0 import BoxZP0Fusion
from tools.temporal.run_p0_doppler import MATRIX, build_config


class GuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        np.save(self.root/'d.npy', [-2., -1., 0., 1.])
        self.options = dict(doppler_bins=str(self.root/'d.npy'), bin_shift=2, sigma_mps=.25)
        self.raw = torch.rand(1, 4, 10, 8)+1
        self.raw[..., 3:6] = 2.
        self.raw[:, :-1, 8:, 3:6] = 0.
        self.r = torch.ones(1, 4, 10, dtype=torch.long)
        self.times = np.array([[1643295352.+i*.125 for i in range(4)]])
        self.frames = np.array([[True]*4])
        self.offset = np.array([[-3, -2, -1, 0]])
        self.xyz = np.zeros((1, 4, 10, 3))
        self.xyz[..., 0] = 10
        self.xyz[0, :-1, :, 0] += np.arange(10)*.02

    def motion(self, arm='ab'):
        return DopplerGuidance(**self.options, use_ranking='a' in arm, use_attention='b' in arm).prepare(
            self.raw, self.r, [9., 10., 10.5], self.times, self.frames)

    def test_decode_unsorted_power_wrap_and_invalid_peaks(self):
        model = DopplerGuidance(**self.options)
        raw = torch.tensor([[1.e38, 3.e38, 2.e38, 3., 1., 0., 0., 0.],
                            [1., 1., 0., 4., -1., 2., 0., 0.]])
        v, w = model.decode(raw)
        torch.testing.assert_close(v[0], torch.tensor([-1., 1., 0.]))
        torch.testing.assert_close(w[0], torch.tensor([1., 3., 2.])/6)
        self.assertEqual(float(w[1].sum()), 0)
        s = model.consistency(torch.tensor([13., -1.]), v, w)
        self.assertAlmostEqual(float(s[0]), (3+2*np.exp(-8)+np.exp(-32))/6, places=6)
        self.assertEqual(float(s[1]), 0.)
        top, _ = DopplerGuidance(**self.options, use_top3_peaks=False).decode(raw)
        self.assertEqual(float(top[0]), 1.)
        self.assertIsNone(build_guidance(dict(enabled=False, use_attention=True)))

    def test_seconds_and_unwarped_ranges_invalid_history(self):
        self.r[:, -1] = 2  # 0.5 m / 0.125 s = 4 m/s, one complete period.
        self.frames[0, 0] = False
        self.times[0, 0] = np.nan
        motion = self.motion()
        out = motion.score(0, [0], torch.tensor([[8, 18, 28]]))
        torch.testing.assert_close(out, torch.tensor([[0., np.exp(-32), 1.]], dtype=torch.float32))
        self.times[0, 2] = self.times[0, 3]
        with self.assertRaisesRegex(ValueError, 'before current'):
            self.motion()

    def test_learned_ranker_only_a_changes_top8_and_preserves_frozen_weights(self):
        path = self.root/'ranker.pth'
        save_ranker(path, PairRanker())
        selector = BoxTopKSelector(checkpoint=path, query_chunk_size=3)
        def run(motion):
            return selector(self.raw, self.xyz, self.frames, self.times, motion=motion)[0]
        base = run(None)
        np.testing.assert_array_equal(run(self.motion('b')), base)
        a = run(self.motion('a'))
        np.testing.assert_array_equal(a, run(self.motion('ab')))
        np.testing.assert_array_equal(a[0, 0].reshape(3, 8)[:, :2], [[8, 9], [18, 19], [28, 29]])
        self.assertFalse(any(p.requires_grad for p in selector.parameters()))

    def test_knn_and_ra_independent_changes_identity_and_gradients(self):
        # Give the unranked Top-8 a nonconstant bias across history frames.
        self.raw[:, 0, :, 3:6] = 0.
        geometry = RadarBinGeometry(np.arange(20), [-.1, 0., .1], [-.1, 0., .1])
        modules = [LocalTemporalAttention(search_k=64, chunk_size=4),
                   RangeAwareDeformableTemporalAttention(geometry, search_mode='anisotropic_knn',
                        search_pool_size=64, candidate_pool_size=8, chunk_size=4, checkpoint_chunks=True)]
        for module in modules:
            def run(arm):
                return module(self.raw, self.xyz, self.offset, self.frames,
                              motion=self.motion(arm) if arm else None)[0]
            self.assertTrue(torch.equal(run('ab'), self.raw[:, -1]))
            with torch.no_grad():
                module.output.weight.normal_(std=.1)
            base, a, b, ab = (run(arm) for arm in ('', 'a', 'b', 'ab'))
            for left, right in ((base, a), (base, b), (a, ab), (b, ab)):
                self.assertGreater(float((left-right).abs().max()), 1e-6)
            self.assertTrue(torch.equal(ab[..., 3:6], self.raw[:, -1, :, 3:6]))
            ab.sum().backward()
            self.assertGreater(float(module.q.weight.grad.abs().sum()), 0.)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters()))
            self.frames[0, :-1] = False
            self.assertTrue(torch.equal(run('ab'), self.raw[:, -1]))
            self.frames[:] = True

    def test_box_alias_corner_scores_and_duplicates(self):
        # Two returns in cell 0 have different spectra, cell 1 has one.
        coords = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0]])
        grid = SparseScoreGrid(coords, (2, 1, 1), 0)
        self.raw[0, 0, [0, 2], 3:6] = 0.
        position = torch.zeros(1, 1, 3, requires_grad=True)
        sampled = grid.sample(self.motion(), torch.tensor([0]), position, 1e-4)
        self.assertAlmostEqual(float(sampled), .75, places=6)
        sampled.sum().backward()
        self.assertAlmostEqual(float(position.grad[0, 0, 2]), .5, places=5)

    def test_box_ranking_respects_gates(self):
        region = dict(center=np.array([10., 0., 0.]), box_size=np.ones(3), support_point_ids=np.arange(3))
        def candidate(i, x):
            center = np.array([x, 0., 0.])
            return dict(id=i, aligned_center=center, aligned_size=np.ones(3),
                        tree=cKDTree(center[None]), ids=np.array([i]))
        options = [candidate(0, 10.), candidate(8, 10.1), candidate(9, 12.)]
        args = (region, options, self.xyz[0, -1])
        self.assertEqual(guided_match(*args, self.motion('a'), 2, 1., 1.)['id'], 8)
        self.assertEqual(guided_match(*args, self.motion('a'), 2, 1., .05)['id'], 0)

    def test_box_attention_operates_on_valid_samples_only(self):
        bins = [torch.arange(1., 5.), torch.tensor([-.2, 0., .2]), torch.tensor([-.2, 0., .2])]
        coords = torch.cartesian_prod(torch.arange(4), torch.arange(3), torch.arange(3)).repeat(4, 1, 1)
        raw = torch.rand(4, 36, 8)+1
        raw[..., 3:6] = 0
        raw[2, :, 3:6] = 2
        pairs = dict(current=torch.tensor([[2., 0., 0., 8., 4., 4.]]),
                     history=torch.tensor([[[2., 0., 0., 8., 4., 4.]]*3]),
                     matched=torch.ones(1, 3, dtype=torch.bool), inverse=torch.eye(4).repeat(3, 1, 1),
                     timestamps=self.times, valid_frames=self.frames)
        model = BoxZP0Fusion(bins, mode='Z3', doppler_guidance=dict(self.options, use_attention=True))
        with torch.no_grad():
            model.output.weight.normal_(std=.1)
        out = model(raw, coords, pairs)
        out.sum().backward()
        self.assertTrue(torch.isfinite(model.z_linear.weight.grad).all())
        model.guidance = None
        self.assertGreater(float((out-model(raw, coords, pairs)).abs().max()), 1e-6)

    def test_unaligned_uses_compressor_distribution_without_pose(self):
        path = self.root/'geometry.npz'
        np.savez(path, range_m=[9., 10.], azimuth_rad=[0.], elevation_rad=[0.])
        model = UnalignedMemoryTemporal(embed_dims=8, num_heads=2, memory_tokens=4,
                  bins_path=path, doppler_guidance=dict(self.options, use_attention=True))
        source = torch.rand(10, 8)
        block = model.compressor
        keys = block.memory_norm(source[None])
        _, weights = block.attention(block.query_norm(model.latents), keys, keys)
        motion = self.motion('b')
        bias = model._memory_bias(motion, 0, 1, source, motion.current[0])
        expected = motion.score(0, torch.arange(10), torch.arange(10, 20).expand(10, -1))
        torch.testing.assert_close(bias, .5 * expected @ weights[0].T)
        with torch.no_grad():
            model.output.weight.normal_(std=.1)
        out, _ = model(self.raw, self.r[..., None].expand(-1, -1, -1, 3), poses=object(),
                       frame_offsets=self.offset, valid_mask=self.frames, timestamps=self.times)
        out.sum().backward()
        self.assertGreater(float(model.latents.grad.abs().sum()), 0.)
        self.assertTrue(torch.equal(out[..., 3:6], self.raw[:, -1, :, 3:6]))

    def test_matrix_controls(self):
        self.assertEqual(sum(map(len, MATRIX.values())), 19)
        with self.assertRaises(ValueError):
            build_config('unaligned_memory', 'a')
        for model in ('knn', 'learned_knn', 'ra_adta', 'prior_box', 'unaligned_memory'):
            arm = MATRIX[model][-1]
            cfg = build_config(model, arm)
            self.assertEqual(cfg.runner.max_epochs, 6)
            self.assertNotIn('_20pct', cfg.data.train.ann_file)
            self.assertEqual(cfg.data.val.ann_file, cfg.data.test.ann_file)
            self.assertEqual(cfg.seed, 42)
            self.assertIsNone(cfg.load_from)
            self.assertIsNone(cfg.resume_from)
            if model == 'prior_box':
                self.assertEqual(cfg.data.val.type, 'DopplerBoxDataset')
                self.assertTrue(cfg.model.box_z_cfg.doppler_guidance['use_attention'])
            elif model == 'knn':
                self.assertEqual(cfg.model.temporal_cfg.attention.search_k, 64)
        cfg = build_config('knn', 'original', 'subset15')
        self.assertEqual(cfg.runner.max_epochs, 15)
        self.assertIn('_20pct', cfg.data.train.ann_file)
        self.assertEqual(cfg.model.temporal_cfg.attention.search_k, 64)
        self.assertFalse(cfg.model.temporal_cfg.doppler_guidance['enabled'])


if __name__ == '__main__':
    unittest.main()
