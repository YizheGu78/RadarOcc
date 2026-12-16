"""Cross-check the CPU diagnostic against the actual P0 selection and forward."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from temporal.core.doppler_guidance import DopplerGuidance
from temporal.core.learned_topk import PairRanker, masked_topk, save_ranker
from temporal.experiments_v2.registry import CONVENTION
from temporal.fusion.local_attention import LocalTemporalAttention
from tools.temporal_vis.replay_p0_doppler import attention, range_shuffle, spatial_pool, summary


class ReplayTests(unittest.TestCase):
    def test_stratified_shuffle(self):
        r = np.repeat([3, 5, 6], 250)
        p = range_shuffle(r, np.random.default_rng(42)).numpy()
        np.testing.assert_array_equal(r[p], r)
        np.testing.assert_array_equal(np.sort(p), np.arange(len(r)))
        self.assertGreater((p != np.arange(len(r))).mean(), .9)

    def test_weighted_summary(self):
        rows = [dict(method='m', stage='A', lag=lag, n=1, off=hits, real=1, shuffle=1,
                     slots=slots, pairs=slots, concordance=1)
                for hits, slots, lag in [(1, 2, 1), (2, 8, 2)]]
        report = summary(rows)
        self.assertEqual(report['m/A']['off'], .3)
        self.assertEqual(report['m/A']['auc'], .2)
        self.assertEqual(report['m/A/t-1']['off'], .5)

    @torch.no_grad()
    def test_matches_model_attention_in_all_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            bins = Path(tmp)/'bins.npy'
            np.save(bins, [-2., -1., 0., 1.])
            ranker = Path(tmp)/'ranker.pth'
            torch.manual_seed(47)
            save_ranker(ranker, PairRanker(), coordinate_convention=CONVENTION)
            raw = torch.rand(4, 17, 8)
            raw[..., 3:6] = torch.randint(0,4,(4,17,3)).float()
            xyz = np.random.default_rng(7).normal(size=(4, 17, 3)) * .45
            xyz[-1, -1] = 50  # no valid history
            q = np.array([3, 8, 16])
            r = np.random.default_rng(4).integers(0, 3, size=(1, 4, 17))
            times = np.array([[0., .09, .2, .3]])
            for options in (dict(search_k=64), dict(selection=dict(
                    checkpoint=ranker, coordinate_convention=CONVENTION))):
                model = LocalTemporalAttention(**options).eval()
                for arm in ('', 'a', 'b', 'ab'):
                    dg = DopplerGuidance(use_ranking='a' in arm, use_attention='b' in arm,
                                         doppler_bins=bins, bin_shift=2)
                    motion = dg.prepare(raw[None], r, [1., 1.12, 1.25], times, [[True]*4])
                    selected, masks = [], []
                    for j in range(3):
                        ix, mask, score = spatial_pool(model, (xyz[-1], raw[-1]), (xyz[j], raw[j]),
                            q, xyz[j], times[0,-1]-times[0,j], 3-j)
                        ids = ix + j*17
                        if model.selector is None and not motion.ranking:
                            ix8, mask8 = ids[:, :8], mask[:, :8]
                        else:
                            order, mask8 = masked_topk(score+motion.ranking*motion.score(0,q,ids),mask)
                            ix8 = ids.gather(1, order)
                        selected.append(ix8)
                        masks.append(mask8)
                    ids = torch.cat(selected, 1)
                    valid = torch.cat(masks, 1)
                    [got] = attention(model, raw, torch.from_numpy(xyz).float(), q, ids, valid,
                                      [motion.attention * motion.score(0, q, ids)])
                    seen = []
                    def record(logits, good, bias):
                        if bias is not None:
                            logits = logits+bias[..., None]
                        w = logits.masked_fill(~good[..., None], -1e9).softmax(1)*good[..., None]
                        w = w/w.sum(1, keepdim=True).clamp_min(1e-9)
                        seen.append(w.mean(-1))
                        return w
                    with patch.object(model, 'attention_weights', side_effect=record):
                        model(raw[None], xyz[None], [[-3,-2,-1,0]], np.ones((1,4), bool),
                              timestamps=times, motion=motion)
                    torch.testing.assert_close(got, seen[0][q], rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(got.sum(1), torch.tensor([1.,1.,0.]))


if __name__ == '__main__':
    unittest.main()
