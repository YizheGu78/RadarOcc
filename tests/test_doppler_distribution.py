"""Circular bin kernel, P0 integration and isolation from range-based runs."""
import math

import numpy as np
import pytest
import torch

from temporal.core.doppler_distribution import DopplerDistributionGuidance
from temporal.core.doppler_guidance import DopplerGuidance
from temporal.core.guidance_factory import build_guidance
from temporal.fusion.local_attention import LocalTemporalAttention
from temporal.fusion.unaligned_memory import UnalignedMemoryTemporal
from tools.temporal.run_p0_doppler import build_config as range_config
from tools.temporal.run_p0_doppler_distribution import MATRIX, build_config


def reference(current, history, sigma):
    # Literal nine-term expression, independently of the lookup implementation.
    total = 0.
    for p, a in zip(current[:3], current[3:6]):
        for q, b in zip(history[:3], history[3:6]):
            d = min(abs(a-b), 64-abs(a-b))
            total += p*q*math.exp(-.5*(d/sigma)**2)
    return total/(sum(current[:3])*sum(history[:3]))


def test_matches_nine_terms_and_both_temporal_directions():
    model = DopplerDistributionGuidance(sigma_bins=2)
    current = [80, 15, 5, 12, 13, 11, 0, 0]
    a = [75, 20, 5, 13, 12, 14, 0, 0]
    b = [80, 15, 5, 30, 31, 12, 0, 0]
    raw = torch.tensor([[[a, b], [b, a], [current, current]]], dtype=torch.float32)
    expected = torch.tensor([reference(current, h, 2) for h in (a, b)])
    assert expected[0] > expected[1]
    ids = torch.tensor([[[0, 1], [3, 2]], [[0, 1], [3, 2]]])
    motion = model.prepare(raw, None, None, None, [[True]*3])
    torch.testing.assert_close(motion.score(0, slice(None), ids), expected.expand(2, 2, 2))
    torch.testing.assert_close(motion.score(0, np.array([0, 1]), torch.tensor([0, 1])), expected)
    reverse = model.prepare(raw.flip(1))
    torch.testing.assert_close(reverse.score(0, [0, 1], torch.tensor([0, 0])), expected)
    raw[..., 3:6] = (raw[..., 3:6]+51) % 64
    shifted = model.prepare(raw, range_indices=object(), range_bins=object(), timestamps=object())
    torch.testing.assert_close(shifted.score(0, [0, 1], torch.tensor([0, 1])), expected)


def test_wrap_invalid_peaks_and_history_mask():
    raw = torch.zeros(1, 3, 5, 8)
    raw[..., 0] = 1
    raw[0, 1, :, 3] = torch.tensor([63, 1, 32, 64, 2.5])
    model = DopplerDistributionGuidance(sigma_bins=8)
    motion = model.prepare(raw, valid=[[False, True, True]])
    scores = motion.score(0, [0], torch.arange(10)[None])
    s = math.exp(-.5/64)
    torch.testing.assert_close(scores[0], torch.tensor([0.]*5 + [s, s, math.exp(-8), 0., 0.]))
    raw[0, -1, 0, :3] = torch.tensor([0., float('nan'), -1.])
    raw[0, -1, 1, :3] = torch.tensor([1.e38, 2.e38, 3.e38])
    motion = model.prepare(raw)
    torch.testing.assert_close(motion.score(0, [0, 1], torch.tensor([5, 5])), torch.tensor([0., s]))
    with pytest.raises(ValueError):
        model.prepare(raw, valid=[[True, True, False]])
    for sigma in (0, -1, float('inf'), float('nan')):
        with pytest.raises(ValueError):
            DopplerDistributionGuidance(sigma_bins=sigma)


def test_knn_separate_interventions_and_backward():
    torch.manual_seed(42)
    raw = torch.rand(1, 4, 10, 8) + 1
    raw[..., 3:6] = 0
    raw[:, :-1, :8, 3:6] = 32
    raw[:, 0, :, 3:6] = 0
    xyz = np.zeros((1, 4, 10, 3))
    xyz[:, :-1, :, 0] = np.arange(10)*.02
    model = LocalTemporalAttention(search_k=64, chunk_size=4)
    with torch.no_grad():
        model.output.weight.normal_(std=.1)

    def run(arm):
        g = DopplerDistributionGuidance(use_ranking='a' in arm, use_attention='b' in arm)
        motion = g.prepare(raw) if arm else None
        return model(raw, xyz, np.arange(4)[None], np.ones((1, 4), bool), motion=motion)[0]

    base, a, b, ab = map(run, ('', 'a', 'b', 'ab'))
    for left, right in ((base, a), (base, b), (a, ab), (b, ab)):
        assert (left-right).abs().max() > 1e-6
    assert torch.equal(ab[..., 3:6], raw[:, -1, :, 3:6])
    ab.sum().backward()
    assert model.q.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_unaligned_factorization_matches_direct_pairs():
    torch.manual_seed(3)
    raw = torch.rand(1, 3, 9, 8)
    raw[..., 3:6] = torch.randint(0, 64, (1, 3, 9, 3))
    cfg = dict(kind='doppler_distribution', use_attention=True)
    model = UnalignedMemoryTemporal(embed_dims=8, num_heads=2, memory_tokens=4,
                                    bins_path='unused', doppler_guidance=cfg, chunk_size=4)
    motion = model.guidance.prepare(raw)
    source = torch.rand(9, 8)
    block = model.compressor
    keys = block.memory_norm(source[None])
    _, weights = block.attention(block.query_norm(model.latents), keys, keys)
    pairs = motion.score(0, torch.arange(9), torch.arange(9, 18).expand(9, -1))
    bins = model._memory_bias(motion, 0, 1, source, None)
    torch.testing.assert_close(motion.response[0] @ bins, .5 * pairs @ weights[0].T)
    with torch.no_grad():
        model.output.weight.normal_(std=.1)
    out, _ = model(raw, torch.zeros(1, 3, 9, 3), frame_offsets=[[-2, -1, 0]])
    out.sum().backward()
    assert torch.isfinite(model.latents.grad).all()


def test_explicit_distribution_only_and_isolated_paths():
    legacy = range_config('knn', 'b')
    opts = legacy.model.temporal_cfg.doppler_guidance
    assert isinstance(build_guidance(opts), DopplerGuidance)
    assert 'kind' not in opts and 'sigma_bins' not in opts
    assert build_guidance(dict(kind='doppler_distribution', enabled=False)) is None
    for model, arms in MATRIX.items():
        for arm in arms:
            cfg = build_config(model, arm)
            assert '/doppler_distribution_p0/full6_a0.5_b0.5_bins3.0/' in cfg.work_dir
            assert cfg.doppler_experiment.sigma_bins == 3.0
            assert cfg.runner.max_epochs == 6 and cfg.data.val.ann_file == legacy.data.val.ann_file
            assert cfg.load_from is None and cfg.resume_from is None
            if model == 'prior_box':
                options = cfg.model.box_z_cfg.doppler_guidance
                assert cfg.model.box_z_cfg.diagnostic_path.startswith(cfg.work_dir+'/')
                if 'a' in arm:
                    assert build_guidance(cfg.data.train.doppler_guidance).ranking == .5
            elif model == 'unaligned_memory':
                options = cfg.model.unaligned_temporal.doppler_guidance
            else:
                options = cfg.model.temporal_cfg.doppler_guidance
            assert not {'bin_shift', 'doppler_bins', 'sigma_mps', 'doppler_sign'} & set(options)
            g = build_guidance(options)
            if model == 'prior_box' and arm == 'a':
                assert g is None
            else:
                assert isinstance(g, DopplerDistributionGuidance)
                assert g.ranking == (.5 if 'a' in arm and model != 'prior_box' else 0)
                assert g.attention == (.5 if 'b' in arm else 0)
    torch.testing.assert_close(DopplerDistributionGuidance().kernel, DopplerDistributionGuidance(sigma_bins=3).kernel)
    assert build_config('knn', 'a', sigma_bins=3).work_dir == build_config('knn', 'a').work_dir
    assert build_config('knn', 'a', sigma_bins=8.28).work_dir.endswith('/full6/knn_a')
    assert build_config('knn', 'a', sigma_bins=2.).work_dir != build_config('knn', 'a').work_dir
    assert legacy.work_dir.endswith('/doppler_p0/full6/knn_b')
    assert range_config('knn', 'b').model == legacy.model
