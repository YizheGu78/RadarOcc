#!/usr/bin/env python3
"""Capture trained MoE gates during full Occupancy inference and show a sequence.

Weights belong to selected CURRENT radar tokens, not output occupancy voxels.
BEV cells average tokens at all heights; empty cells remain transparent. No
random/untrained replacement is generated when the checkpoint is missing.
"""
import argparse
import copy
import csv
import hashlib
import html
import importlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_ANN = ROOT/'data/annotations/kradar_dict_test_official_temporal_doppler8.pkl'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def load_checkpoint_weights(model, state):
    """Strictly load weights, accepting only verified old interpolation tables.

    Earlier checkpoints serialized these three unused fixed tables. The current
    detector keeps them as nonpersistent buffers. Never use strict=False: a
    missing expert/router weight or any unrelated unexpected key must fail.
    """
    import torch

    normalized = copy.copy(state)
    if hasattr(state, '_metadata'):
        normalized._metadata = copy.deepcopy(state._metadata)
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(normalized, 'module.')
    expected = model.state_dict()
    validated = []
    for key in ('azimuth_indices', 'elevation_indices', 'range_indices'):
        if key in normalized and key not in expected:
            try:
                current = model.get_buffer(key)
                torch.testing.assert_close(normalized[key].detach().cpu(), current.detach().cpu(),
                                           rtol=0, atol=0)
            except (AssertionError, AttributeError, TypeError) as error:
                raise RuntimeError(f'Checkpoint fixed interpolation table {key} differs '
                                   'from the current detector; refusing to discard it') from error
            normalized.pop(key)
            validated.append(key)
    model.load_state_dict(normalized, strict=True)
    return validated


def validate_tokens(xyz, weights):
    xyz, weights = np.asarray(xyz), np.asarray(weights)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz)
            or weights.shape != (len(xyz), 2)):
        raise ValueError('Expected current token XYZ [N,3] and expert weights [N,2]')
    if not np.isfinite(xyz).all() or not np.isfinite(weights).all():
        raise ValueError('Nonfinite routing coordinates/weights')
    if (weights < 0).any() or (weights > 1).any():
        raise ValueError('Expert weights must lie in [0,1]')
    if not np.allclose(weights.sum(-1), 1., atol=1e-6):
        raise ValueError('The two expert weights must sum to one per token')


def rasterize_weights(xyz, weights, bounds, cell_size):
    """Return mean expert gates [Y,X,2] and token counts; never fill empty cells."""
    validate_tokens(xyz, weights)
    xmin, ymin, xmax, ymax = bounds
    if (not np.isfinite(bounds).all() or not np.isfinite(cell_size)
            or cell_size <= 0 or xmax <= xmin or ymax <= ymin):
        raise ValueError('Invalid BEV bounds/cell size')
    nx, ny = int(np.ceil((xmax-xmin)/cell_size)), int(np.ceil((ymax-ymin)/cell_size))
    if nx * ny > 4_000_000:
        raise ValueError('BEV grid too large; increase --cell-size')
    ix = np.floor((xyz[:, 0]-xmin)/cell_size).astype(np.int64)
    iy = np.floor((xyz[:, 1]-ymin)/cell_size).astype(np.int64)
    inside = ((xyz[:, 0] >= xmin) & (xyz[:, 0] < xmax)
              & (xyz[:, 1] >= ymin) & (xyz[:, 1] < ymax))
    flat = iy[inside]*nx + ix[inside]
    counts = np.bincount(flat, minlength=nx*ny).reshape(ny, nx)
    sums = np.stack([np.bincount(flat, weights=weights[inside, k], minlength=nx*ny)
                     for k in range(2)], -1).reshape(ny, nx, 2)
    mean = np.full((ny, nx, 2), np.nan)
    np.divide(sums, counts[..., None], out=mean, where=counts[..., None] > 0)
    # Ceiling the number of bins may extend the final cell slightly.
    extent = (xmin, xmin+nx*cell_size, ymin, ymin+ny*cell_size)
    return mean, counts, extent


def sequence_indices(infos, scene, start, frames):
    lookup = {}
    for i, info in enumerate(infos):
        if int(info['scene_id']) == int(scene):
            order = int(info['order_in_scene'])
            if order in lookup:
                raise ValueError(f'Duplicate scene/order: {scene}/{order}')
            lookup[order] = i
    orders = list(range(start, start+frames))
    missing = [order for order in orders if order not in lookup]
    if missing:
        raise ValueError(f'Missing scene {scene} orders: {missing}; no frames substituted')
    return [lookup[order] for order in orders]


def camera_lookup(annotation, scene, camera_root):
    # Reuse the established camera/annotation synchronization, with an explicit
    # full-scene count check. This is ordinal pairing, not pixel calibration.
    from tools.render_scene3_camera_prediction_gt import camera_files, load_infos
    infos = [i for i in load_infos(annotation) if int(i['scene_id']) == int(scene)]
    folder = camera_root/str(int(scene))/'images_rb_switched'
    cameras = camera_files(folder)
    if len(cameras) != len(infos):
        raise ValueError('Full-scene camera and annotation counts differ; cannot pair by ordinal')
    return {int(i['order_in_scene']): (str(i['token']), camera)
            for i, camera in zip(infos, cameras)}


def infer(args):
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmdet3d.models import build_model
    from projects.occ_plugin.datasets.builder import custom_build_dataset
    from temporal.moe import CenterFormerRAADTAMoE
    from temporal.experiments_v2.registry import PROJECTION_VERSION

    if args.checkpoint is None or not args.checkpoint.is_file():
        raise FileNotFoundError('Provide --checkpoint pointing to a trained MoE .pth; no random model is used')
    if not torch.cuda.is_available():
        raise RuntimeError('Full RadarOcc inference requires CUDA; no substitute prediction is generated')
    if (args.output_dir/'manifest.json').exists():
        raise FileExistsError('Output already contains a run; use --render-only or a new --output-dir')
    payload = torch.load(args.checkpoint, map_location='cpu', mmap=True, weights_only=False)
    meta = payload.get('meta', {})
    if not meta.get('config'):
        raise ValueError('Checkpoint must contain its saved training config')
    cfg = Config.fromstring(meta['config'], '.py')
    p0 = cfg.model.get('p0_temporal_cfg', {})
    if (cfg.get('projection_version') != PROJECTION_VERSION
            or p0.get('method') != 'centerformer_ra_adta_moe'):
        raise ValueError('Expected a corrected-projection CenterFormer + RA-ADTA MoE checkpoint')
    if not p0.get('enabled', True) or p0.get('routing', 'soft') != 'soft':
        raise ValueError('Learned routing visualization requires enabled=True and routing=soft in the saved config')
    importlib.import_module(cfg.plugin_dir.rstrip('/').replace('/', '.'))
    options = copy.deepcopy(cfg.data.test)
    options.update(ann_file=str(args.ann_file), test_mode=True)
    options.pop('samples_per_gpu', None)
    dataset = custom_build_dataset(options)
    indices = sequence_indices(dataset.data_infos, args.scene, args.start_order, args.num_frames)
    cameras = camera_lookup(args.ann_file, args.scene, args.camera_root)
    for index in indices:
        info = dataset.data_infos[index]
        if cameras[int(info['order_in_scene'])][0] != str(info['token']):
            raise ValueError('Camera/dataset token mismatch')
    model_options = copy.deepcopy(cfg.model)
    model_options.train_cfg = None
    model_options.p0_temporal_cfg.record_routing = True
    model = build_model(model_options, test_cfg=cfg.get('test_cfg'))
    if not isinstance(model.temporal_plugin, CenterFormerRAADTAMoE):
        raise TypeError('Expected the shared-backbone MoE temporal plugin')
    state = payload['state_dict']
    legacy_constants = load_checkpoint_weights(model, state)
    model.CLASSES = dataset.CLASSES
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    parallel = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    epoch = meta.get('epoch')
    training_annotation = cfg.data.train.ann_file
    del payload, state
    captured = {}

    def capture(plugin, positional, keyword, output):
        coords = keyword['coords'] if 'coords' in keyword else positional[1]
        weights = output[1]['routing_weights'].detach().cpu().numpy()
        if weights.shape[0] != 1:
            raise ValueError('Visualization expects one current frame per batch')
        xyz = plugin.centerformer.geometry.to_xyz(coords[:, -1].detach().cpu().numpy())
        captured.update(xyz=xyz[0], weights=weights[0], diagnostics=dict(plugin.diagnostics))

    handle = model.temporal_plugin.register_forward_hook(capture, with_kwargs=True)
    pc_range = list(cfg.point_cloud_range)
    manifest = dict(completed=False, scene=args.scene, start_order=args.start_order,
                    num_frames=args.num_frames, checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=sha256(args.checkpoint), epoch=epoch,
                    training_annotation=training_annotation, annotation=str(args.ann_file.resolve()),
                    annotation_sha256=sha256(args.ann_file), pc_range=pc_range,
                    routing='soft', eval_mode=True, optimizer_steps=0,
                    validated_nonpersistent_constants=legacy_constants,
                    weight_definition='per-current-token gate, ordered [CenterFormer, RA-ADTA]',
                    camera_pairing='natural-sorted full-scene ordinal; count and token verified; no pixel projection',
                    frames=[], source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in
                        [ROOT/'temporal/moe/fusion.py', Path(__file__).resolve()]})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for index in indices:
            info = dataset.data_infos[index]
            order = int(info['order_in_scene'])
            captured.clear()
            batch = collate([dataset[index]], samples_per_gpu=1)
            with torch.inference_mode():
                result = parallel(return_loss=False, rescale=True, **batch)
            if not captured:
                raise RuntimeError('MoE hook did not capture any routing weights')
            xyz, weights = captured['xyz'], captured['weights']
            validate_tokens(xyz, weights)
            logits = result['pred_c']
            if not bool(torch.isfinite(logits).all()):
                raise ValueError('Nonfinite occupancy logits')
            prediction = logits[0].argmax(0).cpu().numpy().astype(np.uint8)
            folder = args.output_dir/'frames'/f'{order:06d}'
            folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder/'routing.npz', xyz=xyz, weights=weights,
                                prediction_xyz=prediction)
            temporal = dataset.get_temporal_info(index)
            row = dict(order=order, token=str(info['token']),
                       camera=str(cameras[order][1]), folder=str(folder.relative_to(args.output_dir)),
                       tokens=len(xyz), cf_mean=float(weights[:, 0].mean()),
                       ra_mean=float(weights[:, 1].mean()), cf_std=float(weights[:, 0].std()),
                       entropy=float(-(weights*np.log(weights.clip(1e-8, 1))).sum(-1).mean()),
                       history_orders=temporal['orders_in_scene'],
                       history_valid=temporal['valid_mask'].tolist(),
                       diagnostics=captured['diagnostics'])
            manifest['frames'].append(row)
            (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            print(f'INFER scene={args.scene} order={order} tokens={len(xyz)} '
                  f'CF={row["cf_mean"]:.4f} RA={row["ra_mean"]:.4f}', flush=True)
            del result, logits, batch
    finally:
        handle.remove()
    manifest['completed'] = True
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


def render_frame(archive, camera, row, manifest, bounds, cell_size, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle
    from PIL import Image

    xyz, weights, prediction = archive['xyz'], archive['weights'], archive['prediction_xyz']
    grid, counts, extent = rasterize_weights(xyz, weights, bounds, cell_size)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    if Path(camera).is_file():
        with Image.open(camera) as im:
            axes[0, 0].imshow(im.convert('RGB'))
    else:
        axes[0, 0].text(.5, .5, 'Camera unavailable', ha='center', va='center')
    axes[0, 0].set_title('Camera reference (no pixel projection)')
    axes[0, 0].axis('off')
    pc = manifest['pc_range']
    axes[0, 1].imshow(prediction.max(axis=2).T, origin='lower',
                      extent=(pc[0], pc[3], pc[1], pc[4]),
                      cmap=ListedColormap(['white', '#2878c8', '#e34b43']), vmin=0, vmax=2,
                      interpolation='nearest')
    axes[0, 1].set_title('Predicted occupancy BEV: blue background / red foreground')
    axes[0, 1].set_xlabel('X forward (m)')
    axes[0, 1].set_ylabel('Y left (m)')
    for k, name in enumerate(('CenterFormer', 'RA-ADTA')):
        ax = axes[1, k]
        im = ax.imshow(np.ma.masked_invalid(grid[..., k]), origin='lower', extent=extent,
                       cmap='viridis', vmin=0, vmax=1, interpolation='nearest')
        ax.add_patch(Rectangle((pc[0], pc[1]), pc[3]-pc[0], pc[4]-pc[1],
                               fill=False, ls='--', ec='#dc2626', lw=1.1))
        ax.set_title(f'{name} token gate | mean={weights[:, k].mean():.3f}')
        ax.set_xlabel('X forward (m)')
        ax.set_ylabel('Y left (m)')
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
        fig.colorbar(im, ax=ax, label='Expert weight', ticks=[0, .25, .5, .75, 1])
    valid = sum(row['history_valid'][:-1])
    fig.suptitle(f'Scene {manifest["scene"]} | order {row["order"]} | token {row["token"]} | '
                 f'MoE epoch {manifest["epoch"]} | valid history {valid}/{len(row["history_valid"])-1}\n'
                 f'Gate BEV: mean of current tokens per {cell_size:g} m XY cell, all heights; '
                 'empty cells blank; dashed red = occupancy ROI', fontsize=11)
    fig.savefig(output, dpi=120)
    plt.close(fig)
    return int(np.count_nonzero(counts))


def render(output_dir, cell_size=.8, fps=2.):
    from PIL import Image
    manifest = json.loads((output_dir/'manifest.json').read_text())
    if not manifest['completed'] or len(manifest['frames']) != manifest['num_frames']:
        raise ValueError('Inference sequence is incomplete; refusing to present a partial run as complete')
    minima, maxima = [], []
    for row in manifest['frames']:
        with np.load(output_dir/row['folder']/'routing.npz', allow_pickle=False) as archive:
            validate_tokens(archive['xyz'], archive['weights'])
            minima.append(archive['xyz'][:, :2].min(0))
            maxima.append(archive['xyz'][:, :2].max(0))
    lo = np.minimum(np.min(minima, axis=0), [0, 0])
    hi = np.maximum(np.max(maxima, axis=0), [0, 0])
    lo = np.floor(lo/cell_size)*cell_size
    hi = (np.floor(hi/cell_size)+1)*cell_size
    bounds = [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])]
    images, panels, summaries = [], [], []
    for row in manifest['frames']:
        folder = output_dir/row['folder']
        target = folder/'panel.png'
        with np.load(folder/'routing.npz', allow_pickle=False) as archive:
            bins = render_frame(archive, row['camera'], row, manifest, bounds, cell_size, target)
        with Image.open(target) as im:
            small = im.convert('RGB')
            small.thumbnail((1200, 900))
            images.append(small.copy())
        panels.append(str(target.relative_to(output_dir)))
        summaries.append({key: row[key] for key in ('order', 'token', 'tokens', 'cf_mean', 'ra_mean', 'cf_std', 'entropy')})
        summaries[-1]['occupied_xy_cells'] = bins
    images[0].save(output_dir/'routing.gif', save_all=True, append_images=images[1:],
                   duration=round(1000/fps), loop=0)
    with (output_dir/'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader(); writer.writerows(summaries)
    frames_json = json.dumps(panels).replace('<', '\\u003c')
    title = f'MoE routing | Scene {manifest["scene"]} | {manifest["num_frames"]} frames'
    page = f'''<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font:16px sans-serif;max-width:1450px;margin:24px auto;padding:0 16px}}img{{width:100%}}button,input{{margin:8px}}</style>
<h1>{html.escape(title)}</h1>
<p>Checkpoint epoch {html.escape(str(manifest['epoch']))}; trained weights loaded strictly; full model in eval mode.</p>
<p>下方两图是当前雷达 Token 的门控权重，不是最终 Occupancy 体素的专家贡献。
同一 XY 网格的不同高度 Token 取平均；空白处没有 Token。两图固定色标 0～1，权重之和为 1。
热力图覆盖全部当前 Token；红虚框为 Occupancy 预测范围。RGB仅作参考，没有像素级投影。</p>
<button id="prev">上一帧</button><button id="play">播放 / 暂停</button><button id="next">下一帧</button>
<input id="slider" type="range" min="0" max="{len(panels)-1}" value="0"><span id="label"></span>
<img id="panel" src="{html.escape(panels[0], quote=True)}">
<p><a href="routing.gif">{manifest['num_frames']}-frame animation / GIF</a> · <a href="summary.csv">逐帧统计</a> ·
<a href="manifest.json">权重、帧对应和来源记录</a></p>
<p>每帧目录的 routing.npz 保存真实 XYZ、两专家逐 Token 权重和 Occupancy 预测。
若没有有效历史，专家回退当前帧；此时门控分布不能解释为历史信息的实际贡献。
按 Z 取最大类别绘制 Occupancy BEV，前景优先；图中没有加入 GT。</p>
<script>const frames={frames_json}; const orders={json.dumps([r['order'] for r in manifest['frames']])};
const slider=document.getElementById('slider'); let timer=null;
function show(i){{i=(i+frames.length)%frames.length;slider.value=i;document.getElementById('panel').src=frames[i];
document.getElementById('label').textContent=`order ${{orders[i]}} (${{i+1}}/${{frames.length}})`;}}
slider.oninput=()=>show(Number(slider.value));document.getElementById('prev').onclick=()=>show(Number(slider.value)-1);
document.getElementById('next').onclick=()=>show(Number(slider.value)+1);
document.getElementById('play').onclick=()=>{{if(timer){{clearInterval(timer);timer=null;}}else{{timer=setInterval(()=>show(Number(slider.value)+1),{round(1000/fps)});}}}};show(0);</script>'''
    (output_dir/'index.html').write_text(page, encoding='utf-8')
    (output_dir/'render_settings.json').write_text(json.dumps(dict(
        cell_size_m=cell_size, fps=fps, bounds_xy=bounds, color_limits=[0, 1],
        aggregation='arithmetic mean over current tokens in each XY cell, all heights',
        empty_cells='transparent', occupancy_bev='max semantic class over Z; foreground priority'),
        indent=2)+'\n')
    print('VIEW', output_dir/'index.html', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--ann-file', type=Path, default=DEFAULT_ANN)
    parser.add_argument('--scene', type=int, default=3)
    parser.add_argument('--start-order', type=int, default=428)
    parser.add_argument('--num-frames', type=int, default=10)
    parser.add_argument('--cell-size', type=float, default=.8)
    parser.add_argument('--fps', type=float, default=2.)
    parser.add_argument('--camera-root', type=Path, default=ROOT/'data/K-Radar-RGB/K-Radar/K-Radar-RGB')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--render-only', action='store_true', help='Redraw saved tokens/predictions without GPU inference')
    args = parser.parse_args()
    if (args.num_frames < 1 or args.start_order < 0 or not np.isfinite(args.fps)
            or args.fps <= 0 or not np.isfinite(args.cell_size) or args.cell_size <= 0):
        parser.error('Frame count, cell size and FPS must be positive; start order must be nonnegative')
    if not args.render_only:
        infer(args)
    render(args.output_dir, args.cell_size, args.fps)


if __name__ == '__main__':
    main()
