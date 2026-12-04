#!/usr/bin/env python3
"""Visualize actual RA-ADTA candidate gates and optional checkpoint offsets on P1."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull
import torch
from mmcv import Config
from temporal.temporal_plugin import TemporalPlugin
from temporal.core.ego_alignment import align_to_current
from temporal.fusion.sparse_deformable_sampler import anisotropic_knn_candidates
from tools.temporal_vis.vis_p1_reflection_regions import load_scene
from projects.occ_plugin.occupancy.detectors.radarocc_self_small import RadarOcc_small


def boundary(query, basis, scales, bound, cutoff):
    # Minkowski sum of offset cube and interpolation ball; project its 3D hull.
    i = np.arange(2048)
    z = 1 - 2 * (i + .5) / len(i)
    a = i * 2.399963229728653
    sphere = np.c_[np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z]
    corners = np.asarray(list(itertools.product((-bound, bound), repeat=3)))
    local = (corners[:, None] + cutoff*sphere[None]).reshape(-1, 3)
    return query + (local*scales) @ basis.T


def outline(ax, vertices, axes, **kwargs):
    xy = vertices[:, axes]
    hull = ConvexHull(xy).vertices
    xy = xy[np.r_[hull, hull[0]]]
    ax.plot(xy[:, 0], xy[:, 1], **kwargs)


def write_report(output, report):
    lines = ["# RA-ADTA 搜索范围实帧检查", "",
        f"场景 {report['scene']}，order_in_scene={report['order']}；历史顺序 t-1/t-2/t-3。",
        "使用当前 detector 的真实 P1 Top-250 排序、全部八维 descriptor、修正后的物理坐标和 LiDAR ego pose。GT 不参与选点。",
        f"标注：`{report['annotation']}`。当前原始雷达文件：`{report['radar_paths'][-1]}`。",
        "本场景位于 test split，仅用于解释机制，不用于重新选择训练参数。", "",
        "## 实际运行机制", "",
        "当前配置为 anisotropic_knn，每个历史帧先按归一化球坐标距离取最多8个候选，再执行三维局部支撑域过滤；被过滤后不会补足8个。",
        "用物理角度表的中位间隔定义KNN：",
        "```text", "d² = (Δr/(3 median(δr)))² + (wrap(Δaz)/(3 median(δaz)))² + (Δel/(3 median(δel)))²", "```",
        "其中所有历史回波已转换至当前雷达坐标系，再计算其r/az/el。wrap为[-π,π]内的角度差。",
        "不是按历史传感器原始range选择一个独立半径，也没有按t-1/t-2/t-3扩大搜索框。", "",
        "对当前Query q，r=||q||、ρ=sqrt(x²+y²)，局部正交基B的三列为径向、方位角切向、俯仰角切向。物理尺度为：",
        "```text", "s_r = 3 δr(q)", "s_az = max(3 ρ δaz(q), 0.25 m)",
        "s_el = max(3 r δel(q), 0.25 m)", "u = Bᵀ(p_aligned - q) / s",
        "候选通过支撑域门限：Σ_j max(|u_j|-0.5, 0)² <= 2²", "```",
        "δ是物理角度表的局部间隔插值，不是把角度当米。径向尺度基本固定，角向对应的米制尺度随距离增加。",
        "支撑域是归一化空间中半边长0.5的立方体与半径2的球的Minkowski和，不是一个固定半径球或简单长方体。单个局部轴最大延伸2.5s。", "",
        "网络在这8个候选形成的历史context上预测每个head的采样偏移：",
        "```text", "o = 0.5 tanh(MLP([encoded(q), historical_context, Δt/3]))",
        "sample_xyz = q + B diag(s) o",
        "w_k ∝ exp(-||u_k-o||²/(2×0.5)), 仅使用有效候选且||u_k-o||<=2",
        "```",
        "4个head×每head2个采样中心，即每历史帧8个连续采样中心；这些中心是插值位置，不要求与离散Token重合。每个中心没有有效支持候选时会被mask。",
        "同一Query的B、s和候选支撑域在三个历史帧之间完全相同；候选点不同，历史context/Δt不同，故学习偏移可以不同。", "",
        "## 实际数值", "",
        "| Query | 斜距(m) | s_r(m) | s_az(m) | s_el(m) | t-1候选 | t-2候选 | t-3候选 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for qi in (1,2,3):
        rows = [r for r in report['rows'] if r['query']==qi]
        r = rows[0]
        lines.append(f"| Q{qi} | {r['range_m']:.2f} | " + " | ".join(f"{v:.3f}" for v in r['scales_m']) +
                     " | " + " | ".join(str(v['kept_candidates']) for v in rows) + " |")
    lines += ["", "## 图的读取", "",
        "- search_bev.png：当前坐标系BEV，横向比较同Query对三个历史帧的选择。",
        "- search_xz.png：同样的选择在XZ平面投影，可检查高度维。",
        "- search_native_bev.png：把同一搜索支撑域逆变换回各历史帧原始雷达坐标，展示ego motion导致的位置/方向变化。同一行使用共同坐标范围。",
        "- 灰点：该帧P1回波；黑星：当前Query；蓝点：真实KNN选中并通过过滤的候选；橙线：三维支撑域投影；绿虚线：连续采样中心的允许范围；紫叉：有候选支持的学习采样中心；灰叉：无有效支持的采样中心。",
        "- 投影内部的灰点仍可能在第三维超限，不代表漏画了选点。不同Query的局部放大图轴范围不同，应结合坐标刻度及上表比较大小。",
        "- 当前列仅作几何参照，实际模块不对当前帧做历史自融合。", "",
        f"学习采样所用checkpoint：`{report['checkpoint']}`。这是既有20%实验的最佳权重，不代表正在训练的全量6epoch实验；几何支撑域和离散KNN候选不依赖checkpoint。",
        "", "本次检查：每个保留候选满足实际3D门限；学习偏移不超过±0.5；同一点在历史/当前坐标之间变换往返一致。没有运行occupancy整网评估。",
        "", "## 复现", "", "```bash", "source use_radarocc5060.sh",
        "python tools/temporal_vis/visualize_ra_adta_search.py \\",
        f"  --scene {report['scene']} --order {report['order']} \\",
        f"  --checkpoint {report['checkpoint']} \\",
        f"  --output-dir {output}", "```"]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='3')
    parser.add_argument('--order', type=int, default=80)
    parser.add_argument('--ann-file', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cfg = Config.fromfile(str(ROOT/'temporal/experiments_v2/configs/ra_adta.py'))
    plugin = TemporalPlugin(**{k:v for k,v in cfg.model.temporal_cfg.items() if k != 'type'}).eval()
    fusion = plugin.fusion
    if fusion.search_mode != 'anisotropic_knn':
        raise ValueError('This visualization requires the current anisotropic_knn config')
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        saved = Config.fromstring(checkpoint['meta']['config'], '.py')
        if saved.model.temporal_cfg != cfg.model.temporal_cfg:
            raise ValueError('Checkpoint temporal configuration differs from current RA-ADTA')
        prefix = 'temporal_plugin.fusion.'
        state = {k.removeprefix('module.')[len(prefix):]:v for k,v in checkpoint['state_dict'].items()
                 if k.removeprefix('module.').startswith(prefix)}
        fusion.load_state_dict(state, strict=True)
        del checkpoint
    annotation, scene = load_scene(ROOT, args.ann_file, args.scene)
    by_order = {int(info['order_in_scene']):info for info in scene}
    infos = [by_order[args.order-gap] for gap in (3, 2, 1, 0)]
    features, coords = [], []
    for info in infos:
        if not info.get('ego_pose_valid'):
            raise ValueError('Missing ego pose')
        with np.load(info.get('sparse_radar_path') or info['radar_path']) as source:
            radar = {k:torch.as_tensor(source[k].copy())[None] for k in
                     ('power_val', 'range_ind', 'azimuth_ind', 'elevation_ind')}
        # Use the detector's real ordering and all eight descriptor channels.
        feature, indices, _ = RadarOcc_small._prepare_p1_frame(None, radar)
        features.append(feature)
        coords.append(indices[:, [2, 3, 1]].numpy())
    features = torch.stack(features)
    raw = plugin.geometry.to_xyz(np.stack(coords))[None]
    poses = np.array([info['ego_pose'] for info in infos])[None]
    aligned, transforms = align_to_current(raw, poses, valid_mask=np.ones((1,4), bool))
    xyz = aligned[0]
    radius = np.linalg.norm(xyz[-1], axis=-1)
    chosen = []
    for target in (15, 35, 65):
        eligible = np.flatnonzero((abs(radius-target)<2) & (abs(xyz[-1,:,1])<target*.25)
                                 & (abs(xyz[-1,:,2])<3))
        if not len(eligible):
            raise ValueError(f'No query near {target}m')
        chosen.append(int(eligible[torch.argmax(features[-1, eligible, 2]).item()]))
    mask = np.ones(xyz.shape[:2], bool)[None]
    mask[:, -1] = False
    mask[:, -1, chosen] = True
    ids, good, local = anisotropic_knn_candidates(aligned, np.ones((1,4),bool), fusion.geometry,
        fusion.pool, fusion.bound, fusion.cutoff, fusion.search_chunk_size, mask)
    selected_ids, selected_good, selected_local = ids[0,chosen],good[0,chosen],local[0,chosen]
    query = xyz[-1,chosen]
    basis, scales = fusion.geometry.query_geometry(query)
    offsets = None
    if args.checkpoint:
        with torch.no_grad():
            encoded = fusion.input(torch.sign(features)*torch.log1p(features.abs()))
            history = encoded[:-1].reshape(-1,encoded.shape[-1])
            captured = {}
            hook = fusion.offset.register_forward_hook(lambda module, inputs, out: captured.update(raw=out))
            fusion._fuse_chunk(encoded[-1,chosen], history,
                fusion.k_proj(history).view(-1,fusion.heads,fusion.dim),
                fusion.v(history).view(-1,fusion.heads,fusion.dim),
                torch.as_tensor(selected_ids),torch.as_tensor(selected_good),
                torch.as_tensor(selected_local),torch.tensor([-3.,-2.,-1.]))
            hook.remove()
            offsets = (fusion.bound*captured['raw'].tanh()).view(3,3,fusion.heads*fusion.points,3).numpy()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    corners = np.asarray(list(itertools.product((-fusion.bound,fusion.bound),repeat=3)))
    rows = []
    for axes, name in (((0,1),'bev'), ((0,2),'xz')):
        fig, panels = plt.subplots(3,4,figsize=(17,12), constrained_layout=True)
        for qi, point in enumerate(query):
            surface = boundary(point,basis[qi],scales[qi],fusion.bound,fusion.cutoff)
            cube = point+(corners*scales[qi])@basis[qi].T
            half = np.max(abs(surface[:,axes]-point[list(axes)]),axis=0)+.8
            for col,slot in enumerate((3,2,1,0)):
                ax=panels[qi,col]
                background=xyz[slot]
                keep=np.all(abs(background[:,axes]-point[list(axes)])<=half,axis=1)
                ax.scatter(background[keep,axes[0]],background[keep,axes[1]],s=3,c='#aaaaaa',alpha=.35)
                outline(ax,surface,axes,color='#df8b18',lw=1.4,label='3D support gate projection')
                outline(ax,cube,axes,color='#228b59',lw=1.2,ls='--',label='Learned offset bounds')
                ax.scatter(*point[list(axes)],c='black',marker='*',s=90,label='Current query')
                count='reference only'
                if slot!=3:
                    ok=selected_good[qi,slot]
                    indices=selected_ids[qi,slot,ok]-slot*xyz.shape[1]
                    candidates=xyz[slot,indices]
                    ax.scatter(candidates[:,axes[0]],candidates[:,axes[1]],s=40,c='#176aca',label='Kept KNN candidates')
                    count=f'{len(indices)}/8 candidates'
                    if offsets is not None:
                        samples=point+(offsets[qi,slot]*scales[qi])@basis[qi].T
                        d2=((selected_local[qi,slot,None]-offsets[qi,slot,:,None])**2).sum(-1)
                        active=((d2<=fusion.cutoff**2)&ok[None]).any(-1)
                        ax.scatter(samples[active,axes[0]],samples[active,axes[1]],marker='x',s=45,c='#b31da0',label='Valid learned samples')
                        ax.scatter(samples[~active,axes[0]],samples[~active,axes[1]],marker='x',s=40,c='#555555',label='Unsupported samples')
                ax.set(xlim=(point[axes[0]]-half[0],point[axes[0]]+half[0]),
                       ylim=(point[axes[1]]-half[1],point[axes[1]]+half[1]),
                       xlabel='X forward (m)',ylabel=('Y left (m)' if axes[1]==1 else 'Z up (m)'),
                       title=f'Q{qi+1} r={radius[chosen[qi]]:.2f}m | '+('Current' if slot==3 else f't-{3-slot}')+' | '+count)
                ax.set_aspect('equal');ax.grid(alpha=.2)
                if qi==0 and col==1: ax.legend(fontsize=7,loc='best')
        fig.suptitle(f'Scene {args.scene}, order {args.order}: same current-query gate for every aligned history\nOrange/green are 3D-volume projections, not flat XY/XZ selection masks. '+
                     ('Magenta: trained checkpoint offsets.' if offsets is not None else 'No checkpoint offsets plotted.'),fontsize=12)
        fig.savefig(output/f'search_{name}.png',dpi=160);plt.close(fig)
    fig, panels = plt.subplots(3,4,figsize=(17,11),constrained_layout=True)
    for qi,point in enumerate(query):
        surface=boundary(point,basis[qi],scales[qi],fusion.bound,fusion.cutoff)
        mapped=[]
        for slot in (3,2,1,0):
            inv=np.linalg.inv(transforms[0,slot])
            mapped.append((surface@inv[:3,:3].T+inv[:3,3],inv[:3,:3]@point+inv[:3,3]))
        all_vertices=np.concatenate([v for v,c in mapped])
        low=all_vertices[:,:2].min(0)-.7;high=all_vertices[:,:2].max(0)+.7
        for col,slot in enumerate((3,2,1,0)):
            ax=panels[qi,col]
            vertices,center=mapped[col]
            original=raw[0,slot]
            keep=np.all((original[:,:2]>=low)&(original[:,:2]<=high),axis=-1)
            ax.scatter(original[keep,0],original[keep,1],s=3,c='#aaaaaa',alpha=.35)
            outline(ax,vertices,(0,1),color='#df8b18',label='Gate in this native frame')
            ax.scatter(*center[:2],c='#d33030',s=60,marker='*',label='Transformed query center')
            ax.scatter(*point[:2],facecolors='none',edgecolors='black',s=45,label='Current numerical XY reference')
            if slot!=3:
                indices=selected_ids[qi,slot,selected_good[qi,slot]]-slot*xyz.shape[1]
                ax.scatter(original[indices,0],original[indices,1],s=32,c='#176aca')
            ax.set(xlim=(low[0],high[0]),ylim=(low[1],high[1]),xlabel='Native X (m)',ylabel='Native Y (m)',
                   title=f'Q{qi+1} | '+('Current' if slot==3 else f't-{3-slot}')+f' | center X={center[0]:.2f}')
            ax.set_aspect('equal');ax.grid(alpha=.2)
            if qi==0 and col==0:ax.legend(fontsize=7)
    fig.suptitle('Same support volume expressed in each original radar frame (before ego alignment)\n'
                 'Shared XY limits in each row: translation/rotation changes coordinates, not the matching gate policy.')
    fig.savefig(output/'search_native_bev.png',dpi=160);plt.close(fig)
    # Invariants checked on actual frame data, independently of plot rendering.
    assert np.all(np.abs(offsets) <= fusion.bound) if offsets is not None else True
    for qi in range(len(chosen)):
        for slot in range(3):
            local_points=selected_local[qi,slot,selected_good[qi,slot]]
            assert np.all((np.maximum(abs(local_points)-fusion.bound,0)**2).sum(-1) <= fusion.cutoff**2+1e-5)
            inverse=np.linalg.inv(transforms[0,slot])
            native=inverse[:3,:3]@query[qi]+inverse[:3,3]
            np.testing.assert_allclose(transforms[0,slot,:3,:3]@native+transforms[0,slot,:3,3],query[qi],atol=1e-9)
    for qi,point in enumerate(query):
        for slot in (2,1,0):
            inverse=np.linalg.inv(transforms[0,slot])
            native=inverse[:3,:3]@point+inverse[:3,3]
            rows.append(dict(query=qi+1,range_m=float(radius[chosen[qi]]),query_xyz=point.tolist(),
                scales_m=scales[qi].tolist(),gap=3-slot,kept_candidates=int(selected_good[qi,slot].sum()),
                query_center_in_native_history=native.tolist(),
                native_center_shift_m=float(np.linalg.norm(native-point)),
                normalized_offsets=None if offsets is None else offsets[qi,slot].tolist()))
    np.savez_compressed(output/'selection.npz',query_indices=chosen,query_xyz=query,basis=basis,scales=scales,
        candidate_ids=selected_ids,candidate_valid=selected_good,candidate_local=selected_local,
        aligned_xyz=xyz,raw_xyz=raw[0],transforms=transforms[0],
        offsets=np.empty((0,)) if offsets is None else offsets)
    report=dict(scene=args.scene,order=args.order,annotation=str(annotation),
        radar_paths=[i['sparse_radar_path'] for i in infos],search_mode=fusion.search_mode,
        checkpoint=None if args.checkpoint is None else str(args.checkpoint),
        checkpoint_sha256=None if args.checkpoint is None else hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        gate_same_across_history=True,rows=rows)
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    write_report(output, report)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>RA-ADTA Scene 3 order 80</title>'
        '<h1>RA-ADTA 搜索范围：Scene '+args.scene+' / order '+str(args.order)+'</h1>'
        '<p>当前 Query 决定三个历史帧共同的几何门限；灰色为已对齐回波，蓝色为实际保留候选。'
        '橙线为三维候选支撑域的投影，绿虚线为学习偏移的边界。紫色叉为所注明checkpoint的有效采样中心。'
        '当前列只是几何参照，不做当前帧自融合。BEV投影内的点仍可能被Z方向过滤。</p>'
        '<p><a href="metrics.json">数值/权重来源</a> | <a href="selection.npz">完整选点数据</a></p>'
        '<p><a href="REPORT.md">公式、数值和复现说明</a></p>'
        '<img style="width:100%" src="search_bev.png"><img style="width:100%" src="search_xz.png">'
        '<h2>转换回各历史帧原始坐标</h2><img style="width:100%" src="search_native_bev.png">')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
