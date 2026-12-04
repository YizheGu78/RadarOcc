#!/usr/bin/env python3
"""Inspect unaligned-memory attention; no learned coordinate warp is implied."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import torch
from mmcv import Config
from temporal.fusion.unaligned_memory import UnalignedMemoryTemporal
from temporal.core.ego_alignment import RadarBinGeometry, align_to_current, KRADAR_COORDINATES
from tools.temporal_vis.vis_p1_reflection_regions import load_scene
from projects.occ_plugin.occupancy.detectors.radarocc_self_small import RadarOcc_small


def plot_q3_features(output, captured, original, fused, query):
    """Show actual activations, not attention weights or inferred coordinates."""
    q=2
    encoded=captured['input'][q]+captured['position'][q]+captured['time']
    memory=np.concatenate(captured['memory'],axis=0)
    gate=1/(1+np.exp(-captured['gate'][q]))
    correction=.5*np.tanh(captured['output'][q])
    multiplier=np.exp(correction)
    continuous=[0,1,2,6,7]
    before=original[q];after=fused[q]
    np.testing.assert_allclose(after[continuous],before[continuous]*multiplier,rtol=2e-6)
    np.testing.assert_array_equal(after[3:6],before[3:6])
    np.testing.assert_allclose(captured['gated'][q],gate*captured['layer2'][q],rtol=2e-6,atol=1e-6)
    vectors=np.stack([encoded,captured['attn1'][q],captured['layer1'][q],
                      captured['attn2'][q],captured['layer2'][q],captured['gated'][q]])
    labels=['Current encoded Q3 (feature + position + time)',
            'Layer1 attention output from history memory',
            'Layer1 Q3 after attention residual + FFN',
            'Layer2 attention output from history memory',
            'Layer2 Q3 after attention residual + FFN',
            'Gate x final Q3 (input to correction head)']
    fig,axes=plt.subplots(4,1,figsize=(15,15),constrained_layout=True,
                          gridspec_kw={'height_ratios':[2.4,1,2.7,1]})
    limit=float(abs(vectors).max())
    im=axes[0].imshow(vectors,cmap='coolwarm',aspect='auto',vmin=-limit,vmax=limit)
    axes[0].set_yticks(range(len(labels)),labels,fontsize=8)
    axes[0].set(xlabel='Latent channel index (0..63)',title='Actual Q3 activations: signed values, shared color scale')
    fig.colorbar(im,ax=axes[0],label='Feature value',shrink=.7)
    axes[1].bar(np.arange(64),gate,color='#25848e')
    axes[1].set(ylim=(0,1),xlabel='Latent channel index',ylabel='Gate value',title='Learned per-channel gate (not attention)')
    lim=float(abs(memory).max())
    im=axes[2].imshow(memory,cmap='coolwarm',aspect='auto',vmin=-lim,vmax=lim)
    for y in (255.5,511.5):axes[2].axhline(y,color='black',lw=1)
    axes[2].set(xlabel='Latent channel index',ylabel='Memory token index',
                title='Actual compressed history memory: 256 tokens each from t-3 / t-2 / t-1')
    fig.colorbar(im,ax=axes[2],label='Memory feature value',shrink=.7)
    colors=['#db8733' if x>=1 else '#386eb9' for x in multiplier]
    axes[3].bar(range(5),100*(multiplier-1),color=colors)
    axes[3].set_xticks(range(5),[f'descriptor[{c}]' for c in continuous])
    axes[3].axhline(0,color='black',lw=.8)
    axes[3].set(ylabel='Change (%)',title='Actual final change to the five continuous descriptor channels')
    for i,value in enumerate(multiplier):axes[3].annotate(f'{value:.6f}x',(i,100*(value-1)),ha='center',va='bottom',fontsize=9)
    fig.suptitle(f'Q3 feature trace | xyz={np.round(query,3).tolist()} | No coordinate warp\n'
                 '64 latent dimensions have no predefined labels such as car / road; feature changes do not establish accuracy gains.')
    fig.savefig(output/'q3_feature_trace.png',dpi=150);plt.close(fig)
    np.savez_compressed(output/'q3_features.npz',encoded=encoded,memory=memory,
        layer1_attention=captured['attn1'][q],layer1_output=captured['layer1'][q],
        layer2_attention=captured['attn2'][q],layer2_output=captured['layer2'][q],
        gate=gate,gated=captured['gated'][q],correction=correction,multiplier=multiplier,
        original_descriptor=before,fused_descriptor=after,query_xyz=query)
    summary=dict(query_xyz=query.tolist(),original_descriptor=before.tolist(),fused_descriptor=after.tolist(),
        continuous_channels=continuous,multiplier=multiplier.tolist(),change_percent=(100*(multiplier-1)).tolist(),
        encoded_norm=float(np.linalg.norm(encoded)),
        layer1_history_attention_norm=float(np.linalg.norm(captured['attn1'][q])),
        layer2_history_attention_norm=float(np.linalg.norm(captured['attn2'][q])),
        final_query_norm=float(np.linalg.norm(captured['layer2'][q])),
        note='Attention output is the actual projected value aggregation. It is not an independently additive output in raw descriptor space.')
    (output/'q3_features.json').write_text(json.dumps(summary,indent=2))
    rows=''.join(f'<tr><td>{c}</td><td>{before[c]:.7g}</td><td>{after[c]:.7g}</td>'
                 f'<td>{multiplier[i]:.6f}</td><td>{100*(multiplier[i]-1):+.4f}%</td></tr>' for i,c in enumerate(continuous))
    (output/'q3_features.html').write_text('<!doctype html><meta charset="utf-8"><title>Q3 actual feature trace</title>'
        '<h1>Q3实际读取到的特征与最终修改</h1><p><a href="index.html">返回Attention图</a> | '
        '<a href="q3_features.json">数值摘要</a> | <a href="q3_features.npz">完整64维特征和768个memory向量</a></p>'
        '<p>这里画的是运行时真实的特征数值，不是Attention权重。64维编码没有预先指定的车辆/地面语义。</p>'
        '<p>第1幅图从上到下：当前Q3编码、第一层从历史memory读回的输出、第一层更新后的Q3、第二层读回的输出、第二层更新后的Q3、Gate控制后的特征。'
        'Attention读回输出含Value与输出投影，之后还经过残差和FFN，不能把它直接理解成原始特征上的加法量。</p>'
        '<p>历史memory图每行是一个64维向量，三段依次来自t−3、t−2、t−1；它们没有唯一的三维坐标，不能当作点云画出来。</p>'
        '<img style="width:100%" src="q3_feature_trace.png">'
        '<h2>Q3原始descriptor最终变化</h2><table border="1" cellpadding="8"><tr><th>通道</th><th>融合前</th><th>融合后</th><th>倍率</th><th>变化比例</th></tr>'+rows+'</table>'
        '<p>descriptor[3:6]三个Doppler索引保持不变。最终仍是乘法校正；特征有变化不等于预测一定更准确，也不能单凭这里证明历史提供了目标对应信息。'
        '本次用已有20%无对齐模型epoch3最佳权重，不是全量模型。</p>')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene',default='3')
    parser.add_argument('--order',type=int,default=80)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    # Use the trained experiment's saved architecture and metadata.
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=Config.fromstring(checkpoint['meta']['config'],'.py')
    module=UnalignedMemoryTemporal(**cfg.model.unaligned_temporal).eval()
    prefix='temporal_plugin.'
    state={k.removeprefix('module.')[len(prefix):]:v for k,v in checkpoint['state_dict'].items()
           if k.removeprefix('module.').startswith(prefix)}
    # Older checkpoints persisted this constant; current code makes it nonpersistent.
    if 'coord_scales' in state:
        torch.testing.assert_close(state.pop('coord_scales'),module.coord_scales)
    module.load_state_dict(state,strict=True)
    metadata=dict(epoch=checkpoint['meta'].get('epoch'),training_annotation=cfg.data.train.ann_file,
                  projection_version=cfg.get('projection_version'))
    del checkpoint
    annotation,scene=load_scene(ROOT,None,args.scene)
    lookup={int(i['order_in_scene']):i for i in scene}
    infos=[lookup[args.order-gap] for gap in (3,2,1,0)]
    features=[];coords=[]
    for info in infos:
        if not info.get('ego_pose_valid'):raise ValueError('Missing reference ego pose')
        with np.load(info['sparse_radar_path']) as z:
            radar={k:torch.as_tensor(z[k].copy())[None] for k in
                   ('power_val','range_ind','azimuth_ind','elevation_ind')}
        feature,indices,_=RadarOcc_small._prepare_p1_frame(None,radar)
        features.append(feature);coords.append(indices[:,[2,3,1]])
    features=torch.stack(features)[None];coords=torch.stack(coords)[None]
    geometry=RadarBinGeometry.from_file('data/K-Radar-official-meta/resources/info_arr.mat',
                                        coordinate_convention=KRADAR_COORDINATES)
    raw=geometry.to_xyz(coords.numpy())
    aligned,transforms=align_to_current(raw,np.asarray([i['ego_pose'] for i in infos])[None])
    r=np.linalg.norm(raw[0,-1],axis=-1)
    chosen=[]
    for target in (15,35,65):
        eligible=np.flatnonzero((abs(r-target)<2)&(abs(raw[0,-1,:,1])<target*.25)
                               &(abs(raw[0,-1,:,2])<3))
        if not len(eligible):raise ValueError('No visualization query')
        chosen.append(int(eligible[torch.argmax(features[0,-1,eligible,2]).item()]))
    chosen=np.asarray(chosen)
    kwargs=dict(frame_offsets=np.asarray([[-3,-2,-1,0]]),valid_mask=np.ones((1,4),bool))
    captured_features={'memory':[]}
    captured_compression=[]
    captured_layers=[np.zeros((3,3*module.memory_tokens+1),np.float32) for _ in module.layers]
    print('Forward reference (no attention instrumentation)',flush=True)
    with torch.inference_mode(): reference,_=module(features,coords,**kwargs)
    compressor_forward=module.compressor.attention.forward
    def capture_compression(*a,**kw):
        kw.update(need_weights=True,average_attn_weights=True)
        result,weights=compressor_forward(*a,**kw)
        captured_compression.append(weights[0].detach().cpu().numpy().copy())
        return result,weights
    def trace_layer(layer_index):
        original=module.layers[layer_index].attention.forward
        position=0
        def forward(*a,**kw):
            nonlocal position
            length=a[0].shape[1]
            rows=np.flatnonzero((chosen>=position)&(chosen<position+length))
            if len(rows):
                kw.update(need_weights=True,average_attn_weights=True)
                result,weights=original(*a,**kw)
                captured_layers[layer_index][rows]=weights[0,chosen[rows]-position].detach().cpu().numpy()
                captured_features.setdefault(f'attn{layer_index+1}',np.zeros((3,64),np.float32))[rows]=result[0,chosen[rows]-position].detach().cpu().numpy()
            else:result,weights=original(*a,**kw)
            position+=length
            return result,weights
        return forward
    def capture_encoding(name):
        def hook(mod,inputs,result):
            captured_features[name]=result[0,-1,chosen].detach().cpu().numpy().copy()
        return hook
    def capture_memory(mod,inputs,result):
        captured_features['memory'].append(result[0].detach().cpu().numpy().copy())
    def capture_chunk(name, capture_input=False):
        position=0
        def hook(mod,inputs,result):
            nonlocal position
            length=result.shape[1]
            rows=np.flatnonzero((chosen>=position)&(chosen<position+length))
            if len(rows):
                captured_features.setdefault(name,np.zeros((3,result.shape[-1]),np.float32))[rows]=result[0,chosen[rows]-position].detach().cpu().numpy()
                if capture_input:
                    captured_features.setdefault('gated',np.zeros((3,64),np.float32))[rows]=inputs[0][0,chosen[rows]-position].detach().cpu().numpy()
            position+=length
        return hook
    def capture_time(mod,inputs,result):
        captured_features['time']=result[0,-1].detach().cpu().numpy().copy()
    print('Forward with attention capture (weights only; no training)',flush=True)
    with ExitStack() as stack:
        for name in ('input','position'):
            handle=getattr(module,name).register_forward_hook(capture_encoding(name))
            stack.callback(handle.remove)
        stack.callback(module.time.register_forward_hook(capture_time).remove)
        stack.callback(module.compressor.register_forward_hook(capture_memory).remove)
        stack.callback(module.gate.register_forward_hook(capture_chunk('gate')).remove)
        stack.callback(module.output.register_forward_hook(capture_chunk('output',True)).remove)
        stack.enter_context(patch.object(module.compressor.attention,'forward',capture_compression))
        for i,layer in enumerate(module.layers):
            stack.callback(layer.register_forward_hook(capture_chunk(f'layer{i+1}')).remove)
            stack.enter_context(patch.object(layer.attention,'forward',trace_layer(i)))
        with torch.inference_mode(): traced,_=module(features,coords,**kwargs)
    # need_weights=True may select a different numerical attention kernel.
    # Compare in signed-log space because raw power may be ~1e34.
    signed_log=lambda x: x.sign()*torch.log1p(x.abs())
    error=float((signed_log(reference)-signed_log(traced)).abs().max())
    torch.testing.assert_close(signed_log(reference),signed_log(traced),atol=1e-4,rtol=1e-5)
    np.testing.assert_allclose(np.asarray(captured_compression).sum(-1),1,atol=1e-5)
    for weights in captured_layers:np.testing.assert_allclose(weights.sum(-1),1,atol=1e-5)
    memory_count=module.memory_tokens
    # Product of head-averaged attention matrices is a connectivity proxy.
    # It is NOT exact attribution: latent residuals, FFNs, projections, gates and
    # the previous temporal layer's query update are not represented by this product.
    maps=np.stack([np.stack([weights[:,f*memory_count:(f+1)*memory_count]@captured_compression[f]
                            for f in range(3)],axis=1) for weights in captured_layers])
    np.testing.assert_allclose(maps.sum(axis=(2,3)),1,atol=1e-5)
    output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
    query=raw[0,-1,chosen]
    feature_summary=plot_q3_features(output,captured_features,features[0,-1,chosen].numpy(),
                                     traced[0,chosen].numpy(),query[2])
    metrics=[]
    for layer in range(len(module.layers)):
        for qi in range(3):
            for slot in (2,1,0):
                weight=maps[layer,qi,slot]
                mass=float(weight.sum());conditional=weight/mass
                nearest=np.linalg.norm(aligned[0,slot]-query[qi],axis=-1)
                metrics.append(dict(layer=layer+1,query=qi+1,gap=3-slot,frame_attention_mass=mass,
                    conditional_mass_within_3m=float(conditional[nearest<=3].sum()),
                    uniform_fraction_within_3m=float((nearest<=3).mean()),
                    conditional_entropy_normalized=float(-(conditional*np.log(conditional.clip(1e-30))).sum()/np.log(len(weight))),
                    weighted_mean_distance_m=float((conditional*nearest).sum())))
    for layer in range(len(module.layers)):
        fig,panels=plt.subplots(3,6,figsize=(22,11),constrained_layout=True)
        for qi in range(3):
            for gap in (1,2,3):
                slot=3-gap
                conditional=maps[layer,qi,slot]/maps[layer,qi,slot].sum()
                relative=conditional*len(conditional) # 1 = uniform per-token attention
                for view,points in enumerate((raw[0,slot],aligned[0,slot])):
                    ax=panels[qi,2*(gap-1)+view]
                    # Draw all historical P1 tokens; sort so higher weights remain visible.
                    order=np.argsort(relative,kind='stable')
                    plot=ax.scatter(points[order,0],points[order,1],c=relative[order],s=2,
                        cmap='inferno',norm=LogNorm(vmin=.1,vmax=10),rasterized=True)
                    ax.scatter(*query[qi,:2],marker='*',s=85,c='#16cfe0',edgecolors='black',lw=.4)
                    if view==0:
                        inv=np.linalg.inv(transforms[0,slot]);native=inv[:3,:3]@query[qi]+inv[:3,3]
                        ax.scatter(*native[:2],marker='+',s=70,c='#28eb58',lw=1.5)
                    ax.set(xlim=(0,82),ylim=(-45,45),xlabel='X (m)',ylabel='Y (m)',
                        title=f'Q{qi+1} t-{gap}: '+('native / no warp' if view==0 else 'pose-aligned reference'))
                    ax.set_aspect('equal');ax.grid(alpha=.12)
        fig.colorbar(plot,ax=panels.ravel().tolist(),label='Attention connectivity / uniform weight (log scale)',shrink=.65)
        fig.suptitle(f'Unaligned memory layer {layer+1} | Scene {args.scene} order {args.order}\n'
            'Same attention colors in each pair; only display coordinates change. Cyan star=current Q; green +=pose-predicted history location.\n'
            'Attention connectivity is NOT a learned coordinate transform. No GT used.')
        fig.savefig(output/f'layer{layer+1}_attention_comparison.png',dpi=140);plt.close(fig)
    np.savez_compressed(output/'attention.npz',query_indices=chosen,query_xyz=query,
        compressor_attention=np.stack(captured_compression),temporal_attention=np.stack(captured_layers),
        connectivity=maps,raw_xyz=raw[0],aligned_xyz=aligned[0],transforms=transforms[0])
    relative_maps=maps/maps.sum(-1,keepdims=True)*maps.shape[-1]
    attention_range=[float(relative_maps.min()),float(relative_maps.max())]
    query_variation=float(abs(relative_maps-relative_maps[:,:1]).max())
    report=dict(q3_feature_summary=feature_summary,relative_attention_range=attention_range,max_query_difference_in_relative_attention=query_variation,
        scene=args.scene,order=args.order,annotation=str(annotation),checkpoint=str(args.checkpoint),
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),**metadata,
        query_xyz=query.tolist(),query_range_m=r[chosen].tolist(),
        max_signed_log_output_difference=error,learned_coordinate_transform=False,
        attention_proxy='product of head-averaged query-to-memory and memory-to-source weights, separately for each temporal layer',
        diagnostics=metrics)
    (output/'metrics.json').write_text(json.dumps(report,indent=2))
    lines=['# 无对齐 memory：Attention 与位姿对齐参考','',
        '模型没有输出任何点的位移、旋转或平移矩阵；以下图只能检查历史特征关注关系，不能作为学会几何对齐的证据。',
        f"权重：`{args.checkpoint}`；epoch={metadata['epoch']}；训练标注：`{metadata['training_annotation']}`。",
        f"场景{args.scene}，order={args.order}；当前Q的斜距："+', '.join(f'{v:.2f}m' for v in r[chosen])+ '。',
        'Q选择与前次RA-ADTA图一致：15/35/65m附近±2m，|Y|<目标距离×0.25，|Z|<3m，取power[2]最大点。',
        '', '## 模型流程','',
        '每帧43750×8 → signed-log → 64维特征编码＋原始球坐标索引位置编码＋帧间隔编码。',
        '每个历史帧：256个可学习latent通过Cross-Attention读取43750个回波，压缩成256×64 memory；3帧合成768×64。',
        '当前Token通过两层Cross-Attention＋FFN读取memory，经Gate和输出层生成5个连续通道的乘法校正。',
        '模型不使用ego pose，不做坐标warp，也不输出可视化意义上的对齐点云。',
        '', '## 图的读取及限制','',
        '每行一个Q，每个历史帧两列：左列为原始历史坐标，右列仅在画图时使用位姿变换。每对图颜色完全相同，右图不是网络预测的坐标。',
        '青色星号是当前Q；左图绿色加号是用位姿逆变换得到的对应搜索位置，仅用于参照，未输入模型。',
        '颜色来自 当前Q→memory 的多头平均权重，乘上 memory→原始历史Token 的多头平均权重。每帧内部归一化后，除以均匀权重1/43750。颜色1表示等于均匀关注，10表示均匀值的10倍。显示范围0.1～10，超限颜色饱和。',
        '这是Attention连接强度近似，不是完整特征贡献或目标对应概率。它没有追踪残差、FFN、Value投影、gate或前一时序层的完整信息传播。两个层分别展示，未声称得到完整网络归因。',
        '没有GT参与。这是test场景的解释性诊断，不用于重新选参或证明目标匹配正确。',
        '', '## 本帧观察','',
        f'这三个Q、两个层的多头平均Attention连接图相对均匀权重范围为{attention_range[0]:.6f}～{attention_range[1]:.6f}。不同Q之间同层同历史帧的最大相对权重差为{query_variation:.8g}。',
        '图中颜色接近一致是数值结果，不是把颜色归一化隐藏了差异；本样例未显示出局部空间集中。该结论仅针对这些Q的多头平均连接代理，不能代替逐head检查、全数据集评价或occupancy因果消融。',
        '', '## 数值检查','',
        f'开启权重读取与正常前向的最大signed-log输出差：{error:.8g}（容差检查通过）。',
        '压缩和时序Attention权重归一化检查通过。位姿仅用于事后绘图与距离统计。',
        '', '| 层 | Q | 历史 | 帧内Attention质量在位姿对应位置3m内 | 均匀关注基准 | 归一化熵 |',
        '|---|---|---|---:|---:|---:|']
    for row in metrics:
        lines.append(f"| {row['layer']} | Q{row['query']} | t-{row['gap']} | {row['conditional_mass_within_3m']:.2%} | {row['uniform_fraction_within_3m']:.2%} | {row['conditional_entropy_normalized']:.4f} |")
    lines+=['','3m球仅是事后描述性窗口，不是该模型搜索范围，也不是预先指定的正确匹配GT。',
        '熵越接近1表示关注越分散，不能仅凭此判断occupancy性能。', '', '## 复现','', '```bash',
        'source use_radarocc5060.sh',
        f'python tools/temporal_vis/visualize_unaligned_memory.py --scene {args.scene} --order {args.order} --checkpoint {args.checkpoint} --output-dir {output}', '```']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Unaligned memory Attention</title>'
        '<h1>无对齐memory：历史关注区域与位姿参考</h1>'
        '<h2><a href="q3_features.html">新增：查看Q3实际读回的特征及融合前后变化</a></h2>'
        f'<p>本帧三个Q的相对关注权重范围：{attention_range[0]:.6f}～{attention_range[1]:.6f}，几乎均匀；图中颜色相近是实际结果。</p><p>此模型没有预测坐标变换。右列是用位姿处理的显示参考，不能称作网络学会的对齐结果。</p>'
        '<p>每对图的颜色完全相同；颜色表示Attention连接强度相对均匀关注的倍数。青星为当前Q；绿加号为位姿预测的历史位置。</p>'
        '<p><a href="REPORT.md">完整流程、指标与限制</a> | <a href="metrics.json">数值结果与checkpoint来源</a></p>'+
        ''.join(f'<h2>第{i+1}层</h2><img style="width:100%" src="layer{i+1}_attention_comparison.png">' for i in range(len(module.layers))))
    print('Complete:',output,flush=True)
    print('Max signed-log output difference:',error,flush=True)
    for row in metrics:
        print(row,flush=True)

if __name__=='__main__':main()
