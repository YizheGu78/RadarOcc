#!/usr/bin/env python3
"""Single-frame and continuous occupancy comparisons using seven trained 20% checkpoints."""
import argparse
import copy
import hashlib
import html
import importlib
import json
from pathlib import Path
import subprocess
from functools import lru_cache
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
METHODS=('current_only','knn','ra_adta','unaligned_memory','learned_knn','centerformer','rodnet_tdc')
NAMES=dict(zip(METHODS,('Single frame','KNN','RA-ADTA','Unaligned memory','Learned KNN','CenterFormer','RODNet TDC')))
SERIES=ROOT/'work_dirs/geometry_v2/projection_fixed_20261112'
ANN=ROOT/'data/annotations/kradar_dict_test_official_temporal_doppler8.pkl'


@lru_cache(maxsize=8)
def scene_info_cameras(scene):
    from tools.render_scene3_camera_prediction_gt import load_infos,camera_files
    infos=[i for i in load_infos(ANN) if str(int(i['scene_id']))==str(int(scene))]
    camera_dir=ROOT/f'data/K-Radar-RGB/K-Radar/K-Radar-RGB/{int(scene)}/images_rb_switched'
    cameras=camera_files(camera_dir)
    if len(cameras)!=len(infos):
        raise ValueError('Camera/annotation counts differ; cannot assume ordinal synchronization')
    return {int(info['order_in_scene']):(info,cameras[k]) for k,info in enumerate(infos)}


def infos_and_camera(scene,order):
    return scene_info_cameras(str(scene))[order]


def infer(args):
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel,collate
    from mmdet3d.models import build_model
    from projects.occ_plugin.datasets.builder import custom_build_dataset
    from mmdet.apis import set_random_seed
    from temporal.experiments_v2.registry import PROJECTION_VERSION
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for the real spconv model; no substitute predictions are generated')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction,device=0)
    set_random_seed(42,deterministic=True)
    candidates=list((SERIES/args.method).glob('best_SSC_mean_epoch_*.pth'))
    if len(candidates)!=1:raise ValueError(f'Expected one best validation SSC checkpoint for {args.method}: {candidates}')
    checkpoint=candidates[0]
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    cfg=Config.fromstring(payload['meta']['config'],'.py')
    if cfg.get('projection_version')!=PROJECTION_VERSION:raise ValueError('Wrong projection checkpoint')
    if '20pct' not in cfg.data.train.ann_file:raise ValueError('Expected 20% training checkpoint')
    importlib.import_module(cfg.plugin_dir.rstrip('/').replace('/','.'))
    options=copy.deepcopy(cfg.data.test)
    options.update(ann_file=str(ANN),test_mode=True)
    options.pop('samples_per_gpu',None)
    dataset=custom_build_dataset(options)
    indices={int(info['order_in_scene']):i for i,info in enumerate(dataset.data_infos)
             if str(int(info['scene_id']))==str(int(args.scene))}
    for order in range(args.order,args.order+args.frames):
        info,camera=infos_and_camera(args.scene,order)
        if info['token']!=dataset.data_infos[indices[order]]['token']:
            raise ValueError('Frame token mismatch')
    model_options=copy.deepcopy(cfg.model)
    model_options.train_cfg=None
    # Selection geometry and trained ranker are unchanged; do not require a
    # train/val-only selection cache for a held-out scene's inference.
    if model_options.get('temporal_cfg'):
        model_options.temporal_cfg.debug=dict(enabled=False)
        selection=model_options.temporal_cfg.get('attention',{}).get('selection')
        if selection:
            selection['cache_dir']=None
    model=build_model(model_options,test_cfg=cfg.get('test_cfg'))
    state=payload['state_dict']
    torch.nn.modules.utils.consume_prefix_in_state_dict_if_present(state,'module.')
    # Old runs serialized these fixed constants; current code registers them
    # as nonpersistent buffers. Validate values before removing only these keys.
    legacy_constants=[]
    for key in ('azimuth_indices','elevation_indices','range_indices','temporal_plugin.coord_scales'):
        if key in state and key not in model.state_dict():
            torch.testing.assert_close(state[key],model.get_buffer(key))
            state.pop(key)
            legacy_constants.append(key)
    model.load_state_dict(state,strict=True)
    model.CLASSES=dataset.CLASSES
    parallel=MMDataParallel(model.cuda(),device_ids=[0]).eval()
    checkpoint_hash=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    annotation_hash=hashlib.sha256(ANN.read_bytes()).hexdigest()
    for order in range(args.order,args.order+args.frames):
        index=indices[order]
        info,camera=infos_and_camera(args.scene,order)
        frame_root=(args.output_dir/'frames'/f'{order:06d}' if args.frames>1 else args.output_dir)
        output=frame_root/args.method
        output.mkdir(parents=True,exist_ok=True)
        if args.resume and (output/'metadata.json').is_file():
            saved=json.loads((output/'metadata.json').read_text())
            if (saved['checkpoint_sha256']!=checkpoint_hash or saved['annotation_sha256']!=annotation_hash
                    or saved['token']!=info['token'] or saved['camera']!=str(camera)
                    or not (output/'prediction_xyz.npy').is_file() or not (output/'pred_c.npy').is_file()):
                raise ValueError(f'Resume protocol mismatch: {output}')
            print('REUSE',args.method,order,flush=True)
            continue
        batch=collate([dataset[index]],samples_per_gpu=1)
        print('INFER',args.method,info['token'],checkpoint,flush=True)
        with torch.no_grad():result=parallel(return_loss=False,rescale=True,**batch)
        logits=result['pred_c']
        if not torch.isfinite(logits).all():raise ValueError('Nonfinite occupancy logits')
        prediction=logits[0].argmax(0).cpu().numpy().astype(np.uint8)
        if prediction.shape!=(128,128,14):raise ValueError(f'Unexpected grid {prediction.shape}')
        # Save both unambiguous dense [x,y,z] and original save_occ sparse [z,y,x,label].
        np.save(output/'prediction_xyz.npy',prediction)
        xyz=np.argwhere(prediction!=0)
        np.save(output/'pred_c.npy',np.c_[xyz[:,[2,1,0]],prediction[tuple(xyz.T)]])
        confusions={key:np.asarray(result[key]).tolist() for key in
                    ('SC_metric','SC_metric_1','SC_metric_2','SSC_metric','SSC_metric_1','SSC_metric_2')}
        record=dict(method=args.method,name=NAMES[args.method],scene=args.scene,order=order,token=info['token'],
            radar=info['sparse_radar_path'],gt=info['occ_path'],camera=str(camera),
            camera_pairing='natural-sorted camera ordinal matched to full-scene annotation order, identical counts required',
            checkpoint=str(checkpoint),checkpoint_sha256=checkpoint_hash,
            epoch=payload['meta'].get('epoch'),training_annotation=cfg.data.train.ann_file,
            projection_version=cfg.projection_version,annotation=str(ANN),
            annotation_sha256=annotation_hash,
            history=[dict(token=dataset.data_infos[k]['token'],radar=dataset.data_infos[k]['sparse_radar_path'])
                     for k in dataset.sequence_indices[index]],
            prediction_shape=list(prediction.shape),confusions=confusions,
            peak_torch_allocated_mb=torch.cuda.max_memory_allocated()/1024**2,
            memory_fraction=args.memory_fraction,validated_nonpersistent_constants=legacy_constants)
        # This file is the renderer's completion marker: publish only when complete.
        with tempfile.NamedTemporaryFile(mode='w',dir=output,prefix='.metadata-',delete=False) as stream:
            json.dump(record,stream,indent=2)
            temporary=Path(stream.name)
        temporary.replace(output/'metadata.json')
        print('SAVED',output,'peak allocated MiB',record['peak_torch_allocated_mb'],flush=True)

        del logits,result,batch


def render(args):
    import numpy as np
    from PIL import Image,ImageDraw
    from tools.render_scene3_camera_prediction_gt import (load_sparse_occupancy,build_simple_overlay,
        render_simple_overlay,compose_frame,get_font,fit_image)
    output=args.output_dir;output.mkdir(parents=True,exist_ok=True)
    info,camera=infos_and_camera(args.scene,args.order)
    gt_coords,gt_labels=load_sparse_occupancy(Path(info['occ_path']),is_gt=True)
    style=SimpleNamespace(panel_size=600,azimuth=180.,elevation=65.,distance=82.,no_rotate=True,scene=args.scene)
    summaries=[];panels=[]
    for method in METHODS:
        directory=output/method
        meta=json.loads((directory/'metadata.json').read_text())
        if meta['token']!=info['token'] or meta['camera']!=str(camera):raise ValueError('Inconsistent method frame alignment')
        coords,labels=load_sparse_occupancy(directory/'pred_c.npy',is_gt=False)
        overlay,categories,stats=build_simple_overlay(coords,labels,gt_coords,gt_labels)
        if stats['gt_yellow']+stats['overlap_orange']!=int((gt_labels==2).sum()):
            raise ValueError('GT foreground count inconsistent')
        if stats['prediction_red']+stats['overlap_orange']!=int((labels==2).sum()):
            raise ValueError('Prediction foreground count inconsistent')
        panel=render_simple_overlay(overlay,categories,style)
        combined=compose_frame(camera,panel,info['token'],args.order,style)
        # Preserve the original legend/camera layout while adding method identity.
        header=Image.new('RGB',(combined.width,combined.height+40),'white')
        header.paste(combined,(0,40));draw=ImageDraw.Draw(header)
        draw.text((20,7),f'{NAMES[method]} | 20% training | best SSC_mean epoch {meta["epoch"]}',font=get_font(22),fill='black')
        header.save(directory/'comparison.png')
        panel.save(directory/'occupancy_overlay.png')
        (directory/'overlay_counts.json').write_text(json.dumps(stats,indent=2))
        summaries.append(dict(**meta,overlay_counts=stats))
        tile=Image.new('RGB',(600,650),'white')
        tile.paste(fit_image(panel,600,600,(255,255,255)),(0,40));d=ImageDraw.Draw(tile)
        d.text((15,8),f'{NAMES[method]} | epoch {meta["epoch"]}',font=get_font(23),fill='black')
        panels.append(tile)
        print('RENDERED',method,stats,flush=True)
    # Seven methods + one shared camera, in a 4x2 contact sheet.
    sheet=Image.new('RGB',(2400,1370),'white')
    for i,panel in enumerate(panels):sheet.paste(panel,((i%4)*600,(i//4)*650))
    cam=Image.open(camera).convert('RGB');cam.thumbnail((590,560))
    sheet.paste(cam,(1800+(600-cam.width)//2,650+50+(560-cam.height)//2))
    ImageDraw.Draw(sheet).text((1820,658),f'Camera | Scene {args.scene} order {args.order}',font=get_font(22),fill='black')
    draw=ImageDraw.Draw(sheet)
    for i,(label,color) in enumerate((('Predicted background',(26,115,242)),('Prediction foreground only',(242,38,26)),('GT foreground only',(255,209,26)),('Foreground overlap',(255,115,13)))):
        x=25+i*595
        draw.rectangle((x,1325,x+22,1347),fill=color)
        draw.text((x+32,1321),label,font=get_font(23),fill='black')
    sheet.save(output/'all_methods.png')
    (output/'manifest.json').write_text(json.dumps(summaries,indent=2))
    legend='<p>蓝色：预测背景占用；红色：仅预测前景；黄色：仅GT前景；橙色：预测与GT前景在同一体素重合。不是BEV投影重叠。</p>'
    table='<table border="1" cellpadding="7"><tr><th>方法</th><th>最佳epoch</th><th>预测前景体素</th><th>GT前景体素</th><th>前景重合体素</th></tr>'
    for item in summaries:
        counts=item['overlay_counts']
        table+=f'<tr><td>{item["name"]}</td><td>{item["epoch"]}</td><td>{counts["prediction_red"]+counts["overlap_orange"]}</td><td>{counts["gt_yellow"]+counts["overlap_orange"]}</td><td>{counts["overlap_orange"]}</td></tr>'
    table+='</table><p>体素数仅描述本帧，不能代替完整测试集IoU。GT背景没有单独绘制，蓝色来自模型预测。</p>'
    lines=[f'# Scene {args.scene} order {args.order}：七种20%训练模型Occupancy对比','',
        f'统一帧token：{info["token"]}',f'雷达：{info["sparse_radar_path"]}',f'GT：{info["occ_path"]}',f'相机：{camera}',
        '相机沿用既有渲染器的自然排序帧序同步，并检查相机与完整场景标注帧数相等。未进行图像像素级投影。','',
        '全部选择各自验证集SSC_mean最佳checkpoint，不根据本帧表现挑选权重。使用修正投影系列，验证训练标注为20%划分。',
        '每种方法保持训练时的网络和时序策略；当前帧均相同。Learned KNN在完整test历史上按同一冻结ranker在线选点，不读取仅含train/val的缓存。',
        '旧checkpoint曾持久化的固定坐标buffer，先检查与当前常量数值一致，再按当前nonpersistent注册方式加载；其余参数严格加载。',
        '预测保存两种格式：prediction_xyz.npy为dense [x,y,z]，pred_c.npy为sparse [z,y,x,class]；GT按原始[x,y,z,class]读入后统一坐标。',
        '蓝色=预测背景占用；红色=仅预测前景；黄色=仅GT前景；橙色=同一个三维体素的前景重合。绘图视角固定，ego位于下方。',
        '不训练、不更新checkpoint、不修改原始数据；GPU推理逐个方法执行，显存上限20%，绘图使用软件OpenGL。','',
        '| 方法 | 最佳epoch | 预测前景体素 | GT前景体素 | 前景重合体素 |','|---|---:|---:|---:|---:|']
    for item in summaries:
        counts=item['overlay_counts']
        lines.append(f'| {item["name"]} | {item["epoch"]} | {counts["prediction_red"]+counts["overlap_orange"]} | {counts["gt_yellow"]+counts["overlap_orange"]} | {counts["overlap_orange"]} |')
    lines+=['','这些数字只描述本帧，不可用于替代完整数据集评价。每项checkpoint路径、SHA256、训练标注、历史输入和GPU峰值记录见manifest.json。','',
        '## 复现','', '```bash','source use_radarocc5060.sh',
        'for method in current_only knn ra_adta unaligned_memory learned_knn centerformer rodnet_tdc; do',
        f'  python tools/temporal_vis/compare_occupancy_methods.py infer --method "$method" --scene {args.scene} --order {args.order} --output-dir {output} || break',
        'done','export PYTHONPATH="$PWD"','export LIBGL_ALWAYS_SOFTWARE=1','export ETS_TOOLKIT=qt',
        f'xvfb-run -a /home/user1/miniconda3/envs/radarocc-vis/bin/python tools/temporal_vis/compare_occupancy_methods.py render --scene {args.scene} --order {args.order} --output-dir {output}','```']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    cards=''.join(f'<h2>{html.escape(NAMES[m])}</h2><a href="{m}/comparison.png"><img style="width:100%;max-width:1200px" src="{m}/comparison.png"></a>' for m in METHODS)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Seven-method occupancy comparison</title>'
        f'<h1>Scene {args.scene} / order {args.order}：20%训练模型Occupancy对比</h1>'
        f'<p>全部使用各自验证集SSC_mean最佳权重，统一GT、相机、坐标、视角和配色。帧序号指order_in_scene={args.order}，不是雷达文件编号。</p>'+legend+
        f'<p>Token：{html.escape(info["token"])}；相机：{html.escape(camera.name)}。'
        '<a href="manifest.json">权重、帧对应与推理记录</a> | <a href="REPORT.md">复现说明</a></p>'+table+'<a href="all_methods.png"><img style="width:100%" src="all_methods.png"></a>'+cards)
    print('COMPLETE',output/'index.html',flush=True)


def render_sequence(args):
    """Reuse the exact single-frame 3D renderer, then encode synchronized clips."""
    import time
    output=args.output_dir
    order_list=list(range(args.order,args.order+args.frames))
    reference=args.reference_order if args.reference_order is not None else args.order
    if reference not in order_list:raise ValueError('Reference order must lie inside sequence')
    initial_index=reference-args.order
    for order in order_list:
        frame_root=output/'frames'/f'{order:06d}'
        ready=lambda:all((frame_root/m/'metadata.json').is_file() for m in METHODS)
        deadline=time.monotonic()+args.wait_seconds
        while not ready():
            if time.monotonic()>deadline:raise RuntimeError(f'Predictions not ready: frame {order}')
            time.sleep(2)
        # A completed manifest is written after all seven frame images exist.
        if args.resume and (frame_root/'index.html').is_file():
            rows=json.loads((frame_root/'manifest.json').read_text())
            if (len(rows)!=7 or any(r['order']!=order for r in rows)
                    or any(not (frame_root/m/'comparison.png').is_file() for m in METHODS)):
                raise ValueError(f'Invalid rendered resume frame: {order}')
            print('REUSE_RENDER',order,flush=True)
        else:
            render(SimpleNamespace(**dict(vars(args),order=order,output_dir=frame_root)))
        print('FRAME_COMPLETE',order,flush=True)
    output.mkdir(parents=True,exist_ok=True)
    videos=[('all_methods','all_methods.png')]+[(m,f'{m}/comparison.png') for m in METHODS]
    for name,pattern in videos:
        target=output/(name+'.mp4')
        command=['ffmpeg','-y','-loglevel','error','-framerate',str(args.fps),
            '-start_number',str(args.order),'-i',str(output/'frames'/'%06d'/pattern),
            '-frames:v',str(args.frames),'-c:v','libx264','-threads','2','-crf','20',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
        subprocess.run(command,check=True)
        probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=nb_frames,width,height,r_frame_rate,duration','-of','json',str(target)]))
        stream=probe['streams'][0]
        if int(stream['nb_frames'])!=args.frames:raise ValueError(f'Wrong video length: {target}')
        print('VIDEO_COMPLETE',name,stream,flush=True)
    manifest=[]
    for order in order_list:
        rows=json.loads((output/'frames'/f'{order:06d}'/'manifest.json').read_text())
        expected,camera=infos_and_camera(args.scene,order)
        if any(r['token']!=expected['token'] or r['camera']!=str(camera) for r in rows):
            raise ValueError('Sequence frame synchronization mismatch')
        manifest.append(dict(order=order,token=expected['token'],camera=str(camera),methods=rows))
    (output/'sequence_manifest.json').write_text(json.dumps(manifest,indent=2))
    first=Path(manifest[0]['camera']).name;last=Path(manifest[-1]['camera']).name
    (output/'sequence_info.json').write_text(json.dumps(dict(scene=args.scene,start=args.order,end=order_list[-1],frames=args.frames,reference_order=reference,before=initial_index,after=args.frames-initial_index-1,fps=args.fps),indent=2))
    controls='<button onclick="playAll()">同步播放全部</button> <button onclick="pauseAll()">全部暂停</button> <button onclick="seekAll(0)">回到开头</button>'
    cards=''.join(f'<h2>{html.escape(NAMES[m])}</h2><video class="method" controls preload="metadata" src="{m}.mp4" style="width:100%;max-width:1200px"></video>' for m in METHODS)
    js=('<script>const vids=[...document.querySelectorAll("video")];'
        'function seekAll(t){vids.forEach(v=>v.currentTime=t)}'
        'function pauseAll(){vids.forEach(v=>v.pause())}'
        'function playAll(){const t=vids[0].currentTime;vids.forEach(v=>{v.currentTime=t;v.play()})}'
        'const slider=document.getElementById("frame");'
        f'const start={args.order};slider.oninput=()=>{{const k=Number(slider.value);document.getElementById("frameLabel").textContent=start+k;document.getElementById("frameImage").src="frames/"+String(start+k).padStart(6,"0")+"/all_methods.png";document.getElementById("frameLink").href="frames/"+String(start+k).padStart(6,"0")+"/index.html";}};'
        '</script>')
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>100-frame occupancy comparison</title>'
        f'<h1>场景{args.scene}：{args.order}～{order_list[-1]}，连续{args.frames}帧Occupancy对比</h1>'
        f'<p>相机：{html.escape(first)} ～ {html.escape(last)}；{args.fps}fps，时长{args.frames/args.fps:g}秒。七种方法均为相同20%训练最佳权重。'
        f'参照帧为第{reference}帧：之前{initial_index}帧、当前帧、之后{args.frames-initial_index-1}帧。视频从第{args.order}帧开始。'
        '沿用单帧图的相机、GT、视角及配色。时序方法对每个当前帧均使用其自身真实历史帧。</p>'
        '<p>蓝=预测背景；红=仅预测前景；黄=仅GT前景；橙=同一三维体素的前景重合。GT背景不单独显示。</p>'
        '<p><a href="sequence_manifest.json">全部帧、权重、历史输入与体素统计</a> | <a href="REPORT.md">复现说明</a></p>'+
        controls+'<h2>七种方法同步总览</h2><video controls preload="metadata" src="all_methods.mp4" style="width:100%"></video>'
        f'<h2>逐帧查看：第<span id="frameLabel">{reference}</span>帧</h2><input id="frame" type="range" min="0" max="{args.frames-1}" value="{initial_index}" style="width:95%">'
        f'<a id="frameLink" href="frames/{reference:06d}/index.html"><img id="frameImage" src="frames/{reference:06d}/all_methods.png" style="width:100%"></a>'+
        cards+js)
    lines=[f'# 场景{args.scene}连续{args.frames}帧Occupancy对比','',
        f'帧范围：order_in_scene={args.order}～{order_list[-1]}（包含两端）。相机{first}～{last}。',
        f'参照帧{reference}：前{initial_index}帧＋参照帧＋后{args.frames-initial_index-1}帧。',
        f'七种20%训练最佳SSC_mean权重保持不变，每种模型真实推理{args.frames}次，共{args.frames*7}次。',
        '每帧保留原始模型预测、GT/相机路径、checkpoint SHA256、历史输入、七张对比图及总览图，记录见sequence_manifest.json与frames子目录。',
        f'总览视频和七个单方法视频均为{args.fps}fps、{args.frames}帧；每个视频已通过ffprobe检查帧数。',
        '相机对应由完整场景标注序号与相机自然排序序号确定，并校验数量和每个token。模型不训练，GT仅用于评价及叠加。',
        '单帧绘图使用既有Mayavi渲染函数，参数和颜色与第428帧静态图一致；视角固定，各方法同帧共享GT/相机。',
        '', '## 复现','', '```bash','source use_radarocc5060.sh',
        'for method in current_only knn ra_adta unaligned_memory learned_knn centerformer rodnet_tdc; do',
        f'  python tools/temporal_vis/compare_occupancy_methods.py infer --method "$method" --scene {args.scene} --order {args.order} --frames {args.frames} --resume --output-dir {output} || break',
        'done','export PYTHONPATH="$PWD"','export LIBGL_ALWAYS_SOFTWARE=1','export ETS_TOOLKIT=qt',
        f'xvfb-run -a /home/user1/miniconda3/envs/radarocc-vis/bin/python tools/temporal_vis/compare_occupancy_methods.py render-sequence --scene {args.scene} --order {args.order} --frames {args.frames} --reference-order {reference} --resume --fps {args.fps} --output-dir {output}','```']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('SEQUENCE_COMPLETE',output/'index.html',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('infer','render','render-sequence'))
    parser.add_argument('--method',choices=METHODS)
    parser.add_argument('--frames',type=int,default=1)
    parser.add_argument('--fps',type=int,default=10)
    parser.add_argument('--reference-order',type=int)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--wait-seconds',type=int,default=0)
    parser.add_argument('--scene',default='3')
    parser.add_argument('--order',type=int,default=530)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--memory-fraction',type=float,default=.20)
    args=parser.parse_args()
    if args.frames<1 or args.fps<1:parser.error('frames and fps must be positive')
    if args.action=='infer':
        if args.method is None:parser.error('--method is required for infer')
        infer(args)
    elif args.action=='render-sequence':render_sequence(args)
    else:render(args)

if __name__=='__main__':main()
