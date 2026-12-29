"""CPU oracles for the Cartesian boundary, cache and clip update contract."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from temporal.cartesian.fusion import CartesianGridKNN, CartesianKNNFusion
from temporal.fusion.local_attention import LocalTemporalAttention

torch.set_num_threads(1)


def poses():
    result = np.repeat(np.eye(4)[None],4,axis=0)
    for i, angle in enumerate((.17,-.12,.06,0.)):
        result[i,:3,:3] = [[math.cos(angle),-math.sin(angle),0],
                           [math.sin(angle),math.cos(angle),0],[0,0,1]]
        result[i,:3,3] = [(.37,.21,.08,0)[i],(.11,-.16,.13,0)[i],(.07,.1,-.05,0)[i]]
    return result


class CartesianAttentionTest(unittest.TestCase):
    def test_native_tree_matches_bruteforce_aligned_lidar_geometry(self):
        grid = CartesianGridKNN((4,3,2),(0,-1.5,-1,4,1.5,1),k=3,radius_m=1.3)
        pose = poses()
        ids, good, relative = grid.neighbors(pose,[True,False,True,True])
        self.assertFalse(good[:,1].any())
        current = grid.centres
        for frame in [0,2]:
            transform = np.linalg.inv(pose[-1]) @ pose[frame]
            source = current @ transform[:3,:3].T+transform[:3,3]
            distance = np.linalg.norm(current[:,None]-source[None],axis=-1)
            order = np.argsort(distance,axis=1)[:,:3]
            d = np.take_along_axis(distance,order,axis=1)
            mask = d < 1.3
            np.testing.assert_array_equal(good[:,frame],mask)
            np.testing.assert_array_equal(ids[:,frame][mask],order[mask])
            np.testing.assert_allclose(relative[:,frame][mask],
                ((source[order]-current[:,None])/1.3)[mask],atol=1e-7)
        # Rotating in a radar-conjugated frame is a different transform. The
        # Cartesian boundary is already LiDAR/GT XYZ, so E must not enter.
        e=np.eye(4); e[:3,3]=[2.54,-.3,-.7]
        wrong=np.linalg.inv(pose[-1]@e) @ (pose[0]@e)
        self.assertGreater(np.linalg.norm(wrong[:3,3]-pose[0,:3,3]),.1)

    def test_same_attention_as_p0_after_only_channel_adapter_changes(self):
        torch.manual_seed(5)
        shape=(4,3,2); n=math.prod(shape)
        base=LocalTemporalAttention(embed_dims=16,num_heads=4,neighbors_per_frame=3,
                                    radius_m=1.3,chunk_size=7)
        cart=CartesianKNNFusion(channels=8,embed_dims=16,num_heads=4,grid_shape=shape,
            point_cloud_range=(0,-1.5,-1,4,1.5,1),neighbors_per_frame=3,
            radius_m=1.3,chunk_size=7,checkpoint_chunks=False)
        with torch.no_grad():
            base.output.weight.normal_(std=.05)
            base.output.bias.normal_(std=.03)
            for name in ['input','q','k_proj','v','position']:
                getattr(cart,name).load_state_dict(getattr(base,name).state_dict())
            cart.output.weight.zero_(); cart.output.bias.zero_()
            continuous=[0,1,2,6,7]
            cart.output.weight[continuous]=base.output.weight
            cart.output.bias[continuous]=base.output.bias
        features=torch.randn(1,4,n,8)
        pose=poses()
        native=cart.geometry.centres
        xyz=np.stack([native @ p[:3,:3].T+p[:3,3] for p in pose])[None]
        offsets=np.array([[-3,-2,-1,0]])
        valid=np.ones((1,4),dtype=bool)
        expected,_=base(features,xyz,offsets,valid)
        volumes=features.transpose(2,3).reshape(1,4,8,*shape)
        actual=cart(volumes[:,-1],list(volumes[:,:-1].unbind(1)),pose[None],offsets,valid)
        actual=actual.flatten(2).transpose(1,2)
        torch.testing.assert_close(actual,expected,rtol=2e-6,atol=2e-6)
        actual.square().sum().backward()
        expected.square().sum().backward()
        for name in ['input','q','k_proj','v','position']:
            for a,b in zip(getattr(cart,name).parameters(),getattr(base,name).parameters()):
                torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=2e-5)

    def test_identity_no_history_and_checkpointed_gradients(self):
        torch.manual_seed(9)
        layer=CartesianKNNFusion(channels=4,embed_dims=16,num_heads=4,grid_shape=(3,3,2),
            point_cloud_range=(0,0,0,3,3,2),chunk_size=5)
        x=torch.randn(1,4,3,3,2,requires_grad=True)
        history=[torch.randn_like(x).detach() for _ in range(3)]
        p=np.repeat(np.eye(4)[None,None],4,axis=1)
        valid=np.ones((1,4),bool); offsets=np.array([[-3,-2,-1,0]])
        out=layer(x,history,p,offsets,valid)
        self.assertTrue(torch.equal(x,out))
        out.square().mean().backward()
        self.assertGreater(layer.output.weight.grad.abs().sum().item(),0)
        with torch.no_grad(): layer.output.weight.normal_(std=.05)
        plain=copy.deepcopy(layer); plain.checkpoint_chunks=False
        layer.zero_grad(); plain.zero_grad()
        a=layer(x,history,p,offsets,valid); b=plain(x,history,p,offsets,valid)
        torch.testing.assert_close(a,b)
        a.square().mean().backward(); b.square().mean().backward()
        for pa,pb in zip(layer.parameters(),plain.parameters()):
            self.assertTrue(torch.isfinite(pa.grad).all())
            torch.testing.assert_close(pa.grad,pb.grad)
        self.assertGreater(layer.input[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(layer.k_proj.weight.grad.abs().sum().item(),0)
        no_history=np.array([[False,False,False,True]])
        self.assertTrue(torch.equal(layer(x,history,p,offsets,no_history),x))
        far=p.copy(); far[0,:3,0,3]=100
        self.assertTrue(torch.equal(layer(x,history,far,offsets,valid),x))


class CartesianBoundaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from temporal.cartesian.detector import RadarOccCartesianTemporal
        from projects.occ_plugin.occupancy.detectors.radarocc_self_small import RadarOcc_small
        cls.Detector,cls.Base=RadarOccCartesianTemporal,RadarOcc_small

    def model(self):
        from collections import OrderedDict
        m=self.Detector.__new__(self.Detector); nn.Module.__init__(m)
        for name in m.PREFIX: setattr(m,name,nn.Linear(1,1,bias=False))
        m.pts_middle_encoder.weight.data.fill_(.7)
        m.cartesian_fusion=CartesianKNNFusion(channels=4,embed_dims=8,num_heads=2,
            grid_shape=(3,3,2),point_cloud_range=(0,0,0,3,3,2),chunk_size=7)
        with torch.no_grad(): m.cartesian_fusion.output.weight.normal_(std=.1)
        m.cache_mode='clip'; m.detach_history=True; m.cache_size=3; m.deterministic_prefix=True
        m._cartesian_cache=OrderedDict(); m._cartesian_prefix_version=None
        m._cartesian_scene=None; m._cartesian_context=None; m.cartesian_debug={}
        m._cartesian_last_order=None; m._cartesian_generation=0; m._cartesian_cache_generations={}
        m.train()
        return m

    @staticmethod
    def prefix(model,raw,*args,**kwargs):
        value=raw['value']*model.pts_middle_encoder.weight.reshape(())
        field=(value+torch.arange(72).reshape(1,4,3,3,2)/50).float()
        return field,dict(current_value=raw['value'])

    def call(self,model,order,scene='a'):
        frames=[dict(value=torch.tensor(float(i+1),requires_grad=True)) for i in range(order-3,order+1)]
        meta=dict(scene=scene,order=order,frame_keys=[f'{scene}:{i}' for i in range(order-3,order+1)])
        p=np.repeat(np.eye(4)[None,None],4,axis=1)
        with model._metadata(meta):
            out=model.extract_pts_feat(frames[-1],frames,p,np.array([[-3,-2,-1,0]]),np.ones((1,4),bool))
        return out,frames

    def test_cache_matches_recomputation_values_gradients_and_11_vs_32_calls(self):
        torch.manual_seed(6)
        cached=self.model(); recompute=copy.deepcopy(cached); recompute.cache_mode='off'
        calls=[]
        def prefix(model,raw,*a,**kw):
            calls.append(id(model)); return self.prefix(model,raw)
        with patch.object(self.Base,'extract_pts_feat',prefix):
            for order in range(10,18):
                (a,_),_=self.call(cached,order)
                (b,_),_=self.call(recompute,order)
                torch.testing.assert_close(a,b)
                (a.square().mean()/8).backward(); (b.square().mean()/8).backward()
        self.assertEqual(calls.count(id(cached)),11)
        self.assertEqual(calls.count(id(recompute)),32)
        self.assertEqual(len(cached._cartesian_cache),3)
        self.assertTrue(all(not v.requires_grad and v.grad_fn is None for v in cached._cartesian_cache.values()))
        for a,b in zip(cached.parameters(),recompute.parameters()):
            if a.grad is not None or b.grad is not None:
                torch.testing.assert_close(a.grad,b.grad,rtol=3e-5,atol=3e-5)

    def test_only_prefix_history_is_detached_not_temporal_projections(self):
        model=self.model()
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            (out,_),frames=self.call(model,10)
            out.square().mean().backward()
        self.assertTrue(all(f['value'].grad is None for f in frames[:-1]))
        self.assertGreater(frames[-1]['value'].grad.abs().item(),0)
        self.assertGreater(model.pts_middle_encoder.weight.grad.abs().sum().item(),0)
        self.assertGreater(model.cartesian_fusion.input[0].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.cartesian_fusion.v.weight.grad.abs().sum().item(),0)

    def test_cache_invalidates_for_weights_scene_and_mode(self):
        m=self.model()
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            self.call(m,10); self.call(m,11)
            self.assertEqual(m.cartesian_debug['prefix_forwards'],1)
            with torch.no_grad(): m.pts_middle_encoder.weight.add_(.1)
            self.call(m,12)
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)
            self.call(m,13,scene='other')
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)
            m.eval(); self.assertEqual(len(m._cartesian_cache),0)
            m.train(); self.assertFalse(m.pts_middle_encoder.training)
            self.assertTrue(m.pts_middle_encoder.weight.requires_grad)

    def test_disabled_boundary_calls_original_with_only_current(self):
        m=self.model(); m.cartesian_fusion=None
        source={'value':torch.tensor(2.)}
        called=[]
        def original(model,raw,*args,**kwargs):
            called.append((raw,args,kwargs)); return 'original', 'current features'
        with patch.object(self.Base,'extract_pts_feat',original):
            out=m.extract_pts_feat(source,temporal_rdr_cubes=['must not be read'])
        self.assertEqual(out,('original','current features'))
        self.assertEqual(called,[(source,(),{})])

    def test_same_checkpoint_fusion_bypass_restores_cartesian_module(self):
        from tools.temporal.run_geometry_v2 import model_fusion_bypass
        m=self.model()
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            (enabled,_),frames=self.call(m,10)
            current,_=self.prefix(m,frames[-1])
            self.assertFalse(torch.equal(enabled,current))
            with model_fusion_bypass(m,True):
                (disabled,_),_=self.call(m,10)
                torch.testing.assert_close(disabled,current)
            (restored,_),_=self.call(m,10)
            torch.testing.assert_close(restored,enabled)

    def test_full_history_gradients_are_available_with_cache_off(self):
        m=self.model();m.cache_mode='off';m.detach_history=False
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            (out,_),frames=self.call(m,10)
            out.square().mean().backward()
        self.assertTrue(all(f['value'].grad is not None for f in frames))
        self.assertGreater(sum(f['value'].grad.abs().item() for f in frames[:-1]),0)

    def test_sliding_reuses_detached_old_features_across_real_sgd_updates(self):
        m=self.model();m.cache_mode='sliding'
        opt=torch.optim.SGD(m.parameters(),lr=.0001)
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            for step in range(6):
                opt.zero_grad()
                (out,_),frames=self.call(m,10+step)
                if step:
                    self.assertEqual(m.cartesian_debug['prefix_forwards'],1)
                    self.assertEqual(m.cartesian_debug['cache_hits'],3)
                    self.assertEqual(m.cartesian_debug['stale_cache_hits'],3)
                    self.assertEqual(m.cartesian_debug['cache_max_age_updates'],min(step,3))
                    old=m._cartesian_cache[f'a:{9+step}']
                    fresh,_=self.prefix(m,frames[-2])
                    self.assertFalse(torch.equal(old,fresh))
                out.square().mean().backward()
                self.assertTrue(all(f['value'].grad is None for f in frames[:-1]))
                self.assertTrue(all(v.grad_fn is None for v in m._cartesian_cache.values()))
                opt.step()
            self.call(m,30)  # Gap must discard stale history.
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)
            self.call(m,31,scene='b')
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)
            state=copy.deepcopy(m.state_dict());m.load_state_dict(state)
            self.assertFalse(m._cartesian_cache)
            self.call(m,32,scene='b')
            m.eval();self.assertFalse(m._cartesian_cache)
            self.call(m,33,scene='b')
            with torch.no_grad():m.pts_middle_encoder.weight.add_(.1)
            self.call(m,34,scene='b')
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)

    def test_sliding_explicit_clip_restart_discards_old_cache(self):
        m=self.model();m.cache_mode='sliding'
        with patch.object(self.Base,'extract_pts_feat',self.prefix):
            self.call(m,10)
            meta=dict(scene='a',order=11,frame_keys=[f'a:{i}' for i in range(8,12)],
                      clip=dict(token=(1,0),position=0,length=10))
            frames=[dict(value=torch.tensor(float(i))) for i in range(4)]
            with m._metadata(meta):
                m.extract_pts_feat(frames[-1],frames,np.repeat(np.eye(4)[None,None],4,axis=1),
                                   np.array([[-3,-2,-1,0]]),np.ones((1,4),bool))
            self.assertEqual(m.cartesian_debug['prefix_forwards'],4)


class CartesianClipTest(unittest.TestCase):
    def test_sampler_covers_frames_once_and_preserves_groups(self):
        from temporal.cartesian.training import CartesianClipSampler,CartesianTemporalDataset
        infos=[dict(scene_id=s,order_in_scene=i) for s,indices in [('a',[0,1,2,10,11]),('b',[3,4,5,6])]
               for i in indices]
        class Dataset:
            data_infos=infos
            clip_length=2
            def __len__(self): return len(self.data_infos)
        ds=Dataset(); sampler=CartesianClipSampler(ds,seed=8)
        rows=list(sampler)
        self.assertEqual(sorted(r[0] for r in rows),list(range(len(infos))))
        for a,b in zip(rows,rows[1:]):
            if b[3]!=0:
                self.assertEqual(infos[a[0]]['scene_id'],infos[b[0]]['scene_id'])
                self.assertEqual(infos[a[0]]['order_in_scene']+1,infos[b[0]]['order_in_scene'])
        d=CartesianTemporalDataset.__new__(CartesianTemporalDataset);d.data_infos=infos;d.frame_nums=4
        _,valid,_=d._build_sequence_indices()
        self.assertEqual(valid[3].tolist(),[False,False,False,True])
        self.assertEqual(valid[4].tolist(),[False,False,True,True])
        with self.assertRaises(ValueError): CartesianClipSampler(ds,num_replicas=2)
        streaming=list(CartesianClipSampler(ds,seed=8,whole_sequence=True))
        self.assertEqual(sorted(r[0] for r in streaming),list(range(len(infos))))
        self.assertEqual(sorted(r[4] for r in streaming if r[3]==0),[2,3,4])

    def test_hook_averages_actual_clip_length_and_steps_only_at_end(self):
        from temporal.cartesian.training import CartesianClipOptimizerHook
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.weight=nn.Parameter(torch.tensor(.5));self.clears=0
            def clear_cartesian_cache(self): self.clears+=1
        class Log:
            def update(self,*args,**kwargs): pass
        model=Model();reference=Model()
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        refopt=torch.optim.SGD(reference.parameters(),lr=.01)
        runner=SimpleNamespace(model=model,optimizer=opt,log_buffer=Log())
        hook=CartesianClipOptimizerHook(clip_length=8)
        hook.before_run(runner);hook.before_train_epoch(runner)
        for token,length in [(0,8),(1,3)]:
            before=model.weight.detach().clone()
            for i in range(length):
                clip=dict(token=(0,token),position=i,length=length)
                runner.data_batch=dict(cartesian_meta=[dict(clip=clip)])
                hook.before_train_iter(runner)
                runner.outputs=dict(loss=(model.weight*(i+1)-1).square(),num_samples=1)
                hook.after_train_iter(runner)
                if i+1<length: torch.testing.assert_close(model.weight,before)
            refopt.zero_grad();torch.stack([(reference.weight*(i+1)-1).square() for i in range(length)]).mean().backward();refopt.step()
            torch.testing.assert_close(model.weight,reference.weight)
        hook.after_train_epoch(runner)

    def test_frame_hook_matches_per_frame_sgd_and_keeps_cache_after_updates(self):
        from temporal.cartesian.training import CartesianFrameOptimizerHook
        class Model(nn.Module):
            cache_mode='sliding';detach_history=True
            def __init__(self):
                super().__init__();self.weight=nn.Parameter(torch.tensor(.5));self.clears=0
            def clear_cartesian_cache(self):self.clears+=1
        model=Model();reference=Model()
        opt=torch.optim.SGD(model.parameters(),lr=.01)
        refopt=torch.optim.SGD(reference.parameters(),lr=.01)
        runner=SimpleNamespace(model=model,optimizer=opt,
                               log_buffer=SimpleNamespace(update=lambda *a,**kw:None))
        hook=CartesianFrameOptimizerHook()
        hook.before_run(runner);hook.before_train_epoch(runner)
        for i in range(11):  # Longer than the fixed-weight eight-frame clips.
            clip=dict(token=(0,0),position=i,length=11)
            runner.data_batch=dict(cartesian_meta=[dict(clip=clip)])
            hook.before_train_iter(runner)
            clears=model.clears
            runner.outputs=dict(loss=(model.weight*(i+1)-1).square(),num_samples=1)
            hook.after_train_iter(runner)
            refopt.zero_grad();(reference.weight*(i+1)-1).square().backward();refopt.step()
            torch.testing.assert_close(model.weight,reference.weight)
            self.assertEqual(model.clears,clears)
        hook.after_train_epoch(runner)
        self.assertEqual(model.clears,clears+1)

    def test_sliding_accum_hook_averages_tail_clips_once_and_preserves_cache(self):
        from temporal.cartesian.training import CartesianSlidingAccumOptimizerHook
        class Model(nn.Module):
            cache_mode='sliding';detach_history=True
            def __init__(self):
                super().__init__();self.weight=nn.Parameter(torch.tensor(.5));self.clears=0
            def clear_cartesian_cache(self):self.clears+=1
        for steps in (1,8):
            model=Model();reference=Model()
            opt=torch.optim.SGD(model.parameters(),lr=.01)
            refopt=torch.optim.SGD(reference.parameters(),lr=.01)
            runner=SimpleNamespace(model=model,optimizer=opt,
                log_buffer=SimpleNamespace(update=lambda *a,**kw:None))
            hook=CartesianSlidingAccumOptimizerHook(accumulation_steps=steps,
                                                   grad_clip=dict(max_norm=.3,norm_type=2))
            hook.before_run(runner);hook.before_train_epoch(runner)
            for token,length in enumerate((19,3)):
                for i in range(length):
                    runner.data_batch=dict(cartesian_meta=[dict(
                        clip=dict(token=(0,token),position=i,length=length))])
                    hook.before_train_iter(runner)
                    clears=model.clears
                    runner.outputs=dict(loss=(model.weight*(i+1)-1).square(),num_samples=1)
                    boundary=(i+1)%steps==0 or i+1==length
                    with patch.object(hook,'clip_grads',wraps=hook.clip_grads) as clip_call:
                        hook.after_train_iter(runner)
                        self.assertEqual(clip_call.call_count,int(boundary))
                    if boundary:
                        start=i//steps*steps
                        refopt.zero_grad()
                        torch.stack([(reference.weight*(j+1)-1).square()
                                     for j in range(start,i+1)]).mean().backward()
                        nn.utils.clip_grad_norm_(reference.parameters(),.3)
                        refopt.step()
                        self.assertIsNone(model.weight.grad)
                    torch.testing.assert_close(model.weight,reference.weight)
                    self.assertEqual(model.clears,clears)
            hook.after_train_epoch(runner)
            self.assertEqual(model.clears,clears+1)
        for value in (0,-1,1.5):
            with self.assertRaises(ValueError):
                CartesianSlidingAccumOptimizerHook(accumulation_steps=value)

    def test_actual_configs_registry_and_none_state_dictionary(self):
        from mmcv import Config
        import temporal.experiments_v2.plugin
        from mmdet3d.models import build_model
        root=Path(__file__).resolve().parents[2]
        cfg=Config.fromfile(str(root/'temporal/experiments_v2/configs/cartesian_knn.py'))
        self.assertEqual(cfg.model.cartesian_temporal_cfg.embed_dims,256)
        self.assertEqual(cfg.optimizer_config.type,'CartesianClipOptimizerHook')
        detached=Config.fromfile(str(root/'temporal/experiments_v2/configs/cartesian_knn_detached_full.py'))
        sliding=Config.fromfile(str(root/'temporal/experiments_v2/configs/cartesian_knn_sliding_full.py'))
        self.assertEqual(detached.runner.max_epochs,6)
        self.assertEqual(sliding.runner.max_epochs,6)
        self.assertEqual(detached.model.cartesian_temporal_cfg.cache_mode,'clip')
        self.assertEqual(sliding.model.cartesian_temporal_cfg.cache_mode,'sliding')
        self.assertTrue(sliding.model.cartesian_temporal_cfg.detach_history)
        self.assertTrue(sliding.data.shuffler_sampler.whole_sequence)
        self.assertEqual(sliding.optimizer_config.type,'CartesianFrameOptimizerHook')
        self.assertNotIn('clip_length',sliding.optimizer_config)
        self.assertNotEqual(detached.work_dir,sliding.work_dir)
        from mmcv.runner import HOOKS
        from mmcv.utils import build_from_cfg
        self.assertEqual(type(build_from_cfg(sliding.optimizer_config,HOOKS)).__name__,
                         'CartesianFrameOptimizerHook')
        combined=Config.fromfile(str(root/'temporal/experiments_v2/configs/cartesian_knn_sliding_accum8_full.py'))
        self.assertEqual(combined.runner.max_epochs,10)
        self.assertEqual(combined.optimizer_config.accumulation_steps,8)
        self.assertEqual(combined.model.cartesian_temporal_cfg.cache_mode,'sliding')
        self.assertTrue(combined.model.cartesian_temporal_cfg.detach_history)
        self.assertTrue(combined.data.shuffler_sampler.whole_sequence)
        self.assertNotIn(combined.work_dir,(detached.work_dir,sliding.work_dir))
        self.assertEqual(type(build_from_cfg(combined.optimizer_config,HOOKS)).__name__,
                         'CartesianSlidingAccumOptimizerHook')
        enabled=build_model(cfg.model)
        self.assertTrue(enabled.training)
        self.assertTrue(enabled.cartesian_fusion.training)
        for name in enabled.PREFIX:
            prefix=getattr(enabled,name)
            self.assertFalse(prefix.training)
            self.assertTrue(all(p.requires_grad for p in prefix.parameters()))
        del enabled
        baseline=Config.fromfile(str(root/'temporal/experiments_v2/configs/current_only.py'))
        torch.manual_seed(10); a=build_model(baseline.model)
        disabled=copy.deepcopy(cfg);disabled.model.cartesian_temporal_cfg=None
        torch.manual_seed(10); b=build_model(disabled.model)
        self.assertEqual(list(a.state_dict()),list(b.state_dict()))
        for key,value in a.state_dict().items(): self.assertTrue(torch.equal(value,b.state_dict()[key]),key)


if __name__=='__main__': unittest.main()
