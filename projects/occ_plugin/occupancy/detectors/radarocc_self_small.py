import torch
import collections 
import torch.nn.functional as F

from mmdet.models import DETECTORS
from mmcv.runner import auto_fp16, force_fp32
from .bevdepth import BEVDepth
from mmdet3d.models import builder
from mmcv.cnn.bricks.transformer import build_positional_encoding
from mmdet.models.utils import build_transformer
import torch.nn as nn

from temporal import build_temporal_plugin
from temporal.adapters import P1TopKAdapter
from projects.occ_plugin.utils.metric_util import forward_band_histograms


import numpy as np
import time
import copy




@DETECTORS.register_module()
class RadarOcc_small(BEVDepth):
    def __init__(self, 
            loss_cfg=None,
            disable_loss_depth=False,
            empty_idx=0,
            self_transformer=None,
            cross_transformer=None,
            positional_encoding=None,
            occ_fuser=None,
            occ_encoder_backbone=None,
            occ_encoder_neck=None,
            loss_norm=False,
            embed_dims=192,
            temporal_cfg=None,

            **kwargs):
        super().__init__(**kwargs)
        self.embed_dims = embed_dims
        self.loss_cfg = loss_cfg
        self.disable_loss_depth = disable_loss_depth
        self.loss_norm = loss_norm
        self.record_time = False
        self.time_stats = collections.defaultdict(list)
        self.positional_encoding = build_positional_encoding(positional_encoding)
        self.transformer = build_transformer(cross_transformer)
        self.cart_voxel_emb = nn.Embedding(128*128*14,embed_dims)

        self.self_transformer = build_transformer(self_transformer)

    
        self.empty_idx = empty_idx
        self.occ_encoder_backbone = builder.build_backbone(occ_encoder_backbone)
        self.occ_encoder_neck = builder.build_neck(occ_encoder_neck)
        self.occ_fuser = builder.build_fusion_layer(occ_fuser) if occ_fuser is not None else None
        
        # self.azimuth_indices, self.elevation_indices, self.range_indices = self.init_param_for_inter()
        # Legacy interpolation constants are unused by the active projection.
        # Keep them device-portable without changing checkpoint parameter keys.
        for name, value in zip(('azimuth_indices', 'elevation_indices', 'range_indices'),
                               self.init_param_for_inter()):
            self.register_buffer(name, value, persistent=False)

        # DG-STF is optional.  Baseline configs leave temporal_cfg=None and
        # therefore execute the exact original single-frame path.
        self.temporal_plugin = build_temporal_plugin(
            temporal_cfg
        )
        self.temporal_adapter = (
            P1TopKAdapter()
            if self.temporal_plugin is not None
            else None
        )
        self.temporal_debug = None

    # def rdr_cube_encoder(self,rdr_cube):
    #     rdr_cube.shape
    def init_param_for_inter(self):
        x = np.linspace(-51.2, 51.2, 128)
        y = np.linspace(-51.2, 51.2, 128)
        z = np.linspace(-5, 3, 10)
        xx, yy, zz = np.meshgrid(x, y, z, indexing='ij')
        
        # Convert Cartesian (x, y, z) to Spherical (r, theta, phi)
        r = np.sqrt(xx**2 + yy**2 + zz**2)
        theta = np.arctan2(yy, xx)  # Azimuth
        phi = np.arcsin(zz / r)    # Elevation
        
        # Convert Spherical to indices
        range_idx = r / 0.42 # try from 0.4 to 0.8
        azimuth_idx = (theta * (180 / np.pi) + 54) / 2
        elevation_idx = (phi * (180 / np.pi) + 19) / 2
        
        # Convert numpy arrays to torch tensors
        range_idx = torch.tensor(range_idx, dtype=torch.float32)
        azimuth_idx = torch.tensor(azimuth_idx, dtype=torch.float32)
        elevation_idx = torch.tensor(elevation_idx, dtype=torch.float32)

        # return azimuth_idx.cuda(),elevation_idx.cuda(),range_idx.cuda()
        return azimuth_idx, elevation_idx, range_idx
    

    def cartesian_to_spherical(self, x, y, z):
        # 避免 r=0，以及浮点误差使 z/r 超出 [-1, 1]
        r = torch.sqrt(x**2 + y**2 + z**2).clamp_min(1e-6)
        # Before projection-chain correction (kept for comparison):
        # theta = torch.atan2(y, x)
        # K-Radar original angle tables use the opposite azimuth/elevation
        # signs to physical radar XYZ. Invert the official forward conversion.
        theta = -torch.atan2(y, x)
        ratio = (z / r).clamp(min=-1.0, max=1.0)
        # phi = torch.asin(ratio)
        phi = -torch.asin(ratio)
        return r, theta, phi

    def get_reference_points_spherical(self,H=128, W=128, Z=14, bs=1, device='cpu',scale=4, dtype=torch.float,spherical_shape=[64,64,10]):
        # Cartesian coordinates in specified range
        
        grid_size = 0.4 / 2
        x_range = (0, 51.2)
        y_range = (-25.6, 25.6)
        z_range = (-2.6, 3)

        xs = torch.linspace(x_range[0]+grid_size, x_range[1]-grid_size, W, dtype=dtype, device=device)
        ys = torch.linspace(y_range[0]+grid_size, y_range[1]-grid_size, H, dtype=dtype, device=device)
        zs = torch.linspace(z_range[0]+grid_size, z_range[1]-grid_size, Z, dtype=dtype, device=device)
        
        xs -= 2.54
        ys += 0.3
        zs += 0.7

        # Create a meshgrid for 3D coordinates
        xs, ys, zs = torch.meshgrid(xs, ys, zs, indexing='ij')

        # Flatten and stack coordinates
        ref_3d = torch.stack((xs.flatten(), ys.flatten(), zs.flatten()), -1)

        # Convert to spherical coordinates
        rs, thetas, phis = self.cartesian_to_spherical(ref_3d[:, 0], ref_3d[:, 1], ref_3d[:, 2])

        # Scale spherical coordinates to fit into the target grid
        # Original RadarOcc Small distance resolution (preserved for comparison):
        # r_res = 0.46 * scale # offically 0.462890625, but we use 0.46 to avoid out of range
        # Corrected: K-Radar info_arr.mat arrRange is spaced by exactly
        # 0.462890625 m/bin. The active Small Cross-Attention uses scale=2.
        r_res = 0.462890625 * scale
        theta_res = 1 * scale* (torch.pi / 180)  # Convert degrees to radians
        phi_res = 1 * scale* (torch.pi / 180)    # Convert degrees to radians
        azi_shape = spherical_shape[0]
        range_shape = spherical_shape[1]
        ele_shape = spherical_shape[2]

        # Original RadarOcc Small normalization (preserved for comparison):
        # rs_index = (rs / r_res) / range_shape
        # thetas_index = (((thetas) / theta_res) + (azi_shape//2)) / azi_shape
        # phis_index = (((phis) / phi_res)  + ele_shape//2)/ ele_shape
        #
        # Corrected nominal feature-centre alignment for the active scale=2:
        #   sparse R feature index = (2 * raw_range_idx) / 4 = raw_range_idx / 2
        #   sparse A feature index = (2 * raw_azimuth_idx + 149) / 4
        #   sparse E feature index = (2 * raw_elevation_idx - 9) / 4
        
        # The VoxFormer CUDA sampler turns a normalized location into
        # feature_index = normalized * dimension - 0.5.
        # Thus add 0.5 in Range and 0.25 in Azimuth/Elevation before dividing
        # by the corresponding feature dimension. No VoxFormer code is changed.
        rs_index = ((rs / r_res) + 0.5) / range_shape
        # Encoder indices are 2*A_raw+149 and 2*E_raw-9, then stride 4.
        # A_raw = angle_deg+53; E_raw = angle_deg+18. For scale=2,
        # these offsets are 63.75 and 6.75 feature cells before +0.5.
        thetas_index = ((thetas / theta_res) + (azi_shape // 2) + 0.25) / azi_shape
        phis_index = ((phis / phi_res) + (ele_shape // 2) + 0.25) / ele_shape
        # ref_3d_spherical = torch.stack([thetas_index,rs_index,phis_index],-1) #azi,range,ele
        # Storage is [A,R,E]; the CUDA sampler accepts [width,height,depth]
        # = [R,A,E]. Equal A/R sizes must not hide the axis permutation.
        ref_3d_spherical = torch.stack([rs_index, thetas_index, phis_index], -1)
        return ref_3d_spherical

    @staticmethod
    def project_spherical_residual(spherical, references, cart_shape):
        """Sample [B,C,A,R,E] at physical Cartesian centres into [B,C,X,Y,Z]."""
        batch, channels = spherical.shape[:2]
        # PyTorch's 5D sampler expects [B,C,D,H,W], grid components [W,H,D].
        source = spherical.permute(0, 1, 4, 2, 3).contiguous()  # [B,C,E,A,R]
        grid = (2 * references - 1).reshape(1, *cart_shape, 3)
        grid = grid.expand(batch, *cart_shape, 3)
        return F.grid_sample(source, grid, mode='bilinear', padding_mode='zeros',
                             align_corners=False).reshape(batch, channels, *cart_shape)



    def get_ref_3d(self):
        """Get reference points in 3D.
        Args:
            self.real_h, self.bev_h
        Returns:
            vox_coords (Array): Voxel indices
            ref_3d (Array): 3D reference points
        """
        # not used
        real_h = 102.4
        bev_h = 64
        bev_w = 64
        bev_z = 10
        scene_size = (51.2, 51.2, 8)
        vox_origin = np.array([0, 0, 0])
        voxel_size = real_h / bev_h

        vol_bnds = np.zeros((3,2))
        vol_bnds[:,0] = vox_origin
        vol_bnds[:,1] = vox_origin + np.array(scene_size)

        # Compute the voxels index in lidar cooridnates
        vol_dim = np.ceil((vol_bnds[:,1]- vol_bnds[:,0])/ voxel_size).copy(order='C').astype(int)
        idx = np.array([range(vol_dim[0]*vol_dim[1]*vol_dim[2])])
        xv, yv, zv = np.meshgrid(range(vol_dim[0]), range(vol_dim[1]), range(vol_dim[2]), indexing='ij')
        vox_coords = np.concatenate([xv.reshape(1,-1), yv.reshape(1,-1), zv.reshape(1,-1), idx], axis=0).astype(int).T

        # Normalize the voxels centroids in lidar cooridnates
        ref_3d = np.concatenate([(xv.reshape(1,-1)+0.5)/bev_h, (yv.reshape(1,-1)+0.5)/bev_w, (zv.reshape(1,-1)+0.5)/bev_z,], axis=0).astype(np.float64).T 
        # print("ref_3d shape {}".format(ref_3d.shape))
        return vox_coords, ref_3d
    

    def image_encoder(self, img):
        imgs = img
        B, N, C, imH, imW = imgs.shape
        imgs = imgs.view(B * N, C, imH, imW)
        
        backbone_feats = self.img_backbone(imgs)
        if self.with_img_neck:
            x = self.img_neck(backbone_feats)
            if type(x) in [list, tuple]:
                x = x[0]
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        
        return {'x': x,
                'img_feats': [x.clone()]}
    
    def occ_encoder(self, x):
        x = self.occ_encoder_backbone(x)
        x = self.occ_encoder_neck(x)
        return x
    
    def extract_img_feat(self, img, img_metas):
        """Extract features of images."""
        
        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
                
        img_enc_feats = self.image_encoder(img[0])
        x = img_enc_feats['x']
        img_feats = img_enc_feats['img_feats']
        
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['img_encoder'].append(t1 - t0)

        rots, trans, intrins, post_rots, post_trans, bda = img[1:7]
        
        mlp_input = self.img_view_transformer.get_mlp_input(rots, trans, intrins, post_rots, post_trans, bda)
        geo_inputs = [rots, trans, intrins, post_rots, post_trans, bda, mlp_input]
        
        x, depth = self.img_view_transformer([x] + geo_inputs)

        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['view_transformer'].append(t2 - t1)
        
        return x, depth, img_feats

    def _prepare_p1_frame(self, rdr_cube):
        """
        Run the original RadarOcc per-range Top-K selection for one frame.

        This is a literal refactor of the previous first half of
        extract_pts_feat.  Keeping the ordering/indexing unchanged is the core
        identity-regression guarantee.
        """
        power_values = rdr_cube['power_val']
        range_indices = rdr_cube['range_ind']
        elevation_indices = rdr_cube['elevation_ind']
        azimuth_indices = rdr_cube['azimuth_ind']

        batch_size = B = 1
        list_sparse_rdr_cubes = []
        list_sp_indices = []

        for batch_idx in range(B):
            original_k = 250
            n_ranges = 175

            power_val = power_values[
                batch_idx
            ][:, :original_k * n_ranges]
            elevation_ind = elevation_indices[
                batch_idx
            ][:original_k * n_ranges]
            azimuth_ind = azimuth_indices[
                batch_idx
            ][:original_k * n_ranges]
            range_ind = range_indices[
                batch_idx
            ][:original_k * n_ranges]

            k = 250

            # Channel 2 remains the ranking channel used by the validated
            # idfix/timealign baseline.
            power_val = power_val[2]
            reshaped_power_vals = power_val.view(
                n_ranges,
                original_k,
            )

            values, indices = torch.sort(
                reshaped_power_vals,
                dim=1,
                descending=True,
            )
            top_k_values = values[:, :k]
            top_k_indices = indices[:, :k]

            range_offsets = (
                torch.arange(
                    n_ranges,
                    device=top_k_indices.device,
                ).unsqueeze(1) * original_k
            )
            flat_top_k_indices = (
                top_k_indices + range_offsets
            ).flatten()

            top_k_range_inds = torch.arange(
                n_ranges,
                device=top_k_indices.device,
            ).unsqueeze(1).repeat(1, k)

            top_k_elevation_inds = elevation_ind.view(
                n_ranges,
                original_k,
            ).gather(1, top_k_indices)

            top_k_azimuth_inds = azimuth_ind.view(
                n_ranges,
                original_k,
            ).gather(1, top_k_indices)

            final_range_inds = top_k_range_inds.flatten()
            final_elevation_inds = (
                top_k_elevation_inds.flatten()
            )
            final_azimuth_inds = (
                top_k_azimuth_inds.flatten()
            )

            # IMPORTANT: gather all P1 descriptor channels with the corrected
            # flattened global IDs.  Do not reintroduce the historical idmix
            # indexing bug.
            power_val = rdr_cube['power_val'][batch_idx]
            sparse_rdr_cube = torch.swapaxes(
                power_val,
                0,
                1,
            )[flat_top_k_indices, :]

            list_sparse_rdr_cubes.append(
                sparse_rdr_cube
            )

            N, C = sparse_rdr_cube.shape
            batch_indices = torch.full(
                (N, 1),
                batch_idx,
                dtype=torch.long,
                device=sparse_rdr_cube.device,
            )

            sp_indices = torch.cat(
                (
                    batch_indices,
                    final_elevation_inds.unsqueeze(-1),
                    final_range_inds.unsqueeze(-1),
                    final_azimuth_inds.unsqueeze(-1),
                ),
                dim=-1,
            )

            list_sp_indices.append(sp_indices)

        sparse_rdr_cube_all_batches = torch.cat(
            list_sparse_rdr_cubes,
            dim=0,
        ).float()

        sp_indices_all_batches = torch.cat(
            list_sp_indices,
            dim=0,
        ).to(
            device=sparse_rdr_cube_all_batches.device
        )

        return (
            sparse_rdr_cube_all_batches,
            sp_indices_all_batches,
            batch_size,
        )

    def extract_pts_feat(
        self,
        rdr_cube,
        temporal_rdr_cubes=None,
        temporal_ego_poses=None,
        frame_offsets=None,
        temporal_valid_mask=None,
        temporal_timestamps=None,
    ):
        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()

        dtype = torch.float32

        if self.temporal_plugin is not None:
            if temporal_rdr_cubes is None:
                raise KeyError(
                    "temporal_cfg is enabled but temporal_sparse_radar "
                    "was not provided by TemporalKRadarDataset."
                )

            frame_p1_features = []
            frame_p1_indices = []
            batch_size = None

            for temporal_frame in temporal_rdr_cubes:
                (
                    frame_features,
                    frame_indices,
                    frame_batch_size,
                ) = self._prepare_p1_frame(
                    temporal_frame
                )

                if batch_size is None:
                    batch_size = frame_batch_size
                elif batch_size != frame_batch_size:
                    raise ValueError(
                        "Temporal frames disagree on batch size."
                    )

                frame_p1_features.append(
                    frame_features
                )
                frame_p1_indices.append(
                    frame_indices
                )

            temporal_inputs = self.temporal_adapter(
                frame_p1_features,
                frame_p1_indices,
            )

            temporal_output, temporal_debug = (
                self.temporal_plugin(
                    features=temporal_inputs[
                        "features"
                    ],
                    coords=temporal_inputs[
                        "coords"
                    ],
                    poses=temporal_ego_poses,
                    frame_offsets=frame_offsets,
                    doppler=temporal_inputs[
                        "doppler"
                    ],
                    valid_mask=temporal_valid_mask,
                    timestamps=temporal_timestamps,
                )
            )

            # P1 sparse encoder still anchors on the current frame's sparse
            # indices.  Future fusion will produce features on these current
            # anchors as well.
            if temporal_output.ndim != 3:
                raise ValueError(
                    "P1 TemporalPlugin must return [B,N,C], got "
                    f"{tuple(temporal_output.shape)}"
                )
            if temporal_output.shape[0] != 1:
                raise ValueError(
                    "RadarOcc_small temporal identity currently requires B=1."
                )

            sparse_rdr_cube_all_batches = (
                temporal_output[0].float()
            )
            sp_indices_all_batches = (
                frame_p1_indices[-1]
            )
            self.temporal_debug = temporal_debug

        else:
            (
                sparse_rdr_cube_all_batches,
                sp_indices_all_batches,
                batch_size,
            ) = self._prepare_p1_frame(rdr_cube)

        with torch.autocast(
            device_type="cuda",
            enabled=False,
        ):
            pts_enc_feats = self.pts_middle_encoder(
                sparse_rdr_cube_all_batches,
                sp_indices_all_batches,
                batch_size,
            )

        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats[
                'sparse_encoder'
            ].append(t1 - t0)

        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
        
        pts_feats = pts_enc_feats['pts_feats']
        spherical_feat = pts_enc_feats['x']
        h,w,z = [128,128,14]  # [A,R,E], distinct from Cartesian XYZ.
        if tuple(spherical_feat.shape[2:]) != (h, w, z):
            raise ValueError('Small projection requires spherical [A,R,E]=[128,128,14].')
        # spherical_pos_self= self.positional_encoding(torch.zeros((batch_size, h,w,z)).to(dtype).cuda()).to(dtype)
        spherical_mask = spherical_feat.new_zeros((batch_size, h, w, z), dtype=dtype)
        spherical_pos_self = self.positional_encoding(spherical_mask).to(dtype)
        # 44,27
        vox_feats_flatten = spherical_feat.flatten(2) 
        vox_coords, ref_3d = self.get_ref_3d()
        # start.record()

        vox_feats_diff = self.self_transformer.diffuse_vox_features(
            vox_feats_flatten,
            h,
            w,
            ref_3d=ref_3d,
            spatial_shapes = [h,w,z],
            vox_coords=None,
            bev_pos=spherical_pos_self,
            prev_bev=None,
        )
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['self_attn'].append(t1 - t0)
            t0 = time.time()
        # vox_feats_diff= vox_feats_diff.permute(0,2,1)
        # voxel_feat = vox_feats_diff.reshape((1,self.embed_dims,h,w,z))
        # The encoder returns [B,N,C], not [B,C,N]. Preserve cell/channel IDs.
        voxel_feat = vox_feats_diff.transpose(1, 2).reshape(batch_size, self.embed_dims, h, w, z)
        # residual = voxel_feat  # Spherical cells cannot be added to Cartesian cells.
        voxel_queries = self.cart_voxel_emb.weight.to(dtype)
        # bev_pos_self_attn = self.positional_encoding(torch.zeros((batch_size, 128,128,14)).to(dtype).cuda()).to(dtype)
        # spherical_pos= self.positional_encoding(torch.zeros((batch_size, h,w,z)).to(dtype).cuda()).to(dtype)
        cart_shape = (128, 128, 14)
        cart_mask = spherical_feat.new_zeros((batch_size, *cart_shape), dtype=dtype)
        bev_pos_self_attn = self.positional_encoding(cart_mask).to(dtype)
        spherical_pos = self.positional_encoding(spherical_mask).to(dtype)
        voxel_queries = voxel_queries.permute(1,0)
        # voxel_queries = voxel_queries.unsqueeze(0)
        voxel_queries = voxel_queries.unsqueeze(0).expand(batch_size, -1, -1)
        # sph_ref_3d = self.get_reference_points_spherical(device=spherical_feat.device,spherical_shape=[h,w,z],scale=2)
        sph_ref_3d = self.get_reference_points_spherical(
            device=spherical_feat.device, dtype=voxel_feat.dtype,
            spherical_shape=[h, w, z], scale=2)
        residual = self.project_spherical_residual(voxel_feat, sph_ref_3d, cart_shape)
        vox_feats_diff = self.transformer.get_cart_features(
            voxel_queries,
            voxel_feat, 
            128,
            128,
            ref_3d = sph_ref_3d,
            sph_ref_3d = sph_ref_3d,
            spatial_shapes = [h,w,z],
            cart_spatial_shape = [128,128,14],
            vox_coords=None,
            bev_pos=bev_pos_self_attn,
            spherical_pos=spherical_pos,
            prev_bev=None,
        )


        # vox_feats_diff = vox_feats_diff.reshape(128, 128, 14, self.embed_dims)
        # voxel_feat = vox_feats_diff.permute(3,0,1,2)
        # voxel_feat = voxel_feat.unsqueeze(0) + residual
        voxel_feat = vox_feats_diff.transpose(1, 2).reshape(batch_size, self.embed_dims, *cart_shape)
        voxel_feat = voxel_feat + residual  # Both branches now refer to the same XYZ cells.
        

        # voxel_queries = self.cart_voxel_emb.weight.to(dtype)
        # bev_pos_self_attn = self.positional_encoding(torch.zeros((batch_size, 128,128,20)).to(dtype).cuda()).to(dtype) 
        # spherical_pos= self.positional_encoding(torch.zeros((batch_size, 64,64,10)).to(dtype).cuda()).to(dtype) 
        # voxel_queries = voxel_queries.reshape(batch_size, self.embed_dims,-1) 
        # sph_ref_3d = self.get_reference_points_spherical(device=spherical_feat.device,spherical_shape=[64,64,10])

        # vox_feats_diff = self.transformer.get_cart_features(
        #     voxel_queries,
        #     voxel_feat,
        #     128,
        #     128,
        #     ref_3d = sph_ref_3d,
        #     sph_ref_3d = sph_ref_3d,
        #     spatial_shapes = [64,64,10],
        #     cart_spatial_shape = [128,128,20],
        #     vox_coords=None,
        #     bev_pos=bev_pos_self_attn,
        #     spherical_pos=spherical_pos,
        #     prev_bev=None,
        # )
        # voxel_feat = vox_feats_diff.reshape((1,192,128,128,20))
        # voxel_feat =  voxel_feat + inter_feat

        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['sph_to_cart'].append(t1 - t0)

        return voxel_feat.float(), pts_feats

    def extract_feat(
        self,
        rdr_cube,
        temporal_rdr_cubes=None,
        temporal_ego_poses=None,
        frame_offsets=None,
        temporal_valid_mask=None,
        temporal_timestamps=None,
    ):
        """Extract features from radar inputs."""
        img_voxel_feats = None
        pts_voxel_feats, pts_feats = None, None
        depth, img_feats = None, None

        pts_voxel_feats, pts_feats = self.extract_pts_feat(
            rdr_cube,
            temporal_rdr_cubes=temporal_rdr_cubes,
            temporal_ego_poses=temporal_ego_poses,
            frame_offsets=frame_offsets,
            temporal_valid_mask=temporal_valid_mask,
            temporal_timestamps=temporal_timestamps,
        )

        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()

        if self.occ_fuser is not None:
            voxel_feats = self.occ_fuser(img_voxel_feats, pts_voxel_feats)
        else:
            assert (img_voxel_feats is None) or (pts_voxel_feats is None)
            voxel_feats = img_voxel_feats if pts_voxel_feats is None else pts_voxel_feats

        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['occ_fuser'].append(t1 - t0)

        
        with torch.autocast(device_type="cuda", enabled=False):
            voxel_feats_enc = self.occ_encoder(voxel_feats.float())
        if type(voxel_feats_enc) is not list:
            voxel_feats_enc = [voxel_feats_enc]

        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['occ_encoder'].append(t2 - t1)

        return (voxel_feats_enc, img_feats, pts_feats, depth)
    
    def forward_pts_train(
            self,
            voxel_feats,
            gt_occ=None,
            points_occ=None,
            img_metas=None,
            transform=None,
            img_feats=None,
            pts_feats=None,
            visible_mask=None,
        ):
        
        if self.record_time:
            torch.cuda.synchronize()
            t0 = time.time()
        # Occupancy head 使用 FP16 时才转换为 half；
        # 稳定配置中关闭 FP16，使用 FP32 避免数值溢出。
        use_fp16_head = getattr(self.pts_bbox_head, 'fp16', False)

        for i in range(len(voxel_feats)):
            if use_fp16_head:
                voxel_feats[i] = voxel_feats[i].float()
            else:
                voxel_feats[i] = voxel_feats[i].float()

        outs = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=None,
            transform=transform,
        )
        
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['occ_head'].append(t1 - t0)
        
        losses = self.pts_bbox_head.loss(
            output_voxels=outs['output_voxels'],
            output_voxels_fine=outs['output_voxels_fine'],
            output_coords_fine=outs['output_coords_fine'],
            target_voxels=gt_occ,
            target_points=points_occ,
            img_metas=img_metas,
            visible_mask=visible_mask,
        )
        
        if self.record_time:
            torch.cuda.synchronize()
            t2 = time.time()
            self.time_stats['loss_occ'].append(t2 - t1)
        
        return losses
    
    def forward_train(self,
            points=None,
            img_metas=None,
            img_inputs=None,
            gt_occ=None,
            points_occ=None,
            visible_mask=None,
            **kwargs,
        ):

        sparse_radar = kwargs['sparse_radar']

        voxel_feats, img_feats, pts_feats, depth = self.extract_feat(
            rdr_cube=sparse_radar,
            temporal_rdr_cubes=kwargs.get(
                'temporal_sparse_radar'
            ),
            temporal_ego_poses=kwargs.get(
                'temporal_ego_poses'
            ),
            frame_offsets=kwargs.get(
                'frame_offsets'
            ),
            temporal_valid_mask=kwargs.get(
                'temporal_valid_mask'
            ),
            temporal_timestamps=kwargs.get(
                'temporal_timestamps'
            ),
        )

        
        # training losses
        losses = dict()
        
        if self.record_time:        
            torch.cuda.synchronize()
            t0 = time.time()
        
        if not self.disable_loss_depth and depth is not None:
            losses['loss_depth'] = self.img_view_transformer.get_depth_loss(img_inputs[-2], depth)
        
        if self.record_time:
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['loss_depth'].append(t1 - t0)
        
        transform = img_inputs[1:8] if img_inputs is not None else None
        losses_occupancy = self.forward_pts_train(voxel_feats, gt_occ,
                        points_occ, img_metas, img_feats=img_feats, pts_feats=pts_feats, transform=transform, 
                        visible_mask=visible_mask)
        losses.update(losses_occupancy)
        if self.loss_norm:
            # 保留归一化前的 loss，仅用于日志显示。
            # raw_* 不含字符串 "loss"，因此不会计入总训练损失。
            raw_log_vars = {}

            for loss_key, loss_value in list(losses.items()):
                if loss_key.startswith('loss'):
                    if loss_key.startswith('loss_'):
                        raw_name = loss_key[len('loss_'):]
                    else:
                        raw_name = loss_key[len('loss'):]

                    raw_log_vars[f'raw_{raw_name}'] = loss_value.detach()

                    # 保持项目原有的动态 loss 归一化逻辑
                    losses[loss_key] = (
                        loss_value / loss_value.detach().abs().clamp_min(1e-3)
                    )

            losses.update(raw_log_vars)
            # for loss_key in losses.keys():
            #     if loss_key.startswith('loss_voxel_sem') is False:
            #         losses[loss_key] = losses[loss_key] / (losses[loss_key].detach() + 1e-9) * l1_deatch
            #     # L = L1 + L2 / L2.detach() * L1.detach() + L3 / L3.detach() * L1.detach()
        def logging_latencies():
            # logging latencies
            avg_time = {key: sum(val) / len(val) for key, val in self.time_stats.items()}
            sum_time = sum(list(avg_time.values()))
            out_res = ''
            for key, val in avg_time.items():
                out_res += '{}: {:.4f}, {:.1f}, '.format(key, val, val / sum_time)
            
            print(out_res)
        
        if self.record_time:
            logging_latencies()
        
        return losses
        
    def forward_test(self,
            points=None,
            img_metas=None,
            img_inputs=None,
            gt_occ=None,
            visible_mask=None,
            **kwargs,
        ):
        return self.simple_test(img_metas, img_inputs, points, gt_occ=gt_occ, visible_mask=visible_mask, **kwargs)
    
    def simple_test(self, img_metas, img=None, points=None, rescale=False, points_occ=None, 
            gt_occ=None, visible_mask=None, **kwargs):
        rdr_cube = kwargs['sparse_radar']

        voxel_feats, img_feats, pts_feats, depth = self.extract_feat(
            rdr_cube=rdr_cube,
            temporal_rdr_cubes=kwargs.get(
                'temporal_sparse_radar'
            ),
            temporal_ego_poses=kwargs.get(
                'temporal_ego_poses'
            ),
            frame_offsets=kwargs.get(
                'frame_offsets'
            ),
            temporal_valid_mask=kwargs.get(
                'temporal_valid_mask'
            ),
            temporal_timestamps=kwargs.get(
                'temporal_timestamps'
            ),
        )

        transform = img[1:8] if img is not None else None
        if self.record_time:        
            torch.cuda.synchronize()
            t0 = time.time()
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=pts_feats,
            transform=transform,
        )
        if self.record_time:        
            torch.cuda.synchronize()
            t1 = time.time()
            self.time_stats['occ_head'].append(t1 - t0)
        
        def logging_latencies():
            # logging latencies
            avg_time = {key: sum(val) / len(val) for key, val in self.time_stats.items()}
            sum_time = sum(list(avg_time.values()))
            out_res = ''
            for key, val in avg_time.items():
                out_res += '{}: {:.4f}, {:.1f}, '.format(key, val, val / sum_time)
            
            print(out_res)
        
        if self.record_time:
            logging_latencies()



        pred_c = output['output_voxels'][0]
        target_voxels = gt_occ
        B, C, H, W, D = pred_c.shape
        # ratio = target_voxels.shape[2] // H  # Used GT Y for prediction X.
        ratio = target_voxels.shape[1] // H
        if ratio != 1:
            target_voxels = target_voxels.reshape(B, H, ratio, W, ratio, D, ratio).permute(0,1,3,5,2,4,6).reshape(B, H, W, D, ratio**3)
            empty_mask = target_voxels.sum(-1) == self.empty_idx
            target_voxels = target_voxels.to(torch.int64)
            occ_space = target_voxels[~empty_mask]
            occ_space[occ_space==0] = -torch.arange(len(occ_space[occ_space==0])).to(occ_space.device) - 1
            target_voxels[~empty_mask] = occ_space
            target_voxels = torch.mode(target_voxels, dim=-1)[0]
            target_voxels[target_voxels<0] = 255
            target_voxels = target_voxels.long()
        

        
        SC_metric, SC_metric_range1,SC_metric_range2 = self.evaluation_semantic(pred_c, target_voxels, eval_type='SC', visible_mask=visible_mask)
        SSC_metric, SSC_metric_range1, SSC_metric_range2 = self.evaluation_semantic(pred_c, target_voxels, eval_type='SSC', visible_mask=visible_mask)

        pred_f = None
        SSC_metric_fine = None
        if output['output_voxels_fine'] is not None:
            if output['output_coords_fine'] is not None:
                fine_pred = output['output_voxels_fine'][0]  # N ncls
                fine_coord = output['output_coords_fine'][0]  # 3 N
                pred_f = self.empty_idx * torch.ones_like(gt_occ)[:, None].repeat(1, fine_pred.shape[1], 1, 1, 1).float()
                pred_f[:, :, fine_coord[0], fine_coord[1], fine_coord[2]] = fine_pred.permute(1, 0)[None]
            else:
                pred_f = output['output_voxels_fine'][0]
            SC_metric, _ = self.evaluation_semantic(pred_f, gt_occ, eval_type='SC', visible_mask=visible_mask)
            SSC_metric_fine, SSC_occ_metric_fine = self.evaluation_semantic(pred_f, gt_occ, eval_type='SSC', visible_mask=visible_mask)

        test_output = {
            'SC_metric': SC_metric,
            'SC_metric_1': SC_metric_range1,
            'SC_metric_2': SC_metric_range2,
            'SSC_metric': SSC_metric,
            'SSC_metric_1': SSC_metric_range1,
            'SSC_metric_2': SSC_metric_range2,
            'pred_c': pred_c,
            'pred_f': pred_f,
        }

        # Additional reporting only: preserve the original nested-ROI metrics
        # and checkpoint selection. All Small temporal subclasses inherit this.
        if self.empty_idx != 0:
            raise ValueError('Forward-band metrics expect empty_idx=0')
        test_output.update(forward_band_histograms(
            pred_c[0].argmax(dim=0).detach().cpu().numpy(),
            target_voxels[0].detach().cpu().numpy()))

        if SSC_metric_fine is not None:
            test_output['SSC_metric_fine'] = SSC_metric_fine

        return test_output


    def evaluation_semantic(self, pred, gt, eval_type, visible_mask=None):
        _, H, W, D = gt.shape
        # before_inter = torch.argmax(pred[0], dim=0).cpu().numpy()

        # pred = F.interpolate(pred, size=[H, W, D], mode='trilinear', align_corners=False).contiguous()
        pred = torch.argmax(pred[0], dim=0).cpu().numpy()
        gt = gt[0].cpu().numpy()
        gt = gt.astype(np.int64)
        

        # ignore noise
        noise_mask = gt != 255

        if eval_type == 'SC':
            # 0 1 split

            # gt[gt != self.empty_idx] = 1
            # Keep ignored GT=255 out of the near-range histograms as well.
            # The global histogram already uses noise_mask; the ROI ones do not.
            gt[(gt != self.empty_idx) & noise_mask] = 1
            pred[pred != self.empty_idx] = 1

            range2=  fast_hist(pred[:32,48:80,:], gt[:32,48:80,:], max_label=2)
            range1 = fast_hist(pred[:64,32:96,:], gt[:64,32:96,:], max_label=2)


            return fast_hist(pred[noise_mask], gt[noise_mask], max_label=2), range1,range2


        if eval_type == 'SSC':
            hist_occ = None
            if visible_mask is not None:
                visible_mask = visible_mask[0].cpu().numpy()
                mask = noise_mask & (visible_mask!=0)
                hist_occ = fast_hist(pred[mask], gt[mask], max_label=3)

            range2=  fast_hist(pred[:32,48:80,:], gt[:32,48:80,:], max_label=3)
            range1 = fast_hist(pred[:64,32:96,:], gt[:64,32:96,:], max_label=3)
            hist = fast_hist(pred[noise_mask], gt[noise_mask], max_label=3)
            return hist, range1, range2
    
    def forward_dummy(self,
            points=None,
            img_metas=None,
            img_inputs=None,
            points_occ=None,
            **kwargs,
        ):
        sparse_radar = kwargs['sparse_radar']
        voxel_feats, img_feats, pts_feats, depth = self.extract_feat(rdr_cube=sparse_radar)

        transform = img_inputs[1:8] if img_inputs is not None else None
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats,
            points=points_occ,
            img_metas=img_metas,
            img_feats=img_feats,
            pts_feats=pts_feats,
            transform=transform,
        )
        
        
        return output
    
    
def fast_hist(pred, label, max_label=18):
    pred = copy.deepcopy(pred.flatten())
    label = copy.deepcopy(label.flatten())
    bin_count = np.bincount(max_label * label.astype(int) + pred, minlength=max_label ** 2)
    return bin_count[:max_label ** 2].reshape(max_label, max_label)
