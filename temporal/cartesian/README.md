# Cartesian-KNN（T17）

独立的新方案：在当前修正后的 RadarOcc Small 笛卡尔投影和残差相加之后、原 `occ_encoder` 之前融合历史。原单帧模型、P0-KNN、CenterFormer、RODNet、RA-ADTA源码和配置均保留。新增入口为 `RadarOccCartesianTemporal`。

## 融合流程

每帧原始雷达 → Top-250 → Range Attention → 稀疏/球坐标编码 → 笛卡尔投影 → `[B,144,128,128,14]` 单帧特征。

当前帧体素中心作为 Query；对每个历史帧，按 Ego Pose 对齐后的欧氏距离在2米内取最多8个体素，合计最多24个历史候选。使用原普通KNN的 signed-log、Linear＋LayerNorm、Q/K/V、相对XYZ/相对时间编码和Attention；内部维度256、4头，每头64维；输出144维修正量：

`delta = 0.5 * tanh(output(mixed))`

`F_out = F_current + F_current * expm1(delta)`

输出层零初始化；初始化和无有效历史时返回当前特征。之后仍进入原 `occ_encoder` 和原 occupancy head。四项Loss、动态归一化、GT和累计/近中远评价不改。

笛卡尔格子已经是LiDAR/GT坐标：历史到当前使用 `inverse(P_current) @ P_history`，不再次套用雷达到LiDAR外参，也不重新反号。只变换中心坐标并取对应特征，不先warp/插值历史特征。为加速，固定网格只建立一次KD-tree，将Query逆变换到历史本地坐标后查询，严格保持同一个欧氏KNN定义。所有网格格子都可作为候选，不使用GT或“有无原始回波”筛选。

## 配置开关

- 20%/15轮：[cartesian_knn.py](../experiments_v2/configs/cartesian_knn.py)。
- 全量官方train/val、6轮：[cartesian_knn_full.py](../experiments_v2/configs/cartesian_knn_full.py)。
- `model.cartesian_temporal_cfg=None`：新入口直接调用原单帧前端；无时序参数，state_dict键与原版一致。
- `model.cartesian_temporal_cfg.enabled=False`：保留时序参数以便加载同一checkpoint，但前向旁路融合。
- 原来的单帧/P0配置不需要增加任何字段；继续使用原模型入口。要完整复现原单帧训练协议，使用原 `current_only.py`，不要保留新方案的片段优化器/采样器。
- 笛卡尔和P0融合不能同时开启，构造时拒绝冲突配置。

## 训练缓存与梯度

默认单GPU、`samples_per_gpu=1`。每条连续序列切成最多8个监督帧的片段，片段之间打乱、片段内部保持时序。每轮所有训练帧监督一次，不填充重复帧；缺失帧序号和场景切换会切断序列。

片段第一帧计算最多3个历史前端作为预热，随后每个当前帧只新计算自身前端。每帧立即反传 `Loss / 片段实际长度`；只在片段最后执行一次优化器更新，再清空缓存。完整8帧片段最多11次前端计算，逐样本重算4帧需要32次。这是计算次数，不是已测得的整网加速比；原始NPZ仍由四帧Dataset正常读取/整理。

缓存只保存最近3份**融合前、原始本地坐标的144维特征**，不缓存256维Attention投影、融合结果或计算图；不生成磁盘特征缓存。历史前端输出detach；当前前端、历史/当前的Attention投影与后续网络正常训练。默认clip模式在训练/验证切换、场景切换、片段开始、设备迁移、加载权重和前端参数版本变化时清空缓存，不复用旧epoch或旧checkpoint产生的特征。下述sliding近似训练模式明确允许跨优化器更新保留历史。

为使同一帧在片段内重复计算和缓存复用一致，默认 `deterministic_prefix=True`：从输入到Cartesian的前端模块使用eval模式，固定BN统计并关闭Dropout，**其权重仍可求梯度和更新**。融合层、occupancy encoder和head继续正常train。Dataset拒绝未适配的输入增强。此设置、256维和8帧梯度平均都与原P0训练协议不同，不能把结果差异只归因于插入位置。

可调项：

| 配置 | 默认 | 含义 |
|---|---:|---|
| `embed_dims` / `num_heads` | 256 / 4 | Attention内部维度/头数 |
| `neighbors_per_frame` / `radius_m` | 8 / 2.0 | 每历史帧候选数/物理米半径 |
| `chunk_size` | 1024 | Query分块，显存不足可减小；不减少Query数量 |
| `checkpoint_chunks` | True | 反向重算Attention块，减少激活存储 |
| `max_log_correction` | 0.5 | 乘性修正的log幅度上限 |
| `cache_mode` | clip | `clip`固定参数片段缓存；`sliding`允许训练旧特征；`eval`仅推理缓存；`off`全部重算 |
| `detach_history` | True | 只截断历史前端路径，时序投影仍训练 |
| `deterministic_prefix` | True | 关闭缓存前端BN统计更新和Dropout，权重仍训练 |

如需重算历史但保持相同片段更新协议，只改 `cache_mode=off`。如需历史完整反传，训练缓存必须关闭；设置 `cache_mode=off detach_history=False`。这是可选对照，无需先跑完才开始主实验。

## 截断历史与滑动窗口近似训练（全量6轮）

这两组都截断历史前端梯度。滑动窗口并不意味着历史计算图跨帧保留。

| 项目 | A：截断历史、固定参数片段 | B：滑动窗口近似训练 |
|---|---|---|
| 配置 | `cartesian_knn_detached_full.py` | `cartesian_knn_sliding_full.py` |
| 缓存模式 | clip | sliding |
| 参数更新 | 最多8个监督帧平均梯度后更新1次；尾段按实际长度平均 | 每个监督帧更新1次，不除以8 |
| 历史特征 | 当前参数生成，和重算一致 | 最近3帧旧参数生成的特征，允许滞后最多3次更新 |
| 训练顺序 | 连续序列分成最多8帧片段，片段打乱 | 连续序列之间打乱，序列内部严格按帧顺序 |
| 缓存重置 | 每次参数更新/片段边界等 | 序列/epoch/场景/帧序号不连续/训练验证切换/设备迁移/加载权重；训练的每帧参数更新后保留 |

两组均采用相同的全量train/val、seed42、6轮、初始LR 3e-4、144→256→144、4头、2m/每历史帧Top8、前端BN/Dropout保持eval且权重可训练，默认从头训练。原单帧及P0配置不受影响。

这不是仅改变缓存是否过期的严格消融：A的有效批量、优化器更新次数和打乱粒度也与B不同。若要单独检查旧特征造成的影响，可在B配置上只把`cache_mode=off`并换输出目录，得到“每帧更新、截断历史、历史按当前参数重算”的匹配对照。

```bash
source use_radarocc5060.sh

# A：固定参数片段，历史截断，缓存与重算等价
bash tools/dist_train.sh \
  temporal/experiments_v2/configs/cartesian_knn_detached_full.py 1 --seed 42

# B：每帧更新，滑动保留最近3帧旧特征
bash tools/dist_train.sh \
  temporal/experiments_v2/configs/cartesian_knn_sliding_full.py 1 --seed 42

# 可选：与B匹配的每帧更新/新鲜历史对照；更耗时
bash tools/dist_train.sh \
  temporal/experiments_v2/configs/cartesian_knn_sliding_full.py 1 --seed 42 \
  --cfg-options model.cartesian_temporal_cfg.cache_mode=off \
  work_dir=work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn_recompute_full_6ep
```

滑动训练日志中，预热后应看到`cart_prefix_forwards=1`、`cart_cache_hits=3`；正常更新后`cart_stale_cache_hits=3`、`cart_cache_max_age_updates`最多3。计数反映前端参数版本变化，而不是将特征滞后误当成缓存错误。验证时权重固定，不继承训练缓存；两个配置的验证算法相同。

## 滑动窗口与每8帧累积更新（全量10轮）

新配置 [cartesian_knn_sliding_accum8_full.py](../experiments_v2/configs/cartesian_knn_sliding_accum8_full.py) 与前两组配置位于同一目录。沿用滑动窗口的整序列采样、最近3帧缓存和历史前端梯度截断。每帧立即反传，累计8个监督帧的平均梯度后裁剪并更新一次参数，随后清空梯度并保留历史特征缓存。连续序列尾部不足8帧时按实际帧数平均并更新，梯度不跨序列累积。

| 配置 | 更新频率 | 更新后缓存 | 默认轮数 |
|---|---|---|---|
| `cartesian_knn_detached_full.py` | 每个最多8帧的片段一次 | 清空 | 6 |
| `cartesian_knn_sliding_full.py` | 每帧一次 | 保留 | 6 |
| `cartesian_knn_sliding_accum8_full.py` | 每8帧一次，尾部单独更新 | 保留 | 10 |

```bash
source use_radarocc5060.sh
bash tools/dist_train.sh \
  temporal/experiments_v2/configs/cartesian_knn_sliding_accum8_full.py \
  1 --seed 42
```

输出目录为 `work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn_sliding_accum8_full_10ep/`。默认从头训练，沿用原学习率和调度。正常连续训练时，跨更新复用的历史最多滞后一次参数更新，更新后的前三帧逐步替换旧缓存。场景、连续序列、epoch和训练验证切换等边界仍清空缓存。做方案对比时应统一训练轮数，并记录更新次数和实际耗时。每帧仍有完整前向和反向，减少更新次数的实际加速需要实测。

## 检查和训练

```bash
source use_radarocc5060.sh

# CPU：独立数学oracle、P0注意力等价、梯度、缓存和片段优化器检查
python -m pytest temporal/tests/test_cartesian_knn.py -q

# 真实GPU整网单批次前向/反向/验证，不开始长期训练
python tools/temporal/run_geometry_v2.py model-smoke T17 --index 10

# 20%/15轮
python tools/temporal/run_geometry_v2.py run T17

# 全量/6轮；需要GPU，单独开始此项训练
bash tools/dist_train.sh temporal/experiments_v2/configs/cartesian_knn_full.py 1 --seed 42
```

GPU smoke 使用20%配置检查相同网络接线；全量配置仅改变标注文件、轮数和输出目录。默认从头训练，不自动加载旧单帧/P0权重。日志分别位于 `work_dirs/geometry_v2/projection_fixed_20261112/cartesian_knn/` 和 `cartesian_knn_full_6ep/`。

检查 `cart_prefix_forwards`、`cart_cache_hits`、`cart_cache_entries`、`cart_queries_with_history`。片段预热后期望每个样本前端新计算1次、命中3个历史帧；片段边界重新预热。边界/缺失历史不应当作缓存失败。

完整网格每帧229,376个Query，约为P0雷达Token数的5.2倍；Attention按Query分块并使用激活重算，仍需实际GPU测量显存和延迟。CPU模块测试、恒等初始化或前端调用次数不能代替真实GPU整网验证，也不能证明IoU收益。
