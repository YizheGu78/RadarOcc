# P0 Doppler Guidance 实验

先在 KNN 和 Learned KNN 比较 Original 与 B，再跑 A 和 A+B。训练集抽查显示，A 会明显改变 Top-8 的组成，但整体同目标精度略有下降。建议保留四臂，分别回答两个问题。Doppler 能否改善跨帧选点？候选集合不变时，它能否改善融合权重？

## 两个接入位置

P0 指每个 range 选完 250 点、进入 Range Attention 之前。Small 源码沿用 `P1TopKAdapter` 和 `position='P1'`。T=4，顺序为 t−3、t−2、t−1、当前帧，历史帧互不抢占候选配额。输出仍是当前帧的 175×250 个点，保留其坐标、Doppler bin ID 和原有五通道残差更新。两个开关均不增加可训练参数。Original 仍可读取原始 8 维描述符，因此实验检验的是**显式物理引导的增量**。

[共享实现](../core/doppler_guidance.py)使用以下定义。令 Δt = tᵢ − tⱼ > 0，用 FP64 秒时间戳先相减，再转 FP32。rᵢ 和 rⱼ 分别用原始 R 索引查各自的测量距离。自车对齐只用于空间搜索，不用对齐后的模长计算速度，也不再减一次自车速度。

```text
v̂ᵢⱼ   = (rᵢ − rⱼ) / Δt
vⱼₘ   = sign · arr_doppler[(binⱼₘ + shift) mod 64]
eᵢⱼₘ  = ((v̂ᵢⱼ − vⱼₘ + V/2) mod V) − V/2
Sᵢⱼ   = Σₘ wⱼₘ · exp(−eᵢⱼₘ² / (2σ²))
A     = 原始候选得分 + λA · Sᵢⱼ，逐历史帧选择 Top-8 或最优历史框
B     = 原始 attention logits + λB · Sᵢⱼ，随后按原有 mask 做 softmax
```

- `V` 从均匀速度表的 bin 间距乘 bin 数得到，本机为 3.86518244 m/s。周期残差等价于对全部整数折返取最小绝对误差。它保留了多种可能速度之间的歧义。
- 历史原始功率 0:3 与 ID 3:6 逐项配对，按有效正功率归一化。各峰独立计算残差，然后求加权和。无有效峰时加分为零。无有效历史时保留当前输入。有效帧缺时间戳、时间非有限或违反因果顺序会报错。
- 起点为 `σ=0.5 m/s`、`λA=0.5`、`λB=0.5`。KNN 的 A 在米制距离上加分，Learned KNN 在冻结 ranker 的原始分数上加分，RA 和框关联使用归一化距离。相同系数在各方法上的实际影响会不同。B 的系数是 logit 偏置，默认两项间由 B 引入的相对权重倍率最大约为 exp(0.5) = 1.65。仅有一个有效候选或分数相同的 softmax 行不会改变。
- 旧配置默认不开引导。实验脚本把开关写入每个展开配置。核心模块还支持 `use_circular=False`、`use_top3_peaks=False`（取最大功率峰）和 `power_weighted=False`（有效峰等权），主矩阵均用周期 Top-3 功率加权。

## 19 组训练矩阵

| 命令中的模型名 | Original | A | B | A+B | 实现和公平对照 |
|---|:---:|:---:|:---:|:---:|---|
| `current_only` | ✓ | | | | 修正投影的 Small 单帧基线 |
| `knn` | ✓ | ✓ | ✓ | ✓ | 2 m 球内每历史帧最多 64 个欧氏近邻，再取 8 个。B 只对选中的点加偏置 |
| `learned_knn` | ✓ | ✓ | ✓ | ✓ | 沿用原有长方体，X 半宽随时距为 4/6/8 m，Y、Z 为 1.5、1 m。64→冻结 ranker→8，A 叠加在 `−d/8 + MLP` 上，绕过旧 Top-8 缓存 |
| `ra_adta` | ✓ | 可选 | ✓ | 可选 | 四臂统一取 64 个各向异性近邻，通过采样支持门限后按局部归一化距离选 8 个，再预测偏移。B 用 K/V 同一组高斯插值权重聚合点级 S |
| `prior_box` | ✓ | ✓ | ✓ | ✓ | 延用 C 门限和 Z3。四臂均在线提框配对。A 对历史候选框排序，B 在框内采样后调节历史帧权重 |
| `unaligned_memory` | ✓ | | ✓ | | 不用位姿，不新增空间筛选。B 按压缩器各头平均的注意力分布，把原始点的 S 聚合到每帧 256 个 memory token，再加到两层 cross-attention |

RA 的 A 和 A+B 已实现且包含在 `--all` 中。旧 T12 直接搜索 8 个点，不能作为新 RA 的同池对照。KNN 与 Learned KNN 分别保留其球形、长方体搜索区域，跨模型比较同时包含搜索机制的差异。A/B 消融只比较同一行。CenterFormer、RODNet、Cartesian KNN 不在本次矩阵内。

**Prior Box 的 A** 在数据读取阶段执行，输入与 P0 同一批原始点。保留 Y 门限 2/2/1.5 m 和 XY 中心距离门限 8/10/12 m。将当前框的高功率支持点按相对位置映射到候选框，取其最近的历史支持点，使用有效对应的 S 中位数。最小化 `XY 距离 / 中心门限 − λA · median(S)`，随后才进行可学习 Z3 映射。原先只记录最佳框的缓存无法重排候选。**B** 从三线性采样的八个格点追溯原始回波，重复点先在格内平均 S，缺失格不进分母。RA 和框分支都避免将插值后的 bin ID 当作速度。无对齐分支对压缩权重停止梯度，仅作为分数聚合的依据，原压缩器仍通过特征路径训练。

## 已完成的训练集离线检查

训练场景 7、11、16、19、27，各取 order 80 至 200、步长 5，共 125 个当前帧。完整计数和分场景、分时距结果见[本机 JSON](../../outputs/geometry_v2/projection_fixed_20261112/doppler_p0/audit_125.json)。该抽样用于诊断，不作为独立验证成绩。

速度表的零速位于下标 32。用 t−1 至当前的雷达原点位移估计速度，投影到历史视线。在距离大于 5 m、功率通道 2 位于前 20% 且峰聚集的候选上，用静止背景假设检查四种解码。先取各帧绝对周期残差中位数，再对帧平均。此检查不读取目标 ID 来选择符号。

| 相对原始 bin 的移位 | 正号 | 负号 |
|---|---:|---:|
| 0 | 1.522 m/s | 0.977 m/s |
| 32 | **0.410 m/s** | 0.955 m/s |

据此固定 `shift=32, sign=+1`，正号表示距离增大。这个选择来自本地 NPZ 的经验校准，换预处理方式应复核。主分数始终直接用两帧原始距离差，静止背景假设只用于校准。

以下用同一 GT 框 ID 作为关联代理。仅评估当前点有明确框归属且历史同 ID 有回波的查询，共 351,845 个查询与历史帧组合。重复 ID 和重叠框归属不明确的点不参与正负评分，仍保留在搜索中。AUC 比较同一查询下的正负候选，按正负对数加权，平分计 0.5。Hit@8 是至少选中一个同 ID 回波的查询占比，Precision 是全部可评分的已选点中同 ID 的比例。

| 模型 | S 的 AUC | Top-8 集合变化 | Hit@8 原始 → A | Precision 原始 → A |
|---|---:|---:|---:|---:|
| KNN | 0.5097 | 74.48% | 70.09% → 70.18% | 62.61% → 62.17% |
| Learned KNN | 0.5058 | 62.90% | 82.16% → 82.06% | 71.05% → 70.78% |

最近历史 t−1 的 AUC 分别为 0.5282、0.5248，t−3 降到 0.4820、0.4839。单个 range 步长约 0.463 m，典型相邻帧间隔 0.10 s，一个 bin 的距离差相当于约 4.63 m/s，已超过一个 Doppler 周期。再加上同一个框中的多个回波可能来自不同散射点，周期匹配不一定可靠。这个检查没有评估 B，也不能推出 occupancy 精度的升降。

## 运行

从仓库根目录执行。默认 `full6` 使用完整 train/val（11,360/1,059 帧）、6 epochs、单卡 B=1、seed 42、AdamW 3e−4，occupancy 从头训练，沿用原损失和修正后的 `kradar_physical_v2`。测试入口使用同一 val。可给每条矩阵命令加 `--protocol subset15`，改用连续 20% 窗口（2,274/211 帧）训练 15 轮。两个协议分目录，不能直接比较。Learned KNN 均使用现有完整训练集 bbox 监督预训练的冻结选点器，论文中需说明额外标注预算。

```bash
cd /home/user1/projects/RadarOcc
source use_radarocc5060.sh
DG=tools/temporal/run_p0_doppler.py
python "$DG" list
python "$DG" train --all --dry-run
python "$DG" configs --all
python -m pytest -q tests/test_p0_doppler.py
python tools/temporal/audit_p0_doppler.py --stride 5 \
  --output outputs/geometry_v2/projection_fixed_20261112/doppler_p0/audit_125.json
```

本机已存在 `work_dirs/geometry_v2/projection_fixed_20261112/ranker/best.pth`。其他机器缺少时，按[主实验说明](README.md)运行 P01、P02、P03、P04。只检查球形 KNN 时，可给离线脚本加 `--knn-only` 并另设 `--output`。

CPU 检查读取真实第 10 号训练样本，在 Range Attention 入口核对初始化恒等、坐标和历史使用情况。CUDA 单批次再执行一次整网训练损失反向和验证推理，不更新权重。GPU 空闲后执行 smoke 和训练。

```bash
python "$DG" cpu-check --all
python "$DG" smoke --models knn learned_knn ra_adta prior_box --arms ab
python "$DG" smoke --models unaligned_memory --arms b
```

分批训练命令如下。所有组合均为串行执行。

```bash
python "$DG" train --models current_only
python "$DG" train --models knn learned_knn --arms original b
python "$DG" train --models knn learned_knn --arms a ab
python "$DG" train --models ra_adta prior_box --arms original b
python "$DG" train --models prior_box --arms a ab
python "$DG" train --models unaligned_memory
python "$DG" train --models ra_adta --arms a ab
```

也可以用一条命令覆盖上述 19 组。已保存末轮 checkpoint 的组会跳过，遇到未完成的已有训练会停止，以免覆盖日志。中断后对该组执行 resume，再重新运行矩阵。

```bash
python "$DG" train --all
```

单组恢复、验证最佳权重和汇总示例。恢复只读本组 `latest.pth`，验证要求本组恰有一个 `best_SSC_mean_epoch_*.pth`。两者都读训练保存的真实配置。汇总读取训练验证日志，按全范围 `SSC_mean` 最佳轮取同轮前景和 near/mid/far 框差集指标，缺失与未完成会标记，差值单位为百分点。

```bash
python "$DG" resume --models learned_knn --arms ab
python "$DG" val --models learned_knn --arms ab
python "$DG" collect
```

可选的弱引导敏感性检查可用 `python "$DG" train --models knn learned_knn --arms original a b ab --lambda-a 0.1`。其他开关包括 `--lambda-b`、`--sigma`、`--bin-shift 0`、`--sign -1`。改变参数会自动使用带参数后缀的独立目录，恢复、验证和汇总使用同一组参数。

- [运行入口](../../tools/temporal/run_p0_doppler.py)按需展开配置到 `outputs/geometry_v2/projection_fixed_20261112/doppler_p0/<协议>/configs/`。同级目录下有 `cpu_check/`、独立验证的 `val/` 和训练日志汇总 `summary.csv`。
- 权重和日志目录为 `work_dirs/geometry_v2/projection_fixed_20261112/doppler_p0/<协议>/<模型>_<组别>/`。先前 15 轮的单帧、KNN 或 Prior Box 结果不能充当全量 6 轮的 Original。
- CUDA smoke 报告保存在 `outputs/geometry_v2/projection_fixed_20261112/model_smoke/doppler_p0/<协议>/`。离线诊断和 CPU 初始化检查都不产生整网 IoU。

### KNN 验证时统计跨帧关联

在项目根目录执行以下命令，串行验证四个最佳 checkpoint，无需训练。

```bash
source use_radarocc5060.sh
python tools/temporal/run_p0_doppler.py val --models knn --associations --use-knn-full
```

`--use-knn-full` 明确指定 Original 使用已有的 15 轮 `knn_full`，仅供参考。若已另训同协议的 Original，去掉该参数。只比较 B 与 A+B 时使用 `val --models knn --arms b ab --associations`。也可在单卡 `tools/test.py ... --eval occupancy` 后加 `--association-json <路径>.json`。仅支持 batch=1 的四帧稠密 Standard KNN，训练和默认验证不收集。

`outputs/geometry_v2/projection_fixed_20261112/doppler_p0/full6/val/` 下的 `*_associations.csv` 和同名 JSON 含 near/mid/far/full × t-3/t-2/t-1/all 共 16 行。JSON 还记录 checkpoint、标注文件、覆盖帧和查询数。使用小数比例，乘 100 转为百分比或百分点。空分母留空。

- 推理结束后按实际输入的 `temporal_indices` 查各帧的 `occ_frame_idx`。在每帧原始 LiDAR 坐标下判定框归属，以同场景 Tracking ID 判断同目标。当前 Query 按占用评估的嵌套矩形差集分区，Z 为 [-2.6, 3)。
- 仅统计连续完整窗口中唯一归属前景框、三帧均有同 ID 无歧义回波的 Query。无有效邻居或有歧义邻居的 Query 排除并单列。该限制只影响关联诊断，整网 IoU 仍使用全部验证帧。
- `same_rate` 为同目标邻居数占有效邻居数的比例。
- `same_attention` 为同目标邻居获得的注意力总和，按头和 Query 取平均。三帧联合 softmax，分帧贡献之和等于 all。
- `delta_false` 仅在 B 和 A+B 中计算。固定模型和邻居，比较开启与关闭 B 偏置时非同目标注意力的差值。正值表示 B 增加了这部分权重。非同目标包含框外点，可能涉及未标注目标。
