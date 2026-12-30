# P0 跨帧 Doppler 分布一致性

[独立评分模块](../core/doppler_distribution.py)使用当前点和历史点各自的三组 `(power, bin)`。正功率按点分别归一化。只接受 0 至 63 的整数 Bin，忽略无效峰，任一侧没有有效峰时加分为零。

```text
d(a,b) = min(|a-b|, 64-|a-b|)
K(a,b) = exp(-0.5 * (d(a,b) / sigma_bins)^2)
S(i,j) = sum_m sum_n w(i,m) w(j,n) K(bin(i,m), bin(j,n))
```

实现先为当前点计算对 64 个 Bin 的加权响应，再按历史点三个峰的 ID 取值加权。它与逐对计算 9 项等价。评分不读速度表、距离或时间戳，也不做移位。几何搜索、自车对齐、Learned KNN 原有的时间特征保持不变。

- A 将 `lambda_a * S` 加到原始排名分数，B 将 `lambda_b * S` 加到注意力 logits。两个系数默认均为 0.5。
- 默认 `--sigma-bins 3`，约对应 0.181 m/s。两个分布即使完全相同，只要峰分散，S 也可能小于 1。
- KNN、Learned KNN、RA-ADTA 和 Prior Box 支持 `a`、`b`、`ab`。Unaligned Memory 仅支持 `b`，先按压缩注意力聚合历史点的 Bin 分布，再按当前点响应计算偏置。

## 运行

```bash
cd /home/user1/projects/RadarOcc
source use_radarocc5060.sh
DD=tools/temporal/run_p0_doppler_distribution.py

python "$DD" list
python "$DD" cpu-check --models knn --arms a b
python "$DD" train --models knn --arms a b
python "$DD" val --models knn --arms a b --associations
python "$DD" collect
```

默认完整数据 6 轮、单卡、seed 42，按模型和实验臂串行执行。省略 `--arms` 时只运行支持的 A、B 单独实验。没有 Original 或单帧任务。A+B 需要显式指定，`collect` 也按所选实验臂汇总。可选命令如下。

```bash
python "$DD" train --models ra_adta prior_box --arms a b
python "$DD" train --models unaligned_memory --arms b
python "$DD" train --models knn --arms ab
python "$DD" collect --arms a b ab
python "$DD" resume --models knn --arms b
```

权重在 `work_dirs/geometry_v2/projection_fixed_20261112/doppler_distribution_p0/full6_a0.5_b0.5_bins3.0/`，配置、验证结果和汇总在对应的 `outputs/` 路径。无后缀的 `full6/` 仍对应 `--sigma-bins 8.28` 和默认引导系数。修改 `--sigma-bins`、`--lambda-a` 或 `--lambda-b` 会生成单独的参数目录，恢复、验证和汇总时需传相同参数。旧版 `run_p0_doppler.py` 仍使用 `doppler_p0/`。旧离线可视化缓存按距离变化评分，不能用于报告本方案的效果。
