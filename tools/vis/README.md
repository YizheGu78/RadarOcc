# P0 KNN 的 Doppler 可视化

在 RadarOcc 根目录执行。已有 `outputs/vis/doppler/cache.json` 时直接画图，每条命令独立输出 PNG、PDF、SVG 和 TIFF。绘图只依赖 NumPy 和 Matplotlib。

```bash
source use_radarocc5060.sh
python tools/vis/plot_doppler.py selection
python tools/vis/plot_doppler.py attention
python tools/vis/plot_doppler.py distribution
```

前两条可加 `--case loss` 查看退化案例。用 `--input FILE` 读取其他缓存，`--output-dir DIR` 指定图片目录。

首次生成或更新缓存时运行 `python tools/vis/prepare_doppler.py`。默认读取完整验证集，在 CPU 上载入 KNN+B Ep1 的局部注意力层。可指定 `--ann-file`、`--checkpoint`、`--output`，仅适用于相同结构和默认参数的 P0 标准 KNN。无需运行训练、整网验证或加载 Occupancy 预测。

- selection 比较 t−1 的距离 Top-8 和按 −d + 0.5 S 重排的 Top-8。数字是空间排名。颜色依据原始帧三维框和跟踪 ID，二维投影可能重合，框外点包含未标注区域。
- attention 在同一距离 Top-8、同一组权重下开关 0.5 S 偏置。各头先在 24 个邻居上联合归一化，再取平均。图中只画 t−1 的贡献，其他两帧也参与归一化。
- gain 和 loss 各取遍历中首个满足条件的示例。要求三帧共 24 个有效邻居，t−1 至少 7 个不同投影位置，原始邻居中有同目标和非同目标点。A 使同目标数变化至少 2，B 使三帧同目标权重变化至少 1 个百分点、t−1 至少 0.5 个百分点，方向一致。案例用于说明机制，不代表总体精度。
- distribution 使用所有符合条件的窗口，按每帧最多 64 个候选点统计，包含 t−1 至 t−3。要求当前点和三帧历史均有同 ID 回波，排除候选归属歧义的查询和无有效峰值的候选。同一批点对分别用普通和周期残差计算三峰加权一致性。每个 GT 组独立归一化，纵轴为对数刻度，零频分箱留空。
