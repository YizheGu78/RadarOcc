# -*- coding: utf-8 -*-
"""RadarOcc: 12 radar charts of improvement over single-frame baseline.

Output:
  radar_figures/radar_12p8m_SC_IoU.png  (12 standalone PNG files)
  radar_figures/radar_3x4_overview.png
  radar_figures/radar_3x4_overview.pdf

Install: pip install numpy matplotlib
Run:     python plot_radarocc_baseline_radar.py
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 在服务器或无桌面环境中也能保存图片
import matplotlib.pyplot as plt

# =====================================================
# 1. 绘图参数（可自行修改）
# =====================================================
OUT_DIR = Path("radar_figures")
DPI = 300
COLOR = "#1d78bc"     # 与参考图相近的蓝色
FILL_ALPHA = 0.20
LINE_WIDTH = 1.7
ZERO_LINE_WIDTH = 1.7

# 统一 12 张图的真实差值范围（pp），确保跨图比较有意义。
# 负数在 0 虚线圆的内侧，正数在外侧。
DELTA_MIN = -8.0
DELTA_MAX = +6.0
RADIAL_TICK_STEP = 2.0

METHODS = [
    "Ordinary KNN",
    "RA-ADTA",
    "No Alignment",
    "Learned KNN",
    "Prior Box Search",
    "CenterFormer",
    "RODNet TDC",
]
DISTANCES = ["12.8m", "25.6m", "51.2m"]
METRICS = ["SC IoU", "SSC mIoU", "Background IoU", "Foreground IoU"]

# =====================================================
# 2. 原始实验结果（单位：%，每行是 [单帧, 7种方案]）
# =====================================================
DATA = {
    "12.8m": {
        "SC IoU":         [64.30, 62.40, 63.77, 64.39, 61.18, 65.74, 65.98, 66.68],
        "SSC mIoU":       [44.45, 41.37, 40.36, 41.64, 41.82, 46.65, 43.32, 48.29],
        "Background IoU": [64.33, 62.48, 63.43, 64.88, 60.90, 66.49, 66.79, 67.89],
        "Foreground IoU": [24.57, 20.25, 17.29, 18.40, 22.73, 26.80, 19.86, 28.69],
    },
    "25.6m": {
        "SC IoU":         [55.10, 51.96, 55.26, 55.46, 52.94, 56.13, 56.39, 57.93],
        "SSC mIoU":       [38.99, 36.13, 37.13, 37.46, 37.27, 39.70, 37.95, 41.37],
        "Background IoU": [55.06, 51.79, 55.07, 55.75, 52.90, 56.29, 56.58, 58.58],
        "Foreground IoU": [22.92, 20.48, 19.18, 19.17, 21.64, 23.11, 19.32, 24.15],
    },
    "51.2m": {
        "SC IoU":         [31.85, 30.65, 32.61, 32.75, 30.68, 31.85, 32.46, 31.06],
        "SSC mIoU":       [26.16, 24.94, 24.83, 24.97, 24.80, 25.75, 24.33, 25.54],
        "Background IoU": [31.42, 30.22, 32.21, 32.50, 30.31, 31.58, 32.08, 30.80],
        "Foreground IoU": [20.90, 19.67, 17.45, 17.43, 19.29, 20.59, 16.59, 20.28],
    },
}


def draw_radar(ax, distance, metric, title_size=12, label_size=9):
    """在一个 polar Axes 上画一张带 0 基准虚线的雷达图。"""
    values = np.asarray(DATA[distance][metric], dtype=float)
    if len(values) != len(METHODS) + 1:
        raise ValueError(f"{distance} / {metric}: 数据长度必须为 8")

    baseline = values[0]
    delta = values[1:] - baseline   # 用户所指 0 基准（百分点 pp）
    if np.any(delta < DELTA_MIN) or np.any(delta > DELTA_MAX):
        raise ValueError(f"{distance} / {metric} 差值超出绘图范围: {delta}")

    n = len(METHODS)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    closed_angles = np.r_[angles, angles[0]]

    # matplotlib polar 不宜直接使用负半径（可能反向投影）。
    # 将 delta 整体平移，使真正的 delta=0 对应一条内部虚线圆。
    radii = delta - DELTA_MIN
    closed_radii = np.r_[radii, radii[0]]
    zero_radius = -DELTA_MIN

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles)
    ax.set_xticklabels(METHODS, fontsize=label_size)
    ax.tick_params(axis="x", pad=11)
    ax.set_ylim(0, DELTA_MAX - DELTA_MIN)

    ticks = np.arange(DELTA_MIN + RADIAL_TICK_STEP,
                      DELTA_MAX + 1e-9, RADIAL_TICK_STEP)
    ax.set_yticks(ticks - DELTA_MIN)
    ax.set_yticklabels(
        ["0" if abs(t) < 1e-10 else f"{t:+.0f}" for t in ticks],
        fontsize=max(7, label_size - 1),
    )
    ax.set_rlabel_position(78)
    ax.grid(color="#a7acb2", linewidth=0.65, alpha=0.7)
    ax.spines["polar"].set_color("#5f6368")
    ax.spines["polar"].set_linewidth(0.8)

    # 与示例相同：蓝色闭合轮廓 + 浅蓝填充
    ax.plot(closed_angles, closed_radii, color=COLOR, lw=LINE_WIDTH, zorder=3)
    ax.fill(closed_angles, closed_radii, color=COLOR, alpha=FILL_ALPHA, zorder=2)

    # 黑色虚线圆：真实提升 = 0 pp（单帧 Baseline）
    theta_fine = np.linspace(0, 2 * np.pi, 500)
    ax.plot(theta_fine, np.full_like(theta_fine, zero_radius),
            color="black", ls="--", lw=ZERO_LINE_WIDTH, zorder=4)

    ax.set_title(f"{distance} | {metric}", fontsize=title_size, pad=30)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })

    # 12 张独立 PNG：3个距离 × 4个指标
    for distance in DISTANCES:
        for metric in METRICS:
            fig, ax = plt.subplots(figsize=(7.2, 6.6),
                                   subplot_kw={"projection": "polar"})
            draw_radar(ax, distance, metric, title_size=13, label_size=10)
            name = f"radar_{distance.replace('.', 'p')}_{metric.replace(' ', '_')}"
            fig.savefig(OUT_DIR / f"{name}.png", dpi=DPI,
                        bbox_inches="tight", pad_inches=0.32)
            plt.close(fig)

    # 汇总：3 行对应距离，4 列对应指标
    fig, axes = plt.subplots(3, 4, figsize=(24, 18),
                             subplot_kw={"projection": "polar"},
                             constrained_layout=True)
    for row, distance in enumerate(DISTANCES):
        for col, metric in enumerate(METRICS):
            draw_radar(axes[row, col], distance, metric,
                       title_size=12, label_size=9)

    fig.suptitle("RadarOcc: Improvement over Single-frame Baseline (pp)",
                 fontsize=19, fontweight="bold")
    fig.savefig(OUT_DIR / "radar_3x4_overview.png", dpi=DPI,
                bbox_inches="tight", pad_inches=0.32)
    fig.savefig(OUT_DIR / "radar_3x4_overview.pdf",
                bbox_inches="tight", pad_inches=0.32)
    plt.close(fig)
    print(f"Finished: 12 PNG figures + overview PNG/PDF -> {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
