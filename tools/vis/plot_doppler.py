"""Render one GT-referenced Doppler figure from JSON. Requires only NumPy and Matplotlib."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INK, MUTED, SAME, OTHER, OUT = '#193344', '#536a79', '#007969', '#bb4c26', '#8594a1'
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'], 'font.size': 7, 'axes.labelsize': 7,
    'axes.titlesize': 8, 'axes.titleweight': 'bold', 'axes.linewidth': .6,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.edgecolor': MUTED,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'text.color': INK,
    'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'legend.frameon': False, 'legend.fontsize': 7, 'svg.fonttype': 'none',
    'pdf.fonttype': 42, 'savefig.facecolor': 'white',
})


def heading(fig, title, subtitle):
    fig.text(.045, .92, title, fontsize=11, weight='bold')
    fig.text(.045, .85, subtitle, color=MUTED)


def marker(symbol, color, label):
    return Line2D([], [], marker=symbol, color=color, ls='', markersize=6, label=label)


def draw_box(ax, corners, xlim, ylim):
    # Clip vertices before vector export. Do not outline artificial crop edges.
    poly = PlotPath(np.vstack([corners, corners[0]]), closed=True)
    view = Bbox.from_extents(xlim[0], ylim[0], xlim[1], ylim[1])
    vertices = poly.clip_to_bbox(view).vertices
    if len(vertices):
        ax.fill(*vertices.T, facecolor='#e4f3ef', edgecolor='none', zorder=-1)
        for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
            if not any(np.isclose([a[d], b[d]], edge).all()
                       for d, limits in enumerate([xlim, ylim]) for edge in limits):
                ax.plot(*np.array([a, b]).T, color=SAME, ls='--', lw=.8, zorder=0)


def spatial(case, kind):
    xy = np.asarray(case['xy'])
    same, outside = [np.asarray(case[k], bool) for k in ('same', 'outside')]
    old, new = np.arange(8), np.asarray(case['guided'], int)
    if (xy.shape != (len(same), 2) or not np.isfinite(xy).all() or len(same) < 8
            or new.shape != (8,) or len(set(new)) != 8 or min(new) < 0 or max(new) >= len(same)
            or np.any(same & outside)):
        raise ValueError('Invalid candidate coordinates, GT or Top-8 selection')
    colors = np.where(same, SAME, np.where(outside, OUT, OTHER))
    selection = kind == 'selection'
    if selection:
        removed, added = np.setdiff1d(old, new), np.setdiff1d(new, old)
        title = 'A   /   Which neighbors enter the top eight?'
        panels = ['Spatial KNN', 'Doppler re-ranking', 'Replacements']
        stats = [f'{same[idx].sum()} / 8 same track' for idx in (old, new)]
        stats.append(f'{len(added)} in, {len(removed)} out')
        groups = [old, new, np.r_[added, removed]]
        extras = [marker('^', INK, 'Entered'), marker('x', INK, 'Removed')]
        note = 'Numbers identify candidates by spatial rank. The strips separate overlapping projections. Faint dots show the pool.'
    else:
        w = np.asarray([case['before'], case['after']])
        if (w.shape != (2, 24) or not np.isfinite(w).all() or (w < 0).any()
                or not np.allclose(w.sum(1), 1, atol=1e-5)
                or not np.array_equal(case['same24'][-8:], same[:8])):
            raise ValueError('Expected normalized joint attention and matching t-1 labels')
        w = w[:, -8:]
        delta = 100*(w[1]-w[0])
        mass = 100*w[:, same[:8]].sum(1)
        title = 'B   /   How does Doppler shift attention?'
        panels = ['Bias off', 'Bias on', 'Weight change']
        stats = [f'{x:.2f}% on the same track' for x in mass]
        stats.append(f'{mass[1]-mass[0]:+.2f} pp on the same track')
        groups = [old]*3
        extras = [marker('^', INK, 'Increased'), marker('v', INK, 'Decreased')]
        note = 'Bars follow distance rank. Weight (a, b, %) and change (c, pp) use all 24 neighbors for normalization.'
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 110/25.4))
    fig.subplots_adjust(left=.085, right=.985, bottom=.37, top=.71, wspace=.28)
    heading(fig, title, f"Scene {case['scene']}   /   Frame {case['order']}   /   Query {case['query']}   /   GT track {case['track']}   /   History t−1")
    # Use one metric scale. Crop the GT footprint to the neighborhood, without moving any returns.
    bounds = np.vstack([np.zeros((1, 2)), xy if selection else xy[:8]])
    center = (bounds.min(0) + bounds.max(0))/2
    ratio = axes[0].get_window_extent().width/axes[0].get_window_extent().height
    half = max(.16, max(np.ptp(bounds, axis=0)*[1, ratio])*.64)
    xlim, ylim = center[0]+np.array([-half,half]), center[1]+np.array([-half,half])/ratio
    for j, (ax, idx) in enumerate(zip(axes, groups)):
        draw_box(ax, case['footprint'], xlim, ylim)
        if selection:
            ax.scatter(*xy.T, s=8, c='#c1cbd2', linewidths=0)
        for k in idx:
            ax.plot([0, xy[k,0]], [0, xy[k,1]], color=colors[k], lw=.8, alpha=.68)
        if j < 2:
            area = 29 if selection else 155*w[j]/w.max()
            ax.scatter(*xy[idx].T, s=area, c=colors[idx], edgecolors='white', lw=.45, zorder=3)
        elif selection:
            ax.scatter(*xy[added].T, s=52, marker='^', c=colors[added], edgecolors=INK, lw=.5, zorder=3)
            ax.scatter(*xy[removed].T, s=36, marker='x', c=colors[removed], lw=1.2, zorder=3)
        else:
            for symbol, mask in [('^', delta > 0), ('v', delta < 0)]:
                area = 145*np.abs(delta[mask])/max(np.abs(delta).max(), 1e-10)
                ax.scatter(*xy[old[mask]].T, s=area, marker=symbol, c=colors[old[mask]],
                           edgecolors=INK, lw=.35, zorder=3)
        ax.scatter(0, 0, c=INK, marker='*', s=76, edgecolors='white', lw=.45, zorder=4)
        ax.set(xlim=xlim, ylim=ylim, xlabel='Forward offset (m)')
        ax.locator_params(axis='both', nbins=4)
        # The strip preserves all eight identities even where different heights project together.
        xs = np.linspace(.075, .925, 8)
        if selection:
            for slot, k in enumerate(idx):
                symbol = 'o' if j < 2 else ('^' if k in added else 'x')
                x = xs[slot % 8]
                y = -.36 - .14*(slot//8)
                ax.plot(x, y, marker=symbol, color=colors[k], ms=5, transform=ax.transAxes,
                        clip_on=False, ls='')
                ax.text(x, y-.04, str(k+1), ha='center', va='top', fontsize=6.5,
                        transform=ax.transAxes)
        else:
            values = 100*w[j] if j < 2 else delta
            scale = 100*w.max() if j < 2 else max(np.abs(delta).max(), 1e-10)
            base = -.475 if j < 2 else -.415
            ax.plot([.025,.975], [base,base], color=MUTED, lw=.5, clip_on=False, transform=ax.transAxes)
            for x, v, color in zip(xs, values, colors[:8]):
                ax.plot([x,x], [base,base+v/scale*(.15 if j<2 else .085)], color=color, lw=5,
                        solid_capstyle='butt', clip_on=False, transform=ax.transAxes)
                ax.text(x, -.55, f'{v:.1f}'.replace('-0.0', '0.0'), fontsize=6, ha='center', va='top', transform=ax.transAxes)
        ax.set_title(f'{chr(97+j)}    {panels[j]}', loc='left', pad=16)
        ax.text(0, 1.035, stats[j], transform=ax.transAxes, color=MUTED)
    axes[0].set_ylabel('Left offset (m)')
    handles = [marker('*', INK, 'Query'), marker('o', SAME, 'Same track'),
               marker('o', OTHER, 'Other track'), marker('o', OUT, 'Outside boxes'),
               Patch(fc='#e4f3ef', ec=SAME, ls='--', label='GT box')] + extras
    fig.legend(handles=handles, ncol=7, loc='lower center', bbox_to_anchor=(.5, .057),
               handlelength=1, columnspacing=1.15, handletextpad=.45)
    fig.text(.5, .03, note, ha='center', color=MUTED)
    return fig


def distribution(cache):
    hist = np.array([cache['linear'], cache['periodic']])
    totals = hist.sum(-1)
    if (hist.shape[:2] != (2, 2) or np.any(hist < 0) or np.any(totals <= 0)
            or not np.array_equal(totals[0], totals[1])):
        raise ValueError('Both scores must use the same nonempty GT groups')
    fig, axes = plt.subplots(1, 2, figsize=(183/25.4, 86/25.4), sharey=True)
    fig.subplots_adjust(left=.10, right=.97, top=.71, bottom=.24, wspace=.15)
    heading(fig, 'Doppler consistency by GT track',
            f"{cache['windows']:,} windows   /   t−1 to t−3   /   {totals[0,0]:,} same-track and {totals[0,1]:,} nonmatching candidate pairs")
    edges = np.linspace(0, 1, hist.shape[-1]+1)
    for ax, counts, title in zip(axes, hist, ['a    Linear residual', 'b    Periodic residual']):
        for values, color, ls, label in zip(counts, [SAME, OTHER], ['-', '--'],
                                             ['Same track', 'Other track or outside boxes']):
            freq = 100*values/values.sum()
            ax.stairs(np.where(freq > 0, freq, np.nan), edges, baseline=None,
                      color=color, ls=ls, label=label, lw=1.45)
        ax.set(xlim=(0, 1), xlabel='Doppler consistency score')
        ax.set_yscale('log')
        ax.set_yticks([.1, 1, 10, 100], ['0.1', '1', '10', '100'])
        ax.set_title(title, loc='left', pad=8)
        ax.grid(axis='y', color='#dce6e9', lw=.5)
    axes[0].set_ylabel('Pairs per bin within group (%)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2, bbox_to_anchor=(.5,.015))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('figure', choices=['selection', 'attention', 'distribution'])
    parser.add_argument('--case', choices=['gain', 'loss'], default='gain')
    parser.add_argument('--input', type=Path, default=ROOT/'outputs/vis/doppler/cache.json')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--qa-scripts', type=Path)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error('Missing cache. Run python tools/vis/prepare_doppler.py first.')
    cache = json.loads(args.input.read_text())
    out = args.output_dir or args.input.parent
    out.mkdir(parents=True, exist_ok=True)
    name = args.figure
    if name == 'distribution':
        fig = distribution(cache)
    else:
        if args.case not in cache['cases']:
            parser.error(f'No qualifying {args.case} case in this cache')
        fig = spatial(cache['cases'][args.case], name)
        name += '_'+args.case
    fig.canvas.draw()
    if args.qa_scripts:
        sys.path.insert(0, str(args.qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        (out/'qa').mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(fig, json_out=out/'qa'/f'{name}.alignment.json', strict=True)
    fig.savefig(out/f'{name}.png', dpi=600)
    fig.savefig(out/f'{name}.pdf')
    fig.savefig(out/f'{name}.svg')
    fig.savefig(out/f'{name}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    print(out/f'{name}.png')


if __name__ == '__main__':
    main()
