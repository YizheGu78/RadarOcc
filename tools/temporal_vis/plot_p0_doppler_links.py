#!/usr/bin/env python3
"""Plot Original / A / B spatial links from recorded P0 cases, without inference."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.temporal_vis.plot_p0_doppler import (
    INK, METHODS, MUTED, OTHER, SAME, Line2D, Patch, export, plt,
)
from temporal.experiments_v2.registry import RUN_OUT


def case_arrays(case):
    p, a = case['pool'], case['attention']
    xyz = np.asarray(p['relative'], dtype=float)
    original, guided = [np.asarray(p[k], dtype=int) for k in ('original', 'guided')]
    w0, wb = [np.asarray(a[k], dtype=float) for k in ('original', 'guided')]
    if (xyz.shape != (len(p['id']), 3) or w0.shape != (24,) or wb.shape != (24,)
            or not np.isfinite(xyz).all() or not np.isfinite([w0, wb]).all()
            or np.any(w0 < 0) or np.any(wb < 0)
            or not np.allclose([w0.sum(), wb.sum()], 1, atol=1e-5)):
        raise ValueError('Expected finite XYZ and normalized, nonnegative 24-point attention')
    for selected in (original, guided):
        if (selected.shape != (8,) or len(set(selected)) != 8
                or np.any(selected < 0) or np.any(selected >= len(xyz))):
            raise ValueError('Expected eight distinct, in-pool selected indices')
    if list(np.asarray(p['id'])[original]) != a['id'][-8:]:
        raise ValueError('Attention t-1 IDs must match the original Top-8 in order')
    same = np.asarray(p['same'], dtype=bool)
    if not np.array_equal(same[original], a['same'][-8:]):
        raise ValueError('Candidate and attention labels disagree')
    return xyz[:, :2], original, guided, w0[-8:], wb[-8:], same


def spatial_links(method, cases):
    arrays = [case_arrays(c) for c in cases]
    fig, axes = plt.subplots(len(cases), 3, squeeze=False, figsize=(183/25.4, 150/25.4))
    fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.76, wspace=.28, hspace=.65)
    fig.text(.04, .96, METHODS[method]+'   /   Doppler-guided spatial association',
             fontsize=11, weight='bold')
    fig.text(.04, .92, 'Same query, spatial pool and view in every column. Each row is one recorded case.',
             fontsize=7, color=MUTED)
    fig.text(.04, .885, 'Only t−1 links are drawn. Original and B use attention normalized across all 24 history points.',
             fontsize=7, color=MUTED)
    bounds = np.vstack([np.zeros((1,2))]+[
        np.vstack((v[0], c['footprint'])) for c,v in zip(cases,arrays)])
    center = (bounds.min(0) + bounds.max(0))/2
    ratio = axes[0,0].get_window_extent().width/axes[0,0].get_window_extent().height
    half_x = (np.ptp(bounds,axis=0)*[1,ratio]).max()*.57
    limits = [center[0]+np.array([-half_x,half_x]),
              center[1]+np.array([-half_x,half_x])/ratio]
    max_weight = max(max(v[3].max(),v[4].max()) for v in arrays)
    for row,(case,(xy,old,new,w0,wb,same)) in enumerate(zip(cases,arrays)):
        colors = np.where(same, SAME, OTHER)
        for col,(ax,name,chosen) in enumerate(zip(axes[row], ['Original','A · Re-ranking','B · Attention'],[old,new,old])):
            ax.fill(*np.asarray(case['footprint']).T, facecolor='#e4f3ef', edgecolor=SAME,
                    linestyle='--', linewidth=.6, zorder=-1)
            ax.scatter(*xy.T, s=8, c='#c6d0d5', linewidths=0, zorder=1)
            weights = w0 if col == 0 else wb
            widths = np.full(8,1.1) if col == 1 else 3.5*weights/max_weight
            for i,width in zip(chosen,widths):
                ax.plot([0,xy[i,0]], [0,xy[i,1]], color=colors[i], lw=width, alpha=.85, zorder=2)
            ax.scatter(*xy[chosen].T, s=20, c=colors[chosen], edgecolors='white', linewidths=.4, zorder=3)
            if col == 1:
                added, removed = np.setdiff1d(new,old), np.setdiff1d(old,new)
                ax.scatter(*xy[added].T, marker='^', s=45, c=colors[added],
                           edgecolors=INK, linewidths=.5, zorder=4)
                ax.scatter(*xy[removed].T, marker='x', s=32, c=colors[removed], linewidths=1., zorder=4)
                detail = f'Same ID {same[new].sum()}/8   |   {len(added)} replacements'
            else:
                mass = weights[same[old]].sum()*100
                detail = f'Same ID {same[old].sum()}/8   |   ID weight {mass:.2f}%'
            ax.scatter(0,0, marker='*', s=65, c=INK, edgecolors='white', linewidths=.4, zorder=5)
            ax.set(xlim=limits[0], ylim=limits[1], xlabel='Forward offset (m)')
            ax.set_title(f'{chr(97+row*3+col)}    {name}\n{detail}', loc='left', fontsize=7, pad=8)
            if col == 0:
                ax.set_ylabel('Left offset (m)')
            ax.locator_params(axis='both', nbins=4)
        ax = axes[row,0]
        ax.text(0,1.35,f"Scene {case['scene']}   frame {case['order']}   query {case['query']}",
                transform=ax.transAxes, fontsize=7, color=MUTED)
    handles = [
        Line2D([],[], marker='*', ls='', color=INK, label='Query'),
        Line2D([],[], color=SAME, label='Same box ID'),
        Line2D([],[], color=OTHER, label='Other ID / background'),
        Line2D([],[], marker='^', ls='', color=MUTED, label='Entered with A'),
        Line2D([],[], marker='x', ls='', color=MUTED, label='Left with A'),
        Patch(facecolor='#e4f3ef', edgecolor=SAME, ls='--', label='Historical GT box'),
    ]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.5,.04))
    fig.text(.5,.018,'Line width shows attention in Original and B. A shows selection with equal-width links. BEV projections can overlap.',
             ha='center', color=MUTED, fontsize=6.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(RUN_OUT)/'doppler_p0'/'replay_val20')
    parser.add_argument('--method', choices=METHODS, default='knn')
    parser.add_argument('--qa-scripts', type=Path)
    args = parser.parse_args()
    if args.qa_scripts:
        sys.path.insert(0,str(args.qa_scripts))
    cases = json.loads((args.input/'cases.json').read_text())
    selected = [cases[args.method+'_'+outcome] for outcome in ('gain','loss')]
    export(spatial_links(args.method,selected), args.input, args.method+'_links', args.qa_scripts)


if __name__ == '__main__':
    main()
