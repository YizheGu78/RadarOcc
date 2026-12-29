#!/usr/bin/env python3
"""Render P0 evidence from the replay tables. No training data or GPU required."""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from temporal.experiments_v2.registry import RUN_OUT

mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 7, 'axes.titlesize': 7.6,
    'axes.titleweight': 'bold', 'axes.labelsize': 7, 'axes.linewidth': .6,
    'axes.spines.right': False, 'axes.spines.top': False, 'axes.edgecolor': '#627582',
    'text.color': '#172e3b', 'axes.labelcolor': '#263e4d', 'axes.axisbelow': True,
    'xtick.color': '#364d5c', 'ytick.color': '#364d5c', 'xtick.labelsize': 6.5,
    'ytick.labelsize': 6.5, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'legend.frameon': False,
    'legend.fontsize': 6.5, 'legend.handlelength': 1.5, 'legend.handletextpad': .55,
    'legend.columnspacing': 1.4, 'lines.linewidth': 1.2, 'savefig.facecolor': 'white',
})
INK, MUTED, GRID = '#172e3b', '#607787', '#dee6ea'
SAME, OTHER = '#007d73', '#c55723'
REAL, SHUFFLE = '#365db1', '#876390'
METHODS = {'knn': 'KNN', 'learned_knn': 'Learned KNN'}


def export(fig, root, name, qa):
    fig.canvas.draw()
    if qa:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        dest = root/'qa'
        dest.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(
            fig, json_out=dest/f'{name}.alignment.json', overlay_svg=dest/f'{name}.alignment.svg',
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(root/f'{name}.svg')
    fig.savefig(root/f'{name}.pdf')
    fig.savefig(root/f'{name}.png', dpi=600)
    fig.savefig(root/f'{name}.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)


def title(ax, letter, caption):
    ax.set_title(f'{letter}    {caption}', loc='left', pad=7)


def header(fig, main, sub):
    fig.text(.035, .953, main, fontsize=11, weight='bold', va='center')
    fig.text(.035, .901, sub, fontsize=7, color=MUTED, va='center')


def physical(report, hists):
    fig, axes = plt.subplots(1, 3, figsize=(183/25.4, 79/25.4))
    fig.subplots_adjust(left=.084, right=.985, bottom=.23, top=.70, wspace=.44)
    header(fig, 'Can Doppler consistency distinguish returns from the same object?',
           'Spatial candidates before re-ranking   /   Absolute wrapped residuals use the power weights of all three peaks')
    for ax, m, letter in zip(axes, METHODS, 'ab'):
        rows = [r for r in hists if r['method'] == m]
        left = np.unique([float(r['left']) for r in rows])
        edges = np.r_[left, report['settings']['period']/2]
        for col, style, color in [('same', '-', SAME), ('other', '--', OTHER)]:
            v = np.array([sum(float(r[col]) for r in rows if float(r['left']) == x) for x in left])
            if v.sum():
                ax.stairs(100*v/v.sum(), edges, color=color, ls=style, lw=1.25)
        ax.set(xlim=(0, edges[-1]), xlabel='Absolute periodic residual (m/s)', ylabel='Peak weight per bin (%)')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color=GRID, lw=.5)
        title(ax, letter, METHODS[m])
    max_weight = max(a.get_ylim()[1] for a in axes[:2])*1.01
    for ax in axes[:2]:
        ax.set_ylim(0, max_weight)
        ax.set_xticks(np.arange(0, edges[-1], .5))
    ax = axes[2]
    title(ax, 'c', 'Within-query AUC')
    ax.axhline(.5, ls=':', color=MUTED, lw=.9)
    for m, marker, color in zip(METHODS, ['o','s'], [REAL, SHUFFLE]):
        vals = [report['summary'][f'{m}/A/t-{lag}']['auc'] for lag in (1,2,3)]
        ax.plot([1,2,3], vals, marker=marker, ms=4, color=color, markeredgewidth=.8,
                markerfacecolor='white' if m == 'knn' else color, label=METHODS[m])
    ax.set_xticks([1,2,3], ['t−1','t−2','t−3'])
    ax.set(xlim=(.7,3.3), xlabel='History frame', ylabel='Consistency score AUC')
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(y=.15)
    ax.grid(axis='y', color=GRID, lw=.5)
    keys = [Line2D([], [], color=SAME, label='Same box ID'),
            Line2D([], [], color=OTHER, ls='--', label='Other ID or background'),
            *ax.get_legend_handles_labels()[0], Line2D([], [], ls=':', color=MUTED, label='Chance (0.50)')]
    fig.legend(handles=keys, ncol=5, loc='lower center', bbox_to_anchor=(.5,.008))
    return fig


def dot_pairs(ax, rows, labels, xlabel):
    pos = np.arange(len(rows))[::-1]
    ax.axvline(0, color=INK, lw=.7)
    for y, row in zip(pos, rows):
        a,b = [100*(row[k]-row['off']) for k in ('real','shuffle')]
        ax.plot([a,b],[y+.1,y-.1], color='#bdc7d1', lw=.8)
        ax.plot(a,y+.1,'o',color=REAL, ms=4, mec='white', mew=.4)
        ax.plot(b,y-.1,'s',mfc='white',mec=SHUFFLE,ms=3.6,mew=.9)
    ax.set_yticks(pos, labels)
    ax.set_ylim(-.58,len(rows)-.42)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.margins(x=.12)
    ax.grid(axis='x', color=GRID, lw=.5)


def effects(report):
    fig, axes = plt.subplots(2, 2, figsize=(183/25.4, 147/25.4))
    fig.subplots_adjust(left=.165, right=.967, bottom=.145, top=.797, wspace=.50, hspace=.70)
    stats, coverage = report['summary'], report['coverage']
    header(fig, 'How much changes, and does it favour the same object?',
           f"Frozen P0 weights   /   {len(report['scenes'])} scenes   /   {coverage['scored_frames']:,} scored frames"
           f"   /   {coverage['eligible_queries']:,} eligible queries   /   λ = {report['settings']['strength']:g}")
    for ax, key, heading, letter in zip(axes[0], ('A','B'),
            ('A   Top-8 changes per history frame', 'B   Redistribution on fixed candidates'), 'ab'):
        title(ax, letter, heading)
        for y, m in enumerate(reversed(METHODS)):
            row = stats[m+'/'+key]
            val = row['changed'] if key == 'A' else row['tv']
            ax.barh(y, val*100, color=REAL, height=.42)
            ax.text(val*100 + (2 if key == 'A' else .2), y, f'{val:.2%}', va='center', fontsize=7)
        ax.set_yticks([1,0], METHODS.values())
        ax.set(xlim=(0,100 if key == 'A' else max(1., 130*max(stats[m+'/B']['tv'] for m in METHODS))),
               ylim=(-.6,1.6), xlabel='Sets with a replacement (%)' if key == 'A' else 'Attention mass moved per query (%)')
    ax = axes[1,0]
    title(ax, 'c', 'A   Same-ID precision')
    rows = [stats[m+'/A'+tail] for m in METHODS for tail in ('/t-1','/t-2','/t-3','')]
    labels = [label+'   '+suffix for label in ('KNN', 'Learned') for suffix in ('t−1','t−2','t−3','all')]
    dot_pairs(ax, rows, labels, 'Change from original (pp)')
    ax.axhline(3.5, color=GRID, lw=.6)
    ax = axes[1,1]
    title(ax, 'd', 'B   Attention on same-ID returns')
    rows = [stats[m+'/'+tail] for m in METHODS for tail in ('B','B_after_A')]
    labels = [label+'   '+suffix for label in ('KNN', 'Learned') for suffix in ('orig.', 'after A')]
    dot_pairs(ax, rows, labels, 'Change on the same candidate set (pp)')
    ax.axhline(1.5, color=GRID, lw=.6)
    keys = [Line2D([], [], marker='o', ls='', color=REAL, ms=4, label='Measured Doppler'),
            Line2D([], [], marker='s', ls='', mec=SHUFFLE, mfc='white', ms=4, label='Shuffled within range')]
    fig.legend(handles=keys, loc='lower center', ncol=2, bbox_to_anchor=(.50,.034))
    fig.text(.5,.017,'Positive changes in c and d favour the same box ID.   pp = percentage points.',color=MUTED,
             ha='center', fontsize=6.5)
    return fig


def examples(method, cases):
    fig, axes = plt.subplots(2, 3, figsize=(183/25.4, 141/25.4))
    fig.subplots_adjust(left=.082, right=.978, bottom=.174, top=.792, wspace=.49, hspace=.68)
    header(fig, METHODS[method]+'   /   Two queries with opposite outcomes',
           'Left and centre show A at t−1. Right shows B alone on the original 24 candidates, normalized across all three frames.')
    size = axes[0,0].get_window_extent()
    ratio = size.width/size.height
    bounds = np.vstack([np.zeros((1,2))]+[np.vstack([np.asarray(c['pool']['relative'])[:,:2],
                                                      c['footprint']]) for c in cases])
    center = (bounds.min(0) + bounds.max(0)) / 2
    extent = np.max(np.ptp(bounds, axis=0)*[1,ratio]) * .56
    scale = max(abs(np.array(case['attention']['guided'])-case['attention']['original']).max()*100 for case in cases)
    for row, (case, letters) in enumerate(zip(cases, ('abc','def'))):
        loc, rank, weight = axes[row]
        p, w = case['pool'], case['attention']
        xyz = np.asarray(p['relative'])
        color = np.where(p['same'], SAME, OTHER)
        old, new = set(p['original']), set(p['guided'])
        added, removed = sorted(new-old), sorted(old-new)
        joined = added+removed
        hits = [sum(p['same'][i] for i in ids) for ids in (old, new)]
        title(loc, letters[0], f"S{case['scene']}   frame {case['order']}   q{case['query']}")
        loc.fill(*np.asarray(case['footprint']).T, facecolor='#e4f3ef', edgecolor=SAME,
                 linestyle='--', linewidth=.65, zorder=-1)
        loc.axvline(0,color=GRID,lw=.6)
        loc.axhline(0,color=GRID,lw=.6)
        loc.scatter(*xyz[:,:2].T, s=6, c='#c6d0d5', linewidths=0)
        for group, marker in [(added, '^'), (removed, 'v')]:
            loc.scatter(*xyz[group,:2].T, s=32, c=color[group], marker=marker,
                        edgecolors='white', linewidths=.45, zorder=4)
        loc.scatter(0,0,s=45,c=INK,marker='*',edgecolors='white',linewidths=.35,zorder=5)
        loc.set(xlim=center[0]+np.array([-extent,extent]),
                ylim=center[1]+np.array([-extent,extent])/ratio,
                xlabel='Forward offset (m)', ylabel='Left offset (m)')
        loc.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        loc.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        title(rank, letters[1], f'A   Same ID   {hits[0]}/8 → {hits[1]}/8')
        for y,i in enumerate(joined):
            score = p['consistency'][i]
            rank.barh(y, score, height=.58, color=color[i])
            rank.text(score+.025, y, f'{score:.2f}', va='center', fontsize=6.2)
        rank.set_yticks(np.arange(len(joined)),
                        [f'{"In" if i in added else "Out"}  {np.linalg.norm(xyz[i]):.2f} m' for i in joined])
        rank.set(ylim=(len(joined)-.5,-.5), xlim=(0,1.25), xlabel='Doppler consistency')
        rank.set_xticks([0,.5,1.])
        rank.axhline(len(added)-.5, color=GRID, lw=.6)
        title(weight, letters[2], f"B   Same ID   {case['delta_mass']*100:+.2f} pp")
        delta = (np.array(w['guided'])-w['original'])*100
        weight.bar(np.arange(24), delta, width=.85, color=np.where(w['same'], SAME, OTHER))
        weight.axhline(0, color=INK, lw=.6)
        for x in (7.5, 15.5):
            weight.axvline(x, color=MUTED, lw=.6, ls=':')
        weight.set_xticks([3.5,11.5,19.5], ['t−3','t−2','t−1'])
        weight.set(xlim=(-.75,23.75), ylim=(-scale*1.12,scale*1.12),
                   xlabel='Original rank within frame', ylabel='Weight change (pp)')
        weight.yaxis.set_major_locator(MaxNLocator(5))
        weight.grid(axis='y', color=GRID, lw=.5)
    keys = [Line2D([],[], marker=k, ls='', ms=5, color=c, label=t) for k,c,t in
            [('*',INK,'Query'), ('o','#c6d0d5','Spatial pool'), ('^',MUTED,'Entered'), ('v',MUTED,'Left')]]
    keys += [Patch(facecolor=SAME, label='Same box ID'), Patch(facecolor=OTHER, label='Other ID or background')]
    fig.legend(handles=keys, loc='lower center', ncol=6, bbox_to_anchor=(.50,.057))
    fig.text(.5,.032,'Shading shows the historical box footprint. Matching uses 3D boxes. Points can overlap in projection.   pp = percentage points.',
             color=MUTED, ha='center', fontsize=6.5)
    return fig


def interactive_report(root, report, cases, figures):
    """Bundle the Python figures and recorded per-head weights for local inspection."""
    data = dict(report=report, cases=cases, figures={})
    for label, name in figures.items():
        svg = base64.b64encode((root/f'{name}.svg').read_bytes()).decode('ascii')
        data['figures'][label] = 'data:image/svg+xml;base64,'+svg
    template = Path(__file__).with_name('p0_doppler_report.html').read_text(encoding='utf-8')
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    (root/'index.html').write_text(template.replace('__PAYLOAD__', payload), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(RUN_OUT)/'doppler_p0'/'replay_val20')
    parser.add_argument('--qa-scripts', type=Path, help='Path containing audit_panel_alignment.py')
    args = parser.parse_args()
    if args.qa_scripts:
        sys.path.insert(0, str(args.qa_scripts))
    root = args.input
    report = json.loads((root/'report.json').read_text())
    cases = json.loads((root/'cases.json').read_text())
    with (root/'residuals.csv').open() as stream:
        hists = list(csv.DictReader(stream))
    export(physical(report, hists), root, 'residuals', args.qa_scripts)
    export(effects(report), root, 'effects', args.qa_scripts)
    figures = {'01　总体变化与打乱对照': 'effects', '02　周期残差与候选区分度': 'residuals'}
    for m in METHODS:
        keys = [m+'_'+k for k in ('gain','loss')]
        if all(k in cases for k in keys):
            export(examples(m, [cases[k] for k in keys]), root, m+'_cases', args.qa_scripts)
            figures[f'{len(figures)+1:02d}　{METHODS[m]} 的正反案例'] = m+'_cases'
        else:
            print(f'{m} has no qualifying pair of examples in this replay.')
    interactive_report(root, report, cases, figures)


if __name__ == '__main__':
    main()
