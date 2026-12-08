"""Colours, readers and small drawing functions shared by the figures."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'paper' / 'figures'
CASE, CTRL, L3C, INK, INK2, GRID = '#eda100', '#1baf7a', '#2a78d6', '#0b0b0b', '#52514e', '#e4e3df'
STD = '#e34948'  # standard practice (pooled model, subject-level CV): red; framework: blue (validated 2026-11-23)
DESIGN = {'pure': '#a32b2b', 'oneway': '#e34948', 'twoway': '#ef8a89'}  # red ramp, ordinal by shortcut (validated)
BLUE_RAMP = {'oneway': '#77a9e8', 'twoway': '#174a8c'}

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7, 'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 600,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold',
})


def rows(path):
    return list(csv.DictReader(open(ROOT / 'outputs' / path)))


def L_panel(ax, fs=None):
    """Scatter of L against the reverse-set AUC of C0 on a given axis (used alone and in fig_bridging)."""
    pts = []
    for r in rows('T14A/leakage_cells.csv'):
        design = 'pure' if r['method'] == 'B0' else r['direction']
        pts.append(('ABIDE-I, CC200' if r['feature'] == 'CC200' else 'ABIDE-I, Harvard-Oxford', design,
                    r['allocation'] == 'concentrated', float(r['mean_L']), float(r['native_reverse_AUC'])))
    for r in rows('T14B/stage2/L_outcomes.csv'):
        design = 'pure' if r['method'] == 'B0' else r['direction']
        pts.append(('ABIDE-II, Gordon', design, False, float(r['L']), float(r['native_reverse_AUC'])))
    shape = {'ABIDE-I, CC200': 'o', 'ABIDE-I, Harvard-Oxford': 's', 'ABIDE-II, Gordon': '^'}
    rho = {'ABIDE-I, CC200': -0.997, 'ABIDE-I, Harvard-Oxford': -0.991, 'ABIDE-II, Gordon': -0.970}
    ax.axhline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.text(0.62, 0.512, 'chance level', ha='left', fontsize=6.5, color=INK2)
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    for name, design, conc, L, auc in sorted(pts, key=lambda q: q[2]):
        if conc:  # pre-specified confirmatory cells: hollow, drawn on top
            ax.scatter(L, auc, s=46, marker=shape[name], zorder=4, linewidths=1.3, facecolor='none',
                       edgecolor=DESIGN[design])
        else:
            ax.scatter(L, auc, s=28, marker=shape[name], zorder=3, linewidths=0.7, facecolor=DESIGN[design],
                       edgecolor='white')
    ax.set_xlabel('Design coefficient $L$ (computed before training)')
    ax.set_ylabel('$\\mathrm{AUC}_R$ of the pooled model')
    ax.set_xlim(-0.06, 2.08)
    ax.set_ylim(0, 0.75)
    h1 = [Line2D([], [], ls='', marker=shape[n], color=INK2, mec='white', ms=5.5,
                 label=f'{n} ($\\rho={rho[n]:.3f}$)') for n in shape]
    h2 = [Line2D([], [], ls='', marker='o', color=DESIGN[d], mec='white', ms=5.5, label=l)
          for d, l in (('pure', 'class-pure'), ('oneway', 'one-way bridging'), ('twoway', 'two-way bridging'))]
    h2.append(Line2D([], [], ls='', marker='o', mfc='none', mec=DESIGN['twoway'], mew=1.3, ms=6.5,
                     label='concentrated (confirmatory)'))
    l1 = ax.legend(handles=h1, loc='upper right', frameon=False, handletextpad=0.3, borderaxespad=0.2)
    ax.add_artist(l1)
    ax.legend(handles=h2, loc='lower right', bbox_to_anchor=(1.0, 0.25), frameon=False,
              handletextpad=0.3, borderaxespad=0.2)


# ---------------------------------------------------------------- result figures added 2026-11-23
# Colour jobs, fixed across all figures: orange/aqua = case/control; blue = components of the
# framework (LSPO, bridging, L3, within-site criterion); dark ink = standard practice (P, C0,
# subject-level CV); light grey = reference (M, mixed sites). Dots = single repeats, large
# markers = means over repeats.
import numpy as np
from collections import defaultdict

REF = '#a3a29d'
TINT = '#fcebea'  # below-chance region of reverse-set axes (light tint of the standard-practice red)
RNG = np.random.default_rng(0)


def f(x):
    return float(x)


def title(ax, s):
    ax.set_title(s, loc='left', fontweight='bold', pad=4)


def chance(ax, axis='y', label=True, pos=None):
    line = ax.axhline if axis == 'y' else ax.axvline
    line(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)


def strip(ax, x, ys, color, w=0.09, s=5, alpha=0.35, horizontal=False):
    j = x + RNG.uniform(-w, w, len(ys))
    if horizontal:
        ax.scatter(ys, j, s=s, color=color, alpha=alpha, lw=0, zorder=2)
    else:
        ax.scatter(j, ys, s=s, color=color, alpha=alpha, lw=0, zorder=2)


def mean_marker(ax, x, y, color, ms=6, marker='o', hollow=False, z=5):
    ax.plot(x, y, marker=marker, ms=ms, color=color, mec='white' if not hollow else color,
            mfc='white' if hollow else color, mew=0.9 if not hollow else 1.2, ls='', zorder=z)


def t12a():
    """repeat-level metrics of T12-A: d[(arm, k, n)] = (within-site AUCs, reverse-set AUCs)."""
    d = defaultdict(lambda: ([], []))
    for r in rows('T12A/repeat_metrics.csv'):
        if r['no_zero_roi'] != 'False' or r['arm'] not in ('P', 'M'):
            continue
        key = (r['arm'], int(r['k']), int(r['n']))
        if r['reverse'] == 'False':
            d[key][0].append(f(r['within_site_AUC']))
        else:
            d[key][1].append(f(r['pooled_AUC']))
    return d


def ranks_by_job(path, filt, score):
    """Percentile rank of each evaluated subject within its model (test sites + reverse set)."""
    jobs = defaultdict(list)
    for r in rows(path):
        if filt(r):
            jobs[r['job_id']].append((f(r[score]), r['reverse'] == 'True', int(r['label'])))
    out = defaultdict(list)
    for v in jobs.values():
        s = np.array([q[0] for q in v])
        pr = (np.argsort(np.argsort(s)) + 0.5) / len(s)
        for (_, rev, lab), p in zip(v, pr):
            out[(rev, lab)].append(p)
    return out


def paired(path, contrast, metric, **cond):
    out = defaultdict(list)
    for r in rows(path):
        if r['contrast'] == contrast and r['metric'] == metric and all(r[a] == str(b) for a, b in cond.items()):
            out[int(r['k'])].append(f(r['difference']))
    return out
