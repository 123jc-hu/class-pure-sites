"""Figures of the manuscript and the Supplementary Information, drawn from outputs/; writes PDFs to paper/figures/.

Short names in the result files: P class-pure, M mixed, C0 pooled training after cross-class bridging, S0 pooled training
after same-class additions, L3 within-site pairwise logistic loss (WSPL), L1 logistic regression with one intercept per site.
"""
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figure_helpers as pf
from figure_helpers import (BLUE_RAMP, CASE, CTRL, DESIGN, GRID, INK, INK2, L3C as BLUE, REF, ROOT, STD, TINT, L_panel, chance,
                           f, mean_marker, paired, ranks_by_job, rows, strip, t12a, title)

OUT = ROOT / 'paper' / 'figures'
COHORTS = ['ABIDE-I', 'ABIDE-II', 'ADHD-200', 'SRPBS MDD', 'SRPBS SZ']
BASE = {'ABIDE-II': 'T14B/stage2', 'ADHD-200': 'T17A/stage2', 'SRPBS MDD': 'T50/MDD', 'SRPBS SZ': 'T50/SZ'}
PATCH = dict(fc='white', ec='none', pad=0.5)  # behind labels that lie on a reference line
TICKS = ['ABIDE-I\n(ASD)', 'ABIDE-II\n(ASD)', 'ADHD-200\n(ADHD)', 'SRPBS\n(MDD)', 'SRPBS\n(SZ)']


def save(fig, name, **kw):
    for ln in (q for ax in fig.axes for q in ax.lines if q.get_linestyle() == 'None'):
        ln.set_clip_on(False)  # mean markers near 0 stay whole
    fig.savefig(OUT / f'{name}.pdf', metadata={'Creator': None, 'Producer': None}, **kw)
    plt.close(fig)


def cohort_metrics(cohort):
    """Per-repeat AUCs: d[(method, k, b, direction, 'W' or 'R')] = Series indexed by repeat."""
    if cohort == 'ABIDE-I':
        p = pd.read_csv(ROOT / 'outputs/T12A/repeat_metrics.csv')
        p = p[~p.no_zero_roi & p.n.eq(40) & p.arm.isin(['P', 'M'])].assign(b=0, direction='none').rename(columns={'arm': 'method'})
        q = pd.read_csv(ROOT / 'outputs/T13B/repeat_metrics.csv')
        r = pd.concat([p, q[q.feature.eq('CC200') & q.method.isin(['C0', 'L3'])]])
    else:
        r = pd.read_csv(ROOT / 'outputs' / BASE[cohort] / 'repeat_metrics.csv')
        r = r[r.method.isin(['P', 'M', 'C0', 'L3'])]
    r = r.assign(reverse=r.reverse.astype(str).eq('True'))
    out = {}
    for (m, k, b, d, rev), g in r.groupby(['method', 'k', 'b', 'direction', 'reverse']):
        s = g.set_index('repeat')[('pooled_AUC' if rev else 'within_site_AUC')]
        assert s.index.is_unique, (cohort, m, k, b, d, rev)
        out[(m, int(k), int(b), d, 'R' if rev else 'W')] = s
    return out


def bridged_cells(cohort):
    """Bridged configurations (k, b, direction) of a cohort, in display order."""
    ks, bs = ((2, 4), (10, 5, 2)) if cohort == 'ABIDE-I' else ((2, 4), (5, 2)) if cohort == 'ABIDE-II' else ((1,), (5, 2))
    return {k: [(k, b, d) for d in ('twoway', 'oneway') for b in bs] for k in ks}


def forest_axes(groups):
    """Row positions for a forest plot: groups = [(header, [row labels])]."""
    ys, heads, spans, y = [], [], [], 0.0
    for _, labs in groups:
        heads.append(y)
        y += 1.0
        a = y
        for _ in labs:
            ys.append(y)
            y += 1
        spans.append((heads[-1] - 0.55, y - 0.45))
        y += 0.3
    return np.array(ys), heads, spans


def forest_style(ax, groups, ys, heads, spans, labels):
    for g, (lo, hi) in enumerate(spans):
        if g % 2 == 0:
            ax.axhspan(lo, hi, color='#f3f2ef', zorder=0, lw=0)
    ax.set_ylim(ys[-1] + 0.8, -0.8)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    ax.set_yticks(ys, [x for _, labs in groups for x in labs] if labels else [''] * len(ys), fontsize=6)
    if labels:
        for (h, _), y in zip(groups, heads):
            ax.text(-0.02, y, h, transform=ax.get_yaxis_transform(), fontsize=6.6, fontweight='bold', ha='right', va='center')


def cell_label(b, d):
    return f"{'two' if d == 'twoway' else 'one'}-way, $b={b}$"


def densities(ax, data, labels=True):
    """Score ranks of four groups of participants, as densities with median ticks."""
    from scipy.stats import gaussian_kde
    groups = [((False, 1), 'cases at new sites', CASE, False), ((False, 0), 'controls at new sites', CTRL, False),
              ((True, 0), 'controls at case-role sites (reverse set)', CTRL, True),
              ((True, 1), 'cases at control-role sites (reverse set)', CASE, True)]
    grid = np.linspace(0, 1, 200)
    ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for gi, (g, lab, col, rev) in enumerate(groups):
        y0, v = 3 - gi, np.array(data[g])
        dens = gaussian_kde(np.concatenate([-v, v, 2 - v]), bw_method=0.06)(grid)  # reflected at 0 and 1
        dens = dens / dens.max() * 0.6
        if rev:
            ax.fill_between(grid, y0, y0 + dens, color=col, alpha=0.12, lw=0, zorder=2)
            ax.plot(grid, y0 + dens, color=col, lw=1.0, ls=(0, (2.5, 1.5)), zorder=3)
        else:
            ax.fill_between(grid, y0, y0 + dens, color=col, alpha=0.75, lw=0, zorder=2)
        med = np.median(v)
        ax.plot([med, med], [y0, y0 + 0.62], color=INK, lw=1.0, zorder=4)
        ax.text(0.0, y0 + 0.66, lab, fontsize=6, color=INK, va='bottom', bbox=PATCH)
        ax.text(1.0, y0 + 0.66, f'median {med:.2f}', fontsize=6, color=INK2, va='bottom', ha='right')
    ax.set_yticks([])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.08, 4.0)
    ax.set_xticks([0, 0.5, 1], ['0', '0.5', '1'])
    ax.spines['left'].set_visible(False)


def fig2_problem():
    """Class-pure training: reversal in every comparison, score ranks, number of sites and of participants."""
    fig = plt.figure(figsize=(7.2, 5.0))
    top = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], left=0.065, right=0.985, top=0.95, bottom=0.575, wspace=0.14)
    bot = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.1, 1.15], left=0.065, right=0.985, top=0.43, bottom=0.085, wspace=0.3)
    ax = fig.add_subplot(top[0])
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    chance(ax)
    for i, c in enumerate(COHORTS):
        d = cohort_metrics(c)
        for (m, met), col, dx, hol in ((('M', 'W'), REF, -0.25, False), (('P', 'W'), STD, 0, False), (('P', 'R'), STD, 0.25, True)):
            v = d[(m, 1, 0, 'none', met)]
            strip(ax, i + dx, v, col, w=0.07, s=4)
            mean_marker(ax, i + dx, v.mean(), col, ms=6, hollow=hol)
            if hol:
                ax.text(i + dx, 0.27, f'{v.mean():.2f}', fontsize=6.3, color=INK, ha='center')
    ax.set_xticks(range(5), TICKS)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel('AUC')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=REF, mec='white', ms=6, label='mixed training, $\\mathrm{AUC}_W$'),
                       Line2D([], [], ls='', marker='o', color=STD, mec='white', ms=6, label='class-pure training, $\\mathrm{AUC}_W$'),
                       Line2D([], [], ls='', marker='o', mfc='white', mec=STD, mew=1.2, ms=6, label='class-pure training, $\\mathrm{AUC}_R$')],
              loc='upper center', ncol=3, frameon=False, fontsize=6.3, handletextpad=0.1, columnspacing=0.9, borderaxespad=0.1)
    title(ax, 'a  One training site per class')
    ax = fig.add_subplot(top[1])
    densities(ax, ranks_by_job('T12A/predictions.csv', lambda r: r['arm'] == 'P' and r['k'] == '2' and r['n'] == '40'
                               and r['no_zero_roi'] == 'False', 'probability'))
    ax.set_xlabel('Score rank (0 = most control-like, 1 = most case-like)')
    title(ax, 'b  Scores after class-pure training')

    d, ks = t12a(), [1, 2, 4, 6]
    ax = fig.add_subplot(bot[0])
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    means = [np.mean(d[('P', k, 40)][1]) for k in ks]
    for i, k in enumerate(ks):
        strip(ax, i, d[('P', k, 40)][1], STD, w=0.12)
        ax.annotate(f'{means[i]:.2f}', (i, means[i]), xytext=(7, -1), textcoords='offset points', va='center', fontsize=6.3)
        mean_marker(ax, i, means[i], STD, hollow=True)
    ax.plot(range(4), means, color=STD, lw=1.3, ls=(0, (4, 2)), zorder=4)
    chance(ax)
    ax.set_xticks(range(4), ks)
    ax.set_xlim(-0.4, 3.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Sites per class $k$ ($n=40$)')
    ax.set_ylabel('$\\mathrm{AUC}_R$')
    title(ax, 'c  More sites, $\\mathrm{AUC}_R$')
    ax = fig.add_subplot(bot[1])
    for arm, col, dx in (('M', REF, 0.13), ('P', STD, -0.13)):
        mm = [np.mean(d[(arm, k, 40)][0]) for k in ks]
        for i, k in enumerate(ks):
            strip(ax, i + dx, d[(arm, k, 40)][0], col, w=0.07)
            mean_marker(ax, i + dx, mm[i], col)
        ax.plot(np.arange(4) + dx, mm, color=col, lw=1.3, zorder=4)
    for i, k in enumerate(ks):
        ax.text(i, 0.79, f"{np.mean(d[('M', k, 40)][0]) - np.mean(d[('P', k, 40)][0]):+.3f}", ha='center', fontsize=6.3, color=INK2)
    ax.text(1.5, 0.835, 'mixed $-$ class-pure', fontsize=6.3, color=INK2, ha='center')
    chance(ax)
    ax.set_xticks(range(4), ks)
    ax.set_ylim(0.24, 0.87)
    ax.set_xlabel('Sites per class $k$ ($n=40$)')
    ax.set_ylabel('$\\mathrm{AUC}_W$')
    title(ax, 'd  More sites, $\\mathrm{AUC}_W$')
    ax = fig.add_subplot(bot[2])
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    ns = [20, 40, 80]
    for arm, idx, col, lab, dy in (('M', 0, REF, 'mixed, $\\mathrm{AUC}_W$', 0.04), ('P', 0, STD, 'class-pure, $\\mathrm{AUC}_W$', 0),
                                   ('P', 1, STD, 'class-pure, $\\mathrm{AUC}_R$', 0.03)):
        mm = [np.mean(d[(arm, 2, n)][idx]) for n in ns]
        for i, n in enumerate(ns):
            if idx:
                strip(ax, i, d[(arm, 2, n)][idx], col, w=0.1)
            mean_marker(ax, i, mm[i], col, hollow=idx == 1)
        ax.plot(range(3), mm, color=col, lw=1.3, zorder=4, ls=(0, (4, 2)) if idx else '-')
        ax.text(2.2, mm[-1] + dy, lab, fontsize=6, color=INK2, va='center')
    chance(ax)
    ax.set_xticks(range(3), ns)
    ax.set_xlim(-0.3, 4.1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Participants per class $n$ ($k=2$)')
    ax.set_ylabel('AUC')
    title(ax, 'e  More participants per site')
    save(fig, 'fig2_problem')


def estimates(cohort):
    d = pd.read_csv(ROOT / 'outputs' / ('T12B' if cohort == 'ABIDE-I' else BASE[cohort]) / 'performance_estimates.csv')
    return {(m, int(k)): g for (m, k), g in d.groupby(['method', 'k'])}


def natural():
    """Natural collections: label, AUC of the collection (subject CV, LOSO), AUC of the mixed reference, DiD, note."""
    out = []
    a = {r['comparison']: r for r in rows('T15B/addendum1/auc_summary.csv') if r['cohort'] == 'all'}
    t, m = a['KUL_3_ASD_vs_mixed_TD'], a['mixed_ASD_vs_mixed_TD']
    out.append(('KUL_3 (ABIDE-II)\n21 cases', f(t['subject_CV_AUC_mean']), f(t['LOSO_AUC']), f(m['subject_CV_AUC_mean']),
                f(m['LOSO_AUC']), f(a['DiD']['drop_or_DiD_mean'])))
    u = {(r['analysis'], r['evaluation'], r['contrast']): f(r['mean_AUC']) for r in rows('T17A/stage2/natural_auc_table.csv')}
    dd = {r['analysis']: f(r['mean']) for r in rows('T17A/stage2/DiD_table.csv') if r['quantity'] == 'DiD'}

    def adhd(an, lab):
        return (lab, u[(an, 'subject', 'target_TD')], u[(an, 'LOSO', 'target_TD')], u[(an, 'subject', 'mixed_TD')],
                u[(an, 'LOSO', 'mixed_TD')], dd[an])
    out.append(adhd('main', 'WashU (ADHD-200)\n47 controls'))
    for task, lab in (('MDD', 'SWA (SRPBS, MDD)\n95 controls'), ('SZ', 'COI (SRPBS, SZ)\n87 controls')):
        v = {(r['evaluation'], r['contrast']): f(r['mean_AUC']) for r in rows(f'T50/{task}/summary_natural_auc.csv') if r['analysis'] == 'main'}
        z = [f(r['mean']) for r in rows(f'T50/{task}/summary_DiD.csv') if r['analysis'] == 'main' and r['quantity'] == 'DiD'][0]
        out.append((lab, v[('subject', 'target_HC')], v[('LOSO', 'target_HC')], v[('subject', 'mixed_HC')], v[('LOSO', 'mixed_HC')], z))
    out.append(adhd('pittsburgh', 'Pittsburgh (ADHD-200)\n92 controls, 4 cases'))
    return out


def fig3_evaluation():
    """Subject-level CV against held-out sites in five comparisons; LSPO; natural class-pure collections."""
    fig = plt.figure(figsize=(7.2, 5.0))
    top = fig.add_gridspec(1, 2, width_ratios=[1.12, 1], left=0.065, right=0.985, top=0.95, bottom=0.59, wspace=0.2)
    ax = fig.add_subplot(top[0])
    chance(ax)
    for i, c in enumerate(COHORTS):
        g = estimates(c)[('E_subj', 2 if c.startswith('ABIDE') else 1)]
        a, b = g.estimate.mean(), g.within_site_AUC.mean()
        strip(ax, i - 0.17, g.estimate, STD, w=0.07, s=5)
        strip(ax, i + 0.17, g.within_site_AUC, BLUE, w=0.07, s=5)
        ax.plot([i - 0.17, i + 0.17], [a, b], color=INK2, lw=0.8, zorder=4)
        mean_marker(ax, i - 0.17, a, STD, ms=6.5)
        mean_marker(ax, i + 0.17, b, BLUE, ms=6.5)
        ax.text(i, 1.085, f'{a - b:+.2f}'.replace('-', '−'), ha='center', va='center', fontsize=6.8, fontweight='bold')
    ax.set_xticks(range(5), [t + ('\n$k=2$' if i < 2 else '\n$k=1$') for i, t in enumerate(TICKS)])
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(0.2, 1.13)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('AUC of the class-pure model')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=STD, mec='white', ms=6.5, label='subject-level cross-validation'),
                       Line2D([], [], ls='', marker='o', color=BLUE, mec='white', ms=6.5, label='$\\mathrm{AUC}_W$ at held-out sites')],
              loc='lower left', ncol=2, frameon=False, fontsize=6.3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    title(ax, 'a  Subject-level cross-validation')
    ax = fig.add_subplot(top[1])
    ax.axhline(0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    cells = [('ABIDE-I', 2), ('ABIDE-I', 4), ('ABIDE-I', 6), ('ABIDE-II', 2), ('ABIDE-II', 4)]
    xs = [0, 1, 2, 3.4, 4.4]
    for x, (c, k) in zip(xs, cells):
        for m, col, dx in (('E_subj', STD, -0.18), ('E_LSPO', BLUE, 0.18)):
            g = estimates(c)[(m, k)]
            e = g.estimate - g.within_site_AUC
            strip(ax, x + dx, e, col, w=0.08, s=5)
            mean_marker(ax, x + dx, e.mean(), col, ms=6.5)
            ax.text(x, 0.745 if m == 'E_subj' else 0.665, f'{e.mean():+.2f}'.replace('-0.00', '0.00').replace('+0.00', '0.00').replace('-', '−'), ha='center', va='center', fontsize=6.3, color=col)
    ax.set_xticks(xs, [f'$k={k}$' for _, k in cells])
    for x, c in ((1, 'ABIDE-I'), (3.9, 'ABIDE-II')):
        ax.text(x, -0.195, c, transform=ax.get_xaxis_transform(), ha='center', fontsize=7, color=INK2)
    ax.set_xlim(-0.55, 4.95)
    ax.set_ylim(-0.55, 0.79)
    ax.set_ylabel('Estimate $-$ $\\mathrm{AUC}_W$')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=STD, mec='white', ms=6.5, label='subject-level cross-validation'),
                       Line2D([], [], ls='', marker='o', color=BLUE, mec='white', ms=6.5, label='leave-site-pair-out')],
              loc='lower left', ncol=2, frameon=False, fontsize=6.3, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    title(ax, 'b  Error of estimates from class-pure data')
    ax = fig.add_axes([0.2, 0.085, 0.785, 0.335])
    nat = natural()
    ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    for i, (lab, ts, tl, ms_, ml, dd) in enumerate(nat):
        y = len(nat) - 1 - i
        for s0, s1, col, dy in ((ts, tl, STD, 0.16), (ms_, ml, REF, -0.16)):
            ax.annotate('', xy=(s1, y + dy), xytext=(s0, y + dy), arrowprops=dict(arrowstyle='-|>', lw=1.3, color=col, shrinkA=3, shrinkB=3), zorder=3)
            mean_marker(ax, s0, y + dy, col, ms=6, hollow=True)
            mean_marker(ax, s1, y + dy, col, ms=6)
        ax.text(1.05, y, f'${dd:+.2f}$', fontsize=7, color=INK, va='center', ha='center')
    ax.text(1.05, len(nat) - 0.35, 'additional\ndrop', fontsize=6.3, color=INK2, ha='center', va='bottom', linespacing=1.0)
    ax.set_yticks(range(len(nat))[::-1], [q[0] for q in nat], fontsize=6.3)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0.15, 1.1)
    ax.set_xticks(np.arange(0.2, 1.01, 0.1))
    ax.set_ylim(-0.5, len(nat) - 0.5)
    ax.set_xlabel('AUC under subject-level cross-validation (open) and with the site held out (filled)')
    ax.legend(handles=[Line2D([], [], color=STD, lw=1.3, label='collection of one diagnosis'),
                       Line2D([], [], color=REF, lw=1.3, label='participants of the same diagnosis at mixed sites')],
              loc='lower center', frameon=False, fontsize=6.3, ncol=2, bbox_to_anchor=(0.48, 0.99), borderaxespad=0.1)
    ax.set_title('c  Collections that contribute one diagnosis', loc='left', fontweight='bold', pad=15, x=-0.2)
    save(fig, 'fig3_evaluation')


def published():
    d = defaultdict(list)  # (model, design, k, metric, condition) -> per-repeat AUCs
    for r in rows('T19/rev2/repeat_metrics.csv'):
        if r['model'] == 'LR':
            rev = r['reverse'] == 'True'
            d[('LR', r['design'], int(r['k']), rev)].append(f(r['pooled_AUC'] if rev else r['within_site_AUC']))
        elif r['design'] == 'M' and r['model'] in ('Kunda', 'Parisot-HO'):
            d[(r['model'], 'M', int(r['k']), False)].append(f(r['within_site_AUC']))
    for r in rows('T19/rev3/repeat_metrics.csv'):
        d[(r['model'], r['design'], int(r['k']), r['reverse'] == 'True')].append(f(r['AUC']))
    return d


def fig4_methods():
    """Published multi-site methods and corrections on class-pure data alone."""
    d = published()
    methods = [('LR', 'logistic\nregression'), ('Parisot-HO', 'population\ngraph network'), ('Kunda', 'MIDA\npipeline')]
    es = defaultdict(list)
    for r in rows('T19/rev2/E_subj.csv'):
        es[r['model']].append(f(r['E_subj']))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.7))
    ax = axs[0, 0]
    chance(ax)
    for i, (m, _) in enumerate(methods):
        w = d[(m, 'B0', 2, False)]
        a, b = np.mean(es[m]), np.mean(w)
        strip(ax, i - 0.16, es[m], STD, w=0.06, s=4, alpha=0.4)
        strip(ax, i + 0.16, w, BLUE, w=0.06, s=4, alpha=0.4)
        ax.plot([i - 0.16, i + 0.16], [a, b], color=INK2, lw=0.8, zorder=4)
        for x, v, col, ha, dx in ((i - 0.16, a, STD, 'right', -0.12), (i + 0.16, b, BLUE, 'left', 0.12)):
            mean_marker(ax, x, v, col, ms=6.5)
            ax.text(x + dx, v, f'{v:.2f}', fontsize=6.3, ha=ha, va='center', bbox=PATCH)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel('AUC, class-pure training')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=STD, mec='white', ms=6.5, label='subject-level cross-validation'),
                       Line2D([], [], ls='', marker='o', color=BLUE, mec='white', ms=6.5, label='$\\mathrm{AUC}_W$ at held-out sites')],
              loc='lower left', frameon=False, fontsize=6.3, handletextpad=0.1, borderaxespad=0.1)
    title(ax, 'a  Apparent and held-out performance, $k=2$')
    ax = axs[0, 1]
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    chance(ax)
    for i, (m, _) in enumerate(methods):
        for k, dx, mk in ((2, -0.16, 'o'), (4, 0.16, 's')):
            v = d[(m, 'B0', k, True)]
            strip(ax, i + dx, v, STD, w=0.06, s=4, alpha=0.4)
            mean_marker(ax, i + dx, np.mean(v), STD, ms=6, marker=mk, hollow=True)
            ax.text(i + dx, 0.93, f'{np.mean(v):.2f}', ha='center', fontsize=6.3)
    ax.set_ylim(0, 1)
    ax.set_ylabel('$\\mathrm{AUC}_R$, class-pure training')
    ax.legend(handles=[Line2D([], [], ls='', marker=mk, mfc='white', mec=STD, mew=1.2, ms=6, label=f'$k={k}$') for k, mk in ((2, 'o'), (4, 's'))],
              loc='upper left', frameon=False, fontsize=6.3, ncol=2, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0.0, 0.91), borderaxespad=0.1)
    title(ax, 'b  Site reversal')
    ax = axs[1, 0]
    chance(ax)
    for i, (m, _) in enumerate(methods):
        for des, dx, col in (('M', -0.16, REF), ('B0', 0.16, STD)):
            v = d[(m, des, 2, False)]
            strip(ax, i + dx, v, col, w=0.06, s=4, alpha=0.4)
            mean_marker(ax, i + dx, np.mean(v), col, ms=6.5)
            ax.text(i + dx, 0.77, f'{np.mean(v):.2f}', ha='center', fontsize=6.3)
    ax.set_ylim(0.35, 0.8)
    ax.set_ylabel('$\\mathrm{AUC}_W$')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=c, mec='white', ms=6.5, label=l) for c, l in ((REF, 'mixed training'), (STD, 'class-pure training'))],
              loc='lower right', frameon=False, fontsize=6.3, ncol=2, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
    title(ax, 'c  Discrimination at held-out sites, $k=2$')
    for ax in axs.ravel()[:3]:
        ax.set_xticks(range(3), [lab for _, lab in methods])
        ax.set_xlim(-0.55, 2.55)
    ax = axs[1, 1]
    gd = defaultdict(dict)
    for r in rows('T15A/rev1/repeat_metrics.csv'):
        if r['method'] in ('GroupDRO', 'GD_ERM') and r['reverse'] == 'True':
            gd[(r['method'], int(r['k']))][int(r['repeat'])] = f(r['pooled_AUC'])
    meths = [('tuning by leave-\nsite-pair-out', paired('T12B/paired_repeat_differences.csv', 'B1-B0', 'reverse_AUC'), STD),
             ('site-mean\nprojection', paired('T12B/paired_repeat_differences.csv', 'B2-B0', 'reverse_AUC'), STD),
             ('Group DRO', {k: [v - gd[('GD_ERM', k)][i] for i, v in gd[('GroupDRO', k)].items()] for k in (2, 4)}, STD),
             ('bridging, two-way,\n$b=5$ (for scale)', paired('T12C/paired_repeat_differences.csv', 'C0-B0', 'reverse_AUC', b=5, direction='twoway'), BLUE)]
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    for i, (_, dat, col) in enumerate(meths):
        for k, dy, mk in ((2, 0.15, 'o'), (4, -0.15, 's')):
            strip(ax, 3 - i + dy, dat[k], col, w=0.06, s=5, alpha=0.4, horizontal=True)
            mean_marker(ax, np.mean(dat[k]), 3 - i + dy, col, ms=5.5, marker=mk)
    ax.set_yticks([3, 2, 1, 0], [q[0] for q in meths], fontsize=6.5)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    ax.set_xlim(-0.2, 0.6)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel('Change in $\\mathrm{AUC}_R$ from class-pure training')
    ax.legend(handles=[Line2D([], [], ls='', marker=mk, color=INK2, ms=5, label=f'$k={k}$') for k, mk in ((2, 'o'), (4, 's'))],
              loc='upper right', frameon=False, fontsize=6.3, handletextpad=0.1)
    title(ax, 'd  Tuning, projection and reweighting')
    fig.tight_layout(pad=0.4, w_pad=1.4, h_pad=1.4)
    save(fig, 'fig4_methods')


def fig5_bridging():
    """Cross-class against same-class additions in all configurations; L; two collections of one institution."""
    groups, vals = [], []
    for c in COHORTS:
        x = pd.read_csv(ROOT / 'outputs' / ('T12C2' if c == 'ABIDE-I' else BASE[c]) / 'paired_repeat_differences.csv')
        x = x[x.contrast.eq('C0-S0')]
        for k, cells in bridged_cells(c).items():
            labs = []
            for _, b, d in cells:
                if b == 10:  # same-class additions were run for b = 2 and 5
                    continue
                q = x[x.k.eq(k) & x.b.eq(b) & x.direction.eq(d)]
                vals.append({m: q[q.metric.eq(n)].difference.to_numpy() for m, n in (('R', 'reverse_AUC'), ('W', 'within_site_AUC'))})
                labs.append(cell_label(b, d))
            groups.append((f'{c}, $k={k}$', labs))
    ys, heads, spans = forest_axes(groups)
    fig = plt.figure(figsize=(7.2, 5.4))
    left = fig.add_gridspec(1, 2, left=0.135, right=0.585, top=0.955, bottom=0.075, wspace=0.06, width_ratios=[1, 1])
    for j, (m, ttl, lim) in enumerate((('R', 'a  Change in $\\mathrm{AUC}_R$', (-0.12, 0.62)), ('W', 'b  Change in $\\mathrm{AUC}_W$', (-0.13, 0.21)))):
        ax = fig.add_subplot(left[j])
        forest_style(ax, groups, ys, heads, spans, j == 0)
        ax.axvline(0, color=INK2, lw=0.7, zorder=1)
        for y, v in zip(ys, vals):
            few = len(v[m]) < 20
            ax.plot(np.percentile(v[m], [2.5, 97.5]), [y, y], color=BLUE, lw=0.9, alpha=0.7)
            mean_marker(ax, v[m].mean(), y, BLUE, ms=5, hollow=few)
            if j:
                ax.text(0.985, y, str(len(v[m])), transform=ax.get_yaxis_transform(), fontsize=5.6, color=INK2, ha='right', va='center')
        if j:
            ax.text(0.985, heads[0], 'repeats', transform=ax.get_yaxis_transform(), fontsize=5.6, color=INK2, ha='right', va='center')
        ax.set_xlim(*lim)
        ax.set_xlabel('Cross-class $-$ same-class')
        title(ax, ttl)
    ax = fig.add_axes([0.665, 0.575, 0.32, 0.38])
    L_panel(ax)
    ax.grid(False)
    ax.set_xlabel('Design coefficient $L$')
    ax.set_ylabel('$\\mathrm{AUC}_R$, pooled training')
    for lg in [q for q in ax.get_children() if isinstance(q, plt.matplotlib.legend.Legend)]:
        for t in lg.get_texts():
            t.set_fontsize(5.8)
            if t.get_text() == 'concentrated (confirmatory)':
                t.set_text('bridges on half the sites')
    title(ax, 'c  Design coefficient')
    rm = defaultdict(list)
    for r in rows('T18/part4/repeat_metrics.csv'):
        rm[(r['method'], r['reverse'] == 'True')].append(f(r['pooled_AUC'] if r['reverse'] == 'True' else r['within_site_AUC']))
    ax = fig.add_axes([0.665, 0.1, 0.32, 0.36])
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    chance(ax)
    for i, (m, col) in enumerate((('P_cross', STD), ('P_same', BLUE), ('M_same', REF))):
        for rev, dx in ((False, -0.18), (True, 0.18)):
            v = rm[(m, rev)]
            if v:
                strip(ax, i + dx, v, col, w=0.08, s=4, alpha=0.4)
                mean_marker(ax, i + dx, np.mean(v), col, ms=6, hollow=rev)
                ax.text(i + dx, 0.87, f'{np.mean(v):.2f}', fontsize=6.3, ha='center')
    ax.set_xticks(range(3), ['different\ninstitutions', 'same\ninstitution', 'both classes in\neach collection'])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel('AUC')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=INK2, mec='white', ms=6, label='$\\mathrm{AUC}_W$'),
                       Line2D([], [], ls='', marker='o', mfc='white', mec=INK2, mew=1.2, ms=6, label='$\\mathrm{AUC}_R$')],
              loc='lower right', frameon=False, fontsize=6.3, handletextpad=0.1, borderaxespad=0.1)
    title(ax, 'd  Origin of the two collections')
    save(fig, 'fig5_bridging')


def fig6_within():
    """WSPL against pooled training on the same bridged participants, 32 configurations, with score anatomy."""
    groups, vals = [], []
    for c in COHORTS:
        d = cohort_metrics(c)
        for k, cells in bridged_cells(c).items():
            groups.append((f'{c}, $k={k}$', [cell_label(b, q) for _, b, q in cells]))
            vals += [{(m, e): d[(m, k, b, q, e)] for m in ('C0', 'L3') for e in 'RW'} for _, b, q in cells]
    assert len(vals) == 32
    ys, heads, spans = forest_axes(groups)
    fig = plt.figure(figsize=(7.2, 5.9))
    left = fig.add_gridspec(1, 2, left=0.135, right=0.645, top=0.925, bottom=0.07, wspace=0.06, width_ratios=[1.25, 1])
    ax = fig.add_subplot(left[0])
    forest_style(ax, groups, ys, heads, spans, True)
    ax.axvline(0.5, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    for y, v in zip(ys, vals):
        for m, col, dy in (('C0', STD, -0.2), ('L3', BLUE, 0.2)):
            ax.plot(np.percentile(v[(m, 'R')], [2.5, 97.5]), [y + dy] * 2, color=col, lw=0.8, alpha=0.6)
            mean_marker(ax, v[(m, 'R')].mean(), y + dy, col, ms=4.2)
    ax.set_xlim(0, 1)
    ax.set_xlabel('$\\mathrm{AUC}_R$')
    title(ax, 'a  Site-reversal AUC')
    ax = fig.add_subplot(left[1])
    forest_style(ax, groups, ys, heads, spans, False)
    ax.axvline(0, color=INK2, lw=0.7, zorder=1)
    for y, v in zip(ys, vals):
        e = v[('L3', 'W')] - v[('C0', 'W')]
        ax.plot(np.percentile(e, [2.5, 97.5]), [y, y], color=BLUE, lw=0.9, alpha=0.7)
        mean_marker(ax, e.mean(), y, BLUE, ms=4.8)
    ax.set_xlim(-0.25, 0.13)
    ax.set_xlabel('WSPL $-$ pooled, $\\mathrm{AUC}_W$')
    title(ax, 'b  Change in $\\mathrm{AUC}_W$')
    fig.legend(handles=[Line2D([], [], ls='', marker='o', color=STD, mec='white', ms=6, label='pooled training'),
                        Line2D([], [], ls='', marker='o', color=BLUE, mec='white', ms=6, label='within-site pairs (WSPL)')],
               loc='upper left', ncol=2, frameon=False, fontsize=6.8, handletextpad=0.1, bbox_to_anchor=(0.13, 1.0))
    for (lo, m, ttl) in ((0.675, 'C0', 'c  Pooled training'), (0.378, 'L3', 'd  WSPL')):
        ax = fig.add_axes([0.685, lo, 0.3, 0.25])
        densities(ax, ranks_by_job('T13B/reference_predictions.csv', lambda r, m=m: r['feature'] == 'CC200' and r['method'] == m
                                   and r['k'] == '2' and r['b'] == '5' and r['direction'] == 'twoway', 'score'))
        if m == 'L3':
            ax.set_xlabel('Score rank (0 = control-like, 1 = case-like)', fontsize=7)
        else:
            ax.set_xticklabels([])
        title(ax, ttl)
    a2 = defaultdict(lambda: defaultdict(list))
    for r in rows('T18/part1/A2_repeat_metrics.csv'):
        a2[(r['method'], r['k'], r['b'], r['direction'])][r['repeat']].append(f(r['AUC']))
    ax = fig.add_axes([0.735, 0.07, 0.25, 0.205])
    chance(ax)
    for i, k in enumerate(('2', '4')):
        for j, (m, b, q, col) in enumerate((('B0', '0', 'none', DESIGN['pure']), ('C0', '5', 'twoway', STD), ('L3', '5', 'twoway', BLUE))):
            v = [np.mean(u) for u in a2[(m, k, b, q)].values()]
            x = i + (j - 1) * 0.26
            strip(ax, x, v, col, w=0.06, s=4, alpha=0.45)
            mean_marker(ax, x, np.mean(v), col, ms=5.5)
    ax.set_xticks([0, 1], ['$k=2$', '$k=4$'])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(0.2, 1.22)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel('Same-diagnosis\nsite AUC', fontsize=7)
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=c, mec='white', ms=5.5, label=l) for c, l in
                       ((DESIGN['pure'], 'class-pure'), (STD, 'pooled'), (BLUE, 'WSPL'))],
              loc='upper center', ncol=3, frameon=False, fontsize=6, handletextpad=0.0, columnspacing=0.5, borderaxespad=0.0)
    title(ax, 'e  Site role in the score')
    save(fig, 'fig6_within')


def fig7_partial():
    """Unequal case fractions at sites that all hold both classes; both AUCs on one scale."""
    deltas = ['0.0', '0.1', '0.2', '0.3', '0.4', '0.5']
    met = defaultdict(list)
    for r in rows('T20A/repeat_metrics.csv'):
        met[(r['method'], r['delta'])].append(r)
    meths = (('M0', STD, 'o', '-', 'pooled'), ('RW', DESIGN['twoway'], 's', '-', 'site-by-class weights'),
             ('CB', DESIGN['pure'], 'D', '-', 'ComBat'), ('L3', BLUE, 'o', '-', 'WSPL'),
             ('L1', BLUE_RAMP['oneway'], '^', (0, (3, 1.5)), 'site intercepts'))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, metric, ttl in ((axes[0], 'test_auc', 'a  $\\mathrm{AUC}_W$ at new sites'), (axes[1], 'reverse_auc', 'b  $\\mathrm{AUC}_R$')):
        ax.axhspan(0, 0.5, color=TINT, zorder=0, lw=0)
        chance(ax)
        for m, col, mk, ls, lab in meths:
            xs = [i for i, d in enumerate(deltas) if met[(m, d)]]
            ax.plot(xs, [np.mean([f(r[metric]) for r in met[(m, deltas[i])]]) for i in xs], color=col, lw=1.4, ls=ls, marker=mk, ms=4,
                    mec='white', mew=0.6, zorder=3, label=lab)
        ax.set_ylim(0.1, 0.75)  # one scale for both measures
        title(ax, ttl)
    ax = axes[2]
    ax.axhline(0, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for col, key, off, lab in ((STD, 'subject_cv_auc', -0.15, 'subject-level cross-validation'), (BLUE, 'site_cv_auc', 0.15, 'leave one training site out')):
        xs, ys = [], []
        for i, d in enumerate(deltas):
            e = [f(r[key]) - f(r['test_auc']) for r in met[('M0', d)] if r[key]]
            if e:
                strip(ax, i + off, e, col, w=0.06, s=4)
                xs.append(i + off)
                ys.append(np.mean(e))
        ax.plot(xs, ys, color=col, lw=1.4, marker='o', ms=4, mec='white', mew=0.6, zorder=4, label=lab)
    ax.legend(loc='upper left', frameon=False, fontsize=6.3, handlelength=1.6, borderaxespad=0.2)
    ax.set_ylim(-0.3, 0.72)
    ax.set_ylabel('Estimate $-$ $\\mathrm{AUC}_W$')
    title(ax, 'c  Error of internal estimates')
    for ax in axes:
        ax.set_xticks(range(6), ['50/50', '60/40', '70/30', '80/20', '90/10', '100/0'], fontsize=6)
        ax.set_xlabel('Cases (%), case-/control-leaning sites', fontsize=7)
    axes[0].set_ylabel('AUC')
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0, 1, 0.93))
    fig.legend(h, l, loc='upper left', ncol=5, frameon=False, bbox_to_anchor=(0.04, 1.0), fontsize=6.5, handlelength=1.8, columnspacing=1.2)
    save(fig, 'fig7_partial')


def figS_lambda():
    """Mixing the pooled cross-entropy into WSPL: the cliff at lambda = 0, and what selection picks."""
    cur = defaultdict(dict)
    for r in rows('T16A/fixed_lambda_curve.csv'):
        if r['b'] == '5':
            cur[(int(r['k']), r['direction'], r['metric'])][f(r['lambda'])] = f(r['mean'])
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    from matplotlib.colors import LinearSegmentedColormap
    lamcol = LinearSegmentedColormap.from_list('lam', [BLUE, '#c3c2bd', STD])  # diverging: WSPL blue -> pooled red
    styles = {(2, 'oneway'): (REF, '-'), (2, 'twoway'): (INK2, '-'),
              (4, 'oneway'): (REF, (0, (3, 1.5))), (4, 'twoway'): (INK2, (0, (3, 1.5)))}
    for j, (metric, yl, ttl, lim) in enumerate((('reverse_AUC', '$\\mathrm{AUC}_R$', 'a  $\\mathrm{AUC}_R$ against $\\lambda$',
                                                (0.15, 0.72)),
                                               ('within_site_AUC', '$\\mathrm{AUC}_W$',
                                                'b  $\\mathrm{AUC}_W$ against $\\lambda$', (0.57, 0.65)))):
        ax = axes[j]
        if metric == 'reverse_AUC':
            chance(ax)
        for (k, d), (col, ls) in styles.items():
            c = cur[(k, d, metric)]
            lams = sorted(c)
            ax.plot(lams, [c[x] for x in lams], color=col, ls=ls, lw=1.3, zorder=3)
            if metric == 'reverse_AUC':
                ax.text(1.05, c[1.0], f"$k={k}$, {'one' if d == 'oneway' else 'two'}-way", fontsize=6.2,
                        color=INK2, va='center')
            ax.scatter(lams, [c[x] for x in lams], s=26, c=[lamcol(x) for x in lams], edgecolor='white',
                       linewidths=0.7, zorder=6)
        ax.set_xticks([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1], ['0\nWSPL', '.1', '.3', '.5', '.7', '.9', '1\npooled'])
        ax.set_xlabel('Weight $\\lambda$ of pooled cross-entropy')
        ax.set_ylabel(yl)
        ax.set_ylim(*lim)
        title(ax, ttl)
    axes[0].set_xlim(-0.05, 1.45)
    ax = axes[2]
    cnt = defaultdict(lambda: defaultdict(int))
    for r in rows('T16A/selected_lambda_distribution.csv'):
        if r['b'] == '5':
            cnt[r['method']][f(r['lambda'])] += int(r['count'])
    lams = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    for m, col, dx, lab in (('P1-W', BLUE, -0.17, r'$\widetilde{\mathrm{AUC}}_W$'), ('P1-S', STD, 0.17, 'subject-level folds')):
        tot = sum(cnt[m].values())
        ax.bar(np.arange(7) + dx, [100 * cnt[m][x] / tot for x in lams], width=0.32, color=col, label=lab,
               zorder=3)
    ax.set_xticks(range(7), ['0', '.1', '.3', '.5', '.7', '.9', '1'])
    ax.set_xlabel('Selected $\\lambda$ (four configurations)')
    ax.set_ylabel('Repeats (%)')
    ax.legend(title='inner-fold criterion', title_fontsize=6.3, loc='upper right', frameon=False, fontsize=6.3)
    title(ax, 'c  Selected $\\lambda$')
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, 'figS_lambda')


def figS_replication():
    """The three findings on ABIDE-II (top row) and ADHD-200 (bottom row)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for row, (cohort, base, ks) in enumerate((('ABIDE-II', 'T14B/stage2', (1, 2, 4)),
                                              ('ADHD-200', 'T17A/stage2', (1,)))):
        rm = defaultdict(list)
        for r in rows(f'{base}/repeat_metrics.csv'):
            v = f(r['within_site_AUC']) if r['reverse'] == 'False' else f(r['pooled_AUC'])
            rm[(r['method'], int(r['k']), int(r['b']), r['direction'], r['reverse'] == 'True')].append(v)
        ax = axes[row, 0]
        ax.axhspan(0, 0.5, color=TINT, zorder=0)
        for arm, rev, col, dx, lab in (('M', False, REF, 0.18, 'mixed, $\\mathrm{AUC}_W$'), ('P', False, STD, 0.0,
                                                                                    'class-pure, $\\mathrm{AUC}_W$'),
                                       ('P', True, STD, -0.18, 'class-pure, $\\mathrm{AUC}_R$')):
            means = []
            for i, k in enumerate(ks):
                v = rm[(arm, k, 0, 'none', rev)]
                strip(ax, i + dx, v, col, w=0.05, s=4)
                means.append(np.mean(v))
                mean_marker(ax, i + dx, means[-1], col, hollow=rev)
            ax.plot(np.arange(len(ks)) + dx, means, color=col, lw=1.3, ls=(0, (4, 2)) if rev else '-', zorder=4,
                    label=lab)
        chance(ax)
        ax.set_xticks(range(len(ks)), [str(k) for k in ks])
        ax.set_xlim(-0.5, len(ks) - 0.5)
        ax.set_ylim(0, 1.3)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel('Class-pure sites per class $k$')
        ax.set_ylabel(f'{cohort}\nAUC')
        if row == 0:
            ax.legend(loc='upper right', frameon=False, fontsize=6, handlelength=2.0, borderaxespad=0.1)
        title(ax, f"{'ad'[row]}  Class-pure and mixed")
        ax = axes[row, 1]
        ax.plot([0.2, 1], [0.2, 1], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for r_m, col in (('E_subj', STD), ('E_LSPO', BLUE)):
            for k, mk in ((1, 'D'), (2, 'o'), (4, 's')):
                pe = [r for r in rows(f'{base}/performance_estimates.csv') if r['method'] == r_m and r['k'] == str(k)]
                if not pe:
                    continue
                x = np.array([f(r['within_site_AUC']) for r in pe])
                y = np.array([f(r['estimate']) for r in pe])
                ax.scatter(x, y, s=8, color=col, alpha=0.4, lw=0, marker=mk, zorder=2)
                mean_marker(ax, x.mean(), y.mean(), col, ms=6.5, marker=mk)
        ax.set_xlim(0.2, 1.0)
        ax.set_ylim(0.0, 1.3)  # the legend is above the data
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel('$\\mathrm{AUC}_W$ on held-out sites')
        ax.set_ylabel('Estimate from training data')
        hs = [Line2D([], [], ls='', marker='o', color=STD, ms=5, label='subject-level CV')]
        if row == 0:
            hs.append(Line2D([], [], ls='', marker='o', color=BLUE, ms=5, label='LSPO'))
            hs += [Line2D([], [], ls='', marker=mk, color=INK2, mfc='none', ms=5, label=f'$k={k}$')
                   for k, mk in ((2, 'o'), (4, 's'))]
        else:
            hs.append(Line2D([], [], ls='', marker='D', color=INK2, mfc='none', ms=5, label='$k=1$ (LSPO n.a.)'))
        ax.legend(handles=hs, loc='upper center', ncol=2 - row, frameon=False, fontsize=6, handletextpad=0.1, columnspacing=0.8, borderaxespad=0.1)
        title(ax, f"{'be'[row]}  Internal estimates")
        ax = axes[row, 2]
        chance(ax, axis='x')
        cells = sorted({(k, b, d) for (m, k, b, d, rev) in rm if m == 'L3'})
        yl = []
        for i, (k, b, d) in enumerate(cells):
            y = len(cells) - 1 - i
            c0, l3 = np.mean(rm[('C0', k, b, d, True)]), np.mean(rm[('L3', k, b, d, True)])
            if abs(l3 - c0) > 0.04:
                ax.annotate('', xy=(l3, y), xytext=(c0, y),
                            arrowprops=dict(arrowstyle='-|>', lw=1.2, color=BLUE, shrinkA=3, shrinkB=3))
            dy = 0 if abs(l3 - c0) > 0.04 else 0.2
            mean_marker(ax, c0, y + dy, STD, ms=5.5)
            mean_marker(ax, l3, y - dy, BLUE, ms=5.5)
            yl.append(f"$k={k}$, $b={b}$, {'one' if d == 'oneway' else 'two'}-way")
        ax.set_yticks(range(len(cells))[::-1], yl)
        ax.tick_params(axis='y', length=0, labelsize=6.3)
        ax.set_xlim(0, 0.8)
        ax.set_ylim(-0.6, len(cells) - 0.4)
        ax.set_xlabel('$\\mathrm{AUC}_R$, pooled (red) → WSPL (blue)')
        title(ax, f"{'cf'[row]}  Pooled training and WSPL")
    fig.tight_layout(pad=0.4, h_pad=1.2, w_pad=0.8)
    save(fig, 'figS_replication')


def figS_published():
    """Two published multi-site methods (T19): shortcut under class-pure training, with and without the reverse set
    in their transductive unlabeled pool; bridging; subject-level CV against new sites."""
    d = defaultdict(list)  # (method, design, k, metric, condition) -> per-repeat AUCs
    for r in rows('T19/rev2/repeat_metrics.csv'):
        if r['model'] == 'LR':
            rev = r['reverse'] == 'True'
            d[('LR', r['design'], int(r['k']), rev, 'real')].append(f(r['pooled_AUC'] if rev else r['within_site_AUC']))
        elif r['design'] == 'M' and r['model'] in ('Kunda', 'Parisot-HO'):
            d[(r['model'], 'M', int(r['k']), False, 'real')].append(f(r['within_site_AUC']))
    for r in rows('T19/rev3/repeat_metrics.csv'):
        key = (r['model'], r['design'], int(r['k']), r['reverse'] == 'True')
        d[key + ('real',)].append(f(r['AUC']))
        d[key + ('pool',)].append(f(r['AUC_rev2']))
    methods = [('LR', 'logistic\nregression'), ('Parisot-HO', 'population\ngraph network'), ('Kunda', 'MIDA\npipeline')]
    conds = [('B0', 'real', STD, -0.24, False), ('B0', 'pool', REF, 0.0, True), ('C0', 'real', BLUE, 0.24, False)]
    fig = plt.figure(figsize=(7.2, 5.1))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.3)
    panels = [(gs[0, 0], 2, True, 'a  $\\mathrm{AUC}_R$, $k=2$'), (gs[0, 1], 4, True, 'b  $\\mathrm{AUC}_R$, $k=4$'),
              (gs[1, 0], 2, False, 'c  $\\mathrm{AUC}_W$, $k=2$')]
    for spec, k, rev, ttl in panels:
        ax = fig.add_subplot(spec)
        if rev:
            ax.axhspan(0, 0.5, color=TINT, zorder=0)
        chance(ax)
        for i, (m, _) in enumerate(methods):
            for des, cond, col, dx, hollow in conds:
                v = d.get((m, des, k, rev, cond))
                if not v:
                    continue
                strip(ax, i + dx, v, col, w=0.06, s=4, alpha=0.4)
                mean_marker(ax, i + dx, np.mean(v), col, ms=6.5, hollow=hollow)
                ax.text(i + dx, 0.965 if rev else 0.82, f'{np.mean(v):.2f}', ha='center', va='top', fontsize=5.8,
                        color=INK)
            if not rev:
                mv = d[(m, 'M', k, False, 'real')]
                ax.plot([i - 0.36, i + 0.36], [np.mean(mv)] * 2, color=INK, lw=0.9, zorder=4)
        ax.set_xticks(range(3), [lab for _, lab in methods])
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim((0, 1) if rev else (0.35, 0.83))
        ax.set_yticks(np.arange(0, 1.01, 0.2) if rev else np.arange(0.4, 0.71, 0.1))
        ax.set_ylabel('$\\mathrm{AUC}_R$' if rev else '$\\mathrm{AUC}_W$')
        title(ax, ttl)
    ax = fig.add_subplot(gs[1, 1])
    chance(ax)
    es = defaultdict(list)
    for r in rows('T19/rev2/E_subj.csv'):
        es[r['model']].append(f(r['E_subj']))
    for i, (m, _) in enumerate(methods):
        a, b = np.mean(es[m]), np.mean(d[(m, 'B0', 2, False, 'real')])
        strip(ax, i - 0.15, es[m], STD, w=0.05, s=4, alpha=0.4)
        strip(ax, i + 0.15, d[(m, 'B0', 2, False, 'real')], BLUE, w=0.05, s=4, alpha=0.4)
        ax.plot([i - 0.15, i + 0.15], [a, b], color=INK2, lw=0.7, zorder=4)
        mean_marker(ax, i - 0.15, a, STD, ms=6.5)
        mean_marker(ax, i + 0.15, b, BLUE, ms=6.5)
        ax.text(i, 1.1, f'{a - b:+.2f}'.replace('-', '−'), ha='center', va='top', fontsize=6.3, color=INK, fontweight='bold')
    ax.set_xticks(range(3), [lab for _, lab in methods])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel('AUC (class-pure, $k=2$)')
    title(ax, 'd  Subject-level CV and $\\mathrm{AUC}_W$')
    h = [Line2D([], [], marker='o', ls='', color=STD, mec='white', ms=6.5, label='class-pure, reverse set kept out of the fit'),
         Line2D([], [], marker='o', ls='', color=REF, mfc='white', mew=1.2, ms=6.5,
                label='class-pure, reverse set in the fit without labels (original setting)'),
         Line2D([], [], marker='o', ls='', color=BLUE, mec='white', ms=6.5, label='two-way bridging, $b=5$'),
         Line2D([], [], color=INK, lw=0.9, label='mixed training (panel c)')]
    fig.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=6.6,
               handletextpad=0.3, columnspacing=1.2)
    h2 = [Line2D([], [], marker='o', ls='', color=STD, mec='white', ms=6.5, label='subject-level 5-fold CV'),
          Line2D([], [], marker='o', ls='', color=BLUE, mec='white', ms=6.5, label=r'$\mathrm{AUC}_W$')]
    ax.legend(handles=h2, loc='lower left', frameon=False, fontsize=6.3, handletextpad=0.2)
    fig.subplots_adjust(top=0.87)
    save(fig, 'figS_published', bbox_inches='tight', pad_inches=0.03)


def figS_tradeoff():
    """Trade-off between reverse-set AUC and within-site AUC as bridges are added (ABIDE-I, CC200)."""
    val = {}
    for r in rows('T13B/main_table.csv'):
        if r['feature'] == 'CC200' and r['method'] in ('C0', 'L3') and (
                (r['reverse'] == 'False' and r['metric'] == 'within_site_AUC') or r['reverse'] == 'True'):
            val[(r['method'], r['k'], r['direction'], int(r['b']), r['reverse'] == 'True')] = float(r['mean'])
    b0 = {}  # pure baseline (b = 0) from T12-A, n = 40
    for r in rows('T12A/main_table.csv'):
        if r['arm'] == 'P' and r['n'] == '40' and r['k'] in ('2', '4') and r['no_zero_roi'] == 'False':
            if r['reverse'] == 'False' and r['metric'] == 'within_site_AUC':
                b0[(r['k'], False)] = float(r['mean'])
            if r['reverse'] == 'True' and r['metric'] == 'pooled_AUC':
                b0[(r['k'], True)] = float(r['mean'])
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.8), sharex=True, sharey=True)
    for i, k in enumerate(('2', '4')):
        for j, d in enumerate(('oneway', 'twoway')):
            ax = axes[2 * i + j]
            ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
            for meth, col in (('C0', STD), ('L3', BLUE)):
                bs = [2, 5, 10]
                x = [val[(meth, k, d, b, True)] for b in bs]
                y = [val[(meth, k, d, b, False)] for b in bs]
                if meth == 'C0':
                    x, y, bs = [b0[(k, True)]] + x, [b0[(k, False)]] + y, [0] + bs
                ax.plot(x, y, color=col, lw=1.6, zorder=3, solid_capstyle='round')
                ax.scatter(x, y, s=22, color=col, edgecolor='white', linewidths=0.8, zorder=4)
                for xb, yb, b in zip(x, y, bs):
                    # pooled labels lie above the line, except where the line of WSPL is close (k = 4, two-way, b = 10)
                    right = meth == 'L3' or b == 0 or (k, d, b) == ('4', 'twoway', 10)
                    ax.annotate(f'$b={b}$' if b in (0, 10) else f'{b}', (xb, yb), xytext=(5, -1) if right else (-4, 4), va='center',
                                textcoords='offset points', ha='left' if right else 'right', fontsize=6, color=INK2)
            title(ax, f"{'abcd'[2 * i + j]}  $k={k}$, {'one-way' if d == 'oneway' else 'two-way'}")
            ax.set_xlabel('$\\mathrm{AUC}_R$')
    axes[0].set_ylabel('$\\mathrm{AUC}_W$')
    axes[0].set_xlim(0.02, 0.86)
    axes[0].set_ylim(0.54, 0.665)
    hs = [Line2D([], [], color=STD, lw=1.6, marker='o', ms=4, mec='white', label='pooled training'),
          Line2D([], [], color=BLUE, lw=1.6, marker='o', ms=4, mec='white', label='within-site pairs (WSPL)')]
    fig.legend(handles=hs, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, w_pad=0.6, rect=(0, 0, 1, 0.9))
    save(fig, 'figS_tradeoff')


def figS_gdro():
    """Group DRO on class-pure data: the shortcut drives every group loss near zero, so the weights stay uniform."""
    diag = [r for r in rows('T15A/rev1/final_diagnostics.csv')
            if r['method'] == 'GroupDRO' and r['role'] == 'final' and r['design'] == 'B0']
    fig = plt.figure(figsize=(4.2, 2.6))
    gs = fig.add_gridspec(1, 2, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    for i, k in enumerate((2, 4)):
        q = [x for r in diag if r['k'] == str(k) for x in eval(r['q'])]
        strip(ax, i, q, STD, w=0.15, s=5, alpha=0.35)
        ax.plot([i - 0.28, i + 0.28], [1 / (2 * k)] * 2, color=BLUE, lw=1.4, zorder=4)
    ax.text(1.32, 0.125, '$1/(2k)$', color=BLUE, fontsize=6.3, va='center')
    ax.set_xticks([0, 1], ['$k=2$', '$k=4$'])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylim(0, 0.4)
    ax.set_ylabel('Final group weight')
    title(ax, 'a  Group weights')
    ax = fig.add_subplot(gs[0, 1])
    for i, k in enumerate((2, 4)):
        ls = [x for r in diag if r['k'] == str(k) for x in eval(r['group_losses'])]
        strip(ax, i, ls, STD, w=0.15, s=5, alpha=0.35)
        ax.plot([i - 0.28, i + 0.28], [np.median(ls)] * 2, color=INK, lw=1.4, zorder=4)
    ax.axhline(np.log(2), color=INK2, lw=0.6, ls=(0, (3, 2)))
    ax.text(0.5, np.log(2) * 0.75, 'loss of a constant score', fontsize=6.3, color=INK2, ha='center', va='top')
    ax.set_yscale('log')
    ax.set_ylim(1e-4, 3)
    ax.set_xticks([0, 1], ['$k=2$', '$k=4$'])
    ax.set_xlim(-0.5, 1.9)
    ax.set_ylabel('Training loss per group (site)')
    title(ax, 'b  Group losses')
    save(fig, 'figS_gdro', bbox_inches='tight', pad_inches=0.03)

def figS_siteid():
    """Site identification from connectivity features."""
    a1 = defaultdict(lambda: defaultdict(list))
    for r in rows('T18/part1/A1_repeat_metrics.csv'):
        a1[r['group']][r['mode']].append(f(r['value']))
    level = {r['group']: f(r['chance']) for r in rows('T18/part1/A1_main_table.csv')}
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    subsets = [('all', 'all participants', INK2), ('TD', 'controls only', CTRL), ('case', 'cases only', CASE)]
    for i, c in enumerate(COHORTS[:3]):
        for j, (s, _, col) in enumerate(subsets):
            x, g = i + (j - 1) * 0.25, f'{c}_{s}'
            ax.bar(x, np.mean(a1[g]['observed']), width=0.2, color=col, zorder=1)
            ax.plot([x - 0.12, x + 0.12], [level[g]] * 2, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=4)
            strip(ax, x, a1[g]['null'], INK, w=0.06, s=4)
    ax.set_xticks(range(3), COHORTS[:3])
    ax.set_ylim(0, 1.22)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel('Balanced accuracy of site identification')
    ax.legend(handles=[Line2D([], [], ls='', marker='s', ms=6, color=c, label=l) for _, l, c in subsets] +
              [Line2D([], [], ls='', marker='o', ms=4, color=INK, alpha=0.5, label='permuted site labels'),
               Line2D([], [], color=INK, lw=0.9, ls=(0, (3, 2)), label='chance, $1/S$')],
              loc='upper left', frameon=False, fontsize=6.2, ncol=3, handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(pad=0.4)
    save(fig, 'figS_siteid')


def figS_allocation():
    """Bridges spread evenly over sites or concentrated on half of them."""
    fig, ax = plt.subplots(figsize=(3.8, 2.6))
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    cells = [(k, d) for k in (2, 4) for d in ('oneway', 'twoway')]
    for i, (k, d) in enumerate(cells):
        for feat, dy, mk in (('CC200', 0.15, 'o'), ('HO', -0.15, 's')):
            v = [f(r['difference']) for r in rows('T14A/paired_repeat_differences.csv')
                 if r['contrast'] == 'C0:equal-concentrated' and r['metric'] == 'common_reverse_AUC'
                 and r['k'] == str(k) and r['direction'] == d and r['feature'] == feat]
            strip(ax, 3 - i + dy, v, BLUE_RAMP[d], w=0.06, s=6, alpha=0.5, horizontal=True)
            mean_marker(ax, np.mean(v), 3 - i + dy, BLUE, ms=5.5, marker=mk)
    ax.set_yticks([3, 2, 1, 0], [f"$k={k}$, {'one' if d == 'oneway' else 'two'}-way" for k, d in cells])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel('Change in $\\mathrm{AUC}_R$, even $-$ concentrated allocation')
    ax.legend(handles=[Line2D([], [], ls='', marker='o', color=BLUE, ms=5, label='CC200'),
                       Line2D([], [], ls='', marker='s', color=BLUE, ms=5, label='Harvard-Oxford')],
              loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=6.3, handletextpad=0.2)
    fig.tight_layout(pad=0.4)
    save(fig, 'figS_allocation')


def figS_institutions():
    """Similarity of the two collections of an institution and AUC_R."""
    pts = sorted(rows('T18/part4/institution_comparison.csv'), key=lambda r: f(r['subset_AUC']))
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    ax.axhspan(0, 0.5, color=TINT, zorder=0)
    chance(ax)
    for r in pts:
        x, y = f(r['subset_AUC']), f(r['reverse_AUC'])
        mean_marker(ax, x, y, BLUE, ms=7)
        ax.annotate(r['site'], (x, y), xytext=(-7, 0), textcoords='offset points', fontsize=6.5, ha='right', va='center')
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(0.15, 0.8)
    ax.set_xlabel('AUC for telling the two collections apart')
    ax.set_ylabel('$\\mathrm{AUC}_R$ (same institution)')
    fig.tight_layout(pad=0.4)
    save(fig, 'figS_institutions')


if __name__ == '__main__':
    todo = sys.argv[1:] or [n for n in list(globals()) if n.startswith('fig') and callable(globals()[n])]
    for name in todo:
        pf.RNG = np.random.default_rng(0)  # jitter does not depend on which figures are drawn
        globals()[name]()
